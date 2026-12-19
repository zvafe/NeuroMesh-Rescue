"""Focused pytest suite for the simplified cooperative exploration simulation."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch

from neuromesh.core.critic import CentralizedCritic
from neuromesh.core.hooks import BaseLinkHook, ConservatismConfig
from neuromesh.core.snn_cell import (
    MAX_FRONTIERS,
    NeuroMeshSNNCell,
    build_local_graph_tensors,
)
from neuromesh.core.types import RobotMode
from neuromesh.sim.baselines import GreedyNearestFrontierPolicy
from neuromesh.sim.procedural_maps import generate_procedural_map
from neuromesh.sim.sim_backend import ExploreSimBackend

ROOT = Path(__file__).resolve().parent.parent


def test_procedural_maps_connected() -> None:
    rng = np.random.default_rng(123)
    for kind in ("rooms", "corridors", "pillars"):
        tmap = generate_procedural_map(rng, kind=kind, width_m=48.0, height_m=36.0)
        assert tmap.total_free_cells > 500
        assert tmap.is_free(*tmap.portal_xy, inflated=False)


def test_conservatism_hook_zero_and_nonzero() -> None:
    c0 = ConservatismConfig(conservatism=0.0)
    assert c0.compute_penalty(50.0, False, 1.0) == 0.0
    c1 = ConservatismConfig(conservatism=0.5)
    assert c1.compute_penalty(50.0, False, 1.0) < 0.0
    assert c1.compute_penalty(50.0, False, 1.0) < c1.compute_penalty(50.0, True, 1.0)


def test_retreat_or_link_and_help_rejoins_exploration() -> None:
    sim = ExploreSimBackend.from_procedural(num_robots=2, seed=42, map_share=True)
    hook = sim.base_link_hook
    r1 = sim.robots["R01"]
    r2 = sim.robots["R02"]
    c1 = sim.controllers["R01"]
    c2 = sim.controllers["R02"]

    # Force R01 into a "locally exhausted" belief map (all free cells marked known) and far from R02
    c1.belief_map.grid[:, :] = 0
    c1.belief_map.known_free_count = int((c1.belief_map.grid == 0).sum())
    c1.belief_map.known_count = c1.belief_map.grid.size
    r1.mode = RobotMode.EXPLORING
    sim.refresh_frontiers()
    sim.apply_frontier_actions({})
    assert r1.mode == RobotMode.REPORTING
    assert any(ev.event_type == "EXPLORE_COMPLETE" for ev in hook.events)

    # Now reset R01's belief to partially unknown and move R01 next to R02 who has frontiers
    c1.belief_map.grid[:, :] = -1
    c1.belief_map.known_free_count = 0
    c1.belief_map.known_count = 0
    r1.x, r1.y = r2.x + 1.0, r2.y
    sim._update_mesh_and_sharing(dt=0.2)
    sim.refresh_frontiers()
    assert len(sim.frontiers_by_robot["R01"]) > 0
    sim.apply_frontier_actions({"R01": 0, "R02": 0})
    assert r1.mode == RobotMode.EXPLORING
    assert sim.retreat_rejoin_count >= 1


def test_base_link_hook_fires_on_return() -> None:
    hook = BaseLinkHook()
    sim = ExploreSimBackend.from_procedural(num_robots=1, seed=7, base_link_hook=hook)
    r1 = sim.robots["R01"]
    c1 = sim.controllers["R01"]
    # Mark map exhausted while robot is right at start
    c1.belief_map.grid[:, :] = 0
    c1.belief_map.known_free_count = c1.belief_map.grid.size
    r1.x, r1.y = r1.start_x, r1.start_y
    sim.refresh_frontiers()
    sim.apply_frontier_actions({})
    sim.step_physics(0.4)
    assert r1.mode == RobotMode.RETURNED
    assert hook.base_link_established is True


def test_snn_forward_and_cuda_backward() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sim = ExploreSimBackend.from_procedural(num_robots=6, seed=99)
    snn = NeuroMeshSNNCell(hidden_dim=64, num_substeps=4).to(device)
    critic = CentralizedCritic(hidden_dim=64).to(device)

    _, x, ei, ea, ff, fm = build_local_graph_tensors(
        sim.robots, sim.mesh, sim.frontiers_by_robot,
        sim.arena_scale_m, sim.r_comm_m, sim.max_speed_mps,
        max_frontiers=MAX_FRONTIERS, device=device,
    )
    u1, u2 = snn.init_membranes(x.shape[0], device=device)
    emb, u1_out, u2_out, fr, s2 = snn(x, ei, ea, u1, u2, torch.tensor(0.8, device=device))
    logits = snn.score_frontiers(emb, ff, fm)
    assert logits.shape == (6, MAX_FRONTIERS)
    assert u1_out.shape == (6, 64)
    assert torch.isfinite(logits[fm]).all()
    assert 0.0 <= float(fr.mean().item()) <= 1.0

    gs = torch.from_numpy(sim.global_stats_vector()).to(device)
    val = critic(x, ei, ea, gs)
    loss = logits[fm].mean() + val.pow(2)
    loss.backward()
    has_grad = any(p.grad is not None and torch.isfinite(p.grad).all() for p in snn.parameters())
    assert has_grad


def test_greedy_explores_hazard_free_yaml_maps() -> None:
    for yaml_name in ("momaia_tunnel.yaml", "branching_mine.yaml"):
        sim = ExploreSimBackend.from_yaml(ROOT / "configs" / yaml_name, num_robots=6, seed=101)
        greedy = GreedyNearestFrontierPolicy()
        for _ in range(25):
            actions = greedy.select_actions(sim.frontiers_by_robot)
            sim.apply_frontier_actions(actions)
            sim.step_physics(sim.decision_interval_s)
        assert sim.team_coverage() > 0.25


def test_explore_viewer_offscreen_smoke() -> None:
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    from PyQt5.QtWidgets import QApplication

    from neuromesh.ui.explore_viewer import ExploreViewer

    app = QApplication.instance() or QApplication([])
    win = ExploreViewer(num_robots=4, seed=42)
    win.step_once()
    win.canvas.repaint()
    assert win.sim is not None
    assert win.sim.time_s > 0.0
    win.close()
    _ = app
