"""Focused pytest suite for v0.2 multi-hop relay & cooperative exploration simulation."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch

from neuromesh.core.critic import CentralizedCritic
from neuromesh.core.hooks import BaseLinkHook, ConservatismConfig
from neuromesh.core.mesh_plasticity import BASE_ANCHOR_ID
from neuromesh.core.snn_cell import (
    MAX_FRONTIERS,
    NeuroMeshSNNCell,
    build_local_graph_tensors,
)
from neuromesh.core.types import RobotMode
from neuromesh.sim.baselines import GreedyNearestFrontierPolicy, GreedyWithRelayPolicy
from neuromesh.sim.procedural_maps import ALL_MAP_KINDS, generate_procedural_map
from neuromesh.sim.sim_backend import ExploreSimBackend

ROOT = Path(__file__).resolve().parent.parent


def test_all_procedural_map_shapes_connected_and_large() -> None:
    rng = np.random.default_rng(321)
    for kind in ALL_MAP_KINDS:
        tmap = generate_procedural_map(rng, kind=kind, width_m=84.0, height_m=60.0)
        area_m2 = tmap.total_free_cells * (tmap.resolution_m ** 2)
        assert area_m2 >= 900.0, f"{kind} too small: {area_m2} m^2"
        assert tmap.is_free(*tmap.portal_xy, inflated=False), f"{kind} blocked portal"


def test_multihop_transitive_comm_and_bridge_detection() -> None:
    sim = ExploreSimBackend.from_procedural(
        num_robots=3, seed=5, kind="pillars", width_m=84.0, height_m=60.0, r_comm_m=18.0
    )
    sim.require_los = False
    px, py = sim.tunnel_map.portal_xy
    # Build a 3-hop straight relay chain: BASE_N0 -- R01 -- R02 -- R03
    r1, r2, r3 = sim.robots["R01"], sim.robots["R02"], sim.robots["R03"]
    r1.x, r1.y = px + 14.0, py
    r2.x, r2.y = px + 28.0, py
    r3.x, r3.y = px + 42.0, py

    # Plant a unique discovered cell ONLY in R03's local belief map
    sim.controllers["R03"].belief_map.grid[10, 10] = 0
    sim.controllers["R03"].belief_map.known_count += 1
    sim.controllers["R03"].belief_map.known_free_count += 1

    sim.mesh.reset()
    sim._update_mesh_and_sharing(dt=0.2)
    assert r1.hop_to_base == 1
    assert r2.hop_to_base == 2
    assert r3.hop_to_base == 3
    assert BASE_ANCHOR_ID in sim.mesh.neighbors["R01"]
    # R01 and R02 are bridge (articulation) nodes holding the 3-hop chain together
    assert r1.is_bridge_node and r2.is_bridge_node
    # Transitive communication: R03's discovery reaches BOTH R01 AND BASE_N0 across 2 relays!
    assert sim.controllers["R01"].belief_map.grid[10, 10] == 0
    assert sim.base_synced_grid[10, 10] == 0
    assert sim.mesh.total_messages_relayed >= 1


def test_relay_candidates_generated_when_explorer_far() -> None:
    sim = ExploreSimBackend.from_procedural(
        num_robots=4, seed=7, kind="pillars", width_m=84.0, height_m=60.0, r_comm_m=18.0
    )
    sim.require_los = False
    px, py = sim.tunnel_map.portal_xy
    sim.robots["R01"].x, sim.robots["R01"].y = px + 8.0, py
    sim.robots["R02"].x, sim.robots["R02"].y = px + 15.0, py
    sim.robots["R03"].x, sim.robots["R03"].y = px + 28.0, py
    sim.robots["R04"].x, sim.robots["R04"].y = px + 36.0, py
    sim._update_mesh_and_sharing(dt=0.2)
    sim.refresh_frontiers()
    any_relay = any(
        c.is_relay for cands in sim.frontiers_by_robot.values() for c in cands
    )
    assert any_relay


def test_conservatism_hook_zero_and_nonzero() -> None:
    c0 = ConservatismConfig(conservatism=0.0)
    assert c0.compute_penalty(50.0, False, 1.0) == 0.0
    c1 = ConservatismConfig(conservatism=0.5)
    assert c1.compute_penalty(50.0, False, 1.0) < c1.compute_penalty(50.0, True, 1.0) < 0.0


def test_retreat_or_link_and_help_rejoins_exploration() -> None:
    sim = ExploreSimBackend.from_procedural(num_robots=2, seed=42, map_share=True)
    hook = sim.base_link_hook
    r1, r2 = sim.robots["R01"], sim.robots["R02"]
    c1 = sim.controllers["R01"]

    c1.belief_map.grid[:, :] = 0
    c1.belief_map.known_free_count = c1.belief_map.grid.size
    c1.belief_map.known_count = c1.belief_map.grid.size
    r1.mode = RobotMode.EXPLORING
    sim.refresh_frontiers()
    sim.apply_frontier_actions({})
    assert r1.mode == RobotMode.REPORTING
    assert any(ev.event_type == "EXPLORE_COMPLETE" for ev in hook.events)

    c1.belief_map.grid[:, :] = -1
    c1.belief_map.known_free_count = 0
    c1.belief_map.known_count = 0
    r1.x, r1.y = r2.x + 1.0, r2.y
    sim._update_mesh_and_sharing(dt=0.2)
    sim.refresh_frontiers()
    sim.apply_frontier_actions({"R01": 0, "R02": 0})
    assert r1.mode == RobotMode.EXPLORING
    assert sim.retreat_rejoin_count >= 1


def test_base_link_hook_fires_on_return() -> None:
    hook = BaseLinkHook()
    sim = ExploreSimBackend.from_procedural(num_robots=1, seed=7, base_link_hook=hook)
    r1 = sim.robots["R01"]
    c1 = sim.controllers["R01"]
    c1.belief_map.grid[:, :] = 0
    c1.belief_map.known_free_count = c1.belief_map.grid.size
    r1.x, r1.y = r1.start_x, r1.start_y
    sim.refresh_frontiers()
    sim.apply_frontier_actions({})
    sim.step_physics(0.5)
    assert r1.mode == RobotMode.RETURNED
    assert hook.base_link_established is True


def test_snn_v02_forward_and_cuda_backward() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sim = ExploreSimBackend.from_procedural(num_robots=8, seed=99, kind="caverns")
    snn = NeuroMeshSNNCell(hidden_dim=64, num_substeps=4).to(device)
    critic = CentralizedCritic(hidden_dim=64).to(device)

    _, x, ei, ea, ff, fm = build_local_graph_tensors(
        sim.robots, sim.mesh, sim.frontiers_by_robot,
        sim.arena_scale_m, sim.r_comm_m, sim.max_speed_mps,
        max_frontiers=MAX_FRONTIERS, device=device,
    )
    u1, u2 = snn.init_membranes(x.shape[0], device=device)
    emb, u1_out, _, fr, _ = snn(x, ei, ea, u1, u2, torch.tensor(1.0, device=device))
    logits = snn.score_frontiers(emb, ff, fm)
    assert logits.shape == (8, MAX_FRONTIERS)
    assert u1_out.shape == (8, 64)
    assert torch.isfinite(logits[fm]).all()
    assert 0.0 <= float(fr.mean().item()) <= 1.0

    gs = torch.from_numpy(sim.global_stats_vector()).to(device)
    val = critic(x, ei, ea, gs)
    (logits[fm].mean() + val.pow(2)).backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in snn.parameters())


def test_greedy_with_relay_on_big_maps_and_yaml() -> None:
    pol = GreedyWithRelayPolicy()
    for sim in (
        ExploreSimBackend.from_procedural(num_robots=8, seed=12, kind="caverns"),
        ExploreSimBackend.from_yaml(ROOT / "configs" / "branching_mine.yaml", num_robots=8, seed=12),
    ):
        for _ in range(20):
            sim.apply_frontier_actions(pol.select_actions(sim.frontiers_by_robot))
            sim.step_physics(sim.decision_interval_s)
        assert sim.team_coverage() > 0.20
    _ = GreedyNearestFrontierPolicy()


def test_explore_viewer_v02_offscreen_smoke() -> None:
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    from PyQt5.QtWidgets import QApplication

    from neuromesh.ui.explore_viewer import ExploreViewer

    app = QApplication.instance() or QApplication([])
    win = ExploreViewer(num_robots=6, seed=6000)
    win.step_once()
    win.canvas.repaint()
    assert win.sim is not None and win.sim.time_s > 0.0
    win.close()
    _ = app
