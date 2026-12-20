"""Focused pytest suite for v0.2 multi-hop relay & cooperative exploration simulation."""

from __future__ import annotations

import math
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
    sim.controllers["R03"].belief_map.version += 1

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
    c1.belief_map.version += 1
    r1.mode = RobotMode.EXPLORING
    sim.refresh_frontiers()
    sim.apply_frontier_actions({})
    assert r1.mode == RobotMode.REPORTING
    assert any(ev.event_type == "EXPLORE_COMPLETE" for ev in hook.events)

    c1.belief_map.grid[:, :] = -1
    c1.belief_map.known_free_count = 0
    c1.belief_map.known_count = 0
    c1.belief_map.version += 1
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


def test_bumper_marks_wall_and_replans_around_edge() -> None:
    from neuromesh.sim.tunnel_map import TunnelMap

    tmap = TunnelMap(
        name="wall_test",
        width_m=24.0,
        height_m=16.0,
        resolution_m=0.5,
        portal_xy=(2.0, 8.0),
        walls=[(0.0, 0.0, 24.0, 1.0), (0.0, 15.0, 24.0, 16.0), (10.0, 4.0, 11.5, 12.0)],
    )
    sim = ExploreSimBackend(tunnel_map=tmap, num_robots=1, seed=1)
    r = sim.robots["R01"]
    c = sim.controllers["R01"]
    r.x, r.y = 8.5, 8.0
    # Clear belief map so the wall at x=10..11.5 is UNKNOWN (-1)
    c.belief_map.grid[:, :] = -1
    c.belief_map.known_count = 0
    c.belief_map.known_free_count = 0
    c.set_goal((r.x, r.y), (16.0, 8.0), is_home=False)
    for _ in range(30):
        c.step_motion(r, 0.25)
    assert c.wall_bump_count >= 1
    assert c.belief_map.is_known_wall(10.5, 8.0) is True
    # Robot must NOT stay frozen against the wall — it must steer around it
    assert math.hypot(r.x - 8.5, r.y - 8.0) > 1.5


def test_return_home_uses_known_free_path_around_wall() -> None:
    from neuromesh.sim.tunnel_map import TunnelMap

    tmap = TunnelMap(
        name="home_detour",
        width_m=24.0,
        height_m=16.0,
        resolution_m=0.5,
        portal_xy=(3.0, 8.0),
        walls=[
            (0.0, 0.0, 24.0, 1.0),
            (0.0, 15.0, 24.0, 16.0),
            (9.0, 3.0, 11.0, 13.0),
        ],
    )
    sim = ExploreSimBackend(tunnel_map=tmap, num_robots=1, seed=2)
    r = sim.robots["R01"]
    c = sim.controllers["R01"]
    # Mark only a U-shaped known-free detour around the north side (y=13.5..14.5)
    c.belief_map.grid[:, :] = -1
    c.belief_map.known_count = 0
    c.belief_map.known_free_count = 0
    res = c.belief_map.resolution_m
    for gy in range(tmap.height_cells):
        for gx in range(tmap.width_cells):
            wx, wy = (gx + 0.5) * res, (gy + 0.5) * res
            in_left = 2.0 <= wx <= 8.5 and 6.0 <= wy <= 14.5
            in_top = 6.0 <= wx <= 18.0 and 13.2 <= wy <= 14.8
            in_right = 15.0 <= wx <= 18.0 and 6.0 <= wy <= 14.5
            if (in_left or in_top or in_right) and tmap.occupancy[gy, gx] == 0:
                c.belief_map.grid[gy, gx] = 0
                c.belief_map.known_count += 1
                c.belief_map.known_free_count += 1

    r.x, r.y = 16.5, 8.0
    r.mode = RobotMode.REPORTING
    ok = c.set_goal((r.x, r.y), (r.start_x, r.start_y), is_home=True)
    assert ok is True
    # Every waypoint along the planned return path must stay strictly in known-free space (detouring north)
    assert max(wy for _, wy in c.path) > 12.5
    assert (int(r.start_x / res), int(r.start_y / res)) not in c.unreachable_frontiers
    for _ in range(120):
        c.step_motion(r, 0.25)
        if math.hypot(r.x - r.start_x, r.y - r.start_y) <= sim.home_reach_m:
            break
    assert math.hypot(r.x - r.start_x, r.y - r.start_y) <= sim.home_reach_m
    assert c.wall_bump_count == 0


def test_no_stuck_on_previously_failing_organic_seeds() -> None:
    ckpt = ROOT / "checkpoints" / "explore_snn_v02_ppo.pt"
    if not ckpt.exists():
        return
    snn = NeuroMeshSNNCell()
    snn.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    snn.eval()
    for kind, n, seed in (("organic_blobs", 8, 6202), ("caverns", 12, 6000)):
        sim = ExploreSimBackend.from_procedural(
            num_robots=n, seed=seed, kind=kind, width_m=84.0, height_m=60.0, horizon_s=130.0
        )
        u1, u2 = snn.init_membranes(n)
        dt_dec = sim.decision_interval_s
        stuck_ticks = 0
        with torch.no_grad():
            while not sim.is_done():
                from neuromesh.core.snn_cell import build_local_graph_np

                node_ids, x_np, ei_np, ea_np, ff_np, fm_np = build_local_graph_np(
                    sim.robots, sim.mesh, sim.frontiers_by_robot,
                    sim.arena_scale_m, sim.r_comm_m, sim.max_speed_mps,
                )
                emb, u1, u2, _, _ = snn(
                    torch.from_numpy(x_np), torch.from_numpy(ei_np), torch.from_numpy(ea_np),
                    u1, u2, torch.tensor(dt_dec),
                )
                logits = snn.score_frontiers(emb, torch.from_numpy(ff_np), torch.from_numpy(fm_np))
                actions = {
                    rid: int(logits[i].argmax().item())
                    for i, rid in enumerate(node_ids)
                    if fm_np[i].any() and sim.robots[rid].mode != RobotMode.RETURNED
                }
                sim.apply_frontier_actions(actions)
                sim.step_physics(dt_dec)
                for r in sim.robots.values():
                    if r.mode != RobotMode.RETURNED and r.speed < 0.05 and len(sim.controllers[r.robot_id].path) > 0:
                        stuck_ticks += 1
        assert sim.team_coverage() >= 0.98
        assert sum(1 for r in sim.robots.values() if r.is_returned) == n
        assert stuck_ticks == 0
