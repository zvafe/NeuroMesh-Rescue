"""v0.8 acceptance tests covering all 4 workstreams and Section 3 criteria."""

from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import pytest
import torch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from neuromesh.adapters.ros2_khepera_adapter import (
    SPIKE_PACKET_BYTES,
    KheperaLocalBrain,
    ROS2KheperaAdapter,
    decode_spike_packet,
    encode_spike_packet,
)
from neuromesh.core.mesh_plasticity import MeshNetwork, PlasticityConfig
from neuromesh.core.snn_cell import (
    ROLE_ORDER,
    NeuroMeshSNNCell,
    build_local_graph_tensors,
    resolve_lateral_inhibition,
)
from neuromesh.core.types import (
    FaultType,
    PacketType,
    RobotHealthState,
    RobotRole,
    RobotTelemetry,
    Task,
    TaskType,
)
from neuromesh.sim.decentralized_executor import DecentralizedExecutor, sector_key
from neuromesh.sim.sim_backend import SimBackend
from neuromesh.sim.tunnel_map import TunnelMap

ROOT = Path(__file__).resolve().parent.parent
MOMAIA_YAML = ROOT / "configs" / "momaia_tunnel.yaml"
LAB_YAML = ROOT / "configs" / "lab_khepera_3robot.yaml"
SNN_CKPT = ROOT / "checkpoints" / "neuromesh_snn_ppo.pt"


def test_zero_oracle_static_audit() -> None:
    """Confirm zero oracle/ground-truth calls in executor, controller, and dashboard."""
    exec_src = (ROOT / "neuromesh" / "sim" / "decentralized_executor.py").read_text(encoding="utf-8")
    ctrl_src = (ROOT / "neuromesh" / "sim" / "local_controller.py").read_text(encoding="utf-8")
    dash_src = (ROOT / "neuromesh" / "ui" / "swarm_dashboard.py").read_text(encoding="utf-8")

    import io
    import tokenize

    def _code_only(source: str) -> str:
        toks = []
        for tok in tokenize.generate_tokens(io.StringIO(source).readline):
            if tok.type in (tokenize.COMMENT, tokenize.STRING):
                continue
            toks.append(tok.string)
        return " ".join(toks)

    for name, src in (("decentralized_executor.py", exec_src), ("local_controller.py", ctrl_src)):
        code = _code_only(src)
        assert "tunnel_map . find_path" not in code, f"{name} calls tunnel_map.find_path"
        assert "tunnel_map . is_free" not in code, f"{name} calls tunnel_map.is_free"
        assert "ground_truth_casualties" not in code, f"{name} reads ground_truth_casualties"

    assert "OracleTeacher" not in dash_src, "swarm_dashboard.py still references OracleTeacher"


def test_belief_map_discovers_and_replans_around_unseen_wall() -> None:
    """Robot plans straight through an unseen wall, then replans ONLY after FOV observes it."""
    tmap = TunnelMap(
        name="corridor_wall",
        width_m=24.0,
        height_m=12.0,
        resolution_m=0.5,
        portal_xy=(2.0, 6.0),
        walls=[
            (0.0, 0.0, 24.0, 0.5),
            (0.0, 11.5, 24.0, 12.0),
            (10.0, 3.5, 11.0, 8.5),  # Vertical baffle blocking straight path y=6.0
        ],
    )
    from neuromesh.core.types import RobotState
    from neuromesh.sim.local_controller import LocalController

    ctrl = LocalController("R01", tmap, fov_range_m=6.0, fov_deg=110.0, num_rays=25)
    robot = RobotState(robot_id="R01", node_idx=1, x=4.0, y=6.0, theta=0.0)

    # Before observing the baffle, optimistic A* plans straight across x=10.5, y=6.0
    ctrl.set_goal((4.0, 6.0), (16.0, 6.0))
    assert ctrl.path
    assert not any(abs(pt[1] - 6.0) > 2.0 for pt in ctrl.path), (
        f"Oracle leak! Path detoured before seeing the wall: {ctrl.path}"
    )

    # Move closer within FOV range and raycast the baffle wall
    robot.x = 7.0
    ctrl.update_sensors(robot, t=0.5, dt=0.1, nearby_targets=[])
    assert ctrl.replan_count >= 1, "Expected automatic replan once FOV observed blocking wall"
    # New path must detour above or below the baffle (y < 3.5 or y > 8.5)
    assert any(abs(pt[1] - 6.0) > 2.0 for pt in ctrl.path), (
        f"Expected detour around observed baffle, got {ctrl.path}"
    )


def test_lateral_inhibition_strict_tie_breaking_and_reassignment() -> None:
    """Two adjacent SCOUTs with tied bid=100.0 deterministically yield 1 winner and 1 loser."""
    claims_ab = [("R01", "SEC_5_1", 100.0, 4.0), ("R02", "SEC_5_1", 100.0, 4.0)]
    claims_ba = [("R02", "SEC_5_1", 100.0, 4.0), ("R01", "SEC_5_1", 100.0, 4.0)]
    w_ab, inh_ab = resolve_lateral_inhibition(claims_ab)
    w_ba, inh_ba = resolve_lateral_inhibition(claims_ba)
    assert w_ab == w_ba == {"SEC_5_1": "R01"}
    assert inh_ab == inh_ba == {"R02"}

    # Distance breaks ties before robot_id
    w_d, inh_d = resolve_lateral_inhibition(
        [("R01", "SEC_5_1", 100.0, 8.0), ("R02", "SEC_5_1", 100.0, 3.0)]
    )
    assert w_d == {"SEC_5_1": "R02"}
    assert inh_d == {"R01"}

    # End-to-end in DecentralizedExecutor: two connected SCOUTs keeping identical sector
    mesh = MeshNetwork(config=PlasticityConfig(), portal_id="portal")
    sim = SimBackend.from_yaml(MOMAIA_YAML, num_robots=2, seed=2801, mesh=mesh)
    for rid, (rx, ry) in (("R01", (10.0, 6.0)), ("R02", (12.0, 6.0))):
        r = sim.robots[rid]
        r.x, r.y = rx, ry
        # Seed known free patch with two distinct frontier directions
        ctrl = sim.controllers[rid]
        ctrl.belief_map.grid[10:15, 18:24] = 0
        ctrl.goal_xy = (22.0, 6.0)
        ctrl.path = [(22.0, 6.0)]
    sim._edges_dirty = True
    mesh.update_topology_and_heartbeats(sim.get_active_edges(), sim.robots, 0.0, 0.1)

    ex = DecentralizedExecutor(seed=2801)
    sk = sector_key(22.0, 6.0, ex.sector_m)
    ex._last_task_id["R01"] = sk
    ex._last_task_id["R02"] = sk
    stats = ex.apply_roles(sim, mesh, {"R01": RobotRole.SCOUT, "R02": RobotRole.SCOUT})
    assert stats["inhibited"] == 1
    assert ex._last_task_id["R01"] != ex._last_task_id["R02"]


def test_partition_isolated_task_leases_and_ttl_expiry() -> None:
    """Killing a robot in Cluster A must NOT mutate Cluster B until local TTL expires."""
    mesh = MeshNetwork(config=PlasticityConfig(tau_hb_s=1.5, theta_dead=0.25, lease_ttl_s=2.0), portal_id="portal")
    sim = SimBackend.from_yaml(MOMAIA_YAML, num_robots=4, seed=2802, mesh=mesh)
    # Cluster A (left, connected)
    sim.robots["R01"].x, sim.robots["R01"].y = 10.0, 6.0
    sim.robots["R02"].x, sim.robots["R02"].y = 14.0, 6.0
    # Cluster B (far east, disconnected across concrete wall/distance)
    sim.robots["R03"].x, sim.robots["R03"].y = 95.0, 20.0
    sim.robots["R04"].x, sim.robots["R04"].y = 99.0, 20.0
    sim._edges_dirty = True
    mesh.update_topology_and_heartbeats(sim.get_active_edges(), sim.robots, 0.0, 0.1)

    # R01 leases T_A; R03 in Cluster B somehow holds a stale local view of T_A (e.g. before partition)
    mesh.record_task_lease("R01", "T_A", x=25.0, y=6.0, ttl_s=2.0)
    mesh.node_known_tasks.setdefault("R02", {})["T_A"] = Task("T_A", TaskType.EXPLORE_ZONE, 25.0, 6.0, assigned_to="R01", state="CLAIMED")
    mesh.node_known_tasks.setdefault("R03", {})["T_A"] = Task("T_A", TaskType.EXPLORE_ZONE, 25.0, 6.0, assigned_to="R01", state="CLAIMED")
    mesh.node_heard_leases.setdefault("R03", {}).setdefault("R01", {})["T_A"] = (1, 2.0, 25.0, 6.0)
    # One live heartbeat lets R02 hear R01's lease
    mesh.update_topology_and_heartbeats(sim.get_active_edges(), sim.robots, 0.1, 0.1)

    # Kill R01 in Cluster A!
    sim.inject_fault("R01", FaultType.DEBRIS_IMPACT)
    sim._edges_dirty = True
    # Immediately after death: Cluster B must NOT be mutated!
    assert mesh.node_known_tasks["R03"]["T_A"].orphaned is False
    assert mesh.node_known_tasks["R03"]["T_A"].assigned_to == "R01"

    # After 1.0s: R03 still hasn't expired its 2.0s local TTL
    mesh.update_topology_and_heartbeats(sim.get_active_edges(), sim.robots, 1.1, 1.0)
    assert mesh.node_known_tasks["R03"]["T_A"].orphaned is False

    # After another 1.2s (total 2.2s > 2.0s TTL): Cluster B expires T_A locally & independently!
    mesh.update_topology_and_heartbeats(sim.get_active_edges(), sim.robots, 2.3, 1.2)
    assert mesh.node_known_tasks["R03"]["T_A"].orphaned is True
    assert mesh.node_known_tasks["R03"]["T_A"].assigned_to is None
    assert mesh.node_known_tasks["R03"]["T_A"].state == "ORPHANED"


def test_fault_handoff_low_soc_and_immobilized_relay_within_3s() -> None:
    """Injecting SoC=0.20 or IMMOBILIZED_RELAY triggers TASK_RELEASE and neighbor takeover <= 3.0s."""
    for fault_mode in ("low_soc", "rollover"):
        mesh = MeshNetwork(config=PlasticityConfig(), portal_id="portal")
        sim = SimBackend.from_yaml(MOMAIA_YAML, num_robots=2, seed=2803, mesh=mesh)
        sim.robots["R01"].x, sim.robots["R01"].y = 14.0, 6.0
        sim.robots["R02"].x, sim.robots["R02"].y = 18.0, 6.0
        sim._edges_dirty = True
        mesh.update_topology_and_heartbeats(sim.get_active_edges(), sim.robots, 0.0, 0.1)

        ex = DecentralizedExecutor(seed=2803)
        # Seed R01 holding active task T_HANDOFF
        t_obj = Task("T_HANDOFF", TaskType.OPERATOR_HOTSPOT, 36.0, 6.0, operator_current=1.0, state="CLAIMED", assigned_to="R01")
        mesh.node_known_tasks.setdefault("R01", {})["T_HANDOFF"] = t_obj
        mesh.record_task_lease("R01", "T_HANDOFF", x=36.0, y=6.0)
        ex._last_task_id["R01"] = "T_HANDOFF"
        ex._last_goal_xy["R01"] = (36.0, 6.0)

        t0 = sim.time_s
        if fault_mode == "low_soc":
            sim.robots["R01"].soc = 0.20
        else:
            sim.inject_fault("R01", FaultType.RUBBLE_ROLLOVER)

        claimed_by_r2 = False
        for _ in range(15):  # 15 * 0.2s = 3.0s max
            sim.step(dt=0.2, enable_random_faults=False)
            mesh.update_topology_and_heartbeats(sim.get_active_edges(), sim.robots, sim.time_s, 0.2)
            mesh.route_packets(sim.robots)
            ex.apply_roles(sim, mesh, {"R01": RobotRole.SCOUT, "R02": RobotRole.SCOUT})
            if ex._last_task_id.get("R02") == "T_HANDOFF":
                claimed_by_r2 = True
                assert (sim.time_s - t0) <= 3.0
                break
        assert claimed_by_r2, f"Expected R02 to claim orphaned T_HANDOFF within 3.0s for {fault_mode}"


def test_low_soc_robot_docks_recharges_to_85_and_resumes_duty() -> None:
    """Low-SoC robot retreats to portal dock, recharges to >=85%, and resumes SCOUT duty."""
    mesh = MeshNetwork(config=PlasticityConfig(), portal_id="portal")
    sim = SimBackend.from_yaml(MOMAIA_YAML, num_robots=1, seed=2804, mesh=mesh)
    r = sim.robots["R01"]
    r.x, r.y = 14.0, 6.0
    r.soc = 0.20
    sim._edges_dirty = True
    ex = DecentralizedExecutor(seed=2804)

    saw_retreat = False
    saw_charging = False
    resumed_after_charge = False
    for _ in range(250):  # up to 50s at dt=0.2s
        mesh.update_topology_and_heartbeats(sim.get_active_edges(), sim.robots, sim.time_s, 0.2)
        ex.apply_roles(sim, mesh, {"R01": RobotRole.SCOUT})
        sim.step(dt=0.2, enable_random_faults=False)
        if r.role == RobotRole.RETREAT:
            saw_retreat = True
        if r.is_charging:
            saw_charging = True
        if saw_charging and r.role == RobotRole.SCOUT and r.soc >= 0.85:
            resumed_after_charge = True
            break

    assert saw_retreat, "Low-SoC robot should latch into RETREAT"
    assert saw_charging, "Robot should charge inside portal dock"
    assert resumed_after_charge, f"Robot should recharge to >=85% and resume SCOUT (got soc={r.soc:.2f}, role={r.role})"


def test_khepera_83b_spike_codec_and_distributed_equivalence() -> None:
    """3 KheperaLocalBrain instances exchanging 83 B packets match centralized SNN exactly."""
    rng = np.random.default_rng(42)
    s1 = (rng.random((4, 64)) > 0.8).astype(np.float32)
    s2 = (rng.random((4, 64)) > 0.8).astype(np.float32)
    edge_attr = (0.5, 0.4, 1.0, 0.0, 0.1, 1.0)
    raw = encode_spike_packet(neighbor_id_byte=2, seq=17, edge_attr=edge_attr, s1_trace=s1, s2_trace=s2)
    assert len(raw) == SPIKE_PACKET_BYTES == 83
    dec = decode_spike_packet(raw)
    assert dec["neighbor_id_byte"] == 2
    assert dec["seq"] == 17
    np.testing.assert_array_equal(dec["s1_trace"], s1)
    np.testing.assert_array_equal(dec["s2_trace"], s2)

    # Corrupted byte must fail CRC16 check
    bad = bytearray(raw)
    bad[25] ^= 0xFF
    with pytest.raises(ValueError, match="CRC16"):
        decode_spike_packet(bytes(bad))

    # Load trained checkpoint into both centralized model and 3 KheperaLocalBrain instances
    assert SNN_CKPT.exists(), f"Missing {SNN_CKPT}"
    central = NeuroMeshSNNCell()
    central.load_state_dict(torch.load(SNN_CKPT, map_location="cpu", weights_only=True))
    central.eval()

    brains = [KheperaLocalBrain(f"khepera_{i}", ckpt_path=SNN_CKPT, node_id_byte=i) for i in (1, 2, 3)]
    tels = [
        RobotTelemetry(
            robot_id=f"khepera_{i}",
            node_idx=i,
            x=0.8 + (i - 1) * 1.0,
            y=2.5,
            theta=0.0,
            vx=0.0,
            vy=0.0,
            temp_c=24.0,
            dT_dt=0.0,
            soc=0.95,
            health=RobotHealthState.ALIVE,
            role=RobotRole.SCOUT,
            assigned_task_id=None,
            hop_dist_to_portal=i,
            is_portal=False,
            is_mobile=True,
            distress_rate=0.0,
            unexfil_casualties=0,
            timestamp_s=0.0,
        )
        for i in (1, 2, 3)
    ]

    # Single-node zero-spike step vs centralized step with same topology and real checkpoint:
    # Verify healthy non-collapsed firing rates (<= 0.375) and exact mathematical equivalence
    # when neighbor spike packets match centralized substep spikes.
    x_list = [
        brains[i]._encode_self(tels[i], 5.0, 5.0, frontiers_count=20.0, op_bias=0.0)
        for i in range(3)
    ]
    x_t = torch.from_numpy(np.stack(x_list, axis=0))
    # Chain: 0 <-> 1 <-> 2
    src = [0, 1, 1, 2]
    dst = [1, 0, 2, 1]
    e_attr = [
        [1.0 / 1.2, 1.0 / 3.0, 1.0, 0.0, (s + 1) / 10.0, 1.0]
        for s in src
    ]
    edge_index = torch.tensor([src, dst], dtype=torch.long)
    edge_attr_t = torch.tensor(e_attr, dtype=torch.float32)
    u1_0, u2_0 = central.init_membranes(3)
    with torch.no_grad():
        c_out = central.forward_with_traces(x_t, edge_index, edge_attr_t, u1_0, u2_0, torch.tensor(0.2))

    # Pack exact centralized spike traces into 83 B packets and feed each node's brain
    c_s1 = c_out["s1_trace"].numpy()  # [4, 3, 64]
    c_s2 = c_out["s2_trace"].numpy()  # [4, 3, 64]
    fr_list = []
    for i in range(3):
        pkts = []
        for s_idx, d_idx, ea in zip(src, dst, e_attr):
            if d_idx == i:
                pkts.append(encode_spike_packet(s_idx + 1, 1, ea, c_s1[:, s_idx], c_s2[:, s_idx]))
        role, logits, fr, _, _ = brains[i].think_step_distributed(
            tels[i], pkts, arena_width_m=5.0, arena_height_m=5.0, dt=0.2, frontiers_count=20.0, op_bias=0.0
        )
        fr_list.append(fr)
        c_logits = c_out["logits"][i].numpy()
        assert np.allclose(logits, c_logits, atol=1e-4), f"Node {i} logit mismatch: {logits} vs {c_logits}"
        assert role == ROLE_ORDER[int(np.argmax(c_logits))]
    assert float(np.mean(fr_list)) <= 0.375

    # Also confirm ROS2KheperaAdapter runs distributed cycle with live MeshNetwork weights
    adapter = ROS2KheperaAdapter(config_path=LAB_YAML, mock=True, ckpt_path=SNN_CKPT)
    assert adapter.topic_manifest()["spikes"] == "/neuromesh/spikes"
    assert adapter.topic_manifest()["khepera_2.turned_over"] == "/khepera_2/turned_over"
    out = adapter.run_local_brain_cycle(dt=0.2)
    assert set(out.keys()) == {"khepera_1", "khepera_2", "khepera_3"}
    assert all(0.0 <= fr <= 0.375 for _r, fr in out.values())


def test_dashboard_v08_all_policies_and_belief_dead_hiding() -> None:
    """Verify dashboard runs DecentralizedExecutor across all 6 policies & hides dead nodes in belief mode."""
    from PyQt5.QtWidgets import QApplication
    from neuromesh.ui.swarm_dashboard import SwarmDashboard

    app = QApplication.instance() or QApplication([])
    assert app is not None
    win = SwarmDashboard(map_yaml=MOMAIA_YAML, num_robots=8, seed=9001)
    win.timer.stop()

    for pol in ("NeuroMesh", "Fixed-Weight", "GRU-GINE", "T-E-AntHocNet", "AODV+Greedy", "Dense-GNN"):
        win._on_policy_changed(pol)
        win.step_simulation(dt=0.2)
        win._refresh_ui()

    # Switch back to NeuroMesh and verify top-4 U(t) + 4-substep L1+L2 raster
    win._on_policy_changed("NeuroMesh")
    win.select_robot("R01")
    for _ in range(3):
        win.step_simulation(dt=0.2)
    win._refresh_ui()
    assert win.inspector._raster_hist[-1].shape == (4, 128)
    assert win.inspector._u1_hist[-1].shape == (64,)

    # Kill R02 and decay heartbeats below theta_dead -> hidden in Belief-only mode
    win.inject_fault_on_selected("debris")
    r_dead = win.inspector.selected_robot_id
    for _ in range(15):
        win.step_simulation(dt=0.2)
    win._refresh_ui()
    assert not win.canvas.show_ground_truth
    assert win.canvas._label_items[r_dead].isVisible() is False

    # In GT mode, dead robot becomes visible again
    win.toggle_ground_truth(True)
    assert win.canvas._label_items[r_dead].isVisible() is True
    win.close()
