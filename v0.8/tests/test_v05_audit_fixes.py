"""v0.5 Critique Iter 1 verification tests: heartbeat p_drop, rollover SOS, battery DEAD,
RF CASUALTY_ACK round-trip, wall thermal attenuation, decay modes, and zero oracle leakage.
"""

from __future__ import annotations

import inspect
import math
from pathlib import Path

import numpy as np

from neuromesh.core.mesh_plasticity import MeshNetwork, PlasticityConfig
from neuromesh.core.types import FaultType, PacketType, RobotHealthState, TargetSighting, Task, TaskType
from neuromesh.eval import run_benchmarks
from neuromesh.sim import decentralized_executor
from neuromesh.sim.decentralized_executor import DecentralizedExecutor
from neuromesh.sim.hazards import FireSource, HazardField
from neuromesh.sim.sim_backend import SimBackend
from neuromesh.sim.tunnel_map import TunnelMap

ROOT = Path(__file__).resolve().parent.parent
MOMAIA_YAML = ROOT / "configs" / "momaia_tunnel.yaml"


def test_heartbeat_pdrop_causes_decay_and_eviction() -> None:
    """Under link_drop_prob=1.0, heartbeats must drop and prune the edge below theta_dead."""
    sim = SimBackend.from_yaml(MOMAIA_YAML, num_robots=2, seed=2100)
    sim.robots["R01"].x, sim.robots["R01"].y = 10.0, 6.0
    sim.robots["R02"].x, sim.robots["R02"].y = 16.0, 6.0
    sim._edges_dirty = True

    mesh = MeshNetwork(config=PlasticityConfig(tau_hb_s=1.0, theta_dead=0.25, link_drop_prob=0.0))
    rng = np.random.default_rng(7)
    mesh.update_topology_and_heartbeats(sim.get_active_edges(), sim.robots, 0.0, 0.1, rng=rng, dv_rounds=2)
    assert ("R01", "R02") in mesh.edges

    # Turn on 100% packet loss: heartbeats must fail to refresh liveness
    mesh.config.link_drop_prob = 1.0
    mesh.update_topology_and_heartbeats(sim.get_active_edges(), sim.robots, 2.0, 2.0, rng=rng)
    assert ("R01", "R02") not in mesh.edges
    assert mesh.total_heartbeats_dropped > 0


def test_rollover_releases_leases_and_emits_sos_static_relay() -> None:
    """RUBBLE_ROLLOVER must release task leases and enqueue a 2-hop SOS_STATIC_RELAY flood."""
    mesh = MeshNetwork(config=PlasticityConfig(relay_reuse_enabled=True), portal_id="portal")
    sim = SimBackend.from_yaml(MOMAIA_YAML, num_robots=2, seed=2101, mesh=mesh)
    sim.robots["portal"].x, sim.robots["portal"].y = 2.0, 6.0
    sim.robots["R01"].x, sim.robots["R01"].y = 12.0, 6.0
    sim.robots["R02"].x, sim.robots["R02"].y = 22.0, 6.0
    sim._edges_dirty = True
    mesh.update_topology_and_heartbeats(sim.get_active_edges(), sim.robots, 0.0, 0.1, dv_rounds=3)

    mesh.record_task_lease("R01", "T_RESCUE_1")
    mesh.node_known_tasks.setdefault("R02", {})["T_RESCUE_1"] = Task(
        task_id="T_RESCUE_1", task_type=TaskType.EXPLORE_ZONE, x=40.0, y=6.0, assigned_to="R01"
    )
    sim.inject_fault("R01", FaultType.RUBBLE_ROLLOVER)
    assert sim.robots["R01"].health == RobotHealthState.IMMOBILIZED_RELAY
    assert mesh.total_rollover_sos == 1
    # Before RF delivery, R02's local task table must NOT be globally mutated!
    assert mesh.node_known_tasks["R02"]["T_RESCUE_1"].orphaned is False
    mesh.route_packets(sim.robots)
    assert mesh.node_known_tasks["R02"]["T_RESCUE_1"].orphaned is True
    assert mesh.node_known_tasks["R02"]["T_RESCUE_1"].assigned_to is None


def test_battery_depletion_transitions_to_dead() -> None:
    """When SoC hits 0.0, robot must transition to DEAD and stop radio & mobility."""
    sim = SimBackend.from_yaml(MOMAIA_YAML, num_robots=1, seed=2102)
    r = sim.robots["R01"]
    r.soc = 1e-6
    evs = sim.step(dt=0.5, enable_random_faults=False)
    assert r.soc == 0.0
    assert r.health == RobotHealthState.DEAD
    assert r.fault_type == FaultType.BATTERY_DEPLETED
    assert not r.is_mobile
    assert not r.is_radio_active
    assert len(evs) == 1 and evs[0].fault_type == FaultType.BATTERY_DEPLETED


def test_no_global_casualty_ack_teleport_and_rf_ack_round_trip() -> None:
    """record_portal_casualty must NOT notify disconnected robots; ACK arrives only over RF."""
    mesh = MeshNetwork(config=PlasticityConfig(routing_mode="distance_vector"), portal_id="portal")
    sim = SimBackend.from_yaml(MOMAIA_YAML, num_robots=2, seed=2103, mesh=mesh)
    sim.robots["portal"].x, sim.robots["portal"].y = 2.0, 6.0
    sim.robots["R01"].x, sim.robots["R01"].y = 14.0, 6.0   # Connected
    sim.robots["R02"].x, sim.robots["R02"].y = 95.0, 20.0  # Disconnected far away
    sim._edges_dirty = True
    mesh.update_topology_and_heartbeats(sim.get_active_edges(), sim.robots, 0.0, 0.1, dv_rounds=3)

    s1 = TargetSighting("C01", 14.0, 6.0, 1.0, 1.2, "R01", 0.1)
    s2 = TargetSighting("C01", 14.0, 6.0, 1.0, 1.2, "R02", 0.1)
    sim.controllers["R01"].merge_casualty(s1)
    sim.controllers["R02"].merge_casualty(s2)

    # Enqueue report from R01 -> portal
    pkt = mesh.new_packet(PacketType.CASUALTY_REPORT, "R01", "portal", 0.1, payload={"sighting": s1})
    mesh.enqueue_packet(pkt)

    acked: list[tuple[str, str]] = []

    def _cb(rid: str, cid: str) -> None:
        acked.append((rid, cid))
        sim.controllers[rid].mark_casualty_exfiltrated(cid)

    # Pass 1: report reaches portal, updates portal map, and queues CASUALTY_ACK back to R01
    mesh.route_packets(sim.robots, portal_casualty_cb=sim.record_portal_casualty, casualty_ack_cb=_cb)
    assert "C01" in sim.portal_casualties
    assert "C01" in sim.controllers["R01"].unexfiltrated_ids  # ACK not delivered until RF hop!
    assert "C01" in sim.controllers["R02"].unexfiltrated_ids  # Disconnected peer must NOT know!

    # Pass 2: CASUALTY_ACK physically arrives at R01 over RF; R02 STILL does not know!
    mesh.route_packets(sim.robots, portal_casualty_cb=sim.record_portal_casualty, casualty_ack_cb=_cb)
    assert ("R01", "C01") in acked
    assert "C01" not in sim.controllers["R01"].unexfiltrated_ids
    assert "C01" in sim.controllers["R02"].unexfiltrated_ids


def test_wall_thermal_attenuation_blocks_cross_tube_heat() -> None:
    """Concrete divider wall must attenuate Tube A fire plumes into Tube B."""
    tmap = TunnelMap.from_yaml(MOMAIA_YAML)
    fire = FireSource(x=45.0, y=6.0, base_temp_c=130.0, max_temp_c=155.0, sigma_x=10.0, sigma_y=12.0)
    hf_atten = HazardField(ambient_temp_c=25.0, fires=[fire], wall_thermal_attenuation=0.2, tunnel_map=tmap)
    hf_open = HazardField(ambient_temp_c=25.0, fires=[fire], wall_thermal_attenuation=1.0, tunnel_map=tmap)

    t_tube_b_atten = hf_atten.ambient_temp(45.0, 20.0, 0.0)
    t_tube_b_open = hf_open.ambient_temp(45.0, 20.0, 0.0)
    assert t_tube_b_atten < t_tube_b_open
    # Verify exact 0.2 attenuation of delta_T
    assert math.isclose(t_tube_b_atten - 25.0, 0.2 * (t_tube_b_open - 25.0), rel_tol=1e-6)


def test_zero_oracle_in_decentralized_executor() -> None:
    """DecentralizedExecutor must never import/reference OracleTeacher or ground-truth fields."""
    import ast

    src = inspect.getsource(decentralized_executor)
    tree = ast.parse(src)
    forbidden = {"OracleTeacher", "ground_truth_casualties", "portal_belief_map"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            assert node.id not in forbidden, f"Forbidden symbol {node.id} in decentralized_executor"
        elif isinstance(node, ast.Attribute):
            assert node.attr not in forbidden, f"Forbidden attr {node.attr} in decentralized_executor"
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                assert alias.name not in forbidden, f"Forbidden import {alias.name} in decentralized_executor"

    # Also verify run_benchmarks non-oracle branch does not call oracle.plan inside the else block
    rb_src = inspect.getsource(run_benchmarks._run_episode)
    assert "assert oracle is not None\n            decisions = oracle.plan(sim)" in rb_src
    assert rb_src.count("oracle.plan(") == 1
    _ = DecentralizedExecutor


def test_decay_mode_downstream_to_vs_symmetric_max() -> None:
    """downstream_to decay uses only closer-to-portal endpoint fatigue rate."""
    sim = SimBackend.from_yaml(MOMAIA_YAML, num_robots=2, seed=2104)
    sim.robots["portal"].x, sim.robots["portal"].y = 2.0, 6.0
    sim.robots["R01"].x, sim.robots["R01"].y = 14.0, 6.0  # Cool relay (hop 1)
    sim.robots["R02"].x, sim.robots["R02"].y = 26.0, 6.0  # Hot leaf (hop 2)
    sim.robots["R01"].temp_c = 25.0
    sim.robots["R02"].temp_c = 92.0
    sim._edges_dirty = True

    m_sym = MeshNetwork(config=PlasticityConfig(decay_mode="symmetric_max", lambda_0=0.05, alpha_t=30.0))
    m_ds = MeshNetwork(config=PlasticityConfig(decay_mode="downstream_to", lambda_0=0.05, alpha_t=30.0))
    for m in (m_sym, m_ds):
        m.update_topology_and_heartbeats(sim.get_active_edges(), sim.robots, 0.0, 0.1, dv_rounds=3)
        m.update_stigmergic_weights(sim.robots, dt=1.0)

    assert m_ds.edges[("R01", "R02")].weight > m_sym.edges[("R01", "R02")].weight
