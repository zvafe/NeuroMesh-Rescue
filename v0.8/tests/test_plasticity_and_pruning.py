"""M1 acceptance tests: heartbeat pruning, thermal Hebbian plasticity, decentralization, relays."""

from __future__ import annotations

import math
from pathlib import Path

from neuromesh.baselines.aodv_greedy import AODVGreedyBaseline
from neuromesh.core.mesh_plasticity import MeshNetwork, PlasticityConfig
from neuromesh.core.neuromodulator import PortalNeuromodulator
from neuromesh.core.types import (
    FaultType,
    PacketType,
    RobotHealthState,
    RobotRole,
    TargetSighting,
    Task,
    TaskType,
)
from neuromesh.sim.oracle_teacher import OracleTeacher
from neuromesh.sim.sim_backend import SimBackend

ROOT = Path(__file__).resolve().parent.parent
MOMAIA_YAML = ROOT / "configs" / "momaia_tunnel.yaml"


def test_heartbeat_decay_and_dead_edge_pruning() -> None:
    """Silent peer's liveness membrane must decay as exp(-dt/tau_hb) and prune below theta_dead."""
    sim = SimBackend.from_yaml(MOMAIA_YAML, num_robots=2, seed=1010)
    r1, r2 = sim.robots["R01"], sim.robots["R02"]
    r1.x, r1.y = 10.0, 6.0
    r2.x, r2.y = 16.0, 6.0
    sim._edges_dirty = True

    cfg = PlasticityConfig(tau_hb_s=1.5, theta_dead=0.25)
    mesh = MeshNetwork(config=cfg, portal_id=sim.portal_id)

    # Initial heartbeat connects R01-R02
    mesh.update_topology_and_heartbeats(sim.get_active_edges(), sim.robots, timestamp_s=0.0, dt=0.1)
    key = ("R01", "R02")
    assert key in mesh.edges
    assert math.isclose(mesh.edges[key].liveness, 1.0, rel_tol=1e-6)

    # Track a leased task on R02 and propagate it to R01 via a live heartbeat
    mesh.record_task_lease("R02", "TASK_77")
    mesh.node_known_tasks.setdefault("R01", {})["TASK_77"] = Task(
        task_id="TASK_77",
        task_type=TaskType.EXPLORE_ZONE,
        x=30.0,
        y=6.0,
        assigned_to="R02",
    )
    mesh.update_topology_and_heartbeats(sim.get_active_edges(), sim.robots, timestamp_s=0.1, dt=0.1)

    # Kill R02 (debris impact -> total silence)
    sim.inject_fault("R02", FaultType.DEBRIS_IMPACT)
    sim._edges_dirty = True

    # After 1.0s silence: L = exp(-1.0/1.5) ≈ 0.513 > 0.25 -> edge still alive
    lost_early = mesh.update_topology_and_heartbeats(
        sim.get_active_edges(), sim.robots, timestamp_s=1.0, dt=1.0
    )
    assert key in mesh.edges
    assert math.isclose(mesh.edges[key].liveness, math.exp(-1.0 / 1.5), rel_tol=1e-5)
    assert len(lost_early) == 0

    # After another 1.2s (total 2.2s): L = exp(-2.2/1.5) ≈ 0.231 < 0.25 -> pruned + PEER_LOST
    lost_late = mesh.update_topology_and_heartbeats(
        sim.get_active_edges(), sim.robots, timestamp_s=2.2, dt=1.2
    )
    assert key not in mesh.edges
    assert any(p.packet_type == PacketType.PEER_LOST for p in lost_late)
    assert mesh.node_known_tasks["R01"]["TASK_77"].orphaned is True
    assert mesh.node_known_tasks["R01"]["TASK_77"].assigned_to is None


def test_thermal_hebbian_plasticity_shifts_traffic_off_hot_relay() -> None:
    """Overheating relay must depress its synaptic weights and shift routing to cooler path."""
    sim = SimBackend.from_yaml(MOMAIA_YAML, num_robots=3, seed=1011)
    # Diamond topology: portal -> {R01 (hot), R02 (cool)} -> R03
    sim.robots["portal"].x, sim.robots["portal"].y = 2.0, 13.0
    sim.robots["R01"].x, sim.robots["R01"].y = 12.0, 8.0
    sim.robots["R02"].x, sim.robots["R02"].y = 12.0, 18.0
    sim.robots["R03"].x, sim.robots["R03"].y = 22.0, 13.0
    sim.r_comm_m = 15.0
    sim.require_los = False
    sim._edges_dirty = True

    cfg = PlasticityConfig(
        plasticity_enabled=True,
        eta_hebb=0.25,
        lambda_0=0.05,
        alpha_t=40.0,
        t_ambient_c=25.0,
        t_safe_c=65.0,
        t_lethal_c=95.0,
    )
    mesh = MeshNetwork(config=cfg, portal_id=sim.portal_id)
    mesh.update_topology_and_heartbeats(sim.get_active_edges(), sim.robots, timestamp_s=0.0, dt=0.1, dv_rounds=3)

    # First verify Hebbian potentiation on active delivery
    w_before = mesh.edges[("R02", "portal")].weight
    pkt = mesh.new_packet(PacketType.HEARTBEAT, "R03", "portal", timestamp_s=0.1)
    mesh._record_hop("R03", "R02", pkt, sim.robots)
    mesh._record_hop("R02", "portal", pkt, sim.robots)
    mesh.update_hebbian_weights(sim.robots, dt=0.1)
    assert mesh.edges[("R02", "portal")].weight > w_before

    # Heat up R01 well past T_safe (90C vs 65C safe) while R02 stays cool (25C)
    sim.robots["R01"].temp_c = 90.0
    sim.robots["R02"].temp_c = 25.0
    for _ in range(15):
        mesh.update_hebbian_weights(sim.robots, dt=1.0)
    mesh.update_distance_vectors(sim.robots, rounds=3)

    w_hot = mesh.edges[("R01", "R03")].weight
    w_cool = mesh.edges[("R02", "R03")].weight
    assert w_hot < w_cool, f"Expected hot weight ({w_hot:.3f}) < cool weight ({w_cool:.3f})"

    # Routing from R03 to portal MUST now choose the cooler relay R02!
    next_hop = mesh.select_next_hop("R03", "portal", sim.robots, use_weights=True)
    assert next_hop == "R02", f"Expected traffic shifted to cool relay R02, got {next_hop}"


def test_strict_decentralization_operator_hotspot_isolation() -> None:
    """Disconnected cluster must NOT see Neuron 0 clicks until a relay reconnects."""
    sim = SimBackend.from_yaml(MOMAIA_YAML, num_robots=3, seed=1012)
    sim.robots["portal"].x, sim.robots["portal"].y = 2.0, 6.0
    sim.robots["R01"].x, sim.robots["R01"].y = 14.0, 6.0    # Connected to portal in Tube A
    sim.robots["R02"].x, sim.robots["R02"].y = 60.0, 6.0    # Disconnected far down Tube A
    sim.robots["R03"].x, sim.robots["R03"].y = 35.0, 6.0    # Out-of-range bridge robot
    sim.r_comm_m = 18.0
    sim._edges_dirty = True

    mesh = MeshNetwork(config=PlasticityConfig(), portal_id=sim.portal_id)
    neuromod = PortalNeuromodulator(mesh, portal_id=sim.portal_id)
    mesh.update_topology_and_heartbeats(sim.get_active_edges(), sim.robots, timestamp_s=0.0, dt=0.1, dv_rounds=3)

    # Operator clicks "Explore More Here" at Neuron 0
    hotspot = neuromod.inject_explore_hotspot(x=55.0, y=6.0, timestamp_s=0.1, current=2.5)
    mesh.route_packets(sim.robots)

    # R01 (connected) MUST see the hotspot; R02 (disconnected) MUST NOT!
    assert hotspot.task_id in mesh.node_known_tasks.get("R01", {})
    assert hotspot.task_id not in mesh.node_known_tasks.get("R02", {})

    # Reorder task priorities while R02 is still partitioned
    neuromod.inject_explore_hotspot(x=40.0, y=20.0, timestamp_s=0.2, current=2.5)
    biases = neuromod.reorder_tasks([hotspot.task_id], timestamp_s=0.3)
    mesh.route_packets(sim.robots)
    assert math.isclose(
        mesh.node_known_tasks["R01"][hotspot.task_id].priority_bias,
        biases[hotspot.task_id],
        rel_tol=1e-6,
    )
    assert hotspot.task_id not in mesh.node_known_tasks.get("R02", {})

    # Move robots into a connected multi-hop chain: portal->R01->R03->R02
    sim.robots["R01"].x, sim.robots["R01"].y = 16.0, 6.0
    sim.robots["R03"].x, sim.robots["R03"].y = 32.0, 6.0
    sim.robots["R02"].x, sim.robots["R02"].y = 48.0, 6.0
    sim._edges_dirty = True
    mesh.update_topology_and_heartbeats(sim.get_active_edges(), sim.robots, timestamp_s=1.0, dt=0.1, dv_rounds=4)

    # Verify R02 is now connected via multi-hop path and receives new portal waves
    assert mesh.node_hop_dist["R02"] == 3
    hotspot2 = neuromod.inject_explore_hotspot(x=52.0, y=6.0, timestamp_s=1.1, current=2.5)
    mesh.route_packets(sim.robots)
    assert hotspot2.task_id in mesh.node_known_tasks.get("R02", {})


def test_immobilized_relay_forwards_spikes_degraded_reuse() -> None:
    """IMMOBILIZED_RELAY must stay in RF graph and forward casualty packets to Portal."""
    sim = SimBackend.from_yaml(MOMAIA_YAML, num_robots=2, seed=1013)
    sim.robots["portal"].x, sim.robots["portal"].y = 2.0, 6.0
    sim.robots["R01"].x, sim.robots["R01"].y = 16.0, 6.0  # Bridge robot
    sim.robots["R02"].x, sim.robots["R02"].y = 30.0, 6.0  # Scout out of direct portal range
    sim.r_comm_m = 18.0
    sim._edges_dirty = True

    # Flip R01 on rubble -> IMMOBILIZED_RELAY
    sim.inject_fault("R01", FaultType.RUBBLE_ROLLOVER)
    assert sim.robots["R01"].health == RobotHealthState.IMMOBILIZED_RELAY

    # Full system (relay_reuse_enabled=True): R02 reaches portal through immobilized R01!
    mesh_reuse = MeshNetwork(config=PlasticityConfig(relay_reuse_enabled=True), portal_id="portal")
    mesh_reuse.update_topology_and_heartbeats(sim.get_active_edges(), sim.robots, timestamp_s=0.0, dt=0.1, dv_rounds=3)
    assert mesh_reuse.node_hop_dist["R02"] == 2

    sighting = TargetSighting("C01", 32.0, 6.0, 1.0, 1.2, "R02", 0.1)
    pkt = mesh_reuse.new_packet(
        PacketType.CASUALTY_REPORT, "R02", "portal", timestamp_s=0.1, payload={"sighting": sighting}
    )
    mesh_reuse.enqueue_packet(pkt)
    pulses = mesh_reuse.route_packets(sim.robots, portal_casualty_cb=sim.record_portal_casualty)
    assert len(pulses) == 2
    assert "C01" in sim.portal_casualties

    # Ablation B (relay_reuse_enabled=False): R02 is completely isolated!
    mesh_no_reuse = MeshNetwork(config=PlasticityConfig(relay_reuse_enabled=False), portal_id="portal")
    mesh_no_reuse.update_topology_and_heartbeats(sim.get_active_edges(), sim.robots, timestamp_s=0.0, dt=0.1, dv_rounds=3)
    assert mesh_no_reuse.node_hop_dist["R02"] == 999


def test_oracle_teacher_and_aodv_baseline_smoke() -> None:
    """OracleTeacher handles thermal rotation; AODV+Greedy explores & reports to Portal."""
    sim = SimBackend.from_yaml(MOMAIA_YAML, num_robots=10, seed=1014)
    teacher = OracleTeacher(thermal_rotate_frac=0.70, relay_count=2)

    # Overheat R01 past 70% lethal -> teacher must issue RETREAT
    sim.robots["R01"].temp_c = 70.0
    decisions = teacher.plan(sim)
    assert decisions["R01"].role == RobotRole.RETREAT
    assert len(decisions) == 10

    # Run AODV+Greedy baseline for 30 steps -> portal map coverage must grow
    sim2 = SimBackend.from_yaml(MOMAIA_YAML, num_robots=10, seed=1015)
    baseline = AODVGreedyBaseline(sim2)
    for _ in range(30):
        baseline.step(dt=0.1, enable_random_faults=False)

    assert sim2.portal_map_coverage() > 0.0
    assert baseline.mesh.total_packets_delivered_portal > 0


def test_exact_exponential_integrator_dt_invariance_and_no_overshoot() -> None:
    """Exact integrator must be dt-invariant (0.1 vs 2.0) and never overshoot when lam*dt > 1."""
    w0 = 0.5
    phi_rate = 2.0
    lam_eff = 0.6
    eta = 0.45
    t_total = 4.0

    # Integrate T=4.0 using dt=0.1 (40 steps)
    w_fine = w0
    for _ in range(40):
        w_fine = MeshNetwork.integrate_stigmergic_weight(w_fine, phi_rate, lam_eff, eta, dt=0.1)

    # Integrate T=4.0 using dt=2.0 (2 steps, where lam_eff * dt = 1.2 > 1.0!)
    w_coarse = w0
    for _ in range(2):
        w_coarse = MeshNetwork.integrate_stigmergic_weight(w_coarse, phi_rate, lam_eff, eta, dt=2.0)

    assert math.isclose(w_fine, w_coarse, rel_tol=1e-12, abs_tol=1e-12)

    # Verify convergence toward exact steady state w* = eta * phi_rate / lam_eff = 1.5
    w_star = eta * phi_rate / lam_eff
    w_long = MeshNetwork.integrate_stigmergic_weight(w0, phi_rate, lam_eff, eta, dt=50.0)
    assert math.isclose(w_long, w_star, rel_tol=1e-6)

    # Large lam_eff * dt = 3.0 with zero traffic clips cleanly to w_min = 0.1
    w_decay = MeshNetwork.integrate_stigmergic_weight(2.0, 0.0, lam_eff=1.5, eta=eta, dt=2.0)
    assert math.isclose(w_decay, 0.1, rel_tol=1e-12)
    # When lam_eff * dt = 1.5 > 1.0, Euler would give 2*(1-1.5)=-1.0 -> clipped to 0.1; exact stays > 0.4!
    w_decay2 = MeshNetwork.integrate_stigmergic_weight(2.0, 0.0, lam_eff=1.0, eta=eta, dt=1.5)
    assert w_decay2 > 0.4
    assert math.isclose(w_decay2, 2.0 * math.exp(-1.5), rel_tol=1e-12)

    # Zero-decay branch (lam_eff < 1e-9)
    w_zero_lam = MeshNetwork.integrate_stigmergic_weight(1.0, 2.0, lam_eff=0.0, eta=0.25, dt=1.5)
    assert math.isclose(w_zero_lam, 1.75, rel_tol=1e-12)


def test_ack_only_downstream_gating_and_link_drop_no_potentiation() -> None:
    """Dropped/unacked packets and upstream/non-progressing hops must NOT potentiate w_ij."""
    sim = SimBackend.from_yaml(MOMAIA_YAML, num_robots=2, seed=1016)
    sim.robots["portal"].x, sim.robots["portal"].y = 2.0, 6.0
    sim.robots["R01"].x, sim.robots["R01"].y = 14.0, 6.0
    sim.robots["R02"].x, sim.robots["R02"].y = 26.0, 6.0
    sim.r_comm_m = 18.0
    sim._edges_dirty = True

    cfg = PlasticityConfig(plasticity_enabled=True, eta_hebb=0.3, lambda_0=0.0, link_drop_prob=0.0)
    mesh = MeshNetwork(config=cfg, portal_id="portal")
    mesh.update_topology_and_heartbeats(sim.get_active_edges(), sim.robots, timestamp_s=0.0, dt=0.1, dv_rounds=3)

    # Upstream hop (portal -> R01 -> R02) must NOT count as downstream progress
    assert not mesh.record_acked_downstream("portal", "R01")
    assert not mesh.record_acked_downstream("R01", "R02")
    # Downstream hop (R02 -> R01 -> portal) MUST count
    assert mesh.record_acked_downstream("R02", "R01")
    mesh._interval_delivered.clear()

    # With link_drop_prob = 1.0, routed packets are dropped (unacked) and w_ij stays unchanged
    mesh.config.link_drop_prob = 1.0
    w0 = mesh.edges[("R01", "portal")].weight
    mesh.enqueue_packet(mesh.new_packet(PacketType.HEARTBEAT, "R01", "portal", timestamp_s=0.1))
    mesh.route_packets(sim.robots)
    mesh.update_stigmergic_weights(sim.robots, dt=0.5)
    assert math.isclose(mesh.edges[("R01", "portal")].weight, w0, rel_tol=1e-12)

