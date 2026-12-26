"""Hard Invariant #1: Strict information locality (zero global-state leakage into SNN logits)."""

from __future__ import annotations

from pathlib import Path

import torch

from neuromesh.core.mesh_plasticity import MeshNetwork, PlasticityConfig
from neuromesh.core.snn_cell import NeuroMeshSNNCell, build_local_graph_tensors
from neuromesh.core.types import GroundTruthCasualty
from neuromesh.sim.sim_backend import SimBackend

ROOT = Path(__file__).resolve().parent.parent
MOMAIA_YAML = ROOT / "configs" / "momaia_tunnel.yaml"


def _eval_robot_logits(
    model: NeuroMeshSNNCell,
    sim: SimBackend,
    mesh: MeshNetwork,
    robot_id: str,
) -> torch.Tensor:
    node_ids, x, edge_index, edge_attr = build_local_graph_tensors(
        robots=sim.robots,
        mesh=mesh,
        width_m=sim.tunnel_map.width_m,
        height_m=sim.tunnel_map.height_m,
        r_comm_m=sim.r_comm_m,
        temp_ambient_c=sim.hazard_field.ambient_temp_c,
        temp_lethal_c=sim.hazard_field.temp_lethal_c,
        controllers=sim.controllers,
    )
    u1, u2 = model.init_membranes(len(node_ids))
    dt = torch.tensor(0.5, dtype=torch.float32)
    with torch.no_grad():
        logits, _, _, _ = model(x, edge_index, edge_attr, u1, u2, dt)
    return logits[node_ids.index(robot_id)].clone()


def test_out_of_range_robots_and_hidden_casualties_have_zero_effect() -> None:
    """Mutating out-of-range robots or hidden casualties must produce EXACTLY 0.0 logit delta."""
    torch.manual_seed(123)
    model = NeuroMeshSNNCell()
    model.eval()

    sim = SimBackend.from_yaml(MOMAIA_YAML, num_robots=4, seed=1020)
    # Cluster A (near portal): portal, R01, R02
    sim.robots["portal"].x, sim.robots["portal"].y = 2.0, 6.0
    sim.robots["R01"].x, sim.robots["R01"].y = 10.0, 6.0
    sim.robots["R02"].x, sim.robots["R02"].y = 18.0, 6.0
    # Cluster B (far away, completely disconnected): R03, R04
    sim.robots["R03"].x, sim.robots["R03"].y = 95.0, 20.0
    sim.robots["R04"].x, sim.robots["R04"].y = 105.0, 20.0
    sim.r_comm_m = 18.0
    sim._edges_dirty = True

    mesh = MeshNetwork(config=PlasticityConfig(), portal_id=sim.portal_id)
    mesh.update_topology_and_heartbeats(sim.get_active_edges(), sim.robots, timestamp_s=0.0, dt=0.1)

    logits_before = _eval_robot_logits(model, sim, mesh, "R01")

    # Mutate distant out-of-range robots drastically (position, temp, battery, casualties)
    sim.robots["R03"].x, sim.robots["R03"].y = 110.0, 20.0
    sim.robots["R03"].temp_c = 92.0
    sim.robots["R03"].soc = 0.05
    sim.robots["R03"].unexfil_casualties = 5
    sim.robots["R04"].temp_c = 89.0
    sim.robots["R04"].distress_rate = 1.0
    # Add/mutate hidden ground-truth casualties across the tunnel
    sim._ground_truth_casualties["C_HIDDEN_99"] = GroundTruthCasualty(
        casualty_id="C_HIDDEN_99", x=100.0, y=6.0
    )
    sim._edges_dirty = True
    mesh.update_topology_and_heartbeats(sim.get_active_edges(), sim.robots, timestamp_s=0.1, dt=0.1)

    logits_after = _eval_robot_logits(model, sim, mesh, "R01")
    max_diff = float((logits_after - logits_before).abs().max().item())
    assert max_diff == 0.0, f"Information leakage detected! Logit delta={max_diff}"
