"""v1.0 acceptance tests: frontier hysteresis retention and complex procedural maps."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from neuromesh.core.mesh_plasticity import MeshNetwork, PlasticityConfig
from neuromesh.core.types import RobotRole
from neuromesh.sim.decentralized_executor import DecentralizedExecutor
from neuromesh.sim.procedural_maps import ALL_MAP_KINDS
from neuromesh.sim.sim_backend import SimBackend

ROOT = Path(__file__).resolve().parent.parent
PROC_YAML = ROOT / "configs" / "procedural_complex.yaml"
MOMAIA_YAML = ROOT / "configs" / "momaia_tunnel.yaml"


def test_frontier_goal_hysteresis_retained_until_cleared() -> None:
    """A SCOUT assigned a known-free frontier cell keeps its goal while unknown neighbors remain."""
    mesh = MeshNetwork(config=PlasticityConfig(), portal_id="portal")
    sim = SimBackend.from_yaml(MOMAIA_YAML, num_robots=2, seed=9001, mesh=mesh)
    ex = DecentralizedExecutor(seed=9001)

    sim.step(dt=0.2, enable_random_faults=False)
    mesh.update_topology_and_heartbeats(sim.get_active_edges(), sim.robots, sim.time_s, 0.2)

    roles = {"R01": RobotRole.SCOUT, "R02": RobotRole.SCOUT}
    ex.apply_roles(sim, mesh, roles)
    g1 = sim.controllers["R01"].goal_xy
    assert g1 is not None

    # Second tick without clearing the target cell's unknown neighbors must preserve the goal
    ex.apply_roles(sim, mesh, roles)
    g2 = sim.controllers["R01"].goal_xy
    assert g2 == g1, f"Frontier goal thrashed between consecutive ticks: {g1} -> {g2}"


def test_all_procedural_map_kinds_instantiate_in_sim_backend() -> None:
    """All 7 regular and organic procedural map shapes build connected maps with hazards and casualties."""
    base_cfg = yaml.safe_load(PROC_YAML.read_text(encoding="utf-8"))
    for idx, kind in enumerate(ALL_MAP_KINDS):
        cfg = yaml.safe_load(yaml.safe_dump(base_cfg))
        cfg["map"]["procedural_kind"] = kind
        mesh = MeshNetwork(config=PlasticityConfig(), portal_id="portal")
        sim = SimBackend(cfg, num_robots=8, seed=9100 + idx, mesh=mesh)
        assert sim.tunnel_map.total_free_cells > 1000
        assert sim.tunnel_map.is_free(*sim.tunnel_map.portal_xy, inflated=False)
        assert len(sim.hazard_field.fires) >= 2
        assert len(sim.ground_truth_casualties) >= 6
        sim.step(dt=0.2, enable_random_faults=False)


def test_v10_showcase_ui_presets_and_4_tabs() -> None:
    """Unified v1.0 Showcase UI supports all 4 demo presets, 4 inspector tabs, and 83 B wire hex."""
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt5.QtWidgets import QApplication

    from neuromesh.ui.swarm_dashboard import SwarmDashboard

    app = QApplication.instance() or QApplication([])
    assert app is not None
    win = SwarmDashboard(num_robots=8, seed=9004, procedural_kind="caverns")
    win.timer.stop()

    assert win.inspector.tabs.count() == 4
    assert win.inspector.weight_table.rowCount() > 0

    for preset in ("cavern", "mine", "tunnel", "toggle_policy"):
        win.apply_preset(preset)
        win.step_simulation(dt=0.2)
        win._refresh_ui()

    win.spin_pdrop.setValue(25)
    assert abs(win.mesh.config.link_drop_prob - 0.25) < 1e-6
    assert "4E 4D" in win.inspector.pkt_hex.toPlainText()
    win.close()
