"""M3 acceptance smoke tests for the 3-pane PyQt5 Master & Zoom X-Ray Dashboard."""

from __future__ import annotations

import os
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5.QtWidgets import QApplication

from neuromesh.core.types import FaultType, RobotHealthState
from neuromesh.ui.swarm_dashboard import SwarmDashboard

ROOT = Path(__file__).resolve().parent.parent
MOMAIA_YAML = ROOT / "configs" / "momaia_tunnel.yaml"


def _get_app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_dashboard_smoke_and_interactions() -> None:
    """Verify 3 panes, GT toggle, robot click/zoom, hotspot injection, reorder, and fault inject."""
    app = _get_app()
    assert app is not None
    win = SwarmDashboard(map_yaml=MOMAIA_YAML, num_robots=20, seed=9001)
    win.timer.stop()  # Drive deterministically in test

    # 1. Step simulation and verify Portal Belief vs GT toggle
    for _ in range(5):
        win.step_simulation(dt=0.1)
    win._refresh_ui()
    assert not win.canvas.show_ground_truth
    win.toggle_ground_truth(True)
    assert win.canvas.show_ground_truth
    win.canvas.heat_img.render()  # Catches missing levels=() on float heatmap images
    win.toggle_ground_truth(False)
    assert not win.canvas.show_ground_truth

    # 2. Selecting a robot updates inspector & oscilloscope history
    win.select_robot("R05")
    assert win.inspector.selected_robot_id == "R05"
    win.step_simulation(dt=0.1)
    win._refresh_ui()
    assert len(win.inspector._u1_hist) >= 1
    assert len(win.inspector._raster_hist) >= 1
    assert "R05" in win.inspector.lbl_title.text()

    # 3. Right-click "Explore More Here" hotspot injection populates task queue
    win.inject_hotspot(45.0, 6.0)
    win.inject_hotspot(75.0, 20.0)
    assert win.task_list.count() == 2
    assert len(win.neuromod.get_task_queue()) == 2

    # 4. Reorder task queue updates neuromodulatory priority biases
    q_before = [t.task_id for t in win.neuromod.get_task_queue()]
    biases = win.neuromod.reorder_tasks(list(reversed(q_before)), win.sim.time_s)
    assert biases[q_before[-1]] > biases[q_before[0]]

    # 5. Live fault injection: flip (stuck relay), heat (+40C), debris (kill)
    win.select_robot("R02")
    win.inject_fault_on_selected("flip")
    assert win.sim.robots["R02"].health == RobotHealthState.IMMOBILIZED_RELAY

    win.select_robot("R03")
    t_before = win.sim.robots["R03"].temp_c
    win.inject_fault_on_selected("heat")
    assert win.sim.robots["R03"].temp_c >= t_before + 39.0

    win.select_robot("R04")
    win.inject_fault_on_selected("debris")
    assert win.sim.robots["R04"].health == RobotHealthState.DEAD
    assert win.sim.robots["R04"].fault_type == FaultType.DEBRIS_IMPACT

    # 6. UI frame rate benchmark (target >= 30 FPS with N=20 robots)
    n_frames = 25
    t0 = time.perf_counter()
    for _ in range(n_frames):
        win.step_simulation(dt=0.1)
        win._refresh_ui()
    fps = n_frames / (time.perf_counter() - t0)
    print(f"\n[M3 Gate] Offscreen UI+Sim N=20: {fps:.1f} FPS")
    win.close()
