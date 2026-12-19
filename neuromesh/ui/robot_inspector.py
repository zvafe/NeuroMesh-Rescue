"""Pane 3: Robot Zoom & Brain Micro-Inspector (FOV/path, vitals, U(t) traces, raster, logits)."""

from __future__ import annotations

from collections import deque

import numpy as np
import pyqtgraph as pg
from PyQt5.QtWidgets import (
    QGroupBox,
    QLabel,
    QPlainTextEdit,
    QProgressBar,
    QVBoxLayout,
    QWidget,
)

from neuromesh.core.mesh_plasticity import MeshNetwork
from neuromesh.sim.sim_backend import SimBackend
from neuromesh.ui.theme import BG_DARK, COLOR_PORTAL, COLOR_SCOUT


class RobotInspectorWidget(QWidget):
    """Zoomed micro-inspector displaying local egocentric view and SNN oscilloscope traces."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent=parent)
        self.selected_robot_id: str | None = None
        self._u1_hist: deque[float] = deque(maxlen=60)
        self._u2_hist: deque[float] = deque(maxlen=60)
        self._raster_hist: deque[np.ndarray] = deque(maxlen=50)
        self._last_logits: np.ndarray = np.zeros(4, dtype=np.float32)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(5)

        # 1. Local Egocentric View
        fov_box = QGroupBox("Local Egocentric View (FOV & A*)")
        fov_l = QVBoxLayout(fov_box)
        self.fov_plot = pg.PlotWidget()
        self.fov_plot.setBackground(BG_DARK)
        self.fov_plot.setAspectLocked(True)
        self.fov_plot.setMinimumHeight(140)
        self.fov_plot.hideAxis("bottom")
        self.fov_plot.hideAxis("left")
        self.fov_rays_item = pg.PlotDataItem(pen=pg.mkPen(COLOR_SCOUT, width=1.2), connect="pairs")
        self.fov_path_item = pg.PlotDataItem(pen=pg.mkPen(COLOR_PORTAL, width=2.0))
        self.fov_robot_item = pg.ScatterPlotItem(size=12, brush=pg.mkBrush(COLOR_SCOUT))
        self.fov_goal_item = pg.ScatterPlotItem(size=10, symbol="x", pen=pg.mkPen("#ffea00", width=2))
        self.fov_plot.addItem(self.fov_rays_item)
        self.fov_plot.addItem(self.fov_path_item)
        self.fov_plot.addItem(self.fov_robot_item)
        self.fov_plot.addItem(self.fov_goal_item)
        fov_l.addWidget(self.fov_plot)
        layout.addWidget(fov_box)

        # 2. State & Vitals Card
        vitals_box = QGroupBox("State & Vitals")
        vit_l = QVBoxLayout(vitals_box)
        self.lbl_title = QLabel("Robot: (click a node)")
        self.lbl_role = QLabel("Role: — | Health: — | Hops: —")
        self.lbl_task = QLabel("Task: — | SoC: —")
        self.temp_bar = QProgressBar()
        self.temp_bar.setRange(0, 110)
        self.temp_bar.setFormat("Temp: %v °C")
        self.lbl_neighbors = QLabel("Neighbors: —")
        self.lbl_neighbors.setWordWrap(True)
        for w in (self.lbl_title, self.lbl_role, self.lbl_task, self.temp_bar, self.lbl_neighbors):
            vit_l.addWidget(w)
        layout.addWidget(vitals_box)

        # 3. Neural Activity Oscilloscope
        osc_box = QGroupBox("Neural Oscilloscope (U(t), Spikes, Logits)")
        osc_l = QVBoxLayout(osc_box)

        self.u_plot = pg.PlotWidget()
        self.u_plot.setBackground(BG_DARK)
        self.u_plot.setMinimumHeight(85)
        self.u_plot.showGrid(y=True, alpha=0.2)
        self.u1_curve = self.u_plot.plot(pen=pg.mkPen("#00e5ff", width=1.6), name="U1")
        self.u2_curve = self.u_plot.plot(pen=pg.mkPen("#ff9100", width=1.6), name="U2")
        self.thresh_line = pg.InfiniteLine(pos=1.0, angle=0, pen=pg.mkPen("#ff1744", style=2))
        self.u_plot.addItem(self.thresh_line)
        osc_l.addWidget(self.u_plot)

        self.raster_img = pg.ImageView()
        self.raster_img.ui.histogram.hide()
        self.raster_img.ui.roiBtn.hide()
        self.raster_img.ui.menuBtn.hide()
        self.raster_img.setMinimumHeight(70)
        osc_l.addWidget(self.raster_img)

        self.logit_plot = pg.PlotWidget()
        self.logit_plot.setBackground(BG_DARK)
        self.logit_plot.setMinimumHeight(75)
        self.logit_bars = pg.BarGraphItem(x=[0, 1, 2, 3], height=[0, 0, 0, 0], width=0.6, brush="#2979ff")
        self.logit_plot.addItem(self.logit_bars)
        ax = self.logit_plot.getAxis("bottom")
        ax.setTicks([[(0, "SCT"), (1, "RLY"), (2, "MUL"), (3, "RET")]])
        osc_l.addWidget(self.logit_plot)
        layout.addWidget(osc_box)

        # 4. Local Event Log
        log_box = QGroupBox("Local Event Log")
        log_l = QVBoxLayout(log_box)
        self.event_log = QPlainTextEdit()
        self.event_log.setReadOnly(True)
        self.event_log.setMaximumHeight(95)
        log_l.addWidget(self.event_log)
        layout.addWidget(log_box)

    def select_robot(self, robot_id: str) -> None:
        if robot_id != self.selected_robot_id:
            self.selected_robot_id = robot_id
            self._u1_hist.clear()
            self._u2_hist.clear()
            self._raster_hist.clear()
            self.append_log(f"Locked X-Ray inspector onto {robot_id}")

    def push_neural_sample(
        self,
        u1_mean: float,
        u2_mean: float,
        spikes: np.ndarray,
        logits: np.ndarray,
    ) -> None:
        self._u1_hist.append(float(u1_mean))
        self._u2_hist.append(float(u2_mean))
        self._raster_hist.append(spikes.astype(np.float32))
        self._last_logits = logits.astype(np.float32)

    def append_log(self, msg: str) -> None:
        self.event_log.appendPlainText(msg)

    def update_view(self, sim: SimBackend, mesh: MeshNetwork) -> None:
        rid = self.selected_robot_id
        if rid is None or rid not in sim.robots:
            return
        r = sim.robots[rid]
        self.lbl_title.setText(f"Robot: {rid}  ({r.x:.1f}m, {r.y:.1f}m)")
        self.lbl_role.setText(
            f"Role: {r.role.value} | Health: {r.health.value} | Hops: {r.hop_dist_to_portal}"
        )
        self.lbl_task.setText(f"Task: {r.assigned_task_id or '—'} | SoC: {r.soc * 100:.1f}%")
        self.temp_bar.setValue(int(np.clip(round(r.temp_c), 0, 110)))

        nbrs = mesh.get_neighbors(rid)
        if nbrs:
            badge_str = ", ".join(f"{nid}(w={e.weight:.2f},L={e.liveness:.2f})" for nid, e in nbrs[:6])
        else:
            badge_str = "None (isolated)"
        self.lbl_neighbors.setText(f"Neighbors [Stigmergic w_ij, Lease L_ij]: {badge_str}")

        # Update local egocentric FOV + A* path view
        self.fov_robot_item.setData([{"pos": (r.x, r.y)}])
        ctrl = sim.controllers.get(rid)
        if ctrl is not None:
            if ctrl.last_hit_xs.size > 0:
                rx, ry = [], []
                for hx, hy in zip(ctrl.last_hit_xs, ctrl.last_hit_ys):
                    rx.extend((r.x, float(hx)))
                    ry.extend((r.y, float(hy)))
                self.fov_rays_item.setData(rx, ry)
            else:
                self.fov_rays_item.setData([], [])

            if ctrl.path:
                px = [r.x] + [pt[0] for pt in ctrl.path]
                py = [r.y] + [pt[1] for pt in ctrl.path]
                self.fov_path_item.setData(px, py)
                self.fov_goal_item.setData([{"pos": ctrl.path[-1]}])
            else:
                self.fov_path_item.setData([], [])
                self.fov_goal_item.setData([])
        self.fov_plot.setXRange(r.x - 10.0, r.x + 10.0, padding=0.0)
        self.fov_plot.setYRange(r.y - 8.0, r.y + 8.0, padding=0.0)

        # Update oscilloscope plots
        if self._u1_hist:
            self.u1_curve.setData(list(self._u1_hist))
            self.u2_curve.setData(list(self._u2_hist))
        if self._raster_hist:
            mat = np.stack(list(self._raster_hist), axis=0)  # [T, H]
            self.raster_img.setImage(mat, autoLevels=False, levels=(0.0, 1.0))
        shifted = self._last_logits - float(np.min(self._last_logits))
        if float(np.max(shifted)) > 0:
            shifted = shifted / float(np.max(shifted))
        self.logit_bars.setOpts(height=shifted.tolist())
