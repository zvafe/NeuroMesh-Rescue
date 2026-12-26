"""Pane 3: Robot Zoom & Brain Micro-Inspector (FOV/path, vitals, top-4 U(t) traces, L1+L2 4-substep raster, logits)."""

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

_U1_COLORS = ("#00e5ff", "#00b8d4", "#40c4ff", "#18ffff")
_U2_COLORS = ("#ff9100", "#ff6d00", "#ffd180", "#ffab40")


class RobotInspectorWidget(QWidget):
    """Zoomed micro-inspector displaying local egocentric view and SNN oscilloscope traces."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent=parent)
        self.selected_robot_id: str | None = None
        self._u1_hist: deque[np.ndarray] = deque(maxlen=60)
        self._u2_hist: deque[np.ndarray] = deque(maxlen=60)
        # Each entry is [K_sub=4, 128] (L1 64 ch + L2 64 ch)
        self._raster_hist: deque[np.ndarray] = deque(maxlen=24)
        self._last_logits: np.ndarray = np.zeros(4, dtype=np.float32)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(5)

        # 1. Local Egocentric View
        fov_box = QGroupBox("Local Egocentric View (FOV & Belief A*)")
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
        osc_box = QGroupBox("Neural Oscilloscope (Top-4 U(t), L1+L2 4-Sub Raster, Logits)")
        osc_l = QVBoxLayout(osc_box)

        self.u_plot = pg.PlotWidget()
        self.u_plot.setBackground(BG_DARK)
        self.u_plot.setMinimumHeight(90)
        self.u_plot.showGrid(y=True, alpha=0.2)
        self.u1_curves = [self.u_plot.plot(pen=pg.mkPen(c, width=1.2)) for c in _U1_COLORS]
        self.u2_curves = [self.u_plot.plot(pen=pg.mkPen(c, width=1.2)) for c in _U2_COLORS]
        self.u1_curve = self.u1_curves[0]
        self.u2_curve = self.u2_curves[0]
        self.thresh_line = pg.InfiniteLine(pos=1.0, angle=0, pen=pg.mkPen("#ff1744", style=2))
        self.u_plot.addItem(self.thresh_line)
        osc_l.addWidget(self.u_plot)

        self.raster_img = pg.ImageView()
        self.raster_img.ui.histogram.hide()
        self.raster_img.ui.roiBtn.hide()
        self.raster_img.ui.menuBtn.hide()
        self.raster_img.setMinimumHeight(80)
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
        u1_mean: float | np.ndarray,
        u2_mean: float | np.ndarray,
        spikes: np.ndarray,
        logits: np.ndarray,
        s1_trace: np.ndarray | None = None,
        s2_trace: np.ndarray | None = None,
        u1_vec: np.ndarray | None = None,
        u2_vec: np.ndarray | None = None,
    ) -> None:
        """Record per-channel membrane state and all 4 substeps for both L1 and L2."""
        if u1_vec is not None:
            self._u1_hist.append(np.asarray(u1_vec, dtype=np.float32).reshape(-1))
        elif np.ndim(u1_mean) > 0:
            self._u1_hist.append(np.asarray(u1_mean, dtype=np.float32).reshape(-1))
        else:
            self._u1_hist.append(np.array([float(u1_mean)], dtype=np.float32))

        if u2_vec is not None:
            self._u2_hist.append(np.asarray(u2_vec, dtype=np.float32).reshape(-1))
        elif np.ndim(u2_mean) > 0:
            self._u2_hist.append(np.asarray(u2_mean, dtype=np.float32).reshape(-1))
        else:
            self._u2_hist.append(np.array([float(u2_mean)], dtype=np.float32))

        if s1_trace is not None and s2_trace is not None:
            # Stack L1 [4, H] and L2 [4, H] -> [4, 2H] for full 4-substep dual-layer raster
            combined = np.concatenate(
                [np.asarray(s1_trace, dtype=np.float32), np.asarray(s2_trace, dtype=np.float32)],
                axis=-1,
            )
            self._raster_hist.append(combined)
        else:
            arr = np.asarray(spikes, dtype=np.float32)
            if arr.ndim == 1:
                arr = arr[None, :]
            self._raster_hist.append(arr)
        self._last_logits = np.asarray(logits, dtype=np.float32)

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
        chg_tag = " [CHG]" if r.is_charging else ""
        self.lbl_task.setText(f"Task: {r.assigned_task_id or '—'} | SoC: {r.soc * 100:.1f}%{chg_tag}")
        self.temp_bar.setValue(int(np.clip(round(r.temp_c), 0, 110)))

        nbrs = mesh.get_neighbors(rid)
        if nbrs:
            badge_str = ", ".join(f"{nid}(w={e.weight:.2f},L={e.liveness:.2f})" for nid, e in nbrs[:6])
        else:
            badge_str = "None (isolated)"
        self.lbl_neighbors.setText(f"Neighbors [Stigmergic w_ij, Lease L_ij]: {badge_str}")

        # Update local egocentric FOV + belief-map A* path view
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

        # Plot top-4 most active channels of u1 and u2 against theta_m = 1.0
        if self._u1_hist:
            u1_mat = np.stack(list(self._u1_hist), axis=0)  # [T, C]
            u2_mat = np.stack(list(self._u2_hist), axis=0)
            k1 = min(4, u1_mat.shape[1])
            k2 = min(4, u2_mat.shape[1])
            top1 = np.argsort(np.max(np.abs(u1_mat), axis=0))[::-1][:k1]
            top2 = np.argsort(np.max(np.abs(u2_mat), axis=0))[::-1][:k2]
            for i, curve in enumerate(self.u1_curves):
                if i < k1:
                    curve.setData(u1_mat[:, top1[i]])
                else:
                    curve.setData([], [])
            for i, curve in enumerate(self.u2_curves):
                if i < k2:
                    curve.setData(u2_mat[:, top2[i]])
                else:
                    curve.setData([], [])

        # Render all 4 substeps for both Layer 1 and Layer 2 in spike raster
        if self._raster_hist:
            mat = np.concatenate(list(self._raster_hist), axis=0)  # [T*4, 2H]
            self.raster_img.setImage(mat, autoLevels=False, levels=(0.0, 1.0))

        shifted = self._last_logits - float(np.min(self._last_logits))
        if float(np.max(shifted)) > 0:
            shifted = shifted / float(np.max(shifted))
        self.logit_bars.setOpts(height=shifted.tolist())
