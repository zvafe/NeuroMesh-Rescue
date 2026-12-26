"""Pane 3: Unified Under-the-Hood Robot Inspector (Belief Map, SNN Brain X-Ray, 83 B Wire Frame, Weights)."""

from __future__ import annotations

from collections import deque

import numpy as np
import pyqtgraph as pg
import torch
from PyQt5.QtWidgets import (
    QGroupBox,
    QHeaderView,
    QLabel,
    QPlainTextEdit,
    QProgressBar,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from neuromesh.adapters.ros2_khepera_adapter import encode_spike_packet
from neuromesh.core.mesh_plasticity import MeshNetwork
from neuromesh.core.snn_cell import NeuroMeshSNNCell
from neuromesh.sim.sim_backend import SimBackend
from neuromesh.ui.theme import BG_DARK, COLOR_PORTAL, COLOR_SCOUT

_U1_COLORS = ("#00e5ff", "#00b8d4", "#40c4ff", "#18ffff")
_U2_COLORS = ("#ff9100", "#ff6d00", "#ffd180", "#ffab40")


class RobotInspectorWidget(QWidget):
    """4-tab synchronized inspector for live professor demonstrations."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent=parent)
        self.selected_robot_id: str | None = None
        self._u1_hist: deque[np.ndarray] = deque(maxlen=60)
        self._u2_hist: deque[np.ndarray] = deque(maxlen=60)
        # Each entry is [K_sub=4, 128] (L1 64 ch + L2 64 ch)
        self._raster_hist: deque[np.ndarray] = deque(maxlen=24)
        self._last_logits: np.ndarray = np.zeros(4, dtype=np.float32)
        self._last_s1: np.ndarray = np.zeros((4, 64), dtype=np.float32)
        self._last_s2: np.ndarray = np.zeros((4, 64), dtype=np.float32)
        self._last_fr_l1: float = 0.0
        self._last_fr_l2: float = 0.0
        self._pkt_seq: int = 0

        self._belief_lut = np.array(
            [
                [26, 32, 42, 255],    # -1 unknown
                [56, 68, 86, 255],    # 0 known free
                [196, 206, 220, 255], # 1 observed wall
            ],
            dtype=np.uint8,
        )

        outer = QVBoxLayout(self)
        outer.setContentsMargins(4, 4, 4, 4)
        outer.setSpacing(4)

        self.tabs = QTabWidget()
        outer.addWidget(self.tabs)

        # ---- Tab 1: Private LocalBeliefMap + Vitals ----
        tab_belief = QWidget()
        tb_l = QVBoxLayout(tab_belief)
        tb_l.setContentsMargins(4, 4, 4, 4)
        tb_l.setSpacing(5)

        fov_box = QGroupBox("Private LocalBeliefMap, Frontiers && Optimistic A*")
        fov_l = QVBoxLayout(fov_box)
        self.fov_plot = pg.PlotWidget()
        self.fov_plot.setBackground(BG_DARK)
        self.fov_plot.setAspectLocked(True)
        self.fov_plot.setMinimumHeight(185)
        self.fov_plot.hideAxis("bottom")
        self.fov_plot.hideAxis("left")
        self.fov_belief_img = pg.ImageItem()
        self.fov_belief_img.setZValue(0)
        self.fov_frontier_item = pg.ScatterPlotItem(size=4, brush=pg.mkBrush("#00e5ff"), pen=None)
        self.fov_frontier_item.setZValue(1)
        self.fov_rays_item = pg.PlotDataItem(pen=pg.mkPen(COLOR_SCOUT, width=1.1), connect="pairs")
        self.fov_rays_item.setZValue(2)
        self.fov_path_item = pg.PlotDataItem(pen=pg.mkPen(COLOR_PORTAL, width=2.2))
        self.fov_path_item.setZValue(3)
        self.fov_robot_item = pg.ScatterPlotItem(size=12, brush=pg.mkBrush(COLOR_SCOUT), pen=pg.mkPen("#ffffff", width=1.2))
        self.fov_robot_item.setZValue(4)
        self.fov_goal_item = pg.ScatterPlotItem(size=11, symbol="star", brush=pg.mkBrush("#ffea00"), pen=pg.mkPen("#ff9100", width=1.2))
        self.fov_goal_item.setZValue(4)
        for item in (
            self.fov_belief_img,
            self.fov_frontier_item,
            self.fov_rays_item,
            self.fov_path_item,
            self.fov_robot_item,
            self.fov_goal_item,
        ):
            self.fov_plot.addItem(item)
        fov_l.addWidget(self.fov_plot)
        tb_l.addWidget(fov_box)

        vitals_box = QGroupBox("Robot State && Vitals")
        vit_l = QVBoxLayout(vitals_box)
        self.lbl_title = QLabel("Robot: (click a node)")
        self.lbl_role = QLabel("Role: — | Health: — | Hops: —")
        self.lbl_task = QLabel("Task: — | Frontiers: —")
        self.temp_bar = QProgressBar()
        self.temp_bar.setRange(0, 110)
        self.temp_bar.setFormat("Temp: %v °C")
        self.lbl_neighbors = QLabel("Neighbors: —")
        self.lbl_neighbors.setWordWrap(True)
        for w in (self.lbl_title, self.lbl_role, self.lbl_task, self.temp_bar, self.lbl_neighbors):
            vit_l.addWidget(w)
        tb_l.addWidget(vitals_box)

        log_box = QGroupBox("Live Event Log")
        log_l = QVBoxLayout(log_box)
        self.event_log = QPlainTextEdit()
        self.event_log.setReadOnly(True)
        self.event_log.setMaximumHeight(120)
        log_l.addWidget(self.event_log)
        tb_l.addWidget(log_box)
        self.tabs.addTab(tab_belief, "Belief && Vitals")

        # ---- Tab 2: SNN Brain X-Ray ----
        tab_brain = QWidget()
        br_l = QVBoxLayout(tab_brain)
        br_l.setContentsMargins(4, 4, 4, 4)
        br_l.setSpacing(5)

        self.lbl_fr = QLabel("Firing Rate — L1: 0.000 | L2: 0.000 | Total: 0.000")
        br_l.addWidget(self.lbl_fr)

        u_box = QGroupBox("Membrane Voltages u1 (cyan) && u2 (orange) vs. Threshold (1.0)")
        u_l = QVBoxLayout(u_box)
        self.u_plot = pg.PlotWidget()
        self.u_plot.setBackground(BG_DARK)
        self.u_plot.setMinimumHeight(130)
        self.u_plot.showGrid(y=True, alpha=0.2)
        self.u1_curves = [self.u_plot.plot(pen=pg.mkPen(c, width=1.2)) for c in _U1_COLORS]
        self.u2_curves = [self.u_plot.plot(pen=pg.mkPen(c, width=1.2)) for c in _U2_COLORS]
        self.u1_curve = self.u1_curves[0]
        self.u2_curve = self.u2_curves[0]
        self.thresh_line = pg.InfiniteLine(pos=1.0, angle=0, pen=pg.mkPen("#ff1744", style=2))
        self.u_plot.addItem(self.thresh_line)
        u_l.addWidget(self.u_plot)
        br_l.addWidget(u_box)

        ras_box = QGroupBox("4-Substep Dual-Layer Binary Spike Raster (L1 0..63 | L2 64..127)")
        ras_l = QVBoxLayout(ras_box)
        self.raster_img = pg.ImageView()
        self.raster_img.ui.histogram.hide()
        self.raster_img.ui.roiBtn.hide()
        self.raster_img.ui.menuBtn.hide()
        self.raster_img.setMinimumHeight(130)
        ras_l.addWidget(self.raster_img)
        br_l.addWidget(ras_box)

        lg_box = QGroupBox("Role Head Logits (SCOUT / RELAY / MULE / RETREAT)")
        lg_l = QVBoxLayout(lg_box)
        self.logit_plot = pg.PlotWidget()
        self.logit_plot.setBackground(BG_DARK)
        self.logit_plot.setMinimumHeight(95)
        self.logit_bars = pg.BarGraphItem(x=[0, 1, 2, 3], height=[0, 0, 0, 0], width=0.55, brush="#2979ff")
        self.logit_plot.addItem(self.logit_bars)
        ax = self.logit_plot.getAxis("bottom")
        ax.setTicks([[(0, "SCT"), (1, "RLY"), (2, "MUL"), (3, "RET")]])
        lg_l.addWidget(self.logit_plot)
        br_l.addWidget(lg_box)
        self.tabs.addTab(tab_brain, "Brain X-Ray")

        # ---- Tab 3: 83-Byte Wire Packet & 1-Hop Link Plasticity ----
        tab_wire = QWidget()
        wr_l = QVBoxLayout(tab_wire)
        wr_l.setContentsMargins(4, 4, 4, 4)
        wr_l.setSpacing(5)

        pkt_box = QGroupBox("Live 83-Byte Bit-Packed Spike Packet (Pure-C99 / Khepera IV Codec)")
        pkt_l = QVBoxLayout(pkt_box)
        self.lbl_pkt_meta = QLabel("Header: Magic='NM' | Seq=0 | CRC16=0x0000 | 19 B hdr + 64 B spikes")
        self.lbl_pkt_meta.setWordWrap(True)
        self.pkt_hex = QPlainTextEdit()
        self.pkt_hex.setReadOnly(True)
        self.pkt_hex.setMaximumHeight(160)
        self.pkt_hex.setStyleSheet("font-family: monospace; font-size: 8.5pt;")
        pkt_l.addWidget(self.lbl_pkt_meta)
        pkt_l.addWidget(self.pkt_hex)
        wr_l.addWidget(pkt_box)

        nbr_box = QGroupBox("1-Hop RF Neighbors (Weight w_ij && Liveness L_ij)")
        nbr_l = QVBoxLayout(nbr_box)
        self.nbr_table = QTableWidget(0, 5)
        self.nbr_table.setHorizontalHeaderLabels(["Peer", "Dist (m)", "Weight", "Liveness", "Health"])
        self.nbr_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.nbr_table.setEditTriggers(QTableWidget.NoEditTriggers)
        nbr_l.addWidget(self.nbr_table)
        wr_l.addWidget(nbr_box)
        self.tabs.addTab(tab_wire, "83 B Wire && Links")

        # ---- Tab 4: Network Weights & Layer Activity ----
        tab_weights = QWidget()
        wt_l = QVBoxLayout(tab_weights)
        wt_l.setContentsMargins(4, 4, 4, 4)
        wt_l.setSpacing(5)

        self.lbl_ckpt_info = QLabel("Model: NeuroMeshSNNCell (27,047 params)")
        wt_l.addWidget(self.lbl_ckpt_info)

        hist_box = QGroupBox("Trained Parameter Weight Distribution")
        hist_l = QVBoxLayout(hist_box)
        self.weight_hist_plot = pg.PlotWidget()
        self.weight_hist_plot.setBackground(BG_DARK)
        self.weight_hist_plot.setMinimumHeight(130)
        self.weight_hist_plot.showGrid(x=True, y=True, alpha=0.2)
        self.weight_hist_bars = pg.BarGraphItem(x=[], height=[], width=0.05, brush="#00b0ff")
        self.weight_hist_plot.addItem(self.weight_hist_bars)
        hist_l.addWidget(self.weight_hist_plot)
        wt_l.addWidget(hist_box)

        tbl_box = QGroupBox("Parameter Summary by Tensor")
        tbl_l = QVBoxLayout(tbl_box)
        self.weight_table = QTableWidget(0, 4)
        self.weight_table.setHorizontalHeaderLabels(["Layer", "Shape", "Params", "Std"])
        self.weight_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.weight_table.setEditTriggers(QTableWidget.NoEditTriggers)
        tbl_l.addWidget(self.weight_table)
        wt_l.addWidget(tbl_box)
        self.tabs.addTab(tab_weights, "Weights")

    def populate_model_weights(self, model: NeuroMeshSNNCell, ckpt_label: str = "") -> None:
        """Populate Tab 4 weight histogram and per-tensor table from the active SNN."""
        all_vals = []
        rows = []
        total_params = 0
        for name, param in model.named_parameters():
            t = param.detach().cpu().float()
            n = int(t.numel())
            total_params += n
            all_vals.append(t.reshape(-1).numpy())
            std = float(t.std().item()) if n > 1 else 0.0
            rows.append((name, str(tuple(t.shape)), f"{n:,}", f"{std:.4f}"))

        self.lbl_ckpt_info.setText(
            f"Model: NeuroMeshSNNCell ({total_params:,} params) {ckpt_label}".strip()
        )
        self.weight_table.setRowCount(len(rows))
        for r_idx, row in enumerate(rows):
            for c_idx, val in enumerate(row):
                self.weight_table.setItem(r_idx, c_idx, QTableWidgetItem(val))

        if all_vals:
            vec = np.concatenate(all_vals)
            counts, edges = np.histogram(np.clip(vec, -1.5, 1.5), bins=36)
            centers = 0.5 * (edges[:-1] + edges[1:])
            width = float(edges[1] - edges[0]) * 0.85
            self.weight_hist_bars.setOpts(x=centers.tolist(), height=counts.tolist(), width=width)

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
            s1_arr = np.asarray(s1_trace, dtype=np.float32)
            s2_arr = np.asarray(s2_trace, dtype=np.float32)
            self._last_s1 = s1_arr
            self._last_s2 = s2_arr
            self._last_fr_l1 = float(s1_arr.mean())
            self._last_fr_l2 = float(s2_arr.mean())
            combined = np.concatenate([s1_arr, s2_arr], axis=-1)
            self._raster_hist.append(combined)
        else:
            arr = np.asarray(spikes, dtype=np.float32)
            if arr.ndim == 1:
                arr = arr[None, :]
            self._raster_hist.append(arr)
        self._last_logits = np.asarray(logits, dtype=np.float32)
        self._pkt_seq = (self._pkt_seq + 1) & 0xFFFF

    def append_log(self, msg: str) -> None:
        self.event_log.appendPlainText(msg)

    def update_view(self, sim: SimBackend, mesh: MeshNetwork) -> None:
        rid = self.selected_robot_id
        if rid is None or rid not in sim.robots:
            return
        r = sim.robots[rid]
        ctrl = sim.controllers.get(rid)
        n_frontiers = ctrl.belief_map.count_frontiers_near(r.x, r.y) if ctrl is not None else 0

        self.lbl_title.setText(f"Robot: {rid}  ({r.x:.1f}m, {r.y:.1f}m)")
        self.lbl_role.setText(
            f"Role: {r.role.value} | Health: {r.health.value} | Hops: {r.hop_dist_to_portal}"
        )
        self.lbl_task.setText(f"Task: {r.assigned_task_id or '—'} | Local Frontiers: {n_frontiers}")
        self.temp_bar.setValue(int(np.clip(round(r.temp_c), 0, 110)))

        nbrs = mesh.get_neighbors(rid)
        if nbrs:
            badge_str = ", ".join(f"{nid}(w={e.weight:.2f},L={e.liveness:.2f})" for nid, e in nbrs[:5])
        else:
            badge_str = "None (isolated)"
        self.lbl_neighbors.setText(f"1-Hop Neighbors: {badge_str}")

        # Tab 1: LocalBeliefMap + frontiers + FOV rays + optimistic A* path
        self.fov_robot_item.setData([{"pos": (r.x, r.y)}])
        if ctrl is not None:
            g = ctrl.belief_map.grid
            idx_g = np.clip(g.astype(np.int32) + 1, 0, 2)
            rgba = self._belief_lut[idx_g].transpose(1, 0, 2)
            res = sim.tunnel_map.resolution_m
            self.fov_belief_img.setImage(rgba, autoLevels=False)
            self.fov_belief_img.setRect(0.0, 0.0, sim.tunnel_map.width_m, sim.tunnel_map.height_m)

            # Frontier cells inside local view
            h, w = g.shape
            free = g[1 : h - 1, 1 : w - 1] == 0
            unk = (
                (g[0 : h - 2, 1 : w - 1] == -1)
                | (g[2:h, 1 : w - 1] == -1)
                | (g[1 : h - 1, 0 : w - 2] == -1)
                | (g[1 : h - 1, 2:w] == -1)
            )
            fy, fx = np.where(free & unk)
            if fy.size > 0:
                self.fov_frontier_item.setData(
                    x=(fx + 1.5) * res,
                    y=(fy + 1.5) * res,
                )
            else:
                self.fov_frontier_item.setData([], [])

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
        self.fov_plot.setXRange(r.x - 14.0, r.x + 14.0, padding=0.0)
        self.fov_plot.setYRange(r.y - 11.0, r.y + 11.0, padding=0.0)

        # Tab 2: Brain X-Ray (Membranes, 4-substep L1+L2 raster, logits)
        fr_tot = 0.5 * (self._last_fr_l1 + self._last_fr_l2)
        self.lbl_fr.setText(
            f"Firing Rate — L1: {self._last_fr_l1:.3f} | L2: {self._last_fr_l2:.3f} | Mean: {fr_tot:.3f}"
        )
        if self._u1_hist:
            u1_mat = np.stack(list(self._u1_hist), axis=0)
            u2_mat = np.stack(list(self._u2_hist), axis=0)
            k1 = min(4, u1_mat.shape[1])
            k2 = min(4, u2_mat.shape[1])
            top1 = np.argsort(np.max(np.abs(u1_mat), axis=0))[::-1][:k1]
            top2 = np.argsort(np.max(np.abs(u2_mat), axis=0))[::-1][:k2]
            for i, curve in enumerate(self.u1_curves):
                curve.setData(u1_mat[:, top1[i]] if i < k1 else [])
            for i, curve in enumerate(self.u2_curves):
                curve.setData(u2_mat[:, top2[i]] if i < k2 else [])

        if self._raster_hist:
            mat = np.concatenate(list(self._raster_hist), axis=0)
            self.raster_img.setImage(mat, autoLevels=False, levels=(0.0, 1.0))

        shifted = self._last_logits - float(np.min(self._last_logits))
        if float(np.max(shifted)) > 0:
            shifted = shifted / float(np.max(shifted))
        self.logit_bars.setOpts(height=shifted.tolist())

        # Tab 3: Live 83-byte CRC16 wire frame + neighbor plasticity table
        edge_attr = np.zeros(6, dtype=np.float32)
        if nbrs:
            _, e0 = nbrs[0]
            edge_attr = np.array(
                [
                    e0.distance_m / max(sim.r_comm_m, 1e-6),
                    e0.weight / max(mesh.config.w_max, 1e-6),
                    e0.liveness,
                    0.0,
                    min(1.0, r.hop_dist_to_portal / 10.0),
                    1.0 if r.is_mobile else 0.0,
                ],
                dtype=np.float32,
            )
        pkt = encode_spike_packet(
            neighbor_id_byte=int(r.node_idx) & 0xFF,
            seq=self._pkt_seq,
            edge_attr=edge_attr,
            s1_trace=self._last_s1,
            s2_trace=self._last_s2,
        )
        crc_val = int.from_bytes(pkt[4:6], "little")
        self.lbl_pkt_meta.setText(
            f"83 B Frame | Magic='NM' | ID={pkt[6]} | Seq={self._pkt_seq} | CRC16=0x{crc_val:04X} | 19 B hdr + 64 B spikes"
        )
        hex_lines = [
            f"{off:02d}: " + " ".join(f"{b:02X}" for b in pkt[off : off + 12])
            for off in range(0, len(pkt), 12)
        ]
        self.pkt_hex.setPlainText("\n".join(hex_lines))

        self.nbr_table.setRowCount(len(nbrs))
        for row_i, (nid, e) in enumerate(nbrs):
            nr = sim.robots.get(nid)
            h_txt = nr.health.value if nr is not None else "?"
            vals = (nid, f"{e.distance_m:.1f}", f"{e.weight:.2f}", f"{e.liveness:.2f}", h_txt)
            for col_i, txt in enumerate(vals):
                self.nbr_table.setItem(row_i, col_i, QTableWidgetItem(txt))
