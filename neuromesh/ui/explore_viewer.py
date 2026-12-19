"""Lightweight live PyQt5 viewer for inspecting emergent cooperative exploration."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PyQt5.QtCore import QPointF, QRectF, Qt, QTimer
from PyQt5.QtGui import QBrush, QColor, QImage, QPainter, QPen, QPolygonF
from PyQt5.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from neuromesh.core.snn_cell import MAX_FRONTIERS, NeuroMeshSNNCell, build_local_graph_np
from neuromesh.core.types import RobotMode
from neuromesh.sim.baselines import GreedyNearestFrontierPolicy, RandomFrontierPolicy
from neuromesh.sim.sim_backend import ExploreSimBackend
from neuromesh.ui.theme import DARK_STYLESHEET

ROOT = Path(__file__).resolve().parent.parent.parent
PALETTE = [
    "#2ecc71", "#3498db", "#e67e22", "#9b59b6", "#1abc9c",
    "#f1c40f", "#e74c3c", "#00d2ff", "#ff6b81", "#7bed9f",
]


class ExploreCanvas(QWidget):
    """2D canvas rendering walls, union/selected belief map, frontiers, RF edges, and trails."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.sim: ExploreSimBackend | None = None
        self.selected_robot_id: str | None = None
        self.on_select_robot = None
        self.setMinimumSize(780, 480)
        self._last_transform = (1.0, 0.0, 0.0)  # scale, ox, oy

    def _to_screen(self, x: float, y: float) -> QPointF:
        assert self.sim is not None
        scale, ox, oy = self._last_transform
        sx = ox + x * scale
        sy = oy + (self.sim.tunnel_map.height_m - y) * scale
        return QPointF(sx, sy)

    def mousePressEvent(self, event) -> None:  # type: ignore[override]
        if self.sim is None:
            return
        scale, ox, oy = self._last_transform
        wx = (event.x() - ox) / max(scale, 1e-6)
        wy = self.sim.tunnel_map.height_m - (event.y() - oy) / max(scale, 1e-6)
        best_id = None
        best_d = 3.0
        for rid, r in self.sim.robots.items():
            d = float(np.hypot(r.x - wx, r.y - wy))
            if d < best_d:
                best_d = d
                best_id = rid
        self.selected_robot_id = best_id
        if self.on_select_robot:
            self.on_select_robot(best_id)
        self.update()

    def paintEvent(self, _event) -> None:  # type: ignore[override]
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.fillRect(self.rect(), QColor("#12161c"))

        sim = self.sim
        if sim is None:
            return
        tmap = sim.tunnel_map
        pad = 20.0
        scale = min(
            (self.width() - 2 * pad) / max(tmap.width_m, 1.0),
            (self.height() - 2 * pad) / max(tmap.height_m, 1.0),
        )
        ox = (self.width() - tmap.width_m * scale) * 0.5
        oy = (self.height() - tmap.height_m * scale) * 0.5
        self._last_transform = (scale, ox, oy)

        # Render occupancy + explored belief as a fast RGBA image
        h, w = tmap.height_cells, tmap.width_cells
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        rgba[:, :] = (24, 30, 38, 255)  # unknown dark slate

        belief = (
            sim.controllers[self.selected_robot_id].belief_map.grid
            if self.selected_robot_id in sim.controllers
            else sim.union_explored
        )
        rgba[belief == 0] = (46, 84, 72, 255)       # explored free (muted teal-green)
        rgba[tmap.occupancy == 1] = (72, 82, 94, 255)  # ground-truth walls faint
        rgba[belief == 1] = (145, 160, 178, 255)    # discovered walls bright

        rgba_flip = np.ascontiguousarray(rgba[::-1, :, :])
        qimg = QImage(rgba_flip.data, w, h, w * 4, QImage.Format_RGBA8888)
        target_rect = QRectF(ox, oy, tmap.width_m * scale, tmap.height_m * scale)
        p.drawImage(target_rect, qimg)

        # Active 1-hop RF mesh edges
        p.setPen(QPen(QColor(0, 210, 255, 140), 1.4, Qt.SolidLine))
        for edge in sim.mesh.edges.values():
            ra = sim.robots[edge.src_id]
            rb = sim.robots[edge.dst_id]
            p.drawLine(self._to_screen(ra.x, ra.y), self._to_screen(rb.x, rb.y))

        # Trails & goal lines
        for idx, (rid, r) in enumerate(sim.robots.items()):
            col = QColor(PALETTE[idx % len(PALETTE)])
            if len(r.trail) >= 2:
                col_t = QColor(col)
                col_t.setAlpha(170)
                p.setPen(QPen(col_t, 1.8))
                poly = QPolygonF([self._to_screen(tx, ty) for tx, ty in r.trail])
                p.drawPolyline(poly)
            if r.goal_xy is not None and r.mode != RobotMode.RETURNED:
                col_g = QColor(col)
                col_g.setAlpha(110)
                p.setPen(QPen(col_g, 1.1, Qt.DashLine))
                p.drawLine(self._to_screen(r.x, r.y), self._to_screen(r.goal_xy[0], r.goal_xy[1]))

        # Frontier candidates (orange diamonds)
        f_items = (
            [(self.selected_robot_id, sim.frontiers_by_robot.get(self.selected_robot_id, []))]
            if self.selected_robot_id in sim.frontiers_by_robot
            else list(sim.frontiers_by_robot.items())
        )
        p.setPen(QPen(QColor("#f39c12"), 1.0))
        p.setBrush(QBrush(QColor(243, 156, 18, 180)))
        for _, cands in f_items:
            for c in cands:
                pt = self._to_screen(c.x, c.y)
                d = 4.2
                diamond = QPolygonF(
                    [
                        QPointF(pt.x(), pt.y() - d),
                        QPointF(pt.x() + d, pt.y()),
                        QPointF(pt.x(), pt.y() + d),
                        QPointF(pt.x() - d, pt.y()),
                    ]
                )
                p.drawPolygon(diamond)

        # Start / Base marker (yellow star/square)
        bp = self._to_screen(*tmap.portal_xy)
        p.setPen(QPen(QColor("#111"), 1.2))
        p.setBrush(QBrush(QColor("#f1c40f")))
        p.drawRect(QRectF(bp.x() - 6, bp.y() - 6, 12, 12))

        # Robots
        for idx, (rid, r) in enumerate(sim.robots.items()):
            col = QColor(PALETTE[idx % len(PALETTE)])
            pt = self._to_screen(r.x, r.y)
            rad = 7.5 if rid == self.selected_robot_id else 5.8
            pen_col = QColor("#ffffff") if rid == self.selected_robot_id else QColor("#0d1117")
            pen_w = 2.4 if rid == self.selected_robot_id else 1.2
            if r.mode == RobotMode.REPORTING:
                pen_col = QColor("#f1c40f")
                pen_w = 2.0
            elif r.mode == RobotMode.RETURNED:
                col.setAlpha(130)
            p.setPen(QPen(pen_col, pen_w))
            p.setBrush(QBrush(col))
            p.drawEllipse(pt, rad, rad)
            p.setPen(QColor("#e6edf3"))
            tag = "H" if r.is_returned else ("R" if r.is_reporting else "")
            p.drawText(QPointF(pt.x() + 7, pt.y() - 6), f"{rid}{tag}")


class SparklineWidget(QWidget):
    """Tiny oscilloscope sparkline showing mean SNN firing rate over time."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.samples: list[float] = []
        self.setMinimumHeight(80)

    def push(self, value: float) -> None:
        self.samples.append(float(value))
        if len(self.samples) > 120:
            self.samples.pop(0)
        self.update()

    def clear(self) -> None:
        self.samples.clear()
        self.update()

    def paintEvent(self, _event) -> None:  # type: ignore[override]
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#181e26"))
        p.setPen(QColor("#8b949e"))
        p.drawText(8, 16, "Mean SNN Firing Rate (0..1)")
        if len(self.samples) < 2:
            return
        w, h = self.width() - 16, self.height() - 28
        pts = [
            QPointF(8 + i * (w / max(1, len(self.samples) - 1)), 22 + (1.0 - min(1.0, v)) * h)
            for i, v in enumerate(self.samples)
        ]
        p.setPen(QPen(QColor("#9b59b6"), 1.8))
        p.drawPolyline(QPolygonF(pts))


class ExploreViewer(QMainWindow):
    """Interactive PyQt5 dashboard for the simplified cooperative exploration simulation."""

    def __init__(
        self,
        checkpoint_path: str | Path = "checkpoints/explore_snn_ppo.pt",
        num_robots: int = 6,
        seed: int = 5000,
    ) -> None:
        super().__init__()
        self.setWindowTitle("NeuroMesh — Emergent Cooperative Exploration Viewer")
        self.resize(1240, 740)
        self.setStyleSheet(DARK_STYLESHEET)

        self.ckpt_path = Path(checkpoint_path)
        self.snn = NeuroMeshSNNCell()
        self.ckpt_loaded = False
        if self.ckpt_path.exists():
            self.snn.load_state_dict(torch.load(self.ckpt_path, map_location="cpu", weights_only=True))
            self.ckpt_loaded = True
        self.snn.eval()

        self.greedy = GreedyNearestFrontierPolicy()
        self.rand_pol = RandomFrontierPolicy(seed=seed)
        self.u1 = torch.empty((0, self.snn.hidden_dim))
        self.u2 = torch.empty((0, self.snn.hidden_dim))
        self.paused = False
        self.seed = int(seed)
        self.mean_fr = 0.0
        self.sim: ExploreSimBackend | None = None

        self._build_ui(num_robots)
        self._reset_sim()

        self.timer = QTimer(self)
        self.timer.setInterval(80)
        self.timer.timeout.connect(self._on_tick)
        self.timer.start()

    def _build_ui(self, num_robots: int) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        layout = QHBoxLayout(central)

        side = QWidget()
        side.setFixedWidth(290)
        sl = QVBoxLayout(side)

        ctrl_box = QGroupBox("Simulation Controls")
        cl = QVBoxLayout(ctrl_box)
        self.cmb_map = QComboBox()
        self.cmb_map.addItems(["Procedural", "Momaia Tunnel", "Branching Mine"])
        self.cmb_policy = QComboBox()
        self.cmb_policy.addItems(["SNN (PPO)", "Greedy Nearest", "Random Frontier"])
        self.spn_n = QSpinBox()
        self.spn_n.setRange(1, 20)
        self.spn_n.setValue(num_robots)
        self.chk_map_share = QCheckBox("Map Share (1-hop)")
        self.chk_map_share.setChecked(True)
        self.chk_peer_intent = QCheckBox("Peer Goal Intent")
        self.chk_peer_intent.setChecked(True)
        self.btn_pause = QPushButton("Pause")
        self.btn_reset = QPushButton("Reset / New Seed")
        self.btn_pause.clicked.connect(self._toggle_pause)
        self.btn_reset.clicked.connect(self._reset_new_seed)

        for lbl, w in [
            ("Map:", self.cmb_map),
            ("Policy:", self.cmb_policy),
            ("Robots (N):", self.spn_n),
        ]:
            row = QHBoxLayout()
            row.addWidget(QLabel(lbl))
            row.addWidget(w)
            cl.addLayout(row)
        cl.addWidget(self.chk_map_share)
        cl.addWidget(self.chk_peer_intent)
        cl.addWidget(self.btn_pause)
        cl.addWidget(self.btn_reset)
        sl.addWidget(ctrl_box)

        kpi_box = QGroupBox("Emergence & KPIs")
        kl = QVBoxLayout(kpi_box)
        self.lbl_cov = QLabel("Coverage: 0.0%")
        self.lbl_modes = QLabel("Exp: 0 | Rep: 0 | Home: 0")
        self.lbl_rejoin = QLabel("Retreat→Rejoin: 0")
        self.lbl_ov = QLabel("Overlap: 0.00 | Conflict: 0.00")
        self.lbl_disp = QLabel("Dispersion: 0.0 m | Links: 0")
        self.lbl_time = QLabel("Time: 0.0 s")
        self.lbl_ckpt = QLabel(
            f"SNN ckpt: {'LOADED' if self.ckpt_loaded else 'untrained init'}"
        )
        self.lbl_sel = QLabel("Selected: Union View (click robot)")
        for l in (
            self.lbl_cov, self.lbl_modes, self.lbl_rejoin, self.lbl_ov,
            self.lbl_disp, self.lbl_time, self.lbl_ckpt, self.lbl_sel,
        ):
            kl.addWidget(l)
        sl.addWidget(kpi_box)

        self.spark = SparklineWidget()
        sl.addWidget(self.spark)
        sl.addStretch(1)

        self.canvas = ExploreCanvas()
        self.canvas.on_select_robot = self._on_select_robot

        layout.addWidget(side)
        layout.addWidget(self.canvas, stretch=1)

    def _on_select_robot(self, rid: str | None) -> None:
        self.lbl_sel.setText(
            f"Selected: {rid} belief view" if rid else "Selected: Union View (click robot)"
        )

    def _toggle_pause(self) -> None:
        self.paused = not self.paused
        self.btn_pause.setText("Resume" if self.paused else "Pause")

    def _reset_new_seed(self) -> None:
        self.seed += 1
        self._reset_sim()

    def _reset_sim(self) -> None:
        m_choice = self.cmb_map.currentText()
        n = int(self.spn_n.value())
        ms = self.chk_map_share.isChecked()
        pi = self.chk_peer_intent.isChecked()
        if m_choice == "Momaia Tunnel":
            self.sim = ExploreSimBackend.from_yaml(
                ROOT / "configs" / "momaia_tunnel.yaml", num_robots=n, seed=self.seed,
                map_share=ms, use_peer_intent=pi,
            )
        elif m_choice == "Branching Mine":
            self.sim = ExploreSimBackend.from_yaml(
                ROOT / "configs" / "branching_mine.yaml", num_robots=n, seed=self.seed,
                map_share=ms, use_peer_intent=pi,
            )
        else:
            self.sim = ExploreSimBackend.from_procedural(
                num_robots=n, seed=self.seed, map_share=ms, use_peer_intent=pi,
            )
        self.u1, self.u2 = self.snn.init_membranes(n)
        self.rand_pol = RandomFrontierPolicy(seed=self.seed)
        self.canvas.sim = self.sim
        self.canvas.selected_robot_id = None
        self.spark.clear()
        self._refresh_labels()
        self.canvas.update()

    def step_once(self) -> None:
        sim = self.sim
        if sim is None or sim.is_done():
            return
        sim.map_share = self.chk_map_share.isChecked()
        sim.use_peer_intent = self.chk_peer_intent.isChecked()
        pol = self.cmb_policy.currentText()
        dt_dec = sim.decision_interval_s

        if pol == "SNN (PPO)":
            node_ids, x_np, ei_np, ea_np, ff_np, fm_np = build_local_graph_np(
                sim.robots, sim.mesh, sim.frontiers_by_robot, sim.arena_scale_m,
                sim.r_comm_m, sim.max_speed_mps, MAX_FRONTIERS, sim.use_peer_intent,
            )
            with torch.no_grad():
                emb, self.u1, self.u2, fr, _ = self.snn(
                    torch.from_numpy(x_np), torch.from_numpy(ei_np), torch.from_numpy(ea_np),
                    self.u1, self.u2, torch.tensor(dt_dec, dtype=torch.float32),
                )
                logits = self.snn.score_frontiers(
                    emb, torch.from_numpy(ff_np), torch.from_numpy(fm_np)
                )
            self.mean_fr = float(fr.mean().item())
            self.spark.push(self.mean_fr)
            actions = {
                rid: int(logits[i].argmax().item())
                for i, rid in enumerate(node_ids)
                if fm_np[i].any() and sim.robots[rid].mode != RobotMode.RETURNED
            }
        elif pol == "Greedy Nearest":
            actions = self.greedy.select_actions(sim.frontiers_by_robot)
            self.mean_fr = 0.0
        else:
            actions = self.rand_pol.select_actions(sim.frontiers_by_robot)
            self.mean_fr = 0.0

        sim.apply_frontier_actions(actions)
        sim.step_physics(dt_dec)

    def _on_tick(self) -> None:
        if not self.paused:
            self.step_once()
        self._refresh_labels()
        self.canvas.update()

    def _refresh_labels(self) -> None:
        sim = self.sim
        if sim is None:
            return
        m = sim.summary_metrics(self.mean_fr)
        n_exp = sum(1 for r in sim.robots.values() if r.is_exploring)
        n_rep = sum(1 for r in sim.robots.values() if r.is_reporting)
        n_hom = sum(1 for r in sim.robots.values() if r.is_returned)
        self.lbl_cov.setText(f"Coverage: {m['team_coverage'] * 100:.1f}%")
        self.lbl_modes.setText(f"Exp: {n_exp} | Rep: {n_rep} | Home: {n_hom}")
        self.lbl_rejoin.setText(f"Retreat→Rejoin: {m['retreat_rejoin_count']}")
        self.lbl_ov.setText(
            f"Overlap: {m['trajectory_overlap']:.2f} | Conflict: {m['frontier_conflict_rate']:.2f}"
        )
        self.lbl_disp.setText(
            f"Dispersion: {m['mean_pairwise_dist_m']:.1f} m | Links: {len(sim.mesh.edges)}"
        )
        self.lbl_time.setText(f"Time: {sim.time_s:.1f} / {sim.horizon_s:.0f} s")


def main() -> None:
    p = argparse.ArgumentParser(description="Live PyQt5 viewer for cooperative exploration.")
    p.add_argument("--checkpoint", type=str, default="checkpoints/explore_snn_ppo.pt")
    p.add_argument("--num-robots", type=int, default=6)
    p.add_argument("--seed", type=int, default=5000)
    args = p.parse_args()
    app = QApplication(sys.argv)
    win = ExploreViewer(checkpoint_path=args.checkpoint, num_robots=args.num_robots, seed=args.seed)
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
