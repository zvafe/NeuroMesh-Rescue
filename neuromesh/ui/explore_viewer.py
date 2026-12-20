"""v0.2 Live PyQt5 viewer for multi-hop relay chains, bigger regular & organic maps, and emergent SNN cooperation."""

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

from neuromesh.core.mesh_plasticity import BASE_ANCHOR_ID
from neuromesh.core.snn_cell import MAX_FRONTIERS, NeuroMeshSNNCell, build_local_graph_np
from neuromesh.core.types import RobotMode
from neuromesh.sim.baselines import (
    GreedyNearestFrontierPolicy,
    GreedyWithRelayPolicy,
    RandomFrontierPolicy,
)
from neuromesh.sim.sim_backend import ExploreSimBackend
from neuromesh.ui.theme import DARK_STYLESHEET

ROOT = Path(__file__).resolve().parent.parent.parent
PALETTE = [
    "#2ecc71", "#3498db", "#e67e22", "#9b59b6", "#1abc9c",
    "#f1c40f", "#e74c3c", "#00d2ff", "#ff6b81", "#7bed9f",
]
HOP_COLORS = {
    0: "#7f8c8d",
    1: "#00d2ff",
    2: "#2ecc71",
    3: "#a55eea",
    4: "#ff6b81",
}
MAP_CHOICES = [
    "Auto Mix (Big)",
    "Rooms (Big)",
    "Corridors (Big)",
    "Pillars (Big)",
    "Cross Wings",
    "L-Shape",
    "Caverns (Organic)",
    "Organic Blobs",
    "Momaia Tunnel",
    "Branching Mine",
]


class ExploreCanvas(QWidget):
    """2D canvas rendering walls, belief map, hop-colored multi-hop links, relays, and trails."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.sim: ExploreSimBackend | None = None
        self.selected_robot_id: str | None = None
        self.on_select_robot = None
        self.setMinimumSize(840, 540)
        self._last_transform = (1.0, 0.0, 0.0)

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
        best_d = 4.0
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

        h, w = tmap.height_cells, tmap.width_cells
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        rgba[:, :] = (22, 27, 34, 255)

        belief = (
            sim.controllers[self.selected_robot_id].belief_map.grid
            if self.selected_robot_id in sim.controllers
            else sim.union_explored
        )
        rgba[belief == 0] = (38, 70, 62, 255)
        if self.selected_robot_id is None:
            # Tint cells synced all the way back to BASE_N0 slightly brighter teal!
            synced = (sim.base_synced_grid == 0) & (belief == 0)
            rgba[synced] = (46, 98, 86, 255)
        rgba[tmap.occupancy == 1] = (66, 76, 88, 255)
        rgba[belief == 1] = (145, 160, 178, 255)

        rgba_flip = np.ascontiguousarray(rgba[::-1, :, :])
        qimg = QImage(rgba_flip.data, w, h, w * 4, QImage.Format_RGBA8888)
        p.drawImage(QRectF(ox, oy, tmap.width_m * scale, tmap.height_m * scale), qimg)

        # Faint R_comm ring around BASE_N0
        bp = self._to_screen(*tmap.portal_xy)
        rc_px = sim.r_comm_m * scale
        p.setPen(QPen(QColor(241, 196, 15, 70), 1.2, Qt.DashLine))
        p.setBrush(Qt.NoBrush)
        p.drawEllipse(bp, rc_px, rc_px)

        # Multi-hop RF edges color-coded by hop rank
        px, py = tmap.portal_xy
        for edge in sim.mesh.edges.values():
            ax_xy = (px, py) if edge.src_id == BASE_ANCHOR_ID else (sim.robots[edge.src_id].x, sim.robots[edge.src_id].y)
            bx_xy = (px, py) if edge.dst_id == BASE_ANCHOR_ID else (sim.robots[edge.dst_id].x, sim.robots[edge.dst_id].y)
            col = QColor(HOP_COLORS.get(min(4, edge.hop_rank), "#ff6b81"))
            col.setAlpha(185)
            p.setPen(QPen(col, 1.9, Qt.SolidLine))
            p.drawLine(self._to_screen(*ax_xy), self._to_screen(*bx_xy))

        # Trails & goal lines
        for idx, (rid, r) in enumerate(sim.robots.items()):
            col = QColor(PALETTE[idx % len(PALETTE)])
            if len(r.trail) >= 2:
                ct = QColor(col)
                ct.setAlpha(155)
                p.setPen(QPen(ct, 1.6))
                p.drawPolyline(QPolygonF([self._to_screen(tx, ty) for tx, ty in r.trail]))
            if r.goal_xy is not None and r.mode != RobotMode.RETURNED:
                cg = QColor(col)
                cg.setAlpha(105)
                p.setPen(QPen(cg, 1.0, Qt.DashLine))
                p.drawLine(self._to_screen(r.x, r.y), self._to_screen(*r.goal_xy))

        # Candidate frontiers (orange diamonds) & relay bridge candidates (cyan triangles)
        f_items = (
            [(self.selected_robot_id, sim.frontiers_by_robot.get(self.selected_robot_id, []))]
            if self.selected_robot_id in sim.frontiers_by_robot
            else list(sim.frontiers_by_robot.items())
        )
        for _, cands in f_items:
            for c in cands:
                pt = self._to_screen(c.x, c.y)
                d = 4.5
                if c.is_relay:
                    p.setPen(QPen(QColor("#00d2ff"), 1.0))
                    p.setBrush(QBrush(QColor(0, 210, 255, 160)))
                    tri = QPolygonF([
                        QPointF(pt.x(), pt.y() - d),
                        QPointF(pt.x() + d, pt.y() + d * 0.7),
                        QPointF(pt.x() - d, pt.y() + d * 0.7),
                    ])
                    p.drawPolygon(tri)
                else:
                    p.setPen(QPen(QColor("#f39c12"), 0.9))
                    p.setBrush(QBrush(QColor(243, 156, 18, 175)))
                    dia = QPolygonF([
                        QPointF(pt.x(), pt.y() - d),
                        QPointF(pt.x() + d, pt.y()),
                        QPointF(pt.x(), pt.y() + d),
                        QPointF(pt.x() - d, pt.y()),
                    ])
                    p.drawPolygon(dia)

        # Base Anchor N0
        p.setPen(QPen(QColor("#111"), 1.3))
        p.setBrush(QBrush(QColor("#f1c40f")))
        p.drawRect(QRectF(bp.x() - 7, bp.y() - 7, 14, 14))
        p.setPen(QColor("#f1c40f"))
        p.drawText(QPointF(bp.x() - 10, bp.y() - 10), "N0")

        # Robots (with relay halo & hop tag)
        for idx, (rid, r) in enumerate(sim.robots.items()):
            col = QColor(PALETTE[idx % len(PALETTE)])
            pt = self._to_screen(r.x, r.y)
            rad = 7.6 if rid == self.selected_robot_id else 5.8
            if r.is_relay:
                p.setPen(QPen(QColor("#00d2ff"), 2.0))
                p.setBrush(Qt.NoBrush)
                p.drawEllipse(pt, rad + 4.0, rad + 4.0)
            if r.is_bridge_node:
                p.setPen(QPen(QColor("#f1c40f"), 1.5, Qt.DotLine))
                p.setBrush(Qt.NoBrush)
                p.drawEllipse(pt, rad + 7.0, rad + 7.0)
            pen_col = QColor("#ffffff") if rid == self.selected_robot_id else QColor("#0d1117")
            pen_w = 2.4 if rid == self.selected_robot_id else 1.2
            if r.mode == RobotMode.REPORTING:
                pen_col = QColor("#f1c40f")
                pen_w = 2.0
            elif r.mode == RobotMode.RETURNED:
                col.setAlpha(125)
            p.setPen(QPen(pen_col, pen_w))
            p.setBrush(QBrush(col))
            p.drawEllipse(pt, rad, rad)
            p.setPen(QColor("#e6edf3"))
            tag = "H" if r.is_returned else ("R" if r.is_reporting else ("L" if r.is_relay else ""))
            hop_s = f"h{r.hop_to_base}" if r.hop_to_base < 999 else "∅"
            p.drawText(QPointF(pt.x() + 7, pt.y() - 6), f"{rid}{tag} {hop_s}")


class SparklineWidget(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.samples: list[float] = []
        self.setMinimumHeight(76)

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
        w, h = self.width() - 16, self.height() - 26
        pts = [
            QPointF(8 + i * (w / max(1, len(self.samples) - 1)), 21 + (1.0 - min(1.0, v)) * h)
            for i, v in enumerate(self.samples)
        ]
        p.setPen(QPen(QColor("#9b59b6"), 1.8))
        p.drawPolyline(QPolygonF(pts))


class ExploreViewer(QMainWindow):
    def __init__(
        self,
        checkpoint_path: str | Path = "checkpoints/explore_snn_v02_ppo.pt",
        num_robots: int = 8,
        seed: int = 6000,
    ) -> None:
        super().__init__()
        self.setWindowTitle("NeuroMesh v0.2 — Multi-Hop Relay & Cooperative Exploration")
        self.resize(1320, 780)
        self.setStyleSheet(DARK_STYLESHEET)

        self.ckpt_path = Path(checkpoint_path)
        self.snn = NeuroMeshSNNCell()
        self.ckpt_loaded = False
        if self.ckpt_path.exists():
            sd = torch.load(self.ckpt_path, map_location="cpu", weights_only=True)
            if sd["encoder.0.weight"].shape[1] == self.snn.node_dim:
                self.snn.load_state_dict(sd)
                self.ckpt_loaded = True
        self.snn.eval()

        self.greedy = GreedyNearestFrontierPolicy()
        self.greedy_rel = GreedyWithRelayPolicy()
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
        side.setFixedWidth(305)
        sl = QVBoxLayout(side)

        ctrl_box = QGroupBox("Simulation Controls (v0.2)")
        cl = QVBoxLayout(ctrl_box)
        self.cmb_map = QComboBox()
        self.cmb_map.addItems(MAP_CHOICES)
        self.cmb_policy = QComboBox()
        self.cmb_policy.addItems(["SNN v0.2 (PPO)", "Greedy + Relay", "Greedy Nearest", "Random Frontier"])
        self.spn_n = QSpinBox()
        self.spn_n.setRange(1, 24)
        self.spn_n.setValue(num_robots)
        self.chk_map_share = QCheckBox("Multi-Hop Map Share")
        self.chk_map_share.setChecked(True)
        self.chk_peer_intent = QCheckBox("Peer Goal Intent")
        self.chk_peer_intent.setChecked(True)
        self.chk_relays = QCheckBox("Enable Relay Candidates")
        self.chk_relays.setChecked(True)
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
        cl.addWidget(self.chk_relays)
        cl.addWidget(self.btn_pause)
        cl.addWidget(self.btn_reset)
        sl.addWidget(ctrl_box)

        kpi_box = QGroupBox("Multi-Hop & Emergence KPIs")
        kl = QVBoxLayout(kpi_box)
        self.lbl_cov = QLabel("Coverage: 0.0% | Base-Synced: 0.0%")
        self.lbl_modes = QLabel("Exp: 0 | Rel: 0 | Rep: 0 | Home: 0")
        self.lbl_hops = QLabel("Max Hops: 0 | Msgs Relayed: 0")
        self.lbl_comps = QLabel("Components: 1 | Bridges: 0")
        self.lbl_rejoin = QLabel("Retreat→Rejoin: 0")
        self.lbl_ov = QLabel("Overlap: 0.00 | Conflict: 0.00")
        self.lbl_time = QLabel("Time: 0.0 s")
        self.lbl_ckpt = QLabel(f"SNN v0.2 ckpt: {'LOADED' if self.ckpt_loaded else 'untrained init'}")
        self.lbl_sel = QLabel("Selected: Union View (click robot)")
        for l in (
            self.lbl_cov, self.lbl_modes, self.lbl_hops, self.lbl_comps,
            self.lbl_rejoin, self.lbl_ov, self.lbl_time, self.lbl_ckpt, self.lbl_sel,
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
        er = self.chk_relays.isChecked()
        kind_map = {
            "Auto Mix (Big)": None,
            "Rooms (Big)": "rooms",
            "Corridors (Big)": "corridors",
            "Pillars (Big)": "pillars",
            "Cross Wings": "cross_wings",
            "L-Shape": "l_shape",
            "Caverns (Organic)": "caverns",
            "Organic Blobs": "organic_blobs",
        }
        if m_choice == "Momaia Tunnel":
            self.sim = ExploreSimBackend.from_yaml(
                ROOT / "configs" / "momaia_tunnel.yaml", num_robots=n, seed=self.seed,
                map_share=ms, use_peer_intent=pi, enable_relays=er,
            )
        elif m_choice == "Branching Mine":
            self.sim = ExploreSimBackend.from_yaml(
                ROOT / "configs" / "branching_mine.yaml", num_robots=n, seed=self.seed,
                map_share=ms, use_peer_intent=pi, enable_relays=er,
            )
        else:
            self.sim = ExploreSimBackend.from_procedural(
                num_robots=n, seed=self.seed, kind=kind_map[m_choice],
                width_m=84.0, height_m=60.0, r_comm_m=18.0,
                map_share=ms, use_peer_intent=pi, enable_relays=er,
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
        sim.enable_relays = self.chk_relays.isChecked()
        pol = self.cmb_policy.currentText()
        dt_dec = sim.decision_interval_s

        if pol == "SNN v0.2 (PPO)":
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
        elif pol == "Greedy + Relay":
            actions = self.greedy_rel.select_actions(sim.frontiers_by_robot)
            self.mean_fr = 0.0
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
        n_rel = sum(1 for r in sim.robots.values() if r.is_relay)
        n_rep = sum(1 for r in sim.robots.values() if r.is_reporting)
        n_hom = sum(1 for r in sim.robots.values() if r.is_returned)
        self.lbl_cov.setText(
            f"Cov: {m['team_coverage'] * 100:.1f}% | Base-Synced: {m['base_synced_coverage'] * 100:.1f}%"
        )
        self.lbl_modes.setText(f"Exp: {n_exp} | Rel: {n_rel} | Rep: {n_rep} | Home: {n_hom}")
        self.lbl_hops.setText(
            f"Max Hops: {sim.mesh.max_hop_to_base} (peak {m['max_hops_observed']}) | Msgs: {m['total_messages_relayed']}"
        )
        self.lbl_comps.setText(
            f"Components: {len(sim.mesh.components)} | Bridges: {len(sim.mesh.bridge_nodes)}"
        )
        self.lbl_rejoin.setText(f"Retreat→Rejoin: {m['retreat_rejoin_count']}")
        self.lbl_ov.setText(
            f"Overlap: {m['trajectory_overlap']:.2f} | Conflict: {m['frontier_conflict_rate']:.2f}"
        )
        self.lbl_time.setText(f"Time: {sim.time_s:.1f} / {sim.horizon_s:.0f} s")


def main() -> None:
    p = argparse.ArgumentParser(description="Live PyQt5 viewer for v0.2 multi-hop exploration.")
    p.add_argument("--checkpoint", type=str, default="checkpoints/explore_snn_v02_ppo.pt")
    p.add_argument("--num-robots", type=int, default=8)
    p.add_argument("--seed", type=int, default=6000)
    args = p.parse_args()
    app = QApplication(sys.argv)
    win = ExploreViewer(checkpoint_path=args.checkpoint, num_robots=args.num_robots, seed=args.seed)
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
