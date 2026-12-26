"""Pane 1: Master Tunnel & Collective Neural Mesh PyQtGraph Canvas."""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtGui import QColor, QFont, QMouseEvent
from PyQt5.QtWidgets import QGraphicsRectItem

from neuromesh.core.mesh_plasticity import ActivePulse, MeshNetwork
from neuromesh.core.types import RobotHealthState, Task
from neuromesh.sim.sim_backend import SimBackend
from neuromesh.ui.theme import (
    BG_DARK,
    COLOR_PORTAL,
    pulse_color_hex,
    robot_color_hex,
)


class MasterCanvasWidget(pg.PlotWidget):
    """Zoomable 2D tunnel canvas showing Portal Belief / GT, charging dock, SoC rings, and pulses."""

    robot_selected = pyqtSignal(str)
    hotspot_requested = pyqtSignal(float, float)

    def __init__(self, parent=None) -> None:
        super().__init__(parent=parent)
        self.setBackground(BG_DARK)
        self.setAspectLocked(True)
        self.showGrid(x=True, y=True, alpha=0.15)
        self.setLabel("bottom", "X (m)")
        self.setLabel("left", "Y (m)")
        self.setTitle("Master Tunnel & Collective Neural Mesh", color="#e6eaf2", size="11pt")

        self.show_ground_truth = False
        self.selected_robot_id: str | None = None
        self._last_sim: SimBackend | None = None

        # Occupancy image layer
        self.occ_img = pg.ImageItem()
        self.occ_img.setZValue(0)
        self.addItem(self.occ_img)

        # Thermal heatmap overlay (shown in GT mode)
        self.heat_img = pg.ImageItem()
        self.heat_img.setZValue(1)
        self.heat_img.setOpacity(0.45)
        self.addItem(self.heat_img)

        # Portal Charging Dock rectangle (always shown)
        self.dock_rect = QGraphicsRectItem()
        self.dock_rect.setPen(pg.mkPen("#00e5ff", width=1.6, style=Qt.DashLine))
        self.dock_rect.setBrush(pg.mkBrush(0, 229, 255, 22))
        self.dock_rect.setZValue(1.5)
        self.addItem(self.dock_rect)

        # Rubble zone markers
        self.rubble_scatter = pg.ScatterPlotItem(zValue=2)
        self.addItem(self.rubble_scatter)

        # Synaptic edge layers (grouped by weight bucket for fast rendering)
        self.edge_thin = pg.PlotDataItem(pen=pg.mkPen("#3e5166", width=1.0), connect="pairs")
        self.edge_mid = pg.PlotDataItem(pen=pg.mkPen("#00b0ff", width=2.2), connect="pairs")
        self.edge_thick = pg.PlotDataItem(pen=pg.mkPen("#00e676", width=3.8), connect="pairs")
        for item in (self.edge_thin, self.edge_mid, self.edge_thick):
            item.setZValue(3)
            self.addItem(item)

        # Animated spike pulses
        self.pulse_scatter = pg.ScatterPlotItem(size=8)
        self.pulse_scatter.setZValue(5)
        self.addItem(self.pulse_scatter)

        # Casualties & operator hotspots
        self.cas_gt_scatter = pg.ScatterPlotItem(size=12, symbol="star")
        self.cas_gt_scatter.setZValue(4)
        self.addItem(self.cas_gt_scatter)

        self.cas_portal_scatter = pg.ScatterPlotItem(size=13, symbol="t")
        self.cas_portal_scatter.setZValue(6)
        self.addItem(self.cas_portal_scatter)

        self.hotspot_scatter = pg.ScatterPlotItem(size=16, symbol="crosshair")
        self.hotspot_scatter.setZValue(7)
        self.addItem(self.hotspot_scatter)

        # Robot SoC indicator rings (drawn just behind robot dots)
        self.soc_ring_scatter = pg.ScatterPlotItem(brush=None)
        self.soc_ring_scatter.setZValue(7.5)
        self.addItem(self.soc_ring_scatter)

        # Robot neurons
        self.robot_scatter = pg.ScatterPlotItem(size=16)
        self.robot_scatter.setZValue(8)
        self.addItem(self.robot_scatter)

        # Highlight ring around selected robot
        self.sel_ring = pg.ScatterPlotItem(size=28, pen=pg.mkPen("#ffffff", width=2.0), brush=None)
        self.sel_ring.setZValue(9)
        self.addItem(self.sel_ring)

        # Text labels cache
        self._label_items: dict[str, pg.TextItem] = {}

        # Precompute colormaps
        self._occ_lut = np.array(
            [
                [18, 22, 30, 255],   # -1 unknown
                [42, 52, 68, 255],   # 0 free
                [120, 130, 148, 255],  # 1 wall
            ],
            dtype=np.uint8,
        )
        self._heat_lut = pg.colormap.get("inferno").getLookupTable(0.0, 1.0, 256)

    def _build_occupancy_rgba(self, grid: np.ndarray) -> np.ndarray:
        """Map int8 belief grid (-1, 0, 1) to (W, H, 4) RGBA for PyQtGraph."""
        idx = np.clip(grid.astype(np.int32) + 1, 0, 2)
        rgba = self._occ_lut[idx]
        return np.transpose(rgba, (1, 0, 2))

    @staticmethod
    def _soc_ring_color(soc: float, is_charging: bool) -> str:
        if is_charging:
            return "#00e5ff"
        if soc <= 0.25:
            return "#ff1744"
        if soc <= 0.50:
            return "#ffab00"
        return "#00e676"

    def update_scene(
        self,
        sim: SimBackend,
        mesh: MeshNetwork,
        tasks: list[Task],
        pulses: list[ActivePulse],
    ) -> None:
        self._last_sim = sim
        tmap = sim.tunnel_map

        # 1. Occupancy layer: Portal Belief (default) vs Ground Truth
        if self.show_ground_truth:
            gt_grid = tmap.occupancy.astype(np.int8)
            rgba = self._build_occupancy_rgba(gt_grid)
        else:
            rgba = self._build_occupancy_rgba(sim.portal_belief_map.grid)

        self.occ_img.setImage(rgba, autoLevels=False)
        self.occ_img.setRect(0.0, 0.0, tmap.width_m, tmap.height_m)

        # Portal Charging Dock zone rectangle
        sb = tmap.spawn_box
        self.dock_rect.setRect(
            float(sb["x_min"]),
            float(sb["y_min"]),
            float(sb["x_max"]) - float(sb["x_min"]),
            float(sb["y_max"]) - float(sb["y_min"]),
        )

        # 2. Thermal heatmap & rubble (visible only in GT Debug Overlay mode)
        if self.show_ground_truth:
            t_grid = sim.hazard_field.temperature_grid(tmap, sim.time_s)
            norm_t = np.clip(
                (t_grid - sim.hazard_field.ambient_temp_c)
                / max(sim.hazard_field.core_temp_max_c - sim.hazard_field.ambient_temp_c, 1e-6),
                0.0,
                1.0,
            )
            self.heat_img.setImage(
                np.transpose(norm_t), autoLevels=False, levels=(0.0, 1.0), lut=self._heat_lut
            )
            self.heat_img.setRect(0.0, 0.0, tmap.width_m, tmap.height_m)
            self.heat_img.show()

            rz_spots = [
                {
                    "pos": (z.x, z.y),
                    "size": 14,
                    "symbol": "d",
                    "brush": pg.mkBrush(180, 120, 60, 140),
                    "pen": pg.mkPen("#ff9100", width=1),
                }
                for z in sim.hazard_field.rubble_zones
            ]
            self.rubble_scatter.setData(rz_spots)

            gt_cas = [
                {
                    "pos": (c.x, c.y),
                    "brush": pg.mkBrush("#ff4081" if not c.exfiltrated else "#00e676"),
                    "pen": pg.mkPen("#ffffff", width=0.7),
                }
                for c in sim.ground_truth_casualties.values()
            ]
            self.cas_gt_scatter.setData(gt_cas)
        else:
            self.heat_img.hide()
            self.rubble_scatter.setData([])
            self.cas_gt_scatter.setData([])

        # 3. Portal-confirmed casualties (always shown)
        p_cas = [
            {
                "pos": (s.x, s.y),
                "brush": pg.mkBrush("#00e676"),
                "pen": pg.mkPen("#003319", width=1.0),
            }
            for s in sim.portal_casualties.values()
        ]
        self.cas_portal_scatter.setData(p_cas)

        # 4. Operator hotspots
        hs_spots = [
            {
                "pos": (t.x, t.y),
                "brush": pg.mkBrush(0, 229, 255, 160),
                "pen": pg.mkPen(COLOR_PORTAL, width=2.0),
            }
            for t in tasks
            if t.task_type.value == "OPERATOR_HOTSPOT"
        ]
        self.hotspot_scatter.setData(hs_spots)

        # 5. Synaptic mesh edges (thickness scaled by stigmergic weight w_ij)
        thin_x, thin_y = [], []
        mid_x, mid_y = [], []
        thick_x, thick_y = [], []
        live_nodes: set[str] = {sim.portal_id}
        theta_dead = mesh.config.theta_dead
        for edge in mesh.edges.values():
            ra = sim.robots.get(edge.src_id)
            rb = sim.robots.get(edge.dst_id)
            if ra is None or rb is None:
                continue
            if edge.liveness >= theta_dead:
                live_nodes.add(edge.src_id)
                live_nodes.add(edge.dst_id)
            if edge.weight >= 1.6:
                thick_x.extend((ra.x, rb.x))
                thick_y.extend((ra.y, rb.y))
            elif edge.weight >= 1.1:
                mid_x.extend((ra.x, rb.x))
                mid_y.extend((ra.y, rb.y))
            else:
                thin_x.extend((ra.x, rb.x))
                thin_y.extend((ra.y, rb.y))

        self.edge_thin.setData(thin_x, thin_y)
        self.edge_mid.setData(mid_x, mid_y)
        self.edge_thick.setData(thick_x, thick_y)

        # 6. Animated spike pulses hopping along active edges
        pulse_spots = []
        now = sim.time_s
        for p in pulses[-60:]:
            ra = sim.robots.get(p.src_id)
            rb = sim.robots.get(p.dst_id)
            if ra is None or rb is None:
                continue
            frac = float(np.clip((now - p.timestamp_s) * 2.5 + 0.5, 0.15, 0.9))
            px = ra.x + (rb.x - ra.x) * frac
            py = ra.y + (rb.y - ra.y) * frac
            pulse_spots.append(
                {
                    "pos": (px, py),
                    "brush": pg.mkBrush(pulse_color_hex(p.packet_type)),
                    "pen": None,
                }
            )
        self.pulse_scatter.setData(pulse_spots)

        # 7. Robots / Neurons + SoC rings
        # In Belief-only mode, hide dead/timed-out robots once heartbeat liveness expires (< theta_dead).
        rob_spots = []
        ring_spots = []
        sel_pos = []
        active_ids: set[str] = set()
        for rid, r in sim.robots.items():
            is_expired_dead = (
                not r.is_portal
                and r.health == RobotHealthState.DEAD
                and rid not in live_nodes
            )
            if not self.show_ground_truth and is_expired_dead:
                lbl = self._label_items.get(rid)
                if lbl is not None:
                    lbl.setVisible(False)
                continue

            col = QColor(robot_color_hex(r.health, r.role, r.distress_rate, r.is_portal))
            col.setAlpha(110 if (r.health == RobotHealthState.DEAD and not r.is_portal) else 255)
            symbol = "s" if r.is_portal else "o"
            size = 18 if r.is_portal else 14
            rob_spots.append(
                {
                    "pos": (r.x, r.y),
                    "brush": pg.mkBrush(col),
                    "pen": pg.mkPen("#0b0d12", width=1.2),
                    "symbol": symbol,
                    "size": size,
                }
            )
            if not r.is_portal and r.health != RobotHealthState.DEAD:
                ring_col = self._soc_ring_color(float(r.soc), bool(r.is_charging))
                ring_w = 2.6 if r.is_charging else 1.8
                ring_spots.append(
                    {
                        "pos": (r.x, r.y),
                        "size": 21,
                        "pen": pg.mkPen(ring_col, width=ring_w),
                        "brush": None,
                    }
                )
            if rid == self.selected_robot_id:
                sel_pos.append({"pos": (r.x, r.y)})
            active_ids.add(rid)

            lbl = self._label_items.get(rid)
            if lbl is None:
                lbl = pg.TextItem(
                    text="N0" if r.is_portal else rid,
                    color="#d0d8e8",
                    anchor=(0.5, 1.3),
                )
                lbl.setFont(QFont("DejaVu Sans", 7))
                lbl.setZValue(10)
                self.addItem(lbl)
                self._label_items[rid] = lbl
            lbl.setPos(r.x, r.y)
            lbl.setVisible(True)

        for rid in list(self._label_items.keys()):
            if rid not in active_ids:
                self._label_items[rid].setVisible(False)

        self.soc_ring_scatter.setData(ring_spots)
        self.robot_scatter.setData(rob_spots)
        self.sel_ring.setData(sel_pos)

    def mousePressEvent(self, ev: QMouseEvent) -> None:
        if self._last_sim is not None:
            vb = self.plotItem.vb
            pos = vb.mapSceneToView(ev.pos())
            wx, wy = float(pos.x()), float(pos.y())
            if ev.button() == Qt.RightButton or (
                ev.button() == Qt.LeftButton and (ev.modifiers() & Qt.ShiftModifier)
            ):
                self.hotspot_requested.emit(wx, wy)
                ev.accept()
                return
            if ev.button() == Qt.LeftButton:
                best_rid = None
                best_d = 4.0
                for rid, r in self._last_sim.robots.items():
                    d = float(np.hypot(r.x - wx, r.y - wy))
                    if d < best_d:
                        best_d = d
                        best_rid = rid
                if best_rid is not None:
                    self.selected_robot_id = best_rid
                    self.robot_selected.emit(best_rid)
                    ev.accept()
                    return
        super().mousePressEvent(ev)
