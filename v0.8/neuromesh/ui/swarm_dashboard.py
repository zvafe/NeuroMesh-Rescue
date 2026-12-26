"""Main PyQt5 Master Dashboard integrating Pane 1 (Canvas), Pane 2 (Controls), Pane 3 (X-Ray)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QComboBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QPushButton,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from neuromesh.baselines.aodv_greedy import AODVGreedyBaseline
from neuromesh.baselines.dense_gnn import DenseGNNBaseline
from neuromesh.baselines.gru_gnn import GRUGNNBaseline
from neuromesh.baselines.te_anthocnet import TEAntHocNetBaseline
from neuromesh.core.mesh_plasticity import MeshNetwork, PlasticityConfig
from neuromesh.core.neuromodulator import PortalNeuromodulator
from neuromesh.core.snn_cell import (
    ROLE_ORDER,
    NeuroMeshSNNCell,
    build_local_graph_tensors,
)
from neuromesh.core.types import FaultType, PacketType, RobotHealthState, RobotRole
from neuromesh.sim.decentralized_executor import DecentralizedExecutor
from neuromesh.sim.sim_backend import SimBackend
from neuromesh.ui.master_canvas import MasterCanvasWidget
from neuromesh.ui.robot_inspector import RobotInspectorWidget
from neuromesh.ui.theme import DARK_STYLESHEET

ROOT = Path(__file__).resolve().parent.parent.parent
LAYOUT_MAP = {
    "Momaia Tunnel": ROOT / "configs" / "momaia_tunnel.yaml",
    "Branching Mine": ROOT / "configs" / "branching_mine.yaml",
}


class SwarmDashboard(QMainWindow):
    """3-pane interactive Master Dashboard & Robot Zoom X-Ray UI (100% decentralized)."""

    def __init__(
        self,
        map_yaml: str | Path | None = None,
        num_robots: int = 20,
        seed: int = 9001,
        checkpoint_path: str | Path | None = None,
    ) -> None:
        super().__init__()
        self.setWindowTitle("NeuroMesh-Rescue v0.8 — Decentralized Spiking Swarm X-Ray Dashboard")
        self.resize(1520, 860)
        self.setStyleSheet(DARK_STYLESHEET)

        self.map_yaml = Path(map_yaml) if map_yaml is not None else LAYOUT_MAP["Momaia Tunnel"]
        self.num_robots = int(num_robots)
        self.seed = int(seed)
        self.speed_mult = 1.0
        self.paused = False
        self.policy_name = "NeuroMesh"
        self.mean_firing_rate = 0.0

        # Load SNN, Dense-GNN, and GRU-GINE models for all 6 policy dropdown options
        self.snn = NeuroMeshSNNCell()
        default_ckpt = ROOT / "checkpoints" / "neuromesh_snn_ppo.pt"
        if not default_ckpt.exists():
            default_ckpt = ROOT / "checkpoints" / "neuromesh_snn_bc.pt"
        ckpt_to_load = Path(checkpoint_path) if checkpoint_path else default_ckpt
        self.checkpoint_loaded = False
        if ckpt_to_load.exists():
            self.snn.load_state_dict(
                torch.load(ckpt_to_load, map_location="cpu", weights_only=True)
            )
            self.checkpoint_loaded = True
        self.snn.eval()

        self.dense_gnn = DenseGNNBaseline()
        dense_ckpt = ROOT / "checkpoints" / "dense_gnn_bc.pt"
        if dense_ckpt.exists():
            self.dense_gnn.load_state_dict(torch.load(dense_ckpt, map_location="cpu", weights_only=True))
        self.dense_gnn.eval()

        self.gru_gine = GRUGNNBaseline()
        gru_ckpt = ROOT / "checkpoints" / "gru_gine_bc.pt"
        if gru_ckpt.exists():
            self.gru_gine.load_state_dict(torch.load(gru_ckpt, map_location="cpu", weights_only=True))
        self.gru_gine.eval()

        self.executor = DecentralizedExecutor(seed=self.seed + 613)
        self._classical_runner = None

        self._prev_ids: list[str] = []
        self._u1_mem = torch.empty((0, self.snn.hidden_dim))
        self._u2_mem = torch.empty((0, self.snn.hidden_dim))
        self._h_mem = torch.empty((0, self.gru_gine.hidden_dim))

        self._build_ui()
        self._reset_simulation(self.map_yaml, self.seed)

        self.timer = QTimer(self)
        self.timer.setInterval(33)  # ~30 FPS
        self.timer.timeout.connect(self._on_tick)
        self.timer.start()

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        outer = QHBoxLayout(central)
        splitter = QSplitter(Qt.Horizontal)
        outer.addWidget(splitter)

        # ---- Pane 2 (Left, 20%): Operator Control & Task Queue ----
        left_panel = QWidget()
        left_l = QVBoxLayout(left_panel)
        left_l.setContentsMargins(4, 4, 4, 4)

        kpi_box = QGroupBox("Mission KPIs")
        kpi_l = QVBoxLayout(kpi_box)
        self.lbl_cas = QLabel("Exfiltrated: 0 / 0")
        self.lbl_cov = QLabel("Portal Coverage: 0.0%")
        self.lbl_health = QLabel("Alive: 0 | Relay: 0 | Dead: 0")
        self.lbl_conn = QLabel("Connectivity: 0% | S̄: 0.000")
        self.lbl_time = QLabel("Sim Time: 0.0 s")
        for lbl in (self.lbl_cas, self.lbl_cov, self.lbl_health, self.lbl_conn, self.lbl_time):
            kpi_l.addWidget(lbl)
        left_l.addWidget(kpi_box)

        queue_box = QGroupBox("Task Queue (Drag to Reorder)")
        q_l = QVBoxLayout(queue_box)
        self.task_list = QListWidget()
        self.task_list.setDragDropMode(QAbstractItemView.InternalMove)
        self.task_list.model().rowsMoved.connect(self._on_task_queue_reordered)
        q_l.addWidget(self.task_list)
        left_l.addWidget(queue_box)

        ctrl_box = QGroupBox("Controls")
        c_l = QVBoxLayout(ctrl_box)
        row_btn = QHBoxLayout()
        self.btn_play = QPushButton("Pause")
        self.btn_play.setCheckable(True)
        self.btn_play.clicked.connect(self._toggle_pause)
        self.btn_view = QPushButton("GT Overlay")
        self.btn_view.setCheckable(True)
        self.btn_view.clicked.connect(self.toggle_ground_truth)
        row_btn.addWidget(self.btn_play)
        row_btn.addWidget(self.btn_view)
        c_l.addLayout(row_btn)

        self.combo_layout = QComboBox()
        self.combo_layout.addItems(list(LAYOUT_MAP.keys()))
        self.combo_layout.currentTextChanged.connect(self._on_layout_changed)
        c_l.addWidget(QLabel("Layout:"))
        c_l.addWidget(self.combo_layout)

        self.combo_policy = QComboBox()
        self.combo_policy.addItems(
            ["NeuroMesh", "Fixed-Weight", "GRU-GINE", "T-E-AntHocNet", "AODV+Greedy", "Dense-GNN"]
        )
        self.combo_policy.currentTextChanged.connect(self._on_policy_changed)
        c_l.addWidget(QLabel("Policy:"))
        c_l.addWidget(self.combo_policy)

        self.spin_seed = QSpinBox()
        self.spin_seed.setRange(1, 99999)
        self.spin_seed.setValue(self.seed)
        c_l.addWidget(QLabel("Seed:"))
        c_l.addWidget(self.spin_seed)

        self.btn_reset = QPushButton("Reset Episode")
        self.btn_reset.clicked.connect(lambda: self._reset_simulation(self.map_yaml, self.spin_seed.value()))
        c_l.addWidget(self.btn_reset)
        left_l.addWidget(ctrl_box)

        fault_box = QGroupBox("Live Fault Injection")
        f_l = QVBoxLayout(fault_box)
        self.btn_kill = QPushButton("Kill Robot [Debris]")
        self.btn_kill.clicked.connect(lambda: self.inject_fault_on_selected("debris"))
        self.btn_flip = QPushButton("Flip Robot [Stuck Relay]")
        self.btn_flip.clicked.connect(lambda: self.inject_fault_on_selected("flip"))
        self.btn_heat = QPushButton("Spike Temp [+40°C]")
        self.btn_heat.clicked.connect(lambda: self.inject_fault_on_selected("heat"))
        for b in (self.btn_kill, self.btn_flip, self.btn_heat):
            f_l.addWidget(b)
        left_l.addWidget(fault_box)

        # ---- Pane 1 (Center, 60%): Master Tunnel Canvas ----
        self.canvas = MasterCanvasWidget()
        self.canvas.robot_selected.connect(self.select_robot)
        self.canvas.hotspot_requested.connect(self.inject_hotspot)

        # ---- Pane 3 (Right, 20%): Robot Zoom X-Ray Inspector ----
        self.inspector = RobotInspectorWidget()

        splitter.addWidget(left_panel)
        splitter.addWidget(self.canvas)
        splitter.addWidget(self.inspector)
        splitter.setSizes([280, 920, 320])

    def _init_classical_runner(self) -> None:
        if self.policy_name == "AODV+Greedy":
            self._classical_runner = AODVGreedyBaseline(self.sim, relay_reuse_enabled=True)
            self.mesh = self._classical_runner.mesh
        elif self.policy_name == "T-E-AntHocNet":
            self._classical_runner = TEAntHocNetBaseline(
                self.sim, relay_reuse_enabled=True, proactive_thermal_rotation=False
            )
            self.mesh = self._classical_runner.mesh
        else:
            self._classical_runner = None
            pcfg = PlasticityConfig.from_config(self.sim.config)
            pcfg.plasticity_enabled = self.policy_name != "Fixed-Weight"
            self.mesh = MeshNetwork(config=pcfg, portal_id=self.sim.portal_id)
        self.sim.mesh = self.mesh
        self.neuromod = PortalNeuromodulator(self.mesh, portal_id=self.sim.portal_id)

    def _reset_simulation(self, map_yaml: Path, seed: int) -> None:
        self.map_yaml = map_yaml
        self.seed = int(seed)
        self.sim = SimBackend.from_yaml(map_yaml, num_robots=self.num_robots, seed=self.seed)
        self.executor = DecentralizedExecutor(seed=self.seed + 613)
        self._init_classical_runner()
        self._prev_ids = []
        self._u1_mem = torch.empty((0, self.snn.hidden_dim))
        self._u2_mem = torch.empty((0, self.snn.hidden_dim))
        self._h_mem = torch.empty((0, self.gru_gine.hidden_dim))
        self.task_list.clear()
        self.canvas.autoRange()
        if "R01" in self.sim.robots:
            self.select_robot("R01")
        self._refresh_ui()

    def _toggle_pause(self, checked: bool) -> None:
        self.paused = bool(checked)
        self.btn_play.setText("Play" if checked else "Pause")

    def toggle_ground_truth(self, checked: bool) -> None:
        self.canvas.show_ground_truth = bool(checked)
        self.btn_view.setChecked(bool(checked))
        self._refresh_ui()

    def _on_layout_changed(self, name: str) -> None:
        if name in LAYOUT_MAP:
            self._reset_simulation(LAYOUT_MAP[name], self.spin_seed.value())

    def _on_policy_changed(self, name: str) -> None:
        self.policy_name = name
        self._reset_simulation(self.map_yaml, self.spin_seed.value())

    def select_robot(self, robot_id: str) -> None:
        self.canvas.selected_robot_id = robot_id
        self.inspector.select_robot(robot_id)
        self._refresh_ui()

    def inject_hotspot(self, x: float, y: float) -> None:
        task = self.neuromod.inject_explore_hotspot(x, y, self.sim.time_s, current=2.5)
        self._rebuild_task_list_widget()
        self.inspector.append_log(
            f"[{self.sim.time_s:.1f}s] Operator hotspot {task.task_id} @ ({x:.1f},{y:.1f})"
        )

    def _rebuild_task_list_widget(self) -> None:
        self.task_list.blockSignals(True)
        self.task_list.clear()
        for t in self.neuromod.get_task_queue():
            item = QListWidgetItem(
                f"{t.task_id} [{t.task_type.value[:6]}] I={t.operator_current + t.priority_bias:+.2f}"
            )
            item.setData(Qt.UserRole, t.task_id)
            self.task_list.addItem(item)
        self.task_list.blockSignals(False)

    def _on_task_queue_reordered(self) -> None:
        ordered = [
            self.task_list.item(i).data(Qt.UserRole)
            for i in range(self.task_list.count())
        ]
        self.neuromod.reorder_tasks(ordered, self.sim.time_s)
        self._rebuild_task_list_widget()
        self.inspector.append_log(f"[{self.sim.time_s:.1f}s] Reordered task queue ({len(ordered)} tasks)")

    def inject_fault_on_selected(self, mode: str) -> None:
        rid = self.inspector.selected_robot_id
        if not rid or rid not in self.sim.robots:
            return
        if mode == "debris":
            self.sim.inject_fault(rid, FaultType.DEBRIS_IMPACT)
            self.inspector.append_log(f"[{self.sim.time_s:.1f}s] Fault: {rid} DEAD [Debris]")
        elif mode == "flip":
            self.sim.inject_fault(rid, FaultType.RUBBLE_ROLLOVER)
            self.inspector.append_log(f"[{self.sim.time_s:.1f}s] Fault: {rid} IMMOBILIZED_RELAY")
        elif mode == "heat":
            self.sim.spike_temperature(rid, 40.0)
            self.inspector.append_log(f"[{self.sim.time_s:.1f}s] Fault: {rid} Temp +40°C")
        self._refresh_ui()

    def _on_tick(self) -> None:
        if not self.paused:
            self.step_simulation(dt=self.sim.default_dt_s)
        self._refresh_ui()

    def _on_casualty_ack(self, robot_id: str, cid: str) -> None:
        ctrl = self.sim.controllers.get(robot_id)
        if ctrl is not None:
            ctrl.mark_casualty_exfiltrated(cid)

    def step_simulation(self, dt: float = 0.1) -> None:
        sim = self.sim
        if self._classical_runner is not None:
            self._classical_runner.step(dt=dt, enable_random_faults=True)
            self.neuromod.sync_from_portal_casualties(sim.portal_casualties, sim.time_s)
            self.mean_firing_rate = 0.0
            return

        new_faults = sim.step(dt=dt, enable_random_faults=True)
        if new_faults:
            self.executor.register_fault_events(new_faults, sim)
        self.mesh.update_topology_and_heartbeats(sim.get_active_edges(), sim.robots, sim.time_s, dt)

        # Emit local map patches & rate-limited casualty reports (2.0s ACK cooldown)
        for rid, robot in sim.robots.items():
            if robot.is_portal or robot.health == RobotHealthState.DEAD:
                continue
            patch = sim.get_local_occupancy_patch(rid)
            if patch is not None and len(patch) > 0:
                self.mesh.enqueue_packet(
                    self.mesh.new_packet(
                        PacketType.MAP_PATCH, rid, sim.portal_id, sim.time_s, ttl=16, payload={"patch": patch}
                    )
                )
            ctrl = sim.controllers[rid]
            for cid in list(ctrl.unexfiltrated_ids):
                if not self.mesh.can_emit_casualty_report(rid, cid, sim.time_s):
                    continue
                sighting = ctrl.local_casualties.get(cid)
                if sighting is not None:
                    self.mesh.mark_casualty_report_emitted(rid, cid, sim.time_s)
                    self.mesh.enqueue_packet(
                        self.mesh.new_packet(
                            PacketType.CASUALTY_REPORT,
                            rid,
                            sim.portal_id,
                            sim.time_s,
                            ttl=16,
                            payload={"sighting": sighting},
                        )
                    )

        self.mesh.route_packets(
            sim.robots,
            portal_belief_merge_cb=sim.portal_belief_map.merge_patch,
            portal_casualty_cb=sim.record_portal_casualty,
            casualty_ack_cb=self._on_casualty_ack,
        )
        self.mesh.update_stigmergic_weights(sim.robots, dt)
        self.neuromod.sync_from_portal_casualties(sim.portal_casualties, sim.time_s)

        # Run selected decentralized policy graph inference
        node_ids, x, edge_index, edge_attr = build_local_graph_tensors(
            sim.robots,
            self.mesh,
            sim.tunnel_map.width_m,
            sim.tunnel_map.height_m,
            sim.r_comm_m,
            sim.hazard_field.ambient_temp_c,
            sim.hazard_field.temp_lethal_c,
            controllers=sim.controllers,
        )

        firing_rates_map = None
        snn_for_tasks = None
        with torch.no_grad():
            if self.policy_name == "Dense-GNN":
                logits = self.dense_gnn(x, edge_index, edge_attr)
                self.mean_firing_rate = 0.0
            elif self.policy_name == "GRU-GINE":
                h_in = torch.zeros((len(node_ids), self.gru_gine.hidden_dim))
                prev_map = {rid: i for i, rid in enumerate(self._prev_ids)}
                for i, rid in enumerate(node_ids):
                    if rid in prev_map:
                        h_in[i] = self._h_mem[prev_map[rid]]
                logits, h_out = self.gru_gine(
                    x, edge_index, edge_attr, h_in, torch.tensor(dt, dtype=torch.float32)
                )
                self._prev_ids = node_ids
                self._h_mem = h_out
                self.mean_firing_rate = 0.0
            else:
                # NeuroMesh or Fixed-Weight
                u1_in = torch.zeros((len(node_ids), self.snn.hidden_dim))
                u2_in = torch.zeros((len(node_ids), self.snn.hidden_dim))
                prev_map = {rid: i for i, rid in enumerate(self._prev_ids)}
                for i, rid in enumerate(node_ids):
                    if rid in prev_map:
                        u1_in[i] = self._u1_mem[prev_map[rid]]
                        u2_in[i] = self._u2_mem[prev_map[rid]]
                traces = self.snn.forward_with_traces(
                    x, edge_index, edge_attr, u1_in, u2_in, torch.tensor(dt, dtype=torch.float32)
                )
                logits = traces["logits"]
                self._prev_ids = node_ids
                self._u1_mem = traces["u1_out"]
                self._u2_mem = traces["u2_out"]
                self.mean_firing_rate = float(traces["fr_total"].mean().item())
                firing_rates_map = {rid: traces["fr_l2"][i] for i, rid in enumerate(node_ids)}
                snn_for_tasks = self.snn

                sel_id = self.inspector.selected_robot_id
                if sel_id in node_ids:
                    idx = node_ids.index(sel_id)
                    self.inspector.push_neural_sample(
                        u1_mean=float(traces["u1_out"][idx].mean().item()),
                        u2_mean=float(traces["u2_out"][idx].mean().item()),
                        spikes=traces["s2_trace"][-1, idx].numpy(),
                        logits=logits[idx].numpy(),
                        s1_trace=traces["s1_trace"][:, idx].numpy(),
                        s2_trace=traces["s2_trace"][:, idx].numpy(),
                        u1_vec=traces["u1_out"][idx].numpy(),
                        u2_vec=traces["u2_out"][idx].numpy(),
                    )

        pred_roles = {
            rid: ROLE_ORDER[int(logits[idx].argmax().item())]
            for idx, rid in enumerate(node_ids)
            if sim.robots[rid].is_mobile
        }
        self.executor.apply_roles(
            sim,
            self.mesh,
            pred_roles,
            snn_model=snn_for_tasks,
            firing_rates=firing_rates_map,
        )

    def _refresh_ui(self) -> None:
        counts = self.sim.health_counts()
        total_cas = len(self.sim.ground_truth_casualties)
        exfil_cas = len(self.sim.portal_casualties)
        conn = len(self.mesh.get_connected_component(self.sim.portal_id)) - 1
        alive_total = max(1, counts[RobotHealthState.ALIVE] + counts[RobotHealthState.IMMOBILIZED_RELAY])

        self.lbl_cas.setText(f"Exfiltrated: {exfil_cas} / {total_cas}")
        self.lbl_cov.setText(f"Portal Coverage: {self.sim.portal_map_coverage() * 100:.1f}%")
        self.lbl_health.setText(
            f"Alive: {counts[RobotHealthState.ALIVE]} | "
            f"Relay: {counts[RobotHealthState.IMMOBILIZED_RELAY]} | "
            f"Dead: {counts[RobotHealthState.DEAD]}"
        )
        self.lbl_conn.setText(
            f"Connectivity: {100.0 * conn / alive_total:.0f}% | S̄: {self.mean_firing_rate:.3f}"
        )
        self.lbl_time.setText(f"Sim Time: {self.sim.time_s:.1f} s")

        self.canvas.update_scene(
            self.sim,
            self.mesh,
            self.neuromod.get_task_queue(),
            list(self.mesh.recent_pulses),
        )
        self.inspector.update_view(self.sim, self.mesh)


def main() -> None:
    parser = argparse.ArgumentParser(description="NeuroMesh-Rescue v0.8 Interactive Swarm Dashboard")
    parser.add_argument("--map", default=str(LAYOUT_MAP["Momaia Tunnel"]))
    parser.add_argument("--robots", type=int, default=20)
    parser.add_argument("--seed", type=int, default=9001)
    parser.add_argument("--checkpoint", default=None)
    args = parser.parse_args()

    app = QApplication(sys.argv)
    win = SwarmDashboard(
        map_yaml=args.map,
        num_robots=args.robots,
        seed=args.seed,
        checkpoint_path=args.checkpoint,
    )
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
