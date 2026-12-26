"""CUDA-accelerated decentralized SNN swarm engine for FIMM 1:10 Gazebo demo.

Hardware acceleration:
  - RTX 5060 Ti (CUDA):
      * Batched NeuroMeshSNNCell (CT-LIF spiking GINE) inference on GPU
      * Custom Triton GPU kernel (`triton_raycast_fast`) for N x 36 LiDAR rays
      * Vectorized GPU raymarch for N x N 1-hop through-wall RF propagation
      * CUDA FP16 Tensor-Core transitive multi-hop belief-map OR-merging (scales to N=100+)
  - AMD Ryzen 5 7600X (multi-core CPU):
      * ThreadPoolExecutor parallel decentralized frontier extraction & optimistic A*
        strictly on each robot's own LocalBeliefMap (zero OracleTeacher).
"""

from __future__ import annotations

import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from gazebo_demo.fimm_map import FIMMFloorplan
from neuromesh.core.mesh_plasticity import BASE_ANCHOR_ID, MeshConfig, MeshNetwork
from neuromesh.core.snn_cell import (
    EDGE_FEAT_DIM,
    FRONTIER_FEAT_DIM,
    MAX_FRONTIERS,
    NODE_FEAT_DIM,
    NeuroMeshSNNCell,
    build_local_graph_np,
)
from neuromesh.core.types import FrontierCandidate, RobotMode, RobotState
from neuromesh.sim.gpu_kernels import triton_raycast_fast
from neuromesh.sim.local_controller import LocalController


@dataclass(slots=True)
class RFLinkInfo:
    """Detailed 1-hop RF link metadata for Gazebo 3D visualization."""

    src_id: str
    dst_id: str
    src_xy: tuple[float, float]
    dst_xy: tuple[float, float]
    dist_m: float
    walls_crossed: int
    is_through_wall: bool
    signal_strength: float  # in (0, 1]
    hop_rank: int
    info_active: bool = False  # True when spikes/beliefs flowed across this link this step


@dataclass(slots=True)
class HelpPingEvent:
    """Visual & telemetry record of a retreating robot pinging a peer and rejoining to help."""

    helper_id: str
    peer_id: str
    helper_xy: tuple[float, float]
    peer_xy: tuple[float, float]
    created_t: float


@dataclass
class SwarmMetrics:
    sim_time_s: float = 0.0
    num_robots: int = 0
    team_coverage: float = 0.0
    base_synced_coverage: float = 0.0
    n_los_links: int = 0
    n_through_wall_links: int = 0
    max_hop_to_base: int = 0
    peak_hop_observed: int = 0
    num_components: int = 0
    n_exploring: int = 0
    n_relay: int = 0
    n_reporting: int = 0
    n_returned: int = 0
    retreat_rejoin_count: int = 0
    mean_firing_rate: float = 0.0
    gpu_step_ms: float = 0.0
    total_step_ms: float = 0.0
    total_messages_relayed: int = 0


class GPUSwarmEngine:
    """Decentralized SNN exploration + GPU through-wall RF mesh engine for 3..100 robots."""

    def __init__(
        self,
        floorplan: FIMMFloorplan,
        num_robots: int = 12,
        checkpoint_path: str | Path = "checkpoints/explore_snn_v03_hybrid.pt",
        seed: int = 42,
        r_comm_m: float = 4.2,
        fov_range_m: float = 2.6,
        fov_deg: float = 220.0,
        num_rays: int = 36,
        max_speed_mps: float = 0.65,
        through_wall_rf: bool = True,
        interior_wall_penalty_m: float = 1.35,
        exterior_wall_penalty_m: float = 2.80,
        map_share: bool = True,
        use_peer_intent: bool = True,
        enable_relays: bool = True,
        device: str | None = None,
    ) -> None:
        self.fp = floorplan
        self.tmap = floorplan.tunnel_map
        self.num_robots = int(max(1, min(100, num_robots)))
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)

        self.r_comm_m = float(r_comm_m)
        self.fov_range_m = float(fov_range_m)
        self.fov_deg = float(fov_deg)
        self.num_rays = int(num_rays)
        self.max_speed_mps = float(max_speed_mps)
        self.through_wall_rf = bool(through_wall_rf)
        self.interior_wall_penalty_m = float(interior_wall_penalty_m)
        self.exterior_wall_penalty_m = float(exterior_wall_penalty_m)
        self.map_share = bool(map_share)
        self.use_peer_intent = bool(use_peer_intent)
        self.enable_relays = bool(enable_relays)

        self.device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.use_cuda = self.device.type == "cuda"

        # Load trained NeuroMesh SNN onto GPU
        self.snn = NeuroMeshSNNCell(hidden_dim=64).to(self.device)
        ckpt = Path(checkpoint_path)
        if not ckpt.exists():
            # Fallback to workspace root relative path
            root = Path(__file__).resolve().parent.parent
            ckpt = root / checkpoint_path
        if ckpt.exists():
            state = torch.load(ckpt, map_location=self.device, weights_only=True)
            self.snn.load_state_dict(state)
        self.snn.eval()

        # Persistent CT-LIF membranes (detached, never reset mid-run!)
        self.u1, self.u2 = self.snn.init_membranes(self.num_robots, device=self.device)
        self.last_firing_rates = np.zeros(self.num_robots, dtype=np.float32)

        # GPU map tensors: [1, H, W] for Triton raycast & RF through-wall raymarch
        self.H = self.tmap.height_cells
        self.W = self.tmap.width_cells
        self.HW = self.H * self.W
        self.res = self.tmap.resolution_m
        self.inv_res = 1.0 / self.res
        self.arena_scale_m = float(math.hypot(self.tmap.width_m, self.tmap.height_m))

        self.occ_gpu = torch.from_numpy(self.tmap.occupancy).to(self.device, dtype=torch.uint8).unsqueeze(0).contiguous()
        self.wall_type_gpu = torch.from_numpy(self.fp.wall_type).to(self.device, dtype=torch.uint8).contiguous()

        # Per-robot GPU belief tensors: [1, N, H, W] uint8
        self.bel_free_gpu = torch.zeros((1, self.num_robots, self.H, self.W), dtype=torch.uint8, device=self.device)
        self.bel_wall_gpu = torch.zeros((1, self.num_robots, self.H, self.W), dtype=torch.uint8, device=self.device)
        self.union_free_gpu = torch.zeros((self.H, self.W), dtype=torch.uint8, device=self.device)
        self.base_free_gpu = torch.zeros((self.H, self.W), dtype=torch.uint8, device=self.device)

        # Raycast angle table on GPU
        half_fov = 0.5 * math.radians(self.fov_deg)
        self.rel_angles_gpu = torch.linspace(-half_fov, half_fov, self.num_rays, dtype=torch.float32, device=self.device)
        self.init_360_angles_gpu = torch.linspace(-math.pi, math.pi, 48, dtype=torch.float32, device=self.device)
        self.ray_step = 0.65 * self.res
        self.ray_steps = int(math.ceil(self.fov_range_m / self.ray_step)) + 1

        # RF raymarch sample alphas [1, 1, S]
        self.rf_samples = 48
        self.rf_alphas = torch.linspace(0.02, 0.98, self.rf_samples, dtype=torch.float32, device=self.device).view(1, 1, -1)

        # Multi-core CPU worker pool for parallel frontier extraction & optimistic A*
        n_workers = min(max(2, os.cpu_count() or 6), 12)
        self._pool = ThreadPoolExecutor(max_workers=n_workers)

        # Robot states, decentralized LocalControllers, and RF mesh
        self.mesh = MeshNetwork(config=MeshConfig(tau_hb_s=1.5, theta_dead=0.25))
        self.robots: dict[str, RobotState] = {}
        self.robot_ids: list[str] = []
        self.controllers: dict[str, LocalController] = {}
        self.frontiers_by_robot: dict[str, list[FrontierCandidate]] = {}
        self.active_rf_links: list[RFLinkInfo] = []
        self.active_help_pings: list[HelpPingEvent] = []
        self._assist_targets: dict[str, tuple[float, float]] = {}
        self._home_slots: dict[str, tuple[float, float]] = {}
        self._last_belief_sync_ver: dict[str, int] = {}

        self.time_s = 0.0
        self.decision_timer_s = 0.0
        self.decision_interval_s = 0.35
        self.waypoint_reach_m = 0.28
        self.home_reach_m = 0.90
        self.peak_hop_observed = 0
        self.metrics = SwarmMetrics(num_robots=self.num_robots)
        self._last_pos_check: dict[str, tuple[float, float, float]] = {}

        # Cached CPU grids for ROS2/Gazebo visualization
        self.union_free_np = np.zeros((self.H, self.W), dtype=np.uint8)
        self.base_free_np = np.zeros((self.H, self.W), dtype=np.uint8)

        self._init_robots()
        self._gpu_raycast(full_360=True)
        self._update_rf_mesh_and_sharing(dt=0.1)
        self._sync_beliefs_to_cpu()
        self._refresh_frontiers_parallel()
        self.run_snn_decision(dt=self.decision_interval_s)

    def _init_robots(self) -> None:
        """Spawn N robots neatly in concentric rings / free cells near BASE_N0 lobby."""
        px, py = self.tmap.portal_xy
        # Collect candidate free cells sorted by distance to BASE_N0
        free_ys, free_xs = np.where(self.tmap.inflated_occupancy == 0)
        wx = (free_xs + 0.5) * self.res
        wy = (free_ys + 0.5) * self.res
        d2 = (wx - px) ** 2 + (wy - py) ** 2
        order = np.argsort(d2)

        min_sep = 0.24 if self.num_robots <= 30 else 0.19
        chosen: list[tuple[float, float]] = []
        for idx in order:
            cx, cy = float(wx[idx]), float(wy[idx])
            if math.hypot(cx - px, cy - py) < 0.34:
                continue  # keep BASE_N0 beacon clear
            if all(math.hypot(cx - ox, cy - oy) >= min_sep for ox, oy in chosen):
                chosen.append((cx, cy))
                if len(chosen) >= self.num_robots:
                    break

        # Fallback if lobby was tight for 100 robots
        while len(chosen) < self.num_robots:
            ang = 2.0 * math.pi * len(chosen) / max(1, self.num_robots)
            r = 0.45 + 0.15 * (len(chosen) // 16)
            gx, gy = self.tmap.world_to_grid(px + r * math.cos(ang), py + r * math.sin(ang))
            fgx, fgy = self.tmap.nearest_free_grid(gx, gy, inflated=False)
            chosen.append(self.tmap.grid_to_world(fgx, fgy))

        for i in range(self.num_robots):
            rid = f"khepera_{i + 1}"
            sx, sy = chosen[i]
            theta = math.atan2(sy - py, sx - px)
            self.robot_ids.append(rid)
            self._home_slots[rid] = (sx, sy)
            self.robots[rid] = RobotState(
                robot_id=rid,
                node_idx=i,
                x=sx,
                y=sy,
                theta=theta,
                start_x=sx,
                start_y=sy,
                mode=RobotMode.EXPLORING,
            )
            self.controllers[rid] = LocalController(
                robot_id=rid,
                tunnel_map=self.tmap,
                fov_range_m=self.fov_range_m,
                fov_deg=self.fov_deg,
                num_rays=self.num_rays,
            )
            self._last_belief_sync_ver[rid] = -1

    def get_spawn_poses(self) -> list[tuple[str, float, float, float]]:
        return [(rid, self.robots[rid].x, self.robots[rid].y, self.robots[rid].theta) for rid in self.robot_ids]

    def set_robot_pose_from_gazebo(self, rid: str, x: float, y: float, theta: float, vx: float, vy: float) -> None:
        """Update robot state from Gazebo physics odometry (used in `physics` mode)."""
        r = self.robots.get(rid)
        if r is not None:
            r.x = float(x)
            r.y = float(y)
            r.theta = float(theta)
            r.vx = float(vx)
            r.vy = float(vy)

    def _gpu_raycast(self, full_360: bool = False) -> None:
        """Run fused Triton GPU raycasting for all N robots simultaneously."""
        rx = torch.tensor([[self.robots[rid].x for rid in self.robot_ids]], dtype=torch.float32, device=self.device)
        ry = torch.tensor([[self.robots[rid].y for rid in self.robot_ids]], dtype=torch.float32, device=self.device)
        rth = torch.tensor([[self.robots[rid].theta for rid in self.robot_ids]], dtype=torch.float32, device=self.device)
        alive = torch.ones((1, self.num_robots), dtype=torch.bool, device=self.device)

        if self.use_cuda:
            angles = self.init_360_angles_gpu if full_360 else self.rel_angles_gpu
            triton_raycast_fast(
                self.occ_gpu,
                self.bel_free_gpu,
                self.bel_wall_gpu,
                rx,
                ry,
                rth,
                alive,
                angles,
                self.inv_res,
                self.ray_step,
                self.ray_steps,
            )
        else:
            # CPU fallback
            for idx, rid in enumerate(self.robot_ids):
                ctrl = self.controllers[rid]
                ctrl.update_sensors(self.robots[rid])
                g = ctrl.belief_map.grid
                self.bel_free_gpu[0, idx] = torch.from_numpy((g == 0).astype(np.uint8))
                self.bel_wall_gpu[0, idx] = torch.from_numpy((g == 1).astype(np.uint8))

    @torch.no_grad()
    def _update_rf_mesh_and_sharing(self, dt: float) -> None:
        """Compute N x N through-wall RF propagation & transitive belief sharing on GPU."""
        N = self.num_robots
        M = N + 1  # index N is BASE_N0
        px, py = self.tmap.portal_xy

        xs = [self.robots[rid].x for rid in self.robot_ids] + [px]
        ys = [self.robots[rid].y for rid in self.robot_ids] + [py]
        pos = torch.tensor(list(zip(xs, ys)), dtype=torch.float32, device=self.device)  # [M, 2]

        diff = pos.unsqueeze(1) - pos.unsqueeze(0)  # [M, M, 2]
        dist = torch.linalg.norm(diff, dim=-1)  # [M, M]

        # Parallel GPU raymarch along all M x M pairs across wall_type_gpu
        # Sample positions: [M, M, S]
        sx = pos[:, 0].view(M, 1, 1) + (pos[:, 0].view(1, M, 1) - pos[:, 0].view(M, 1, 1)) * self.rf_alphas
        sy = pos[:, 1].view(M, 1, 1) + (pos[:, 1].view(1, M, 1) - pos[:, 1].view(M, 1, 1)) * self.rf_alphas
        gx = torch.clamp((sx * self.inv_res).long(), 0, self.W - 1)
        gy = torch.clamp((sy * self.inv_res).long(), 0, self.H - 1)
        wt = self.wall_type_gpu[gy, gx]  # [M, M, S] uint8 (0=free, 1=ext, 2=int)

        # Count distinct wall crossings (transitions from free -> wall along the ray)
        is_wall = wt > 0
        prev_free = torch.cat(
            [torch.ones((M, M, 1), dtype=torch.bool, device=self.device), ~is_wall[:, :, :-1]],
            dim=-1,
        )
        entries = is_wall & prev_free
        int_crossings = (entries & (wt == 2)).sum(dim=-1).float()  # [M, M]
        ext_crossings = (entries & (wt == 1)).sum(dim=-1).float()  # [M, M]
        total_walls = (int_crossings + ext_crossings).to(torch.int32)

        if self.through_wall_rf:
            d_eff = (
                dist
                + self.interior_wall_penalty_m * int_crossings
                + self.exterior_wall_penalty_m * ext_crossings
            )
            adj = (d_eff <= self.r_comm_m) & (dist > 1e-5)
        else:
            d_eff = dist
            adj = (dist <= self.r_comm_m) & (total_walls == 0) & (dist > 1e-5)

        # Symmetrize & extract upper triangle on CPU
        adj = adj | adj.T
        iu, ju = torch.triu_indices(M, M, offset=1, device=self.device)
        active_mask = adj[iu, ju]
        a_i = iu[active_mask].cpu().numpy()
        a_j = ju[active_mask].cpu().numpy()
        a_dist = dist[iu[active_mask], ju[active_mask]].cpu().numpy()
        a_deff = d_eff[iu[active_mask], ju[active_mask]].cpu().numpy()
        a_walls = total_walls[iu[active_mask], ju[active_mask]].cpu().numpy()

        all_ids = self.robot_ids + [BASE_ANCHOR_ID]
        physical_edges: list[tuple[str, str, float]] = []
        edge_meta: dict[tuple[str, str], tuple[int, float]] = {}

        for i_idx, j_idx, dm, de, wc in zip(a_i, a_j, a_dist, a_deff, a_walls):
            id_a = all_ids[int(i_idx)]
            id_b = all_ids[int(j_idx)]
            physical_edges.append((id_a, id_b, float(dm)))
            key = (id_a, id_b) if id_a < id_b else (id_b, id_a)
            sig = float(max(0.08, 1.0 - de / max(self.r_comm_m, 1e-3)))
            edge_meta[key] = (int(wc), sig)

        self.mesh.update(physical_edges, self.robots, self.time_s, dt, base_id=BASE_ANCHOR_ID)

        # Build GPU reachability matrix [N, N] from connected components for O(1) GPU Tensor-Core belief share!
        reach_np = np.eye(N, dtype=np.float16 if self.use_cuda else np.float32)
        for comp in self.mesh.components:
            idxs = [self.robots[rid].node_idx for rid in comp if rid in self.robots]
            if len(idxs) > 1:
                ix = np.array(idxs, dtype=np.int64)
                reach_np[np.ix_(ix, ix)] = 1.0

        reach_base_np = np.array(
            [1.0 if self.robots[rid].is_connected_to_base else 0.0 for rid in self.robot_ids],
            dtype=np.float16 if self.use_cuda else np.float32,
        )

        # Update team union_free and base_synced_free on GPU
        bf_flat = self.bel_free_gpu[0].view(N, self.HW)  # [N, HW] uint8
        bw_flat = self.bel_wall_gpu[0].view(N, self.HW)

        self.union_free_gpu |= bf_flat.any(dim=0).view(self.H, self.W)

        rb_t = torch.from_numpy(reach_base_np).to(self.device)
        if rb_t.any():
            base_mask = rb_t > 0.5
            self.base_free_gpu |= bf_flat[base_mask].any(dim=0).view(self.H, self.W)

        # Transitive multi-hop belief map OR-sharing on CUDA Tensor Cores!
        if self.map_share and len(physical_edges) > 0:
            reach_t = torch.from_numpy(reach_np).to(self.device)  # [N, N]
            dtype_mm = torch.float16 if self.use_cuda else torch.float32
            shared_f = (reach_t @ bf_flat.to(dtype_mm)) > 0.5
            shared_w = (reach_t @ bw_flat.to(dtype_mm)) > 0.5
            self.bel_free_gpu[0] = shared_f.view(N, self.H, self.W).to(torch.uint8)
            self.bel_wall_gpu[0] = shared_w.view(N, self.H, self.W).to(torch.uint8)
            self.mesh.total_messages_relayed += len(physical_edges)

        # Update robot local_coverage & retreat-or-link-and-help check
        free_counts = self.bel_free_gpu[0].view(N, self.HW).sum(dim=1).cpu().numpy()
        total_free = max(1, self.tmap.total_free_cells)
        for i, rid in enumerate(self.robot_ids):
            r = self.robots[rid]
            r.local_coverage = float(min(1.0, free_counts[i] / total_free))

        # Build detailed RFLinkInfo list for Gazebo 3D visualization
        links: list[RFLinkInfo] = []
        n_los = 0
        n_tw = 0
        for key, edge in self.mesh.edges.items():
            wc, sig = edge_meta.get(key, (0, edge.liveness))
            is_tw = wc > 0
            if is_tw:
                n_tw += 1
            else:
                n_los += 1
            s_xy = (px, py) if edge.src_id == BASE_ANCHOR_ID else (self.robots[edge.src_id].x, self.robots[edge.src_id].y)
            d_xy = (px, py) if edge.dst_id == BASE_ANCHOR_ID else (self.robots[edge.dst_id].x, self.robots[edge.dst_id].y)
            # Info pulse active if either endpoint has high firing rate or active map share
            fr_s = 0.5 if edge.src_id == BASE_ANCHOR_ID else float(self.last_firing_rates[self.robots[edge.src_id].node_idx])
            fr_d = 0.5 if edge.dst_id == BASE_ANCHOR_ID else float(self.last_firing_rates[self.robots[edge.dst_id].node_idx])
            links.append(
                RFLinkInfo(
                    src_id=edge.src_id,
                    dst_id=edge.dst_id,
                    src_xy=s_xy,
                    dst_xy=d_xy,
                    dist_m=edge.distance_m,
                    walls_crossed=wc,
                    is_through_wall=is_tw,
                    signal_strength=sig,
                    hop_rank=edge.hop_rank,
                    info_active=(fr_s > 0.22 or fr_d > 0.22),
                )
            )
        self.active_rf_links = links
        self.peak_hop_observed = max(self.peak_hop_observed, self.mesh.max_hop_to_base)

        self.union_free_np = self.union_free_gpu.cpu().numpy()
        self.base_free_np = self.base_free_gpu.cpu().numpy()
        self.metrics.n_los_links = n_los
        self.metrics.n_through_wall_links = n_tw
        self.metrics.max_hop_to_base = self.mesh.max_hop_to_base
        self.metrics.peak_hop_observed = self.peak_hop_observed
        self.metrics.num_components = len(self.mesh.components)
        self.metrics.team_coverage = float(self.union_free_np.sum() / total_free)
        self.metrics.base_synced_coverage = float(self.base_free_np.sum() / total_free)
        self.metrics.total_messages_relayed = self.mesh.total_messages_relayed

    def _sync_beliefs_to_cpu(self) -> None:
        """Copy GPU belief grids into each robot's LocalBeliefMap (single batched D2H transfer)."""
        bf_cpu = self.bel_free_gpu[0].cpu().numpy()  # [N, H, W] uint8
        bw_cpu = self.bel_wall_gpu[0].cpu().numpy()
        for i, rid in enumerate(self.robot_ids):
            bm = self.controllers[rid].belief_map
            # Encode: -1 unknown, 0 free, 1 wall
            grid = np.full((self.H, self.W), -1, dtype=np.int8)
            grid[bf_cpu[i] > 0] = 0
            grid[bw_cpu[i] > 0] = 1
            bm.grid = grid
            bm.known_free_count = int(bf_cpu[i].sum())
            bm.known_count = bm.known_free_count + int(bw_cpu[i].sum())
            bm.version += 1

    def _refresh_frontiers_parallel(self) -> None:
        """Extract frontiers strictly from each robot's own LocalBeliefMap (parallelized across CPU cores).

        When map_share=True, robots in the same connected component have identical belief grids,
        so we cluster once per component and select robot-centric frontiers in parallel!
        """
        comp_clusters: dict[int, Any] = {}
        if self.map_share:
            def _cluster_comp(cid: int, rep_rid: str) -> tuple[int, Any]:
                return cid, self.controllers[rep_rid].belief_map.extract_frontier_clusters(min_cluster_cells=3)

            c_futs = []
            for cid, members in enumerate(self.mesh.components):
                rep = next((m for m in members if m in self.controllers), None)
                if rep is not None:
                    c_futs.append(self._pool.submit(_cluster_comp, cid, rep))
            for fut in c_futs:
                cid, cl = fut.result()
                comp_clusters[cid] = cl

        # Expire old visual help-ping events (> 1.8 s)
        self.active_help_pings = [ev for ev in self.active_help_pings if (self.time_s - ev.created_t) <= 1.8]
        new_pings: list[HelpPingEvent] = []

        # Share blacklisted/visited corner slivers across connected components when map_share=True
        comp_blacklists: dict[int, set[tuple[int, int]]] = {}
        if self.map_share:
            for cid, members in enumerate(self.mesh.components):
                merged: set[tuple[int, int]] = set()
                for m in members:
                    if m in self.controllers:
                        merged |= self.controllers[m].unreachable_frontiers
                comp_blacklists[cid] = merged
                for m in members:
                    if m in self.controllers and merged:
                        self.controllers[m].unreachable_frontiers |= merged

        def _for_robot(rid: str) -> tuple[str, list[FrontierCandidate], HelpPingEvent | None]:
            r = self.robots[rid]
            ctrl = self.controllers[rid]

            cid = self.mesh.node_component.get(rid, -1)
            if self.map_share and cid in comp_clusters:
                clusters = comp_clusters[cid]
            else:
                clusters = ctrl.belief_map.extract_frontier_clusters(min_cluster_cells=3)

            bl = comp_blacklists.get(cid, ctrl.unreachable_frontiers) if self.map_share else ctrl.unreachable_frontiers
            cands = ctrl.belief_map.select_frontiers_from_clusters(
                clusters,
                r.x,
                r.y,
                max_candidates=MAX_FRONTIERS - (2 if self.enable_relays else 0),
                blacklisted_cells=bl,
            )
            # Once a robot's map is >=98.5% complete, ignore tiny wall-corner raycast slivers (<8 cells)
            if r.local_coverage >= 0.985:
                cands = [fc for fc in cands if fc.size >= 8]

            # Collect 1-hop neighbors & connected-component peers
            nbrs_1hop = [nid for nid in self.mesh.robot_neighbors(rid) if nid in self.robots]
            peer_goals: list[tuple[float, float]] = []
            peer_positions: list[tuple[float, float]] = []
            busy_peer: RobotState | None = None
            busy_peer_dist = 1e9

            if 0 <= cid < len(self.mesh.components):
                for pid in self.mesh.components[cid]:
                    if pid == rid or pid not in self.robots:
                        continue
                    pr = self.robots[pid]
                    peer_positions.append((pr.x, pr.y))
                    p_ctrl = self.controllers[pid]
                    if self.use_peer_intent and p_ctrl.goal_xy is not None:
                        peer_goals.append(p_ctrl.goal_xy)

            # Check 1-hop peers (LOS or through-wall) for anyone with real remaining frontiers
            for pid in nbrs_1hop:
                pr = self.robots[pid]
                if pr.mode == RobotMode.EXPLORING and pr.local_frontier_count > 0:
                    d_p = math.hypot(pr.x - r.x, pr.y - r.y)
                    if d_p < busy_peer_dist:
                        busy_peer_dist = d_p
                        busy_peer = pr

            for fc in cands:
                if peer_goals:
                    fc.min_peer_goal_dist_m = min(math.hypot(fc.x - gx, fc.y - gy) for gx, gy in peer_goals)
                if peer_positions:
                    fc.min_peer_pos_dist_m = min(math.hypot(fc.x - px, fc.y - py) for px, py in peer_positions)

            ping_ev: HelpPingEvent | None = None

            # =====================================================================
            # Retreat-to-Start & Ping-Peers-to-Help State Machine
            # =====================================================================
            if r.mode in (RobotMode.REPORTING, RobotMode.RETURNED):
                if len(cands) > 0:
                    # Belief sync from a peer revealed remaining frontiers -> rejoin and help!
                    r.mode = RobotMode.EXPLORING
                    self._assist_targets.pop(rid, None)
                    ref_peer = busy_peer or (self.robots[nbrs_1hop[0]] if nbrs_1hop else None)
                    if ref_peer is not None:
                        ping_ev = HelpPingEvent(
                            helper_id=rid,
                            peer_id=ref_peer.robot_id,
                            helper_xy=(r.x, r.y),
                            peer_xy=(ref_peer.x, ref_peer.y),
                            created_t=self.time_s,
                        )
                elif (not self.map_share) and busy_peer is not None and busy_peer.goal_xy is not None:
                    # When map_share=False: follow & assist the busy 1-hop peer directly!
                    r.mode = RobotMode.EXPLORING
                    self._assist_targets[rid] = busy_peer.goal_xy
                    ping_ev = HelpPingEvent(
                        helper_id=rid,
                        peer_id=busy_peer.robot_id,
                        helper_xy=(r.x, r.y),
                        peer_xy=(busy_peer.x, busy_peer.y),
                        created_t=self.time_s,
                    )
            elif r.mode == RobotMode.EXPLORING:
                if len(cands) > 0:
                    self._assist_targets.pop(rid, None)
                elif rid in self._assist_targets:
                    ax, ay = self._assist_targets[rid]
                    if math.hypot(r.x - ax, r.y - ay) < 0.85:
                        self._assist_targets.pop(rid, None)
                        r.mode = RobotMode.REPORTING
                else:
                    # No reachable frontiers left in local belief -> immediately retreat to BASE_N0!
                    r.mode = RobotMode.REPORTING

            r.local_frontier_count = len(cands)
            return rid, cands, ping_ev

        futures = [self._pool.submit(_for_robot, rid) for rid in self.robot_ids]
        for fut in futures:
            rid, cands, ping_ev = fut.result()
            self.frontiers_by_robot[rid] = cands
            if ping_ev is not None:
                new_pings.append(ping_ev)

        if new_pings:
            self.active_help_pings.extend(new_pings)
            self.metrics.retreat_rejoin_count += len(new_pings)

    @torch.no_grad()
    def run_snn_decision(self, dt: float) -> None:
        """Run batched NeuroMeshSNNCell on CUDA and assign frontier goals & optimistic A* paths."""
        node_ids, x_np, ei_np, ea_np, ff_np, fm_np = build_local_graph_np(
            self.robots,
            self.mesh,
            self.frontiers_by_robot,
            self.arena_scale_m,
            self.r_comm_m,
            self.max_speed_mps,
            MAX_FRONTIERS,
            self.use_peer_intent,
        )
        x_t = torch.from_numpy(x_np).to(self.device)
        ei_t = torch.from_numpy(ei_np).to(self.device)
        ea_t = torch.from_numpy(ea_np).to(self.device)
        ff_t = torch.from_numpy(ff_np).to(self.device)
        fm_t = torch.from_numpy(fm_np).to(self.device)
        dt_t = torch.tensor(dt, dtype=torch.float32, device=self.device)

        emb, self.u1, self.u2, fr, _ = self.snn(x_t, ei_t, ea_t, self.u1, self.u2, dt_t)
        self.u1 = self.u1.detach()
        self.u2 = self.u2.detach()
        logits = self.snn.score_frontiers(emb, ff_t, fm_t)

        logits_cpu = logits.cpu().numpy()
        fr_cpu = fr.mean(dim=-1).cpu().numpy()
        self.last_firing_rates = fr_cpu
        self.metrics.mean_firing_rate = float(fr_cpu.mean())

        # SNN-guided frontier assignment: when peer_intent is enabled, robots in the same
        # connected component avoid picking the exact same frontier if another valid SNN frontier exists.
        claimed_by_comp: dict[int, list[tuple[float, float]]] = {}
        chosen_targets: dict[str, tuple[float, float]] = {}
        for i, rid in enumerate(node_ids):
            r = self.robots[rid]
            if r.mode != RobotMode.EXPLORING:
                continue
            if rid in self._assist_targets and not self.frontiers_by_robot.get(rid):
                chosen_targets[rid] = self._assist_targets[rid]
                continue
            cands = self.frontiers_by_robot.get(rid, [])
            if not cands or not fm_np[i].any():
                continue
            order = np.argsort(-logits_cpu[i])
            cid = self.mesh.node_component.get(rid, -1)
            claimed = claimed_by_comp.setdefault(cid, [])
            picked_fc = None
            if self.use_peer_intent and claimed:
                for act in order:
                    act_i = int(act)
                    if act_i >= len(cands) or not fm_np[i, act_i]:
                        continue
                    fc = cands[act_i]
                    if all(math.hypot(fc.x - cx, fc.y - cy) > 0.75 for cx, cy in claimed):
                        picked_fc = fc
                        break
            if picked_fc is None:
                best_act = int(order[0])
                if 0 <= best_act < len(cands):
                    picked_fc = cands[best_act]
            if picked_fc is not None:
                chosen_targets[rid] = (picked_fc.x, picked_fc.y)
                claimed.append((picked_fc.x, picked_fc.y))

        def _plan_robot(i: int, rid: str) -> None:
            r = self.robots[rid]
            ctrl = self.controllers[rid]
            if r.mode == RobotMode.RETURNED:
                return
            if r.mode == RobotMode.REPORTING:
                home_xy = self._home_slots.get(rid, self.tmap.portal_xy)
                r.goal_xy = home_xy
                ctrl.set_goal((r.x, r.y), home_xy, is_home=True)
                return
            target = chosen_targets.get(rid)
            if target is not None:
                r.goal_xy = target
                ctrl.set_goal((r.x, r.y), target, is_home=False)

        futs = [self._pool.submit(_plan_robot, i, rid) for i, rid in enumerate(node_ids)]
        for fut in futs:
            fut.result()

    def compute_velocity_commands(self, dt: float = 0.05) -> dict[str, tuple[float, float]]:
        """Compute critically-damped differential-drive (linear_v, angular_w) with zero overshoot."""
        cmds: dict[str, tuple[float, float]] = {}

        pos_arr = np.array([[self.robots[rid].x, self.robots[rid].y] for rid in self.robot_ids], dtype=np.float32)
        repulse_r = 0.22

        for idx, rid in enumerate(self.robot_ids):
            r = self.robots[rid]
            ctrl = self.controllers[rid]
            if r.mode == RobotMode.RETURNED:
                cmds[rid] = (0.0, 0.0)
                continue

            home_xy = self._home_slots.get(rid, self.tmap.portal_xy)
            if r.mode == RobotMode.REPORTING and math.hypot(r.x - home_xy[0], r.y - home_xy[1]) <= 0.35:
                r.mode = RobotMode.RETURNED
                r.vx = 0.0
                r.vy = 0.0
                ctrl.path.clear()
                cmds[rid] = (0.0, 0.0)
                continue

            # Stuck check: if robot barely moved over 0.9s, blacklist current goal cell & replan
            prev = self._last_pos_check.get(rid)
            if prev is None:
                self._last_pos_check[rid] = (r.x, r.y, self.time_s)
            elif self.time_s - prev[2] >= 0.9:
                if math.hypot(r.x - prev[0], r.y - prev[1]) < 0.08:
                    if r.mode == RobotMode.EXPLORING and ctrl.goal_xy is not None:
                        gx, gy = self.tmap.world_to_grid(ctrl.goal_xy[0], ctrl.goal_xy[1])
                        ctrl.unreachable_frontiers.add((gx, gy))
                    ctrl.path.clear()
                self._last_pos_check[rid] = (r.x, r.y, self.time_s)

            # If exploring robot arrived right at its frontier goal, mark cell visited so occluded corner slivers clear
            if (
                r.mode == RobotMode.EXPLORING
                and ctrl.goal_xy is not None
                and math.hypot(r.x - ctrl.goal_xy[0], r.y - ctrl.goal_xy[1]) <= 0.40
            ):
                gx, gy = self.tmap.world_to_grid(ctrl.goal_xy[0], ctrl.goal_xy[1])
                ctrl.unreachable_frontiers.add((gx, gy))

            # Advance along optimistic A* waypoints
            while ctrl.path and math.hypot(ctrl.path[0][0] - r.x, ctrl.path[0][1] - r.y) <= self.waypoint_reach_m:
                ctrl.path.pop(0)

            target = ctrl.path[0] if ctrl.path else ctrl.goal_xy
            if target is None:
                cmds[rid] = (0.0, 0.0)
                continue

            dx = target[0] - r.x
            dy = target[1] - r.y
            dist = math.hypot(dx, dy)
            if dist < 1e-4:
                cmds[rid] = (0.0, 0.0)
                continue

            ux = dx / dist
            uy = dy / dist
            if self.num_robots > 1:
                deltas = pos_arr[idx] - pos_arr
                dists = np.linalg.norm(deltas, axis=1)
                close = (dists > 1e-4) & (dists < repulse_r)
                if np.any(close):
                    w = ((repulse_r - dists[close]) / repulse_r)[:, None]
                    rep = (deltas[close] / dists[close, None] * w).sum(axis=0)
                    ux += 0.65 * float(rep[0])
                    uy += 0.65 * float(rep[1])
                    norm = math.hypot(ux, uy)
                    if norm > 1e-4:
                        ux /= norm
                        uy /= norm

            desired_yaw = math.atan2(uy, ux)
            err = math.atan2(math.sin(desired_yaw - r.theta), math.cos(desired_yaw - r.theta))

            # Critically-damped angular rate: never overshoot target heading in a single step!
            max_w_step = abs(err) / max(dt, 0.05)
            w_cmd = float(np.clip(math.copysign(min(4.8, 3.8 * abs(err), max_w_step), err), -4.8, 4.8))
            align = max(0.0, math.cos(err))
            v_cmd = float(self.max_speed_mps * (0.20 + 0.80 * align) * min(1.0, dist / 0.18))
            if abs(err) > 1.25:
                v_cmd *= 0.10
            cmds[rid] = (v_cmd, w_cmd)
        return cmds

    def step_kinematic_motion(self, dt: float, cmds: dict[str, tuple[float, float]]) -> None:
        """Advance robot poses in `swarm` mode with fast wall-collision sliding."""
        for rid in self.robot_ids:
            r = self.robots[rid]
            ctrl = self.controllers[rid]
            v, w = cmds[rid]
            r.theta = math.atan2(math.sin(r.theta + w * dt), math.cos(r.theta + w * dt))
            nx = r.x + v * math.cos(r.theta) * dt
            ny = r.y + v * math.sin(r.theta) * dt

            if self.tmap.is_free(nx, ny, inflated=False):
                r.vx = (nx - r.x) / max(dt, 1e-4)
                r.vy = (ny - r.y) / max(dt, 1e-4)
                r.x = nx
                r.y = ny
            elif self.tmap.is_free(nx, r.y, inflated=False):
                r.vx = (nx - r.x) / max(dt, 1e-4)
                r.vy = 0.0
                r.x = nx
            elif self.tmap.is_free(r.x, ny, inflated=False):
                r.vx = 0.0
                r.vy = (ny - r.y) / max(dt, 1e-4)
                r.y = ny
            else:
                r.vx = 0.0
                r.vy = 0.0
                ctrl.path.clear()

    def tick(self, dt: float, kinematic_move: bool = True) -> dict[str, tuple[float, float]]:
        """Run one full control + GPU perception + through-wall RF + SNN tick."""
        t0 = time.perf_counter()
        self.time_s += dt
        self.decision_timer_s += dt

        # 1. Compute velocity commands (and move kinematically if in swarm mode)
        cmds = self.compute_velocity_commands(dt=dt)
        if kinematic_move:
            self.step_kinematic_motion(dt, cmds)

        # 2. GPU Triton raycasting + GPU Through-Wall RF + Tensor-Core belief sharing
        tg0 = time.perf_counter()
        self._gpu_raycast(full_360=False)
        self._update_rf_mesh_and_sharing(dt=dt)
        if self.use_cuda:
            torch.cuda.synchronize()
        gpu_ms = (time.perf_counter() - tg0) * 1000.0

        # 3. Decentralized SNN frontier decision at decision_interval_s
        if self.decision_timer_s >= self.decision_interval_s:
            dec_dt = self.decision_timer_s
            self.decision_timer_s = 0.0
            self._sync_beliefs_to_cpu()
            self._refresh_frontiers_parallel()
            tg1 = time.perf_counter()
            self.run_snn_decision(dt=dec_dt)
            if self.use_cuda:
                torch.cuda.synchronize()
            gpu_ms += (time.perf_counter() - tg1) * 1000.0

        # Update mode counts
        self.metrics.sim_time_s = self.time_s
        self.metrics.n_exploring = sum(1 for r in self.robots.values() if r.mode == RobotMode.EXPLORING)
        self.metrics.n_relay = sum(1 for r in self.robots.values() if r.mode == RobotMode.RELAY)
        self.metrics.n_reporting = sum(1 for r in self.robots.values() if r.mode == RobotMode.REPORTING)
        self.metrics.n_returned = sum(1 for r in self.robots.values() if r.mode == RobotMode.RETURNED)
        self.metrics.gpu_step_ms = gpu_ms
        self.metrics.total_step_ms = (time.perf_counter() - t0) * 1000.0
        return cmds

    def shutdown(self) -> None:
        self._pool.shutdown(wait=False)
