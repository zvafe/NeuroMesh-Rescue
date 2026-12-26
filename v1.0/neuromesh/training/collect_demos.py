"""Multi-seed privileged teacher rollout collector for Stage 1 BC and DAgger.

Fixes B-06(5):
  - Records (obs_t, label_t) strictly BEFORE stepping the simulation forward.
  - Activates route_packets (with cooldown + RF CASUALTY_ACK) and update_stigmergic_weights
    so edge.weight, liveness, and hop_dist features are non-trivial during Stage 1 training.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from neuromesh.core.mesh_plasticity import MeshNetwork, PlasticityConfig
from neuromesh.core.snn_cell import ROLE_ORDER, build_local_graph_tensors
from neuromesh.core.types import PacketType, RobotHealthState
from neuromesh.sim.oracle_teacher import OracleTeacher
from neuromesh.sim.sim_backend import SimBackend

ROLE_TO_IDX = {role: idx for idx, role in enumerate(ROLE_ORDER)}


@dataclass
class DemoStep:
    """Single simulation epoch snapshot with strictly local student tensors and teacher labels."""

    node_ids: list[str]
    x: torch.Tensor
    edge_index: torch.Tensor
    edge_attr: torch.Tensor
    labels: torch.Tensor          # [N] long (-100 ignore index for portal/immobilized)
    dt: float


def _emit_local_packets(sim: SimBackend, mesh: MeshNetwork) -> None:
    for rid, robot in sim.robots.items():
        if robot.is_portal or robot.health == RobotHealthState.DEAD:
            continue
        ctrl = sim.controllers[rid]
        patch = sim.get_local_occupancy_patch(rid)
        if patch is not None and len(patch) > 0:
            mesh.enqueue_packet(
                mesh.new_packet(
                    PacketType.MAP_PATCH, rid, sim.portal_id, sim.time_s, ttl=16, payload={"patch": patch}
                )
            )
        for cid in list(ctrl.unexfiltrated_ids):
            if not mesh.can_emit_casualty_report(rid, cid, sim.time_s):
                continue
            sighting = ctrl.local_casualties.get(cid)
            if sighting is not None:
                mesh.mark_casualty_report_emitted(rid, cid, sim.time_s)
                mesh.enqueue_packet(
                    mesh.new_packet(
                        PacketType.CASUALTY_REPORT,
                        rid,
                        sim.portal_id,
                        sim.time_s,
                        ttl=16,
                        payload={"sighting": sighting},
                    )
                )


def collect_oracle_episode(
    sim_cfg: dict[str, Any],
    seed: int,
    num_robots: int,
    num_steps: int = 120,
    epoch_dt: float = 0.5,
    sub_dt: float = 0.1,
    teacher: OracleTeacher | None = None,
    link_drop_prob: float = 0.0,
) -> list[DemoStep]:
    """Run one episode using the privileged OracleTeacher while recording aligned (obs_t, label_t)."""
    pcfg = PlasticityConfig.from_config(sim_cfg)
    pcfg.link_drop_prob = float(link_drop_prob)
    mesh = MeshNetwork(config=pcfg, portal_id="portal")
    sim = SimBackend(sim_cfg, num_robots=num_robots, seed=seed, mesh=mesh)
    rng = np.random.default_rng(seed + 313)
    oracle = teacher if teacher is not None else OracleTeacher()

    # Bootstrap initial connectivity & DV table at t=0
    mesh.update_topology_and_heartbeats(sim.get_active_edges(), sim.robots, sim.time_s, sub_dt, rng=rng, dv_rounds=3)

    def _on_ack(robot_id: str, cid: str) -> None:
        ctrl = sim.controllers.get(robot_id)
        if ctrl is not None:
            ctrl.mark_casualty_exfiltrated(cid)

    steps_per_epoch = max(1, int(round(epoch_dt / sub_dt)))
    episode: list[DemoStep] = []

    for _ in range(num_steps):
        # 1. Build observation obs_t AND compute teacher label_t on the SAME state t!
        decisions = oracle.plan(sim)
        node_ids, x, edge_index, edge_attr = build_local_graph_tensors(
            robots=sim.robots,
            mesh=mesh,
            width_m=sim.tunnel_map.width_m,
            height_m=sim.tunnel_map.height_m,
            r_comm_m=sim.r_comm_m,
            temp_ambient_c=sim.hazard_field.ambient_temp_c,
            temp_lethal_c=sim.hazard_field.temp_lethal_c,
            controllers=sim.controllers,
        )
        labels = np.full(len(node_ids), -100, dtype=np.int64)
        for idx, rid in enumerate(node_ids):
            r = sim.robots[rid]
            if r.is_portal or r.health != RobotHealthState.ALIVE:
                continue
            dec = decisions.get(rid)
            if dec is not None and dec.role in ROLE_TO_IDX:
                labels[idx] = ROLE_TO_IDX[dec.role]

        episode.append(
            DemoStep(
                node_ids=node_ids,
                x=x,
                edge_index=edge_index,
                edge_attr=edge_attr,
                labels=torch.from_numpy(labels),
                dt=float(epoch_dt),
            )
        )

        # 2. Apply teacher actions and step physics + RF mesh + plasticity forward
        for rid, dec in decisions.items():
            if sim.robots[rid].is_mobile:
                sim.send_waypoint_goal(rid, dec.goal_xy[0], dec.goal_xy[1], dec.role.value)

        for _ in range(steps_per_epoch):
            sim.step(dt=sub_dt, enable_random_faults=True)
            mesh.update_topology_and_heartbeats(
                sim.get_active_edges(), sim.robots, sim.time_s, sub_dt, rng=rng
            )
            _emit_local_packets(sim, mesh)
            mesh.route_packets(
                sim.robots,
                portal_belief_merge_cb=sim.portal_belief_map.merge_patch,
                portal_casualty_cb=sim.record_portal_casualty,
                casualty_ack_cb=_on_ack,
                rng=rng,
            )
            mesh.update_stigmergic_weights(sim.robots, sub_dt)

    return episode


def _collect_one_worker(args: tuple[dict[str, Any], int, int, int, float]) -> list[DemoStep]:
    sim_cfg, seed, num_robots, episode_steps, link_drop_prob = args
    return collect_oracle_episode(
        sim_cfg=sim_cfg,
        seed=seed,
        num_robots=num_robots,
        num_steps=episode_steps,
        link_drop_prob=link_drop_prob,
    )


def collect_demos(
    map_yaml: str | Path,
    train_seeds: list[int],
    fleet_size_range: tuple[int, int] = (10, 20),
    episode_steps: int = 120,
    seed_offset: int = 0,
    link_drop_prob: float = 0.0,
    workers: int | None = None,
) -> list[list[DemoStep]]:
    """Collect multiple episodes across strictly training-split seeds."""
    import concurrent.futures
    import os

    with Path(map_yaml).open("r", encoding="utf-8") as f:
        sim_cfg = yaml.safe_load(f)

    rng = np.random.default_rng(12345 + seed_offset)
    tasks = [
        (
            sim_cfg,
            int(s),
            int(rng.integers(fleet_size_range[0], fleet_size_range[1] + 1)),
            int(episode_steps),
            float(link_drop_prob),
        )
        for s in train_seeds
    ]
    n_workers = workers if workers is not None else max(1, (os.cpu_count() or 4) - 2)
    if n_workers > 1 and len(tasks) >= 6:
        with concurrent.futures.ProcessPoolExecutor(max_workers=min(n_workers, len(tasks))) as ex:
            return list(ex.map(_collect_one_worker, tasks))
    return [_collect_one_worker(t) for t in tasks]
