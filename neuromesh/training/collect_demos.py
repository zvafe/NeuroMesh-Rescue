"""Multi-seed privileged teacher rollout collector for Stage 1 BC and DAgger."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from neuromesh.core.mesh_plasticity import MeshNetwork, PlasticityConfig
from neuromesh.core.snn_cell import ROLE_ORDER, build_local_graph_tensors
from neuromesh.core.types import RobotHealthState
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


def collect_oracle_episode(
    sim_cfg: dict[str, Any],
    seed: int,
    num_robots: int,
    num_steps: int = 40,
    epoch_dt: float = 0.5,
    sub_dt: float = 0.1,
    teacher: OracleTeacher | None = None,
    link_drop_prob: float = 0.0,
) -> list[DemoStep]:
    """Run one episode using the privileged OracleTeacher while recording local student obs."""
    sim = SimBackend(sim_cfg, num_robots=num_robots, seed=seed)
    pcfg = PlasticityConfig.from_config(sim_cfg)
    pcfg.link_drop_prob = float(link_drop_prob)
    mesh = MeshNetwork(config=pcfg, portal_id=sim.portal_id)
    oracle = teacher if teacher is not None else OracleTeacher()

    steps_per_epoch = max(1, int(round(epoch_dt / sub_dt)))
    episode: list[DemoStep] = []

    for _ in range(num_steps):
        decisions = oracle.plan(sim)
        for rid, dec in decisions.items():
            if sim.robots[rid].is_mobile:
                sim.send_waypoint_goal(rid, dec.goal_xy[0], dec.goal_xy[1], dec.role.value)

        for _ in range(steps_per_epoch):
            sim.step(dt=sub_dt, enable_random_faults=True)
            mesh.update_topology_and_heartbeats(sim.get_active_edges(), sim.robots, sim.time_s, sub_dt)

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
    return episode


def collect_demos(
    map_yaml: str | Path,
    train_seeds: list[int],
    fleet_size_range: tuple[int, int] = (10, 20),
    episode_steps: int = 40,
    seed_offset: int = 0,
    link_drop_prob: float = 0.0,
) -> list[list[DemoStep]]:
    """Collect multiple episodes across strictly training-split seeds."""
    with Path(map_yaml).open("r", encoding="utf-8") as f:
        sim_cfg = yaml.safe_load(f)

    rng = np.random.default_rng(12345 + seed_offset)
    episodes: list[list[DemoStep]] = []
    for s in train_seeds:
        n_rob = int(rng.integers(fleet_size_range[0], fleet_size_range[1] + 1))
        episodes.append(
            collect_oracle_episode(
                sim_cfg=sim_cfg,
                seed=int(s),
                num_robots=n_rob,
                num_steps=episode_steps,
                link_drop_prob=link_drop_prob,
            )
        )
    return episodes
