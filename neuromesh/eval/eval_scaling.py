"""v0.2 Scaling benchmark & multi-hop relay cooperation analysis across varying N."""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from neuromesh.core.mesh_plasticity import BASE_ANCHOR_ID
from neuromesh.core.snn_cell import MAX_FRONTIERS, NeuroMeshSNNCell, build_local_graph_np
from neuromesh.core.types import RobotMode
from neuromesh.sim.baselines import (
    GreedyNearestFrontierPolicy,
    GreedyWithRelayPolicy,
    RandomFrontierPolicy,
)
from neuromesh.sim.sim_backend import ExploreSimBackend

ROOT = Path(__file__).resolve().parent.parent.parent


def _build_sim(
    map_spec: str,
    num_robots: int,
    seed: int,
    map_share: bool = True,
    use_peer_intent: bool = True,
    enable_relays: bool = True,
    horizon_s: float | None = None,
) -> ExploreSimBackend:
    if map_spec == "procedural":
        return ExploreSimBackend.from_procedural(
            num_robots=num_robots,
            seed=seed,
            width_m=84.0,
            height_m=60.0,
            r_comm_m=18.0,
            map_share=map_share,
            use_peer_intent=use_peer_intent,
            enable_relays=enable_relays,
            horizon_s=horizon_s if horizon_s is not None else 130.0,
        )
    if map_spec == "caverns":
        return ExploreSimBackend.from_procedural(
            num_robots=num_robots,
            seed=seed,
            kind="caverns",
            width_m=84.0,
            height_m=60.0,
            r_comm_m=18.0,
            map_share=map_share,
            use_peer_intent=use_peer_intent,
            enable_relays=enable_relays,
            horizon_s=horizon_s if horizon_s is not None else 130.0,
        )
    if map_spec == "momaia_tunnel":
        return ExploreSimBackend.from_yaml(
            ROOT / "configs" / "momaia_tunnel.yaml",
            num_robots=num_robots,
            seed=seed,
            map_share=map_share,
            use_peer_intent=use_peer_intent,
            enable_relays=enable_relays,
            horizon_s=horizon_s if horizon_s is not None else 180.0,
        )
    if map_spec == "branching_mine":
        return ExploreSimBackend.from_yaml(
            ROOT / "configs" / "branching_mine.yaml",
            num_robots=num_robots,
            seed=seed,
            map_share=map_share,
            use_peer_intent=use_peer_intent,
            enable_relays=enable_relays,
            horizon_s=horizon_s if horizon_s is not None else 180.0,
        )
    raise ValueError(f"Unknown map_spec: {map_spec}")


def _run_one(
    policy_name: str,
    map_spec: str,
    num_robots: int,
    seed: int,
    ckpt_path: str | None,
    map_share: bool = True,
    use_peer_intent: bool = True,
    enable_relays: bool = True,
    hidden_dim: int = 64,
    num_substeps: int = 4,
) -> dict[str, Any]:
    torch.set_num_threads(1)
    sim = _build_sim(map_spec, num_robots, seed, map_share, use_peer_intent, enable_relays)

    is_snn = policy_name.startswith("SNN")
    snn: NeuroMeshSNNCell | None = None
    greedy = GreedyNearestFrontierPolicy()
    greedy_rel = GreedyWithRelayPolicy()
    rand_pol = RandomFrontierPolicy(seed=seed + 77)
    u1 = torch.empty((0, hidden_dim))
    u2 = torch.empty((0, hidden_dim))
    fr_samples: list[float] = []

    if is_snn:
        snn = NeuroMeshSNNCell(hidden_dim=hidden_dim, num_substeps=num_substeps)
        if ckpt_path and Path(ckpt_path).exists():
            snn.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
        snn.eval()
        u1, u2 = snn.init_membranes(num_robots, device="cpu")

    dt_dec = sim.decision_interval_s
    with torch.no_grad():
        while not sim.is_done():
            if is_snn and snn is not None:
                node_ids, x_np, ei_np, ea_np, ff_np, fm_np = build_local_graph_np(
                    robots=sim.robots,
                    mesh=sim.mesh,
                    frontiers_by_robot=sim.frontiers_by_robot,
                    arena_scale_m=sim.arena_scale_m,
                    r_comm_m=sim.r_comm_m,
                    max_speed_mps=sim.max_speed_mps,
                    max_frontiers=MAX_FRONTIERS,
                    use_peer_intent=use_peer_intent,
                )
                emb, u1, u2, fr, _ = snn(
                    torch.from_numpy(x_np),
                    torch.from_numpy(ei_np),
                    torch.from_numpy(ea_np),
                    u1,
                    u2,
                    torch.tensor(dt_dec, dtype=torch.float32),
                )
                logits = snn.score_frontiers(
                    emb, torch.from_numpy(ff_np), torch.from_numpy(fm_np)
                )
                fr_samples.append(float(fr.mean().item()))
                actions: dict[str, int] = {}
                for i, rid in enumerate(node_ids):
                    if fm_np[i].any() and sim.robots[rid].mode != RobotMode.RETURNED:
                        actions[rid] = int(logits[i].argmax().item())
            elif policy_name == "GreedyWithRelay":
                actions = greedy_rel.select_actions(sim.frontiers_by_robot)
            elif policy_name == "GreedyNearest":
                actions = greedy.select_actions(sim.frontiers_by_robot)
            else:
                actions = rand_pol.select_actions(sim.frontiers_by_robot)

            sim.apply_frontier_actions(actions)
            sim.step_physics(dt_dec)

    m = sim.summary_metrics(mean_firing_rate=float(np.mean(fr_samples)) if fr_samples else 0.0)
    m["policy"] = policy_name
    m["map_spec"] = map_spec
    return m


def _plot_scaling(df: pd.DataFrame, out_dir: Path) -> None:
    maps = sorted(df["map_spec"].unique())
    policies = [
        ("SNN_Full", "#2ecc71", "-o"),
        ("SNN_NoPeerIntent", "#9b59b6", "--^"),
        ("SNN_NoMapShare", "#e67e22", ":s"),
        ("GreedyWithRelay", "#1abc9c", "-P"),
        ("GreedyNearest", "#3498db", "-D"),
        ("RandomFrontier", "#95a5a6", "--x"),
    ]
    present_pols = [p for p in policies if p[0] in set(df["policy"])]

    fig, axes = plt.subplots(len(maps), 3, figsize=(15, 3.8 * len(maps)), dpi=130, squeeze=False)
    for r_i, mname in enumerate(maps):
        sub = df[df["map_spec"] == mname]
        for c_i, (metric, ylabel) in enumerate(
            [
                ("team_coverage", "Team Coverage"),
                ("base_synced_coverage", "Base-Synced Cov (Multi-Hop)"),
                ("t80_s", "Time to 80% Coverage (s)"),
            ]
        ):
            ax = axes[r_i, c_i]
            for pname, color, style in present_pols:
                psub = sub[sub["policy"] == pname].groupby("num_robots")[metric].agg(["mean", "std"])
                if psub.empty:
                    continue
                xs = psub.index.to_numpy()
                ys = psub["mean"].to_numpy()
                es = psub["std"].fillna(0.0).to_numpy()
                ax.plot(xs, ys, style, color=color, label=pname, linewidth=1.8, markersize=5)
                ax.fill_between(xs, ys - es, ys + es, color=color, alpha=0.10)
            ax.set_title(f"{mname} — {ylabel}", fontsize=10)
            ax.set_xlabel("Number of Robots (N)")
            ax.set_ylabel(ylabel)
            ax.grid(True, alpha=0.25)
            if r_i == 0 and c_i == 0:
                ax.legend(fontsize=7.5)
    plt.tight_layout()
    fig.savefig(out_dir / "scaling_vs_N.png")
    plt.close(fig)

    # Multi-hop relay & cooperation emergence plot
    fig2, axes2 = plt.subplots(1, 4, figsize=(16.5, 3.8), dpi=130)
    sub0 = df[df["map_spec"] == maps[0]]
    for ax, (metric, title) in zip(
        axes2,
        [
            ("max_hops_observed", "Max Active Hops to Base"),
            ("mean_active_relays", "Mean Active Relays"),
            ("total_messages_relayed", "Messages Relayed / Ep"),
            ("frontier_conflict_rate", "Frontier Conflict Rate"),
        ],
    ):
        for pname, color, style in present_pols:
            psub = sub0[sub0["policy"] == pname].groupby("num_robots")[metric].mean()
            if psub.empty:
                continue
            ax.plot(psub.index.to_numpy(), psub.to_numpy(), style, color=color, label=pname, linewidth=1.8)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("N")
        ax.grid(True, alpha=0.25)
    axes2[0].legend(fontsize=7.5)
    plt.suptitle(f"v0.2 Multi-Hop Relay & Emergence ({maps[0]})", fontsize=12)
    plt.tight_layout()
    fig2.savefig(out_dir / "cooperation_emergence.png")
    plt.close(fig2)


def _plot_trajectory_compare(ckpt_path: str, map_spec: str, num_robots: int, seed: int, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=130)
    cmap = plt.get_cmap("tab10")
    hop_colors = {0: "#7f8c8d", 1: "#00d2ff", 2: "#2ecc71", 3: "#9b59b6", 4: "#e84393"}

    for ax, pname in zip(axes, ("SNN_Full", "GreedyWithRelay")):
        sim = _build_sim(map_spec, num_robots, seed)
        greedy_rel = GreedyWithRelayPolicy()
        snn = NeuroMeshSNNCell()
        if pname == "SNN_Full" and Path(ckpt_path).exists():
            snn.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
        snn.eval()
        u1, u2 = snn.init_membranes(num_robots)
        dt_dec = sim.decision_interval_s

        with torch.no_grad():
            while not sim.is_done():
                if pname == "SNN_Full":
                    node_ids, x_np, ei_np, ea_np, ff_np, fm_np = build_local_graph_np(
                        sim.robots, sim.mesh, sim.frontiers_by_robot, sim.arena_scale_m, sim.r_comm_m, sim.max_speed_mps
                    )
                    emb, u1, u2, _, _ = snn(
                        torch.from_numpy(x_np), torch.from_numpy(ei_np), torch.from_numpy(ea_np),
                        u1, u2, torch.tensor(dt_dec, dtype=torch.float32),
                    )
                    logits = snn.score_frontiers(emb, torch.from_numpy(ff_np), torch.from_numpy(fm_np))
                    actions = {
                        rid: int(logits[i].argmax().item())
                        for i, rid in enumerate(node_ids)
                        if fm_np[i].any() and sim.robots[rid].mode != RobotMode.RETURNED
                    }
                else:
                    actions = greedy_rel.select_actions(sim.frontiers_by_robot)
                sim.apply_frontier_actions(actions)
                sim.step_physics(dt_dec)

        tmap = sim.tunnel_map
        ax.imshow(tmap.occupancy, origin="lower", extent=[0, tmap.width_m, 0, tmap.height_m], cmap="Greys", alpha=0.6, vmin=0, vmax=1)
        explored = np.where(sim.union_explored == 0, 1.0, np.nan)
        ax.imshow(explored, origin="lower", extent=[0, tmap.width_m, 0, tmap.height_m], cmap="Greens", alpha=0.22, vmin=0, vmax=1)

        px, py = tmap.portal_xy
        # Draw final active multi-hop links colored by hop rank
        for edge in sim.mesh.edges.values():
            ax_xy = (px, py) if edge.src_id == BASE_ANCHOR_ID else (sim.robots[edge.src_id].x, sim.robots[edge.src_id].y)
            bx_xy = (px, py) if edge.dst_id == BASE_ANCHOR_ID else (sim.robots[edge.dst_id].x, sim.robots[edge.dst_id].y)
            hcol = hop_colors.get(min(4, edge.hop_rank), "#e84393")
            ax.plot([ax_xy[0], bx_xy[0]], [ax_xy[1], bx_xy[1]], color=hcol, linewidth=1.6, alpha=0.7)

        for idx, r in enumerate(sim.robots.values()):
            pts = np.array(r.trail)
            col = cmap(idx % 10)
            ax.plot(pts[:, 0], pts[:, 1], color=col, linewidth=1.5, alpha=0.88)
            marker = "D" if r.is_relay else "o"
            ax.scatter(r.x, r.y, color=col, marker=marker, s=36, edgecolor="black", zorder=4)
        ax.scatter([px], [py], marker="*", s=180, color="#f1c40f", edgecolor="black", zorder=5)
        m = sim.summary_metrics()
        ax.set_title(
            f"{pname} | cov={m['team_coverage']*100:.1f}% bcov={m['base_synced_coverage']*100:.1f}% "
            f"hops={m['max_hops_observed']} rel={m['mean_active_relays']:.1f}",
            fontsize=9.5,
        )
        ax.set_xlim(0, tmap.width_m)
        ax.set_ylim(0, tmap.height_m)
        ax.set_aspect("equal")

    plt.tight_layout()
    fig.savefig(out_dir / "trajectory_comparison.png")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate v0.2 multi-hop scaling & emergent cooperation.")
    p.add_argument("--checkpoint", type=str, default="checkpoints/explore_snn_v02_ppo.pt")
    p.add_argument("--robot-counts", type=int, nargs="+", default=[2, 4, 6, 8, 12, 16, 20])
    p.add_argument("--maps", type=str, nargs="+", default=["procedural", "caverns", "branching_mine"])
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--results-dir", type=str, default="results/explore_v02")
    args = p.parse_args()

    out_dir = Path(args.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n_workers = args.workers if args.workers > 0 else max(1, (os.cpu_count() or 4) - 2)

    policy_configs = [
        ("SNN_Full", True, True, True),
        ("SNN_NoPeerIntent", True, False, True),
        ("SNN_NoMapShare", False, True, True),
        ("GreedyWithRelay", True, True, True),
        ("GreedyNearest", True, True, False),
        ("RandomFrontier", True, True, False),
    ]

    jobs: list[tuple[Any, ...]] = []
    for map_spec in args.maps:
        for n_rob in args.robot_counts:
            for s in range(args.seeds):
                seed = 6000 + s * 101 + n_rob * 3
                for pname, m_share, p_intent, en_rel in policy_configs:
                    jobs.append((pname, map_spec, n_rob, seed, args.checkpoint, m_share, p_intent, en_rel))

    print(f"Running {len(jobs)} v0.2 eval episodes across {n_workers} workers...")
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        results = list(pool.map(_run_one, *zip(*jobs)))

    df = pd.DataFrame(results)
    df.to_csv(out_dir / "scaling_metrics.csv", index=False)

    summary = (
        df.groupby(["map_spec", "policy", "num_robots"])[
            [
                "team_coverage",
                "base_synced_coverage",
                "t80_s",
                "max_hops_observed",
                "mean_active_relays",
                "total_messages_relayed",
                "trajectory_overlap",
                "frontier_conflict_rate",
                "retreat_rejoin_count",
                "returned_count",
                "mean_firing_rate",
            ]
        ]
        .mean()
        .reset_index()
    )
    with (out_dir / "scaling_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary.to_dict(orient="records"), f, indent=2)

    _plot_scaling(df, out_dir)
    _plot_trajectory_compare(args.checkpoint, "caverns", num_robots=8, seed=6000, out_dir=out_dir)

    print("\n=== v0.2 Mean Summary (across seeds) ===")
    print(summary.to_string(index=False))
    print(f"\nSaved v0.2 metrics & plots to {out_dir}")


if __name__ == "__main__":
    main()
