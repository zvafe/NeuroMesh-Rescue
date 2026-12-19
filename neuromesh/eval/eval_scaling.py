"""Scaling benchmark & emergent cooperation analysis across varying robot counts N."""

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

from neuromesh.core.snn_cell import MAX_FRONTIERS, NeuroMeshSNNCell, build_local_graph_np
from neuromesh.core.types import RobotMode
from neuromesh.sim.baselines import GreedyNearestFrontierPolicy, RandomFrontierPolicy
from neuromesh.sim.sim_backend import ExploreSimBackend

ROOT = Path(__file__).resolve().parent.parent.parent


def _run_one(
    policy_name: str,
    map_spec: str,
    num_robots: int,
    seed: int,
    ckpt_path: str | None,
    map_share: bool = True,
    use_peer_intent: bool = True,
    hidden_dim: int = 64,
    num_substeps: int = 4,
    horizon_s: float | None = None,
) -> dict[str, Any]:
    torch.set_num_threads(1)

    if map_spec == "procedural":
        sim = ExploreSimBackend.from_procedural(
            num_robots=num_robots,
            seed=seed,
            width_m=48.0,
            height_m=36.0,
            map_share=map_share,
            use_peer_intent=use_peer_intent,
            horizon_s=horizon_s if horizon_s is not None else 90.0,
        )
    elif map_spec == "momaia_tunnel":
        sim = ExploreSimBackend.from_yaml(
            ROOT / "configs" / "momaia_tunnel.yaml",
            num_robots=num_robots,
            seed=seed,
            map_share=map_share,
            use_peer_intent=use_peer_intent,
            horizon_s=horizon_s if horizon_s is not None else 180.0,
        )
    elif map_spec == "branching_mine":
        sim = ExploreSimBackend.from_yaml(
            ROOT / "configs" / "branching_mine.yaml",
            num_robots=num_robots,
            seed=seed,
            map_share=map_share,
            use_peer_intent=use_peer_intent,
            horizon_s=horizon_s if horizon_s is not None else 180.0,
        )
    else:
        raise ValueError(f"Unknown map_spec: {map_spec}")

    is_snn = policy_name.startswith("SNN")
    snn: NeuroMeshSNNCell | None = None
    greedy = GreedyNearestFrontierPolicy()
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
        ("GreedyNearest", "#3498db", "-D"),
        ("RandomFrontier", "#95a5a6", "--x"),
    ]
    present_pols = [p for p in policies if p[0] in set(df["policy"])]

    fig, axes = plt.subplots(len(maps), 3, figsize=(15, 4.0 * len(maps)), dpi=130, squeeze=False)
    for r_i, mname in enumerate(maps):
        sub = df[df["map_spec"] == mname]
        for c_i, (metric, ylabel) in enumerate(
            [
                ("team_coverage", "Final Team Coverage"),
                ("t80_s", "Time to 80% Coverage (s)"),
                ("coverage_efficiency_m2_per_m", "Area / Distance (m²/m)"),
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
                ax.fill_between(xs, ys - es, ys + es, color=color, alpha=0.12)
            ax.set_title(f"{mname} — {ylabel}", fontsize=10)
            ax.set_xlabel("Number of Robots (N)")
            ax.set_ylabel(ylabel)
            ax.grid(True, alpha=0.25)
            if r_i == 0 and c_i == 0:
                ax.legend(fontsize=8)
    plt.tight_layout()
    fig.savefig(out_dir / "scaling_vs_N.png")
    plt.close(fig)

    # Emergence & cooperation figure
    fig2, axes2 = plt.subplots(1, 4, figsize=(16, 3.8), dpi=130)
    sub0 = df[df["map_spec"] == maps[0]]
    for ax, (metric, title) in zip(
        axes2,
        [
            ("trajectory_overlap", "Trajectory Overlap"),
            ("frontier_conflict_rate", "Frontier Conflict Rate"),
            ("mean_pairwise_dist_m", "Mean Dispersion (m)"),
            ("retreat_rejoin_count", "Retreat -> Rejoin Count"),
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
    axes2[0].legend(fontsize=8)
    plt.suptitle(f"Emergent Cooperation Metrics ({maps[0]})", fontsize=12)
    plt.tight_layout()
    fig2.savefig(out_dir / "cooperation_emergence.png")
    plt.close(fig2)


def _plot_trajectory_compare(ckpt_path: str, map_spec: str, num_robots: int, seed: int, out_dir: Path) -> None:
    """Save side-by-side spatial trail comparison of SNN vs GreedyNearest."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=130)
    cmap = plt.get_cmap("tab10")

    for ax, pname in zip(axes, ("SNN_Full", "GreedyNearest")):
        if map_spec == "procedural":
            sim = ExploreSimBackend.from_procedural(num_robots=num_robots, seed=seed)
        elif map_spec == "momaia_tunnel":
            sim = ExploreSimBackend.from_yaml(ROOT / "configs" / "momaia_tunnel.yaml", num_robots=num_robots, seed=seed)
        else:
            sim = ExploreSimBackend.from_yaml(ROOT / "configs" / "branching_mine.yaml", num_robots=num_robots, seed=seed)

        greedy = GreedyNearestFrontierPolicy()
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
                    actions = greedy.select_actions(sim.frontiers_by_robot)
                sim.apply_frontier_actions(actions)
                sim.step_physics(dt_dec)

        tmap = sim.tunnel_map
        ax.imshow(
            tmap.occupancy,
            origin="lower",
            extent=[0, tmap.width_m, 0, tmap.height_m],
            cmap="Greys",
            alpha=0.55,
            vmin=0,
            vmax=1,
        )
        explored = np.where(sim.union_explored == 0, 1.0, np.nan)
        ax.imshow(
            explored,
            origin="lower",
            extent=[0, tmap.width_m, 0, tmap.height_m],
            cmap="Greens",
            alpha=0.22,
            vmin=0,
            vmax=1,
        )
        for idx, r in enumerate(sim.robots.values()):
            pts = np.array(r.trail)
            col = cmap(idx % 10)
            ax.plot(pts[:, 0], pts[:, 1], color=col, linewidth=1.6, alpha=0.9)
            ax.scatter(r.x, r.y, color=col, s=30, zorder=4)
        px, py = tmap.portal_xy
        ax.scatter([px], [py], marker="*", s=160, color="#f1c40f", edgecolor="black", zorder=5)
        m = sim.summary_metrics()
        ax.set_title(
            f"{pname} | cov={m['team_coverage']*100:.1f}% t80={m['t80_s']:.1f}s "
            f"ov={m['trajectory_overlap']:.2f} rej={m['retreat_rejoin_count']}",
            fontsize=9.5,
        )
        ax.set_xlim(0, tmap.width_m)
        ax.set_ylim(0, tmap.height_m)
        ax.set_aspect("equal")

    plt.tight_layout()
    fig.savefig(out_dir / "trajectory_comparison.png")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate scaling & emergent cooperation across N.")
    p.add_argument("--checkpoint", type=str, default="checkpoints/explore_snn_ppo.pt")
    p.add_argument("--robot-counts", type=int, nargs="+", default=[1, 2, 4, 6, 8, 12, 16, 20])
    p.add_argument("--maps", type=str, nargs="+", default=["procedural", "momaia_tunnel", "branching_mine"])
    p.add_argument("--seeds", type=int, default=4)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--results-dir", type=str, default="results/explore")
    args = p.parse_args()

    out_dir = Path(args.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n_workers = args.workers if args.workers > 0 else max(1, (os.cpu_count() or 4) - 2)

    policy_configs = [
        ("SNN_Full", True, True),
        ("SNN_NoPeerIntent", True, False),
        ("SNN_NoMapShare", False, True),
        ("GreedyNearest", True, True),
        ("RandomFrontier", True, True),
    ]

    jobs: list[tuple[Any, ...]] = []
    for map_spec in args.maps:
        for n_rob in args.robot_counts:
            for s in range(args.seeds):
                seed = 5000 + s * 101 + n_rob * 3
                for pname, m_share, p_intent in policy_configs:
                    jobs.append(
                        (pname, map_spec, n_rob, seed, args.checkpoint, m_share, p_intent)
                    )

    print(f"Running {len(jobs)} eval episodes across {n_workers} workers...")
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        results = list(pool.map(_run_one, *zip(*jobs)))

    df = pd.DataFrame(results)
    df.to_csv(out_dir / "scaling_metrics.csv", index=False)

    summary = (
        df.groupby(["map_spec", "policy", "num_robots"])[
            [
                "team_coverage",
                "t80_s",
                "trajectory_overlap",
                "redundant_scan_ratio",
                "frontier_conflict_rate",
                "mean_pairwise_dist_m",
                "retreat_rejoin_count",
                "returned_count",
                "coverage_efficiency_m2_per_m",
                "mean_firing_rate",
            ]
        ]
        .mean()
        .reset_index()
    )
    with (out_dir / "scaling_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary.to_dict(orient="records"), f, indent=2)

    _plot_scaling(df, out_dir)
    _plot_trajectory_compare(args.checkpoint, "branching_mine", num_robots=6, seed=5000, out_dir=out_dir)

    print("\n=== Mean Summary (across seeds) ===")
    print(summary.to_string(index=False))
    print(f"\nSaved metrics & plots to {out_dir}")


if __name__ == "__main__":
    main()
