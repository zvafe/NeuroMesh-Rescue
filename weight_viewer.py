"""Inspect shapes and summary statistics of a PyTorch checkpoint state_dict."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch


def inspect_checkpoint(
    path: str | Path,
    name_filter: str | None = None,
    show_values: bool = False,
) -> None:
    ckpt_path = Path(path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "state_dict" in state and isinstance(state["state_dict"], dict):
        state = state["state_dict"]
    if not isinstance(state, dict):
        raise TypeError(f"Expected a state_dict mapping, got {type(state).__name__}")

    print(f"Checkpoint: {ckpt_path} ({ckpt_path.stat().st_size / 1024:.1f} KiB)")
    print(f"{'Layer':<42} {'Shape':<18} {'Params':>8} {'Min':>9} {'Max':>9} {'Mean':>9} {'Std':>9}")
    print("-" * 110)

    total_params = 0
    shown_layers = 0
    for name, tensor in state.items():
        if name_filter and name_filter not in name:
            continue
        if not isinstance(tensor, torch.Tensor):
            print(f"{name:<42} {type(tensor).__name__}")
            continue
        t = tensor.detach().float()
        n = int(t.numel())
        total_params += n
        shown_layers += 1
        std = float(t.std().item()) if n > 1 else 0.0
        shape_str = str(tuple(tensor.shape))
        print(
            f"{name:<42} {shape_str:<18} {n:>8d} "
            f"{float(t.min().item()):>9.4f} {float(t.max().item()):>9.4f} "
            f"{float(t.mean().item()):>9.4f} {std:>9.4f}"
        )
        if show_values:
            print(t)

    print("-" * 110)
    print(f"Layers shown: {shown_layers} | Total params: {total_params:,}")


def plot_embedding_and_raster(
    ckpt_path: str | Path,
    map_spec: str = "branching_mine",
    num_robots: int = 6,
    seed: int = 5000,
    out_path: str | Path = "results/explore/embedding_raster.png",
) -> None:
    """Run one episode with the SNN checkpoint and plot 2D PCA embedding + firing-rate raster."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    from neuromesh.core.snn_cell import MAX_FRONTIERS, NeuroMeshSNNCell, build_local_graph_np
    from neuromesh.core.types import RobotMode
    from neuromesh.sim.sim_backend import ExploreSimBackend

    root = Path(__file__).resolve().parent
    if map_spec == "procedural":
        sim = ExploreSimBackend.from_procedural(num_robots=num_robots, seed=seed)
    elif map_spec == "caverns":
        sim = ExploreSimBackend.from_procedural(num_robots=num_robots, seed=seed, kind="caverns")
    elif map_spec == "momaia_tunnel":
        sim = ExploreSimBackend.from_yaml(
            root / "configs" / "momaia_tunnel.yaml", num_robots=num_robots, seed=seed
        )
    elif map_spec == "branching_mine":
        sim = ExploreSimBackend.from_yaml(
            root / "configs" / "branching_mine.yaml", num_robots=num_robots, seed=seed
        )
    else:
        raise ValueError(f"Unknown map_spec: {map_spec}")

    snn = NeuroMeshSNNCell()
    snn.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
    snn.eval()
    u1, u2 = snn.init_membranes(num_robots, device="cpu")
    dt_dec = sim.decision_interval_s

    fr_history: list[np.ndarray] = []  # each [N, H]
    times: list[float] = []
    with torch.no_grad():
        while not sim.is_done():
            node_ids, x_np, ei_np, ea_np, ff_np, fm_np = build_local_graph_np(
                sim.robots,
                sim.mesh,
                sim.frontiers_by_robot,
                sim.arena_scale_m,
                sim.r_comm_m,
                sim.max_speed_mps,
                max_frontiers=MAX_FRONTIERS,
            )
            emb, u1, u2, fr, _ = snn(
                torch.from_numpy(x_np),
                torch.from_numpy(ei_np),
                torch.from_numpy(ea_np),
                u1,
                u2,
                torch.tensor(dt_dec, dtype=torch.float32),
            )
            logits = snn.score_frontiers(emb, torch.from_numpy(ff_np), torch.from_numpy(fm_np))
            fr_history.append(fr.numpy())
            times.append(sim.time_s)
            actions = {
                rid: int(logits[i].argmax().item())
                for i, rid in enumerate(node_ids)
                if fm_np[i].any() and sim.robots[rid].mode != RobotMode.RETURNED
            }
            sim.apply_frontier_actions(actions)
            sim.step_physics(dt_dec)

    fr_arr = np.stack(fr_history, axis=0)  # [T, N, H]
    t_len, n_rob, h_dim = fr_arr.shape

    # 2D PCA via SVD over all (T * N, H) firing-rate embeddings
    flat = fr_arr.reshape(-1, h_dim)
    centered = flat - flat.mean(axis=0, keepdims=True)
    _, s, vt = np.linalg.svd(centered, full_matrices=False)
    proj = (centered @ vt[:2].T).reshape(t_len, n_rob, 2)
    var_ratio = (s[:2] ** 2) / max(1e-12, float((s ** 2).sum()))

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=130)
    cmap = plt.get_cmap("tab10")

    # Panel 1: 2D PCA Embedding trajectories
    ax0 = axes[0]
    for r_i in range(n_rob):
        col = cmap(r_i % 10)
        pts = proj[:, r_i, :]
        ax0.plot(pts[:, 0], pts[:, 1], color=col, alpha=0.65, linewidth=1.3, label=f"R{r_i + 1:02d}")
        ax0.scatter(pts[0, 0], pts[0, 1], color=col, marker="o", s=38, edgecolor="black", zorder=4)
        ax0.scatter(pts[-1, 0], pts[-1, 1], color=col, marker="X", s=55, edgecolor="black", zorder=5)
    ax0.set_title(
        f"2D Firing-Rate Embedding (PCA: {var_ratio[0]*100:.1f}% + {var_ratio[1]*100:.1f}% var)",
        fontsize=10.5,
    )
    ax0.set_xlabel("PC1")
    ax0.set_ylabel("PC2")
    ax0.grid(True, alpha=0.25)
    ax0.legend(fontsize=7.5, ncol=2, loc="best")

    # Panel 2: Mean Firing-Rate Raster across robots x time
    ax1 = axes[1]
    robot_mean_fr = fr_arr.mean(axis=2).T  # [N, T]
    im = ax1.imshow(
        robot_mean_fr,
        aspect="auto",
        origin="lower",
        cmap="magma",
        vmin=0.0,
        vmax=1.0,
        extent=[times[0] if times else 0.0, times[-1] if times else 1.0, -0.5, n_rob - 0.5],
    )
    ax1.set_yticks(range(n_rob))
    ax1.set_yticklabels([f"R{i + 1:02d}" for i in range(n_rob)])
    ax1.set_title(f"Firing-Rate Raster ({map_spec}, N={n_rob}, mean={fr_arr.mean():.3f})", fontsize=10.5)
    ax1.set_xlabel("Simulation Time (s)")
    ax1.set_ylabel("Robot")
    cbar = fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)
    cbar.set_label("Mean Layer-2 Firing Rate")

    plt.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved 2D embedding & firing-rate raster to {out}")


def plot_3d_forward_pass(
    ckpt_path: str | Path,
    map_spec: str = "branching_mine",
    num_robots: int = 6,
    seed: int = 5000,
    robot_idx: int = 0,
    out_path: str | Path = "results/explore/snn_3d_forward.png",
) -> None:
    """Arrange SNN layers as 3D slabs and render a real input firing through them."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    from neuromesh.core.snn_cell import (
        MAX_FRONTIERS,
        NeuroMeshSNNCell,
        atan_spike,
        build_local_graph_np,
    )
    from neuromesh.sim.sim_backend import ExploreSimBackend

    root = Path(__file__).resolve().parent
    if map_spec == "procedural":
        sim = ExploreSimBackend.from_procedural(num_robots=num_robots, seed=seed)
    elif map_spec == "caverns":
        sim = ExploreSimBackend.from_procedural(num_robots=num_robots, seed=seed, kind="caverns")
    elif map_spec == "momaia_tunnel":
        sim = ExploreSimBackend.from_yaml(
            root / "configs" / "momaia_tunnel.yaml", num_robots=num_robots, seed=seed
        )
    else:
        sim = ExploreSimBackend.from_yaml(
            root / "configs" / "branching_mine.yaml", num_robots=num_robots, seed=seed
        )

    snn = NeuroMeshSNNCell()
    snn.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
    snn.eval()

    # Step briefly so robots have active neighbors & multiple frontier candidates
    u1, u2 = snn.init_membranes(num_robots, device="cpu")
    dt_dec = sim.decision_interval_s
    with torch.no_grad():
        for _ in range(3):
            node_ids, x_np, ei_np, ea_np, ff_np, fm_np = build_local_graph_np(
                sim.robots, sim.mesh, sim.frontiers_by_robot, sim.arena_scale_m,
                sim.r_comm_m, sim.max_speed_mps, max_frontiers=MAX_FRONTIERS,
            )
            emb, u1, u2, _, _ = snn(
                torch.from_numpy(x_np), torch.from_numpy(ei_np), torch.from_numpy(ea_np),
                u1, u2, torch.tensor(dt_dec, dtype=torch.float32),
            )
            logits = snn.score_frontiers(emb, torch.from_numpy(ff_np), torch.from_numpy(fm_np))
            actions = {rid: int(logits[i].argmax().item()) for i, rid in enumerate(node_ids) if fm_np[i].any()}
            sim.apply_frontier_actions(actions)
            sim.step_physics(dt_dec)

        # Trace one detailed forward pass capturing every layer's activation
        node_ids, x_np, ei_np, ea_np, ff_np, fm_np = build_local_graph_np(
            sim.robots, sim.mesh, sim.frontiers_by_robot, sim.arena_scale_m,
            sim.r_comm_m, sim.max_speed_mps, max_frontiers=MAX_FRONTIERS,
        )
        r_i = max(0, min(len(node_ids) - 1, int(robot_idx)))
        x_t = torch.from_numpy(x_np)
        ei_t = torch.from_numpy(ei_np)
        ea_t = torch.from_numpy(ea_np)
        ff_t = torch.from_numpy(ff_np)
        fm_t = torch.from_numpy(fm_np)

        enc0_out = torch.relu(snn.encoder[0](x_t))
        x_enc = snn.encoder[2](enc0_out)
        s1 = torch.zeros_like(u1)
        s2 = torch.zeros_like(u2)
        s1_sum = torch.zeros_like(u1)
        s2_sum = torch.zeros_like(u2)
        decay = torch.exp(-torch.tensor(dt_dec, dtype=torch.float32) / snn.tau_m)
        u1_t, u2_t = u1 * decay, u2 * decay
        for _ in range(snn.num_substeps):
            h1 = snn.gine1(s2, ei_t, ea_t)
            u1_t = snn.beta * u1_t + x_enc + h1 - snn.threshold * s1
            s1 = atan_spike(u1_t - snn.threshold, snn.alpha_atan)
            s1_sum = s1_sum + s1
            h2 = snn.gine2(s1, ei_t, ea_t)
            u2_t = snn.beta * u2_t + x_enc + h2 - snn.threshold * s2
            s2 = atan_spike(u2_t - snn.threshold, snn.alpha_atan)
            s2_sum = s2_sum + s2
        fr1 = s1_sum / float(snn.num_substeps)
        fr2 = s2_sum / float(snn.num_substeps)

        node_embed = torch.cat([fr2, x_enc], dim=-1)
        logits = snn.score_frontiers(node_embed, ff_t, fm_t)
        valid_mask = fm_t[r_i]
        win_k = int(logits[r_i].argmax().item()) if valid_mask.any() else 0

        # Trace winning frontier through frontier_head
        fh_in = torch.cat([node_embed[r_i], ff_t[r_i, win_k]], dim=-1)
        fh0 = torch.nn.functional.silu(snn.frontier_head[0](fh_in))
        fh2 = torch.nn.functional.silu(snn.frontier_head[2](fh0))
        out_scores = logits[r_i].numpy()
        out_vis = np.where(valid_mask.numpy(), out_scores, 0.0)
        if valid_mask.any():
            vmin, vmax = out_vis[valid_mask.numpy()].min(), out_vis[valid_mask.numpy()].max()
            out_norm = np.where(valid_mask.numpy(), (out_vis - vmin) / max(1e-6, vmax - vmin), 0.0)
        else:
            out_norm = np.zeros_like(out_vis)

    def _norm(v: np.ndarray) -> np.ndarray:
        mx = float(np.abs(v).max())
        return np.clip(v / max(mx, 1e-6), -1.0, 1.0)

    def _grid_coords(n: int, x_pos: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        cols = int(np.ceil(np.sqrt(n)))
        rows = int(np.ceil(n / cols))
        ys = np.array([(i % cols) - (cols - 1) * 0.5 for i in range(n)], dtype=np.float32)
        zs = np.array([(i // cols) - (rows - 1) * 0.5 for i in range(n)], dtype=np.float32)
        xs = np.full(n, x_pos, dtype=np.float32)
        return xs, ys, zs

    layers = [
        (f"input\n({snn.node_dim})", _norm(x_t[r_i].numpy())),
        ("enc.0\n(64)", _norm(enc0_out[r_i].numpy())),
        ("enc.2\n(64)", _norm(x_enc[r_i].numpy())),
        ("gine1\n(64 spk)", fr1[r_i].numpy()),
        ("gine2\n(64 spk)", fr2[r_i].numpy()),
        ("head.0\n(64)", _norm(fh0.numpy())),
        ("head.2\n(32)", _norm(fh2.numpy())),
        (f"frontiers\n(K={MAX_FRONTIERS})", out_norm),
    ]

    # Weight matrices linking consecutive slabs (where direct matrix exists)
    links = [
        (0, 1, snn.encoder[0].weight.detach().numpy()),
        (1, 2, snn.encoder[2].weight.detach().numpy()),
        (2, 3, snn.gine1.mlp[2].weight.detach().numpy()),
        (3, 4, snn.gine2.mlp[2].weight.detach().numpy()),
        (4, 5, snn.frontier_head[0].weight.detach().numpy()[:, :64]),
        (5, 6, snn.frontier_head[2].weight.detach().numpy()),
    ]

    fig = plt.figure(figsize=(14, 6.8), dpi=130, facecolor="#12161c")
    ax = fig.add_subplot(111, projection="3d", facecolor="#12161c")

    coords = []
    spacing = 3.2
    for li, (label, vals) in enumerate(layers):
        xs, ys, zs = _grid_coords(len(vals), li * spacing)
        coords.append((xs, ys, zs))
        mag = np.clip(np.abs(vals), 0.0, 1.0)
        # Subtle wireframe slab border
        y0, y1 = ys.min() - 0.5, ys.max() + 0.5
        z0, z1 = zs.min() - 0.5, zs.max() + 0.5
        bx = [li * spacing] * 5
        by = [y0, y1, y1, y0, y0]
        bz = [z0, z0, z1, z1, z0]
        ax.plot(bx, by, bz, color="#3b4757", linewidth=0.9, alpha=0.6)
        ax.text(li * spacing, 0.0, z1 + 0.7, label, color="#e6edf3", ha="center", fontsize=8.5)
        ax.scatter(xs, ys, zs, c=mag, cmap="plasma", vmin=0.0, vmax=1.0, s=26 + 48 * mag, alpha=0.92, depthshade=False)

    # Highlight winning output frontier
    ox, oy, oz = coords[-1]
    if valid_mask.any():
        ax.scatter([ox[win_k]], [oy[win_k]], [oz[win_k]], color="#2ecc71", s=160, marker="*", edgecolor="white", zorder=10)

    # Draw strongest active signal paths between consecutive slabs
    for src_li, dst_li, wmat in links:
        sx, sy, sz = coords[src_li]
        dx, dy, dz = coords[dst_li]
        src_act = layers[src_li][1]
        contrib = wmat * src_act[None, :]  # [out, in]
        flat_abs = np.abs(contrib).ravel()
        top_k = min(65, flat_abs.size)
        top_idx = np.argpartition(flat_abs, -top_k)[-top_k:]
        n_in = wmat.shape[1]
        mx = max(1e-6, float(flat_abs[top_idx].max()))
        for flat_i in top_idx:
            oi = int(flat_i // n_in)
            ii = int(flat_i % n_in)
            val = float(contrib[oi, ii])
            col = "#ff9f43" if val >= 0 else "#00d2ff"
            alp = 0.12 + 0.45 * (abs(val) / mx)
            ax.plot([sx[ii], dx[oi]], [sy[ii], dy[oi]], [sz[ii], dz[oi]], color=col, linewidth=0.65, alpha=alp)

    ax.set_title(
        f"NeuroMesh SNN 3D Forward Pass — {node_ids[r_i]} on {map_spec} "
        f"(winning frontier k={win_k}, score={out_scores[win_k]:.2f})",
        color="#e6edf3",
        fontsize=11,
        pad=10,
    )
    ax.view_init(elev=18, azim=-62)
    ax.set_box_aspect([len(layers) * 1.4, 2.2, 2.2])
    ax.set_axis_off()
    plt.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor="#12161c")
    plt.close(fig)
    print(f"Saved 3D forward-pass visualization to {out}")


def main() -> None:
    p = argparse.ArgumentParser(description="Inspect weights in a PyTorch .pt/.pth checkpoint.")
    p.add_argument(
        "checkpoint",
        nargs="?",
        default="checkpoints/explore_snn_v02_ppo.pt",
        help="Path to checkpoint file (default: checkpoints/explore_snn_v02_ppo.pt)",
    )
    p.add_argument("--filter", dest="name_filter", default=None, help="Only show layers matching substring")
    p.add_argument("--show-values", action="store_true", help="Print full tensor values")
    p.add_argument("--raster", action="store_true", help="Generate 2D PCA embedding & firing-rate raster plot")
    p.add_argument("--3d", dest="plot_3d", action="store_true", help="Generate 3D layered forward-pass visualization")
    p.add_argument("--robot-idx", type=int, default=0, help="Robot index to trace in --3d mode")
    p.add_argument("--map", dest="map_spec", default="caverns", choices=["procedural", "caverns", "momaia_tunnel", "branching_mine"])
    p.add_argument("--num-robots", type=int, default=6)
    p.add_argument("--seed", type=int, default=5000)
    p.add_argument("--out", default="results/explore/embedding_raster.png")
    p.add_argument("--out-3d", default="results/explore/snn_3d_forward.png")
    args = p.parse_args()
    inspect_checkpoint(args.checkpoint, name_filter=args.name_filter, show_values=args.show_values)
    if args.raster:
        plot_embedding_and_raster(
            args.checkpoint,
            map_spec=args.map_spec,
            num_robots=args.num_robots,
            seed=args.seed,
            out_path=args.out,
        )
    if args.plot_3d:
        plot_3d_forward_pass(
            args.checkpoint,
            map_spec=args.map_spec,
            num_robots=args.num_robots,
            seed=args.seed,
            robot_idx=args.robot_idx,
            out_path=args.out_3d,
        )


if __name__ == "__main__":
    main()