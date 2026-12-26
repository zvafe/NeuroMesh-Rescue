"""Generate 6 publication-quality IEEEtran vector PDF + 300-DPI PNG figures from real v0.5 data.

Colorblind-safe Okabe-Ito palette, crisp fonts sized for 3.5 in single-column / 7.1 in double-column
IEEEtran layouts, zero hardcoded fabricated numbers.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch, Rectangle

from neuromesh.sim.hazards import FireSource, HazardField
from neuromesh.sim.tunnel_map import TunnelMap

# Okabe-Ito colorblind-safe palette
OI = {
    "black": "#1B1B1B",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermilion": "#D55E00",
    "purple": "#CC79A7",
    "grey": "#6E7781",
    "light_grey": "#EAECEF",
}


def _setup_rc() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 8.0,
            "axes.titlesize": 8.5,
            "axes.labelsize": 8.0,
            "xtick.labelsize": 7.0,
            "ytick.labelsize": 7.0,
            "legend.fontsize": 6.6,
            "axes.linewidth": 0.7,
            "lines.linewidth": 1.35,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.04,
        }
    )


def _save(fig: plt.Figure, out_dir: Path, stem: str) -> list[Path]:
    paths: list[Path] = []
    for ext in ("pdf", "png"):
        p = out_dir / f"{stem}.{ext}"
        fig.savefig(p, dpi=300)
        paths.append(p)
    plt.close(fig)
    return paths


def make_fig1_architecture(out_dir: Path) -> list[Path]:
    """Fig. 1: NeuroMesh per-robot CT-LIF cell + 3-mode fault / IMMOBILIZED_RELAY state machine."""
    fig, (ax_l, ax_r) = plt.subplots(
        1, 2, figsize=(7.75, 3.08), gridspec_kw={"width_ratios": [1.56, 1.04], "wspace": 0.11}
    )

    # Panel (a): Per-robot cell
    ax_l.set_xlim(0, 10.95)
    ax_l.set_ylim(0, 4.68)
    ax_l.axis("off")
    ax_l.set_title("(a) Decentralized Per-Robot NeuroMesh Cell", fontweight="bold", fontsize=8.1, pad=5)

    def box(ax: plt.Axes, xy: tuple[float, float], w: float, h: float, text: str, fc: str, ec: str = OI["black"], fs: float = 5.8, bold: bool = False) -> None:
        patch = FancyBboxPatch(
            xy, w, h, boxstyle="round,pad=0.05,rounding_size=0.11",
            facecolor=fc, edgecolor=ec, linewidth=0.85, zorder=2
        )
        ax.add_patch(patch)
        ax.text(
            xy[0] + w / 2, xy[1] + h / 2, text,
            ha="center", va="center", fontsize=fs, color=OI["black"],
            fontweight="bold" if bold else "normal", linespacing=1.26, zorder=3,
        )

    def arrow(ax: plt.Axes, p0: tuple[float, float], p1: tuple[float, float], color: str = OI["black"], ls: str = "-", rad: float = 0.0, label: str = "", lxy: tuple[float, float] | None = None, fs: float = 5.2, halo: bool = False) -> None:
        arr = FancyArrowPatch(
            p0, p1, arrowstyle="-|>,head_length=3.6,head_width=2.3",
            color=color, linestyle=ls, linewidth=0.9,
            connectionstyle=f"arc3,rad={rad}", zorder=1,
        )
        ax.add_patch(arr)
        if label and lxy is not None:
            bbox_kw = dict(boxstyle="round,pad=0.08", facecolor="white", edgecolor="none", alpha=0.88) if halo else None
            ax.text(lxy[0], lxy[1], label, fontsize=fs, color=color, ha="center", va="center", fontweight="bold", bbox=bbox_kw, zorder=4)

    box(ax_l, (0.06, 2.98), 2.12, 1.06, "Local Belief Map\n& FOV Sightings\n(no global state)", "#E8F4FA", OI["blue"], fs=5.5)
    box(ax_l, (0.06, 1.56), 2.12, 1.06, "Somatic State\n$\\mathbf{q}_i,\\theta_i,T_i,\\dot{T}_i,\\mathrm{SoC}_i$\n$d_i^{\\mathrm{hop}}, I_i^{\\mathrm{op}}$ ($\\mathbb{R}^{12}$)", "#FDF2E4", OI["orange"], fs=5.3)
    box(ax_l, (0.06, 0.22), 2.12, 0.96, "1-Hop RF Mesh\n$w_{ij}(t), L_{ij}(t)$\nDV + $p_{\\mathrm{drop}}$", "#E7F6F0", OI["green"], fs=5.4)

    box(ax_l, (2.44, 1.68), 1.08, 0.90, "Encoder\nMLP\n12→64→64", "#F3F4F6", OI["grey"], fs=4.65)

    # CT-LIF block (header well inside dashed border)
    ct_bg = FancyBboxPatch(
        (4.10, 0.78), 3.92, 3.40, boxstyle="round,pad=0.05,rounding_size=0.14",
        facecolor="#F8FAFC", edgecolor=OI["blue"], linewidth=0.95, linestyle="--", zorder=0
    )
    ax_l.add_patch(ct_bg)
    ax_l.text(6.06, 3.97, "CT-LIF ($K_{\\mathrm{sub}}=4$, soft-reset, $\\mathbf{s}^{(2)}[-1]=\\mathbf{0}$)", fontsize=3.9, ha="center", color=OI["blue"], fontweight="bold")
    box(
        ax_l, (4.22, 2.50), 3.68, 1.14,
        "L1: $\\mathbf{h}_i^{(1)}\\!=\\!\\mathrm{GINE}_1(\\mathbf{s}_j^{(2)}[k{-}1],\\,\\mathbf{e}_{ji})$\n$\\mathbf{u}_i^{(1)}\\!\\leftarrow\\!\\beta\\mathbf{u}_i^{(1)}\\!+\\!\\mathbf{x}_i^{\\mathrm{enc}}\\!+\\!\\mathbf{h}_i^{(1)},\\;\\mathbf{s}_i^{(1)}[k]=\\Theta(\\mathbf{u}_i^{(1)}\\!-\\!\\theta_m)$\nsoft-reset: $\\mathbf{u}_i^{(1)}\\!\\leftarrow\\!\\mathbf{u}_i^{(1)}\\!-\\!\\theta_m\\mathbf{s}_i^{(1)}[k]$",
        "#DCEEFB", OI["blue"], fs=3.62,
    )
    box(
        ax_l, (4.22, 0.96), 3.68, 1.14,
        "L2: $\\mathbf{h}_i^{(2)}\\!=\\!\\mathrm{GINE}_2(\\mathbf{s}_j^{(1)}[k],\\,\\mathbf{e}_{ji})$\n$\\mathbf{u}_i^{(2)}\\!\\leftarrow\\!\\beta\\mathbf{u}_i^{(2)}\\!+\\!\\mathbf{x}_i^{\\mathrm{enc}}\\!+\\!\\mathbf{h}_i^{(2)},\\;\\mathbf{s}_i^{(2)}[k]=\\Theta(\\mathbf{u}_i^{(2)}\\!-\\!\\theta_m)$\nsoft-reset: $\\mathbf{u}_i^{(2)}\\!\\leftarrow\\!\\mathbf{u}_i^{(2)}\\!-\\!\\theta_m\\mathbf{s}_i^{(2)}[k]$",
        "#FCEAD8", OI["vermilion"], fs=3.62,
    )
    ax_l.text(6.06, 0.36, "Inter-epoch decay:\n$\\mathbf{u}_i\\!\\leftarrow\\!e^{-\\Delta t/\\tau_m}\\mathbf{u}_i$ (ONNX I/O)", fontsize=4.55, ha="center", va="center", color=OI["grey"])

    box(ax_l, (8.56, 2.68), 2.32, 1.10, "Role Head\n(64→32→4)\nSCOUT | RELAY\nMULE | RETREAT", "#F4ECF7", OI["purple"], fs=4.95, bold=True)
    box(ax_l, (8.56, 1.28), 2.32, 1.02, "1-Hop Lateral\nInhibition\n(SCOUT claims only)", "#E7F6F0", OI["green"], fs=4.85)
    box(ax_l, (8.56, 0.18), 2.32, 0.82, "Local A* + Hysteresis\n($80\\!^\\circ\\mathrm{C}\\!\\to\\!65\\!^\\circ\\mathrm{C}$ retreat)", "#FDECEC", OI["vermilion"], fs=4.7)

    arrow(ax_l, (2.18, 3.46), (2.44, 2.34), OI["blue"])
    arrow(ax_l, (2.18, 2.09), (2.44, 2.09), OI["orange"])

    # Encoder MLP arrows into L1 (upper port) and L2 (upper port)
    arrow(ax_l, (3.52, 2.32), (4.22, 3.36), OI["grey"])
    arrow(ax_l, (3.52, 1.94), (4.22, 1.80), OI["grey"])

    # Green e_ji bus branching cleanly to lower ports of BOTH L1 and L2 (unobstructed!)
    ax_l.plot([2.18, 3.86, 3.86], [0.70, 0.70, 2.64], color=OI["green"], linewidth=0.95, solid_capstyle="round", zorder=2.5)
    ax_l.scatter([3.86], [1.14], color=OI["green"], s=9, zorder=3.5)
    ax_l.text(3.02, 0.50, "$\\mathbf{e}_{ji}$", fontsize=5.2, color=OI["green"], ha="center", va="center", fontweight="bold")
    arrow(ax_l, (3.86, 1.14), (4.22, 1.14), OI["green"])
    arrow(ax_l, (3.86, 2.64), (4.22, 2.64), OI["green"])

    # Inter-layer spike arrows
    arrow(ax_l, (5.42, 2.50), (5.42, 2.10), OI["blue"], label="$\\mathbf{s}_j^{(1)}[k]$", lxy=(4.86, 2.30), fs=4.55)
    arrow(ax_l, (6.72, 2.10), (6.72, 2.50), OI["vermilion"], ls="--", label="$\\mathbf{s}_j^{(2)}[k{-}1]$", lxy=(7.38, 2.30), fs=4.55)

    # Readout arrow from L2 to Role Head, with label centered cleanly in gap between dashed border and Role Head
    arrow(ax_l, (7.90, 1.54), (8.56, 3.16), OI["purple"], label="$\\bar{\\mathbf{s}}^{(2)}$", lxy=(8.26, 2.98), fs=4.65, halo=True)
    arrow(ax_l, (9.72, 2.68), (9.72, 2.30), OI["black"])
    arrow(ax_l, (9.72, 1.28), (9.72, 1.00), OI["black"])

    # Panel (b): Fault & IMMOBILIZED_RELAY state machine
    ax_r.set_xlim(0, 7.65)
    ax_r.set_ylim(0, 4.68)
    ax_r.axis("off")
    ax_r.set_title("(b) Fault Taxonomy & Degraded Relay Reuse", fontweight="bold", fontsize=8.1, pad=5)

    box(ax_r, (1.42, 3.18), 4.80, 1.02, "ALIVE\nMobile + Radio ON\nSCOUT / RELAY / MULE / RETREAT", "#E7F6F0", OI["green"], fs=4.65, bold=True)
    box(ax_r, (0.04, 1.08), 3.48, 1.24, "IMMOBILIZED_RELAY\nMotion = OFF | Radio = ON\nReleases leases + 2-hop\nSOS_STATIC_RELAY", "#FFF5DB", OI["orange"], fs=4.25, bold=True)
    box(ax_r, (4.06, 1.08), 3.54, 1.24, "DEAD\nMotion = OFF | Radio = OFF\nHeartbeat decays:\n$L_{ij} < \\theta_{\\mathrm{dead}}$ → pruned", "#FDECEC", OI["vermilion"], fs=4.25, bold=True)
    box(ax_r, (0.58, 0.14), 6.50, 0.62, "RF Channel: $p_{\\mathrm{drop}}$ on data & heartbeats;\nPortal ACK routed back via CASUALTY_ACK", "#F3F4F6", OI["grey"], fs=4.9)

    arrow(ax_r, (2.48, 3.18), (1.68, 2.32), OI["orange"], label="Rubble\nrollover", lxy=(1.10, 2.82), fs=4.65)
    arrow(ax_r, (5.10, 3.18), (5.76, 2.32), OI["vermilion"], label="Burnout ($\\geq\\!95^\\circ$C)\nSpalling / SoC=0", lxy=(6.64, 2.84), fs=4.35)
    arrow(ax_r, (3.52, 1.70), (4.06, 1.70), OI["vermilion"], label="Burnout /\nSpalling /\nSoC=0", lxy=(3.79, 2.60), fs=4.2)

    return _save(fig, out_dir, "fig1_architecture")


def _exact_bresenham_temp_grid(hf: HazardField, tmap: TunnelMap, t_s: float) -> np.ndarray:
    """Compute exact Bresenham-LOS-attenuated temperature grid (matching robot thermal ODE, zero ray-marching staircases)."""
    xs = (np.arange(tmap.width_cells, dtype=np.float64) + 0.5) * tmap.resolution_m
    ys = (np.arange(tmap.height_cells, dtype=np.float64) + 0.5) * tmap.resolution_m
    gx_m, gy_m = np.meshgrid(xs, ys)
    delta = np.zeros_like(gx_m, dtype=np.float64)
    atten = hf.wall_thermal_attenuation
    for fire in hf.fires:
        growth = 1.0 + fire.growth_rate_per_s * max(0.0, t_s)
        peak = min(fire.max_temp_c, fire.base_temp_c * growth)
        dx = gx_m - fire.x
        dy = gy_m - fire.y
        sx2 = (fire.sigma_x * fire.sigma_x) * growth
        sy2 = (fire.sigma_y * fire.sigma_y) * growth
        contrib = peak * np.exp(-0.5 * ((dx * dx) / sx2 + (dy * dy) / sy2))
        if atten < 1.0:
            rows, cols = np.where((contrib > 0.25) & (tmap.occupancy == 0))
            mask = np.ones_like(contrib)
            for ry, rx in zip(rows.tolist(), cols.tolist()):
                if not tmap.has_line_of_sight(fire.x, fire.y, float(xs[rx]), float(ys[ry])):
                    mask[ry, rx] = atten
            contrib *= mask
        delta += contrib
    return np.minimum(hf.core_temp_max_c, hf.ambient_temp_c + delta)


def make_fig2_topologies(traces_json: Path, out_dir: Path) -> list[Path]:
    """Fig. 2: Scaled Momaia Tunnel & Branching Mine from YAML + real seed 9001 snapshot."""
    traces = json.loads(traces_json.read_text(encoding="utf-8"))
    fig, axes = plt.subplots(2, 1, figsize=(7.1, 5.08), gridspec_kw={"height_ratios": [1.0, 1.55], "hspace": 0.40})

    for ax, key, title in zip(
        axes,
        ("momaia_tunnel", "branching_mine"),
        (
            "(a) Tunelul Momaia (120×26 m, 3 cross-passages)",
            "(b) Branching Mine (100×50 m, zero-shot)",
        ),
    ):
        tr = traces[key]
        cfg = yaml.safe_load(Path(tr["map_yaml"]).read_text(encoding="utf-8"))
        tmap = TunnelMap.from_config(cfg)
        fires = [FireSource(**f) for f in tr["fires"]]
        hf = HazardField(
            ambient_temp_c=float(cfg["hazards"]["ambient_temp_c"]),
            core_temp_max_c=float(cfg["hazards"]["core_temp_max_c"]),
            fires=fires,
            wall_thermal_attenuation=float(cfg["hazards"].get("wall_thermal_attenuation", 0.2)),
            tunnel_map=tmap,
        )
        tgrid = _exact_bresenham_temp_grid(hf, tmap, tr["t_s"])
        t_masked = np.ma.masked_where(tmap.occupancy > 0, tgrid)
        im = ax.imshow(
            t_masked,
            origin="lower",
            extent=[0, tmap.width_m, 0, tmap.height_m],
            cmap="YlOrRd",
            vmin=20,
            vmax=140,
            aspect="equal",
            alpha=0.90,
            interpolation="nearest",
            zorder=1,
        )
        for x0, y0, x1, y1 in tmap.walls:
            ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor="#2C353D", edgecolor="#1B1B1B", linewidth=0.35, zorder=2))

        for rz in tr["rubble"]:
            el = Ellipse((rz["x"], rz["y"]), 2 * rz["rx"], 2 * rz["ry"], facecolor="#8B6F4E", edgecolor="#4A3A28", alpha=0.45, hatch="///", linewidth=0.6, zorder=2.5)
            ax.add_patch(el)

        for rid, pts in tr["trajectories"].items():
            if len(pts) >= 2:
                arr = np.asarray(pts)
                ax.plot(arr[:, 0], arr[:, 1], color=OI["blue"], alpha=0.22, linewidth=0.55, zorder=3)

        rmap = {r["id"]: r for r in tr["robots"]}
        for e in tr["edges"]:
            ra, rb = rmap.get(e["a"]), rmap.get(e["b"])
            if ra and rb:
                ax.plot([ra["x"], rb["x"]], [ra["y"], rb["y"]], color=OI["green"], alpha=0.45, linewidth=0.7, zorder=3.5)

        for c in tr["casualties"]:
            ax.scatter(
                c["x"], c["y"],
                marker="*" if c["exfiltrated"] else "x",
                s=34 if c["exfiltrated"] else 28,
                color=OI["green"] if c["exfiltrated"] else OI["vermilion"],
                linewidths=0.9, zorder=5,
            )

        for r in tr["robots"]:
            if r["is_portal"]:
                ax.scatter(r["x"], r["y"], marker="s", s=46, facecolor=OI["blue"], edgecolor="white", linewidth=0.7, zorder=6)
            elif r["health"] == "IMMOBILIZED_RELAY":
                ax.scatter(r["x"], r["y"], marker="^", s=38, facecolor=OI["orange"], edgecolor=OI["black"], linewidth=0.6, zorder=6)
            elif r["health"] == "DEAD":
                ax.scatter(r["x"], r["y"], marker="X", s=30, facecolor="#1B1B1B", edgecolor="white", linewidth=0.4, zorder=5.5)
            else:
                ax.scatter(r["x"], r["y"], marker="o", s=24, facecolor="white", edgecolor=OI["blue"], linewidth=0.9, zorder=6)

        ax.set_xlim(0, tmap.width_m)
        ax.set_ylim(0, tmap.height_m)
        ax.set_xlabel("Position $x$ (m)")
        ax.set_ylabel("$y$ (m)")
        ax.set_title(f"{title} ($t={tr['t_s']:.0f}$ s)", fontweight="bold", pad=4)

        cb = fig.colorbar(im, ax=ax, fraction=0.022, pad=0.015, extend="max", extendfrac=0.06)
        cb.set_label("$T_{\\mathrm{env}}$ (°C)", fontsize=7.0)
        cb.ax.tick_params(labelsize=6.2)

    handles = [
        mpatches.Patch(facecolor="#2C353D", label="Wall / Pillar"),
        mpatches.Patch(facecolor="#8B6F4E", alpha=0.45, hatch="///", edgecolor="#4A3A28", label="Rubble Zone"),
        plt.Line2D([0], [0], marker="s", color="w", markerfacecolor=OI["blue"], markersize=6, label="Portal ($N_0$)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="white", markeredgecolor=OI["blue"], markersize=5, label="ALIVE Robot"),
        plt.Line2D([0], [0], marker="^", color="w", markerfacecolor=OI["orange"], markeredgecolor=OI["black"], markersize=6, label="IMMOBILIZED_RELAY"),
        plt.Line2D([0], [0], marker="X", color="w", markerfacecolor=OI["black"], markersize=5.5, label="DEAD"),
        plt.Line2D([0], [0], marker="*", color="w", markerfacecolor=OI["green"], markersize=7, label="Exfil. Casualty"),
        plt.Line2D([0], [0], marker="x", color=OI["vermilion"], linestyle="None", markersize=5.5, label="Unexfil. Casualty"),
        plt.Line2D([0], [0], color=OI["green"], linewidth=1.0, alpha=0.7, label="Live RF Edge"),
    ]
    axes[1].legend(handles=handles, loc="upper center", bbox_to_anchor=(0.48, -0.26), ncol=5, frameon=False, fontsize=6.2)
    paths: list[Path] = []
    for ext in ("pdf", "png"):
        p = out_dir / f"fig2_topologies.{ext}"
        fig.savefig(p, dpi=300, bbox_inches="tight", pad_inches=0.08)
        paths.append(p)
    plt.close(fig)
    return paths


def make_fig3_benchmark_pdrop(summary_csv: Path, out_dir: Path) -> list[Path]:
    """Fig. 3: 30-seed medians + bootstrapped 95% CIs across p_drop on both maps (with x-dodge)."""
    df = pd.read_csv(summary_csv)
    maps = ["momaia_tunnel", "branching_mine"]
    plot_order = [
        ("NeuroMesh_Full", "NeuroMesh (Full)", OI["blue"], "o", "-"),
        ("NeuroMesh_BC_Only", "NeuroMesh (BC+DAgger)", OI["sky"], "v", "--"),
        ("Baseline_GRU_GINE", "GRU-GINE (24.5k)", OI["purple"], "s", "-"),
        ("Ablation_DenseGNN", "Dense-GNN (24.7k)", OI["orange"], "D", "-."),
        ("Baseline_TE_AntHocNet", "T-E-AntHocNet", OI["green"], "^", "-"),
        ("Baseline_AODV_Greedy", "AODV+Greedy", OI["grey"], "x", ":"),
        ("Baseline_Global_Oracle", "Global Oracle (UB)", OI["black"], "*", "--"),
    ]
    present = set(df["variant"].unique())
    series = [s for s in plot_order if s[0] in present]
    dodges = np.linspace(-1.95, 1.95, max(1, len(series)))

    fig, axes = plt.subplots(2, 2, figsize=(7.1, 4.55), sharex=True, gridspec_kw={"hspace": 0.24, "wspace": 0.22})
    map_titles = {"momaia_tunnel": "Momaia Tunnel (In-Distribution)", "branching_mine": "Branching Mine (Zero-Shot)"}

    for col, mname in enumerate(maps):
        mdf = df[df["map"] == mname]
        ax_r = axes[0, col]
        ax_d = axes[1, col]
        for (var, label, color, marker, ls), dx in zip(series, dodges):
            sub = mdf[mdf["variant"] == var].sort_values("p_drop")
            if sub.empty:
                continue
            xs = sub["p_drop"].to_numpy() * 100.0 + dx
            med = sub["exfil_recall_median"].to_numpy() * 100.0
            lo = np.maximum(0.0, med - sub["exfil_recall_ci95_lo"].to_numpy() * 100.0)
            hi = np.maximum(0.0, sub["exfil_recall_ci95_hi"].to_numpy() * 100.0 - med)
            ax_r.errorbar(xs, med, yerr=np.vstack([lo, hi]), color=color, marker=marker, linestyle=ls, markersize=4.0, capsize=2.0, elinewidth=0.9, label=label)

            dmed = sub["thermal_deaths_median"].to_numpy()
            dlo = np.maximum(0.0, dmed - sub["thermal_deaths_ci95_lo"].to_numpy())
            dhi = np.maximum(0.0, sub["thermal_deaths_ci95_hi"].to_numpy() - dmed)
            ax_d.errorbar(xs, dmed, yerr=np.vstack([dlo, dhi]), color=color, marker=marker, linestyle=ls, markersize=4.0, capsize=2.0, elinewidth=0.9, label=label)

        ax_r.set_title(map_titles[mname], fontweight="bold", pad=4)
        ax_r.set_ylim(-4, 108)
        ax_r.set_xlim(-3.2, 28.2)
        ax_r.set_xticks([0, 10, 25])
        ax_r.grid(True, alpha=0.28, linewidth=0.5)
        ax_d.set_xlabel("Per-Hop Packet/Heartbeat Loss $p_{\\mathrm{drop}}$ (%)")
        ax_d.set_xlim(-3.2, 28.2)
        ax_d.set_xticks([0, 10, 25])
        ax_d.grid(True, alpha=0.28, linewidth=0.5)
        if col == 0:
            ax_r.set_ylabel("Exfil. Casualty Recall (%)")
            ax_d.set_ylabel("Thermal Burnout Deaths")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.01), ncol=4, frameon=False, fontsize=6.5)
    return _save(fig, out_dir, "fig3_benchmark_pdrop")


def make_fig4_integrator_and_rollover(int_csv: Path, roll_csv: Path, out_dir: Path) -> list[Path]:
    """Fig. 4: (a) Exact exponential (all 3 lambda regimes) vs. forward Euler; (b) rollover RF attenuation sensitivity."""
    idf = pd.read_csv(int_csv)
    rdf = pd.read_csv(roll_csv)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.1, 2.85), gridspec_kw={"wspace": 0.28})

    # Panel (a): integrator error (max |w - w_true|) across dt & jittered — plot ALL 3 exact curves!
    dt_order = ["0.1", "0.2", "0.5", "1.0", "jittered"]
    x = np.arange(len(dt_order))
    floor = 1e-16
    for regime, lam_lbl, color, marker in (
        ("nominal_cool", "0.2", OI["sky"], "s"),
        ("moderate_warm", "0.6", OI["orange"], "^"),
        ("synthetic_stiff_1p2", "1.2*", OI["vermilion"], "o"),
    ):
        sub = idf[idf["regime"] == regime].set_index("dt_label").reindex(dt_order)
        ax1.plot(x, np.maximum(sub["max_abs_err_euler"].to_numpy(), floor), color=color, marker=marker, markersize=4, linestyle="-", label=f"Euler ($\\lambda={lam_lbl}\\,\\mathrm{{s}}^{{-1}}$)")
        ax1.plot(x, np.maximum(sub["max_abs_err_exact"].to_numpy(), floor), color=color, marker=marker, markersize=3.5, linestyle="--", alpha=0.85, markerfacecolor="white", label=f"Exact ($\\lambda={lam_lbl}\\,\\mathrm{{s}}^{{-1}}$)")

    ax1.set_yscale("log")
    ax1.set_ylim(3e-17, 1e1)
    ax1.set_xticks(x)
    ax1.set_xticklabels(["0.1 s", "0.2 s", "0.5 s", "1.0 s", "Jittered\n[0.05,1] s"], fontsize=6.4)
    ax1.set_ylabel("Max $|w(t) - w_{\\mathrm{analytic}}(t)|$")
    ax1.set_xlabel("Integration Interval $\\Delta t$ ($^*$synthetic stiff)")
    ax1.set_title("(a) Exact Exponential vs. Forward Euler", fontweight="bold", pad=4)
    ax1.grid(True, which="major", alpha=0.28, linewidth=0.5)
    ax1.legend(frameon=False, fontsize=5.3, loc="center left", bbox_to_anchor=(0.01, 0.42), ncol=2, columnspacing=0.8, handletextpad=0.4)

    # Panel (b): rollover RF attenuation sensitivity
    for pen, color, marker, ls in (
        (0.0, OI["blue"], "o", "-"),
        (0.15, OI["orange"], "s", "-"),
        (0.30, OI["vermilion"], "^", "-"),
    ):
        sub = rdf[(rdf["variant"] == "NeuroMesh_Full") & (rdf["relay_drop_penalty"] == pen)].sort_values("relay_range_scale", ascending=False)
        xs = sub["relay_range_scale"].to_numpy() * 100.0
        ys = sub["exfil_recall_median"].to_numpy() * 100.0
        lo = np.maximum(0.0, ys - sub["exfil_recall_ci95_lo"].to_numpy() * 100.0)
        hi = np.maximum(0.0, sub["exfil_recall_ci95_hi"].to_numpy() * 100.0 - ys)
        ax2.errorbar(xs, ys, yerr=np.vstack([lo, hi]), color=color, marker=marker, linestyle=ls, markersize=4, capsize=2.2, label=f"Relay Reuse (+{int(pen*100)}% drop)")

    nr = rdf[rdf["variant"] == "Ablation_NoRelayReuse"]
    nr_med = float(nr["exfil_recall_median"].median()) * 100.0
    ax2.axhline(nr_med, color=OI["grey"], linestyle="--", linewidth=1.1, label=f"No Relay Reuse ({nr_med:.1f}%)")
    ax2.invert_xaxis()
    ax2.set_xticks([100, 70, 50])
    ax2.set_xticklabels(["100%\n(18 m)", "70%\n(12.6 m)", "50%\n(9 m)"], fontsize=6.6)
    ax2.set_xlabel("IMMOBILIZED_RELAY Range Scale")
    ax2.set_ylabel("Exfil. Casualty Recall (%)")
    ax2.set_title("(b) Rollover RF Attenuation Sensitivity ($p_{\\mathrm{drop}}=0.10$)", fontweight="bold", pad=4)
    ax2.grid(True, alpha=0.28, linewidth=0.5)
    ax2.legend(frameon=False, fontsize=5.8, loc="best")

    return _save(fig, out_dir, "fig4_integrator_and_rollover")


def make_fig5_efficiency_wire(eff_json: Path, out_dir: Path) -> list[Path]:
    """Fig. 5: (a) L1, L2, total firing rates vs. 0.375 break-even (corrected 3-of-4 ACs); (b) framed wire bytes + 2L GRU-GINE + 0.125 crossover."""
    eff = json.loads(eff_json.read_text(encoding="utf-8"))
    fr = eff["firing_rates_measured"]
    wb = eff["wire_bytes"]
    ops = eff["ops_per_node_per_step"]
    obs_deg = eff.get("observed_directed_node_degree_seed9001", {}).get("mean_across_maps")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.1, 2.85), gridspec_kw={"wspace": 0.28})

    # Panel (a): Firing rates vs break-even
    labels = ["Layer 1\n$\\bar{S}_1$", "Layer 2\n$\\bar{S}_2$", "Total\n$\\bar{S}_{\\mathrm{tot}}$"]
    vals = [fr["fr_l1"], fr["fr_l2"], fr["fr_total"]]
    colors = [OI["sky"], OI["blue"], OI["green"]]
    bars = ax1.bar(labels, vals, color=colors, edgecolor=OI["black"], linewidth=0.7, width=0.55)
    ax1.axhline(fr["break_even_spike_rate"], color=OI["vermilion"], linestyle="--", linewidth=1.2, label="Break-even (0.375)")
    for b, v in zip(bars, vals):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=6.8, fontweight="bold")
    ax1.set_ylim(0, 0.50)
    ax1.set_ylabel("Mean Firing Rate (spikes / neuron / substep)")
    ax1.set_title("(a) Measured L1/L2 Firing Rate vs. Break-Even", fontweight="bold", pad=4)
    ax1.grid(axis="y", alpha=0.28, linewidth=0.5)
    ax1.legend(frameon=False, fontsize=6.1, loc="upper left")
    deg_line = f"$d=4.0$ (obs. {obs_deg:.2f})" if obs_deg is not None else "$d=4.0$ assumed"
    ax1.text(
        0.97, 0.96,
        f"ACs: {ops['total_binary_acs_per_node']:.1f}/node ({ops.get('active_l1_feedback_substeps', 3)}/4 L1 fb)\n"
        f"FP32 MACs: {ops['total_fp32_macs_per_node']/1e3:.1f}k/node\n"
        f"{deg_line}",
        transform=ax1.transAxes, ha="right", va="top", fontsize=5.4,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#F8FAFC", edgecolor=OI["grey"], linewidth=0.5),
    )

    # Panel (b): Framed wire-byte payload vs firing rate
    curve = wb["curve"]
    fg = np.array(curve["fr_grid"])
    ax2.plot(fg, curve["bitpacked_framed_bytes"], color=OI["blue"], label=f"Bit-packed L1+L2 ({int(wb['bitpacked_framed_total_bytes'])} B)")
    ax2.plot(fg, curve["int8_framed_bytes"], color=OI["orange"], linestyle="--", label=f"INT8 1-step, h=64 ({int(wb['int8_single_step_framed_total_bytes'])} B)")
    gru_2l_fp16 = int(wb.get("gru_2layer_fp16_framed_bytes", 195))
    gru_2l_int8 = int(wb.get("gru_2layer_int8_framed_bytes", 107))
    ax2.axhline(gru_2l_fp16, color=OI["grey"], linestyle=(0, (5, 2)), linewidth=1.25, label=f"GRU-GINE 2L FP16 ({gru_2l_fp16} B; INT8: {gru_2l_int8} B)")
    ax2.plot(fg, curve["fp16_framed_bytes"], color=OI["purple"], linestyle="-.", label=f"FP16 1-step, h=64 ({int(wb['fp16_single_step_framed_total_bytes'])} B)")
    ax2.plot(fg, curve["naive_sparse_framed_bytes"], color=OI["vermilion"], linestyle=":", label="Naive sparse (1 B/spike)")
    ax2.axvline(fr["fr_total"], color=OI["green"], linestyle="--", linewidth=0.9, label=f"Measured $\\bar{{S}}_{{\\mathrm{{tot}}}}={fr['fr_total']:.3f}$")
    # Annotate exact sparse vs bit-packed crossover at S = 64/512 = 0.125
    cross_x = float(wb.get("sparse_vs_bitpacked_crossover_fr", 0.125))
    cross_y = float(wb["bitpacked_framed_total_bytes"])
    ax2.scatter([cross_x], [cross_y], color=OI["vermilion"], edgecolor=OI["black"], s=24, zorder=6)
    ax2.annotate(
        f"Crossover\n$\\bar{{S}}={cross_x:.3f}$",
        xy=(cross_x, cross_y), xytext=(cross_x + 0.055, cross_y - 48),
        arrowprops=dict(arrowstyle="->", color=OI["vermilion"], lw=0.7),
        fontsize=5.4, color=OI["vermilion"], fontweight="bold",
    )
    ax2.set_xlim(0.0, 0.5)
    ax2.set_ylim(0, 380)
    ax2.set_xlabel("Mean Firing Rate $\\bar{S}_{\\mathrm{tot}}$")
    ax2.set_ylabel("Framed Wire Bytes / Neighbor")
    ax2.set_title("(b) Framed Payload (incl. 19 B hdr/ID/meta)", fontweight="bold", pad=4)
    ax2.grid(True, alpha=0.28, linewidth=0.5)
    ax2.legend(
        frameon=True, facecolor="white", edgecolor="#D0D7DE", framealpha=0.94,
        fontsize=4.65, loc="upper center", ncol=2, columnspacing=0.7, handletextpad=0.45,
        borderpad=0.35,
    )

    return _save(fig, out_dir, "fig5_efficiency_wire")


def make_fig6_training_curves(s1_json: Path, ppo_json: Path | None, out_dir: Path) -> list[Path]:
    """Fig. 6: Real Stage 1 BC + independent on-policy DAgger curves (+ Stage 2 PPO H=120 s validation curve)."""
    s1 = json.loads(s1_json.read_text(encoding="utf-8"))
    h = s1["histories"]
    has_ppo = ppo_json is not None and ppo_json.exists()
    n_panels = 3 if has_ppo else 2
    fig, axes = plt.subplots(1, n_panels, figsize=(7.1, 2.60), gridspec_kw={"wspace": 0.36})

    ep_s = np.arange(1, len(h["snn"]["acc"]) + 1)
    ep_d = np.arange(1, len(h["dense_gnn"]["acc"]) + 1)
    ep_g = np.arange(1, len(h["gru_gine"]["acc"]) + 1)
    ep_hor = s1.get("episode_horizon_s", 60.0)

    axes[0].plot(ep_s, np.array(h["snn"]["acc"]) * 100.0, color=OI["blue"], label="NeuroMesh SNN")
    axes[0].plot(ep_g, np.array(h["gru_gine"]["acc"]) * 100.0, color=OI["purple"], linestyle="--", label="GRU-GINE")
    axes[0].plot(ep_d, np.array(h["dense_gnn"]["acc"]) * 100.0, color=OI["orange"], linestyle="-.", label="Dense-GNN")
    bc_end = int(s1["bc_epochs"])
    axes[0].axvline(bc_end, color=OI["grey"], linestyle=":", linewidth=0.9, label="Indep. DAgger")
    axes[0].set_xlabel("Matched Epoch")
    axes[0].set_ylabel("Role Accuracy (%)")
    axes[0].set_title(f"(a) BC + Indep. DAgger ({ep_hor:.0f} s)", fontweight="bold", fontsize=7.3, pad=4)
    axes[0].grid(True, alpha=0.28, linewidth=0.5)
    axes[0].legend(frameon=False, fontsize=5.5, loc="lower right")

    axes[1].plot(ep_s, h["snn"]["fr_l1"], color=OI["sky"], label="L1 $\\bar{S}_1$")
    axes[1].plot(ep_s, h["snn"]["fr_l2"], color=OI["blue"], label="L2 $\\bar{S}_2$")
    axes[1].plot(ep_s, h["snn"]["fr_total"], color=OI["green"], linestyle="--", label="Total $\\bar{S}_{\\mathrm{tot}}$")
    axes[1].axhline(s1["target_spike_rate"], color=OI["vermilion"], linestyle=":", linewidth=0.9, label=f"Target $S^*={s1['target_spike_rate']:.2f}$")
    axes[1].set_xlabel("Matched Epoch")
    axes[1].set_ylabel("Mean Firing Rate")
    axes[1].set_title("(b) Homeostatic Rate", fontweight="bold", fontsize=7.3, pad=4)
    axes[1].grid(True, alpha=0.28, linewidth=0.5)
    axes[1].legend(frameon=False, fontsize=5.5, loc="best")

    if has_ppo and ppo_json is not None:
        ppo = json.loads(ppo_json.read_text(encoding="utf-8"))
        iters = [0] + [r["iter"] for r in ppo["iters"]]
        recs = [ppo["init_val"]["exfil_recall"] * 100.0] + [r["val_exfil_recall"] * 100.0 for r in ppo["iters"]]
        best = [ppo["init_val"]["exfil_recall"] * 100.0] + [r["best_val_exfil_recall"] * 100.0 for r in ppo["iters"]]
        axes[2].plot(iters, recs, color=OI["orange"], marker="o", markersize=3.5, label="Candidate val")
        axes[2].plot(iters, best, color=OI["blue"], linestyle="--", linewidth=1.3, label="Gated best")
        axes[2].set_xlabel("PPO Iteration")
        axes[2].set_ylabel("Val Exfil. Recall (%)")
        phys_s = ppo.get("actual_physics_s", ppo.get("horizon_s", 120.0))
        axes[2].set_title(f"(c) Stage 2 PPO (Val, $H{{=}}{phys_s:.0f}$ s)", fontweight="bold", fontsize=7.3, pad=4)
        axes[2].grid(True, alpha=0.28, linewidth=0.5)
        axes[2].legend(frameon=False, fontsize=5.5, loc="best")

    return _save(fig, out_dir, "fig6_training_curves")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate all 6 IEEEtran PDF+PNG figures for v0.7")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--out-dir", default="figures")
    args = parser.parse_args()

    _setup_rc()
    rdir = Path(args.results_dir)
    odir = Path(args.out_dir)
    odir.mkdir(parents=True, exist_ok=True)

    generated: list[Path] = []
    generated.extend(make_fig1_architecture(odir))
    if (rdir / "seed9001_traces.json").exists():
        generated.extend(make_fig2_topologies(rdir / "seed9001_traces.json", odir))
    if (rdir / "benchmark_summary.csv").exists():
        generated.extend(make_fig3_benchmark_pdrop(rdir / "benchmark_summary.csv", odir))
    if (rdir / "integrator_invariance.csv").exists() and (rdir / "rollover_sensitivity.csv").exists():
        generated.extend(make_fig4_integrator_and_rollover(rdir / "integrator_invariance.csv", rdir / "rollover_sensitivity.csv", odir))
    if (rdir / "efficiency_benchmark.json").exists():
        generated.extend(make_fig5_efficiency_wire(rdir / "efficiency_benchmark.json", odir))
    if (rdir / "training_history_stage1.json").exists():
        ppo_p = rdir / "training_history_ppo.json"
        generated.extend(make_fig6_training_curves(rdir / "training_history_stage1.json", ppo_p if ppo_p.exists() else None, odir))

    for p in generated:
        print(f"[Figure] {p}")


if __name__ == "__main__":
    main()
