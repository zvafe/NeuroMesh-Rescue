"""Generate all publication-grade vector PDF figures for the NeuroMesh v1.0 IEEE paper.

Reads measured CSV/JSON artifacts directly from v1.0/results/ and live v1.0 simulation
traces (zero hardcoded dummy numbers).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.colors import ListedColormap
import numpy as np
import torch
import yaml

from neuromesh.core.mesh_plasticity import MeshNetwork, PlasticityConfig
from neuromesh.core.snn_cell import ROLE_ORDER, NeuroMeshSNNCell, build_local_graph_tensors
from neuromesh.core.types import RobotState
from neuromesh.sim.decentralized_executor import DecentralizedExecutor
from neuromesh.sim.local_controller import LocalController
from neuromesh.sim.procedural_maps import generate_procedural_map
from neuromesh.sim.sim_backend import SimBackend
from neuromesh.sim.tunnel_map import TunnelMap

ROOT = Path(__file__).resolve().parent.parent
RES_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def make_fig1_procedural_maps() -> None:
    """2x3 gallery of complex procedurally generated subterranean maps with hazards."""
    kinds = ["rooms", "corridors", "pillars", "cross_wings", "caverns", "organic_blobs"]
    titles = [
        "(a) Multi-Room Complex",
        "(b) Interconnected Corridors",
        "(c) Pillar Hall",
        "(d) Cross-Wing Junction",
        "(e) Organic Caverns",
        "(f) Irregular Blobs",
    ]
    base_cfg = yaml.safe_load((ROOT / "configs" / "procedural_complex.yaml").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 5.2), dpi=200)
    cmap = ListedColormap(["#f8f9fa", "#343a40"])

    for idx, (ax, kind, title) in enumerate(zip(axes.flat, kinds, titles)):
        cfg = yaml.safe_load(yaml.safe_dump(base_cfg))
        cfg["map"]["procedural_kind"] = kind
        mesh = MeshNetwork(config=PlasticityConfig(), portal_id="portal")
        sim = SimBackend(cfg, num_robots=16, seed=9101 + idx, mesh=mesh)
        occ = sim.tunnel_map.occupancy
        res = sim.tunnel_map.resolution_m
        h, w = occ.shape
        ax.imshow(occ, origin="lower", extent=[0, w * res, 0, h * res], cmap=cmap, interpolation="nearest")

        # Draw fire plumes
        for f in sim.hazard_field.fires:
            ell = patches.Ellipse((f.x, f.y), f.sigma_x * 2.0, f.sigma_y * 2.0, color="#e53935", alpha=0.28)
            ax.add_patch(ell)
            ax.scatter([f.x], [f.y], c="#b71c1c", s=16, marker="^", zorder=5)

        # Draw rubble zones
        for rz in sim.hazard_field.rubble_zones:
            ell = patches.Ellipse((rz.x, rz.y), rz.rx * 2.0, rz.ry * 2.0, color="#8d6e63", alpha=0.45, hatch="///", fill=True)
            ax.add_patch(ell)

        # Draw casualties & portal
        cxs = [c.x for c in sim.ground_truth_casualties.values()]
        cys = [c.y for c in sim.ground_truth_casualties.values()]
        ax.scatter(cxs, cys, c="#1e88e5", s=14, marker="o", edgecolor="white", linewidth=0.4, zorder=6)
        px, py = sim.tunnel_map.portal_xy
        ax.scatter([px], [py], c="#2e7d32", s=45, marker="s", edgecolor="white", linewidth=0.7, zorder=7)
        ax.set_title(title, fontweight="bold", pad=4)
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")

    handles = [
        patches.Patch(facecolor="#343a40", label="Wall / rock"),
        patches.Patch(facecolor="#e53935", alpha=0.35, label="Fire plume"),
        patches.Patch(facecolor="#8d6e63", alpha=0.5, label="Rubble zone"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#1e88e5", markersize=5.5, label="Casualty target"),
        plt.Line2D([0], [0], marker="s", color="w", markerfacecolor="#2e7d32", markersize=6.5, label="Portal (Node 0)"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=5, frameon=True, facecolor="white", bbox_to_anchor=(0.5, 0.995))
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(FIG_DIR / "fig1_procedural_maps.pdf")
    fig.savefig(FIG_DIR / "fig1_procedural_maps.png")
    plt.close(fig)


def make_fig2_architecture() -> None:
    """Clean vector schematic of the 2-layer CT-LIF GINE cell and 83-byte packet layout."""
    fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(8.2, 4.3), dpi=200, gridspec_kw={"height_ratios": [2.2, 1.0]})

    # Top: Per-robot SNN dataflow
    ax = ax_top
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 3.6)
    ax.axis("off")

    def box(x, y, w, h, txt, fc, ec="#333", fs=8.0, bold=False):
        r = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.1", facecolor=fc, edgecolor=ec, linewidth=1.1)
        ax.add_patch(r)
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal")

    box(0.15, 1.55, 1.55, 1.0, "Local State\n$x_i \\in \\mathbb{R}^{12}$\n(pose, T, SoC,\nhops, frontiers)", "#eceff1", bold=False, fs=7.2)
    box(2.15, 1.65, 1.35, 0.8, "Encoder\nMLP (64)", "#e3f2fd", ec="#1565c0", bold=True)
    box(3.95, 1.55, 1.75, 1.0, "Layer 1\nGINE-1 + LIF\n$(u_1, s_1)$", "#fff3e0", ec="#e65100", bold=True)
    box(6.15, 1.55, 1.75, 1.0, "Layer 2\nGINE-2 + LIF\n$(u_2, s_2)$", "#fff3e0", ec="#e65100", bold=True)
    box(8.35, 2.05, 1.95, 0.72, "Role Head (4)\nSCOUT/RELAY/\nMULE/RETREAT", "#e8f5e9", ec="#2e7d32", bold=True, fs=7.3)
    box(8.35, 1.05, 1.95, 0.72, "Task Head (1)\n+ Lateral Inhib.\n(bid, -dist, -id)", "#e8f5e9", ec="#2e7d32", bold=True, fs=7.3)
    box(4.4, 0.18, 3.0, 0.75, "1-Hop RF Neighbors (83 B UDP)\nBinary Spikes $(s_1, s_2)$ + Edge Attr $e_{ji} \\in \\mathbb{R}^6$", "#fffde7", ec="#f9a825", bold=True, fs=7.2)

    akw = dict(arrowstyle="-|>", lw=1.2, color="#263238", mutation_scale=11)
    ax.annotate("", xy=(2.12, 2.05), xytext=(1.73, 2.05), arrowprops=akw)
    ax.annotate("", xy=(3.92, 2.05), xytext=(3.53, 2.05), arrowprops=akw)
    ax.annotate("", xy=(6.12, 2.05), xytext=(5.73, 2.05), arrowprops=akw)
    ax.annotate("", xy=(8.32, 2.41), xytext=(7.93, 2.2), arrowprops=akw)
    ax.annotate("", xy=(8.32, 1.41), xytext=(7.93, 1.9), arrowprops=akw)
    ax.annotate("", xy=(4.82, 1.52), xytext=(5.3, 0.96), arrowprops=akw)
    ax.annotate("", xy=(7.02, 1.52), xytext=(6.5, 0.96), arrowprops=akw)

    # Recurrent 4-substep feedback loop
    ax.annotate(
        "",
        xy=(4.82, 2.60),
        xytext=(7.02, 2.60),
        arrowprops=dict(arrowstyle="-|>", lw=1.15, ls="--", color="#bf360c", connectionstyle="arc3,rad=0.28", mutation_scale=11),
    )
    ax.text(5.92, 3.22, "4 internal substeps ($s_2$ feedback -> up to 8 hops/step)", ha="center", va="center", fontsize=7.6, color="#bf360c", fontweight="bold")
    ax.set_title("(a) Decentralized Per-Robot Spiking Graph Cell (27,047 Parameters)", fontweight="bold", loc="left", pad=2)

    # Bottom: Exact 83-byte wire frame bit layout (visual widths expanded on tiny header fields for legibility)
    ax2 = ax_bot
    ax2.set_xlim(0, 100)
    ax2.set_ylim(0, 1.48)
    ax2.axis("off")
    segs = [
        (0, 7, "0", "Magic\n2 B", "#cfd8dc"),
        (7, 7, "2", "Seq\n2 B", "#b0bec5"),
        (14, 8, "4", "CRC16\n2 B", "#90a4ae"),
        (22, 6, "6", "ID\n1 B", "#ffe082"),
        (28, 18, "7", "Edge Attr (6x fp16)\n12 B", "#b3e5fc"),
        (46, 27, "19", "Layer 1 Bit-Packed Spikes\n(4 substeps x 64 ch) = 32 B", "#ffcc80"),
        (73, 27, "51", "Layer 2 Bit-Packed Spikes\n(4 substeps x 64 ch) = 32 B", "#ffab91"),
    ]
    for x0, w, byte_lbl, lbl, fc in segs:
        rect = patches.Rectangle((x0, 0.28), w, 0.85, facecolor=fc, edgecolor="#37474f", linewidth=0.9)
        ax2.add_patch(rect)
        fs = 6.8 if w <= 8 else (7.2 if w <= 18 else 7.6)
        ax2.text(x0 + w / 2.0, 0.705, lbl, ha="center", va="center", fontsize=fs, fontweight="bold" if w >= 18 else "normal")
        ax2.text(x0, 0.12, byte_lbl, ha="center", va="center", fontsize=6.8, color="#455a64")
    ax2.text(100, 0.12, "83 B", ha="right", va="center", fontsize=7.0, fontweight="bold", color="#263238")
    ax2.set_title("(b) Exact 83-Byte Bit-Packed Neighbor Spike Frame (19 B Framing + 64 B Binary Payload)", fontweight="bold", loc="left", pad=2)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig2_architecture.pdf")
    fig.savefig(FIG_DIR / "fig2_architecture.png")
    plt.close(fig)


def make_fig3_belief_replan() -> None:
    """2-panel LocalBeliefMap showing optimistic A* straight through unknown, then replanning on wall hit."""
    tmap = TunnelMap(
        name="corridor_demo",
        width_m=24.0,
        height_m=12.0,
        resolution_m=0.5,
        portal_xy=(2.0, 6.0),
        walls=[(0.0, 0.0, 24.0, 0.5), (0.0, 11.5, 24.0, 12.0), (10.0, 3.5, 11.0, 8.5)],
    )
    ctrl = LocalController("R01", tmap, fov_range_m=6.0, fov_deg=110.0, num_rays=25)
    robot = RobotState(robot_id="R01", node_idx=1, x=3.5, y=6.0, theta=0.0)
    ctrl.update_sensors(robot, t=0.0, dt=0.1, nearby_targets=[])
    ctrl.set_goal((robot.x, robot.y), (18.0, 6.0))
    g1, p1 = ctrl.belief_map.grid.copy(), list(ctrl.path)

    robot.x = 7.2
    ctrl.update_sensors(robot, t=0.5, dt=0.1, nearby_targets=[])
    g2, p2 = ctrl.belief_map.grid.copy(), list(ctrl.path)

    def find_f(g):
        h, w = g.shape
        free = g[1:h-1, 1:w-1] == 0
        unk = (g[0:h-2, 1:w-1] == -1) | (g[2:h, 1:w-1] == -1) | (g[1:h-1, 0:w-2] == -1) | (g[1:h-1, 2:w] == -1)
        ys, xs = np.where(free & unk)
        return ys + 1, xs + 1

    cmap = ListedColormap(["#d3d7cf", "#ffffff", "#2e3436"])
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6), dpi=200)
    for ax, g, p, rxy, title in [
        (axes[0], g1, p1, (3.5, 6.0), "(a) Before Wall Sighting (Optimistic A*)"),
        (axes[1], g2, p2, (7.2, 6.0), "(b) After FOV Wall Hit (Auto-Replan)"),
    ]:
        h, w = g.shape
        ax.imshow(g + 1, origin="lower", extent=[0, 24.0, 0, 12.0], cmap=cmap, vmin=0, vmax=2, interpolation="nearest")
        ax.contour(np.linspace(0.25, 23.75, w), np.linspace(0.25, 11.75, h), (tmap.occupancy == 1).astype(float),
                   levels=[0.5], colors=["#e53935"], linewidths=0.9, linestyles="--", alpha=0.6)
        fy, fx = find_f(g)
        ax.scatter((fx + 0.5) * 0.5, (fy + 0.5) * 0.5, s=8, c="#00acc1", marker="s")
        pts = [rxy] + list(p)
        ax.plot([q[0] for q in pts], [q[1] for q in pts], color="#1565c0", lw=2.0)
        ax.scatter([18.0], [6.0], s=70, c="#f57c00", marker="*", zorder=6)
        ax.scatter([rxy[0]], [rxy[1]], s=55, c="#2e7d32", edgecolor="white", lw=0.8, zorder=7)
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")

    handles = [
        patches.Patch(facecolor="#d3d7cf", edgecolor="#888", label="Unknown (-1)"),
        patches.Patch(facecolor="#ffffff", edgecolor="#888", label="Known free (0)"),
        patches.Patch(facecolor="#2e3436", label="Observed wall (1)"),
        plt.Line2D([0], [0], color="#e53935", ls="--", lw=1.0, label="True wall (hidden)"),
        plt.Line2D([0], [0], marker="s", color="w", markerfacecolor="#00acc1", markersize=5.5, label="Frontier cell"),
        plt.Line2D([0], [0], color="#1565c0", lw=2.0, label="Optimistic A* path"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=6, frameon=True, facecolor="white", bbox_to_anchor=(0.5, 0.995))
    plt.tight_layout(rect=[0, 0, 1, 0.89])
    fig.savefig(FIG_DIR / "fig3_belief_map_replan.pdf")
    fig.savefig(FIG_DIR / "fig3_belief_map_replan.png")
    plt.close(fig)


def make_fig4_main_benchmark() -> None:
    """Recall & Thermal Deaths across Procedural Complex, Branching Mine, and Momaia Tunnel."""
    csv_path = RES_DIR / "v10_main" / "benchmark_summary.csv"
    with csv_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    maps = [("procedural_complex", "Procedural Complex (7 Shapes)"), ("branching_mine", "Branching Mine"), ("momaia_tunnel", "Twin-Bore Tunnel")]
    variants = [
        ("NeuroMesh_Full", "NeuroMesh SNN", "#1565c0"),
        ("Baseline_GRU_GINE", "GRU-GINE", "#00897b"),
        ("Ablation_DenseGNN", "Dense-GNN", "#7cb342"),
        ("Baseline_AODV_Greedy", "AODV+Greedy", "#fb8c00"),
        ("Baseline_TE_AntHocNet", "T-E-AntHocNet", "#e53935"),
    ]
    lookup = {(r["map"], float(r["p_drop"]), r["variant"]): r for r in rows}

    fig, axes = plt.subplots(2, 3, figsize=(10.5, 5.2), dpi=200, sharex=True)
    x = np.arange(2)  # p=0.0, p=0.25
    w = 0.15

    for col, (mkey, mtitle) in enumerate(maps):
        ax_r = axes[0, col]
        ax_d = axes[1, col]
        for vi, (vkey, vlbl, colr) in enumerate(variants):
            offs = x + (vi - 2) * w
            recs = [float(lookup[(mkey, p, vkey)]["exfil_recall_median"]) * 100.0 for p in (0.0, 0.25)]
            dths = [float(lookup[(mkey, p, vkey)]["thermal_deaths_median"]) for p in (0.0, 0.25)]
            ax_r.bar(offs, recs, width=w, color=colr, label=vlbl if col == 0 else None, edgecolor="#222", linewidth=0.4)
            ax_d.bar(offs, dths, width=w, color=colr, edgecolor="#222", linewidth=0.4)

        ax_r.set_title(mtitle, fontweight="bold")
        ax_r.set_ylim(0, 105)
        ax_r.grid(axis="y", alpha=0.25)
        ax_d.set_ylim(0, 16)
        ax_d.grid(axis="y", alpha=0.25)
        ax_d.set_xticks(x)
        ax_d.set_xticklabels(["$p_{drop}=0.0$", "$p_{drop}=0.25$"])
        if col == 0:
            ax_r.set_ylabel("Median Recall (%)")
            ax_d.set_ylabel("Median Thermal Deaths")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=True, facecolor="white", bbox_to_anchor=(0.5, 0.995))
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(FIG_DIR / "fig4_main_benchmark.pdf")
    fig.savefig(FIG_DIR / "fig4_main_benchmark.png")
    plt.close(fig)


def make_fig5_scaling_and_ablations() -> None:
    """Left: Team-size scaling N=3,8,16 on Procedural Complex. Right: Ablation study."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.6), dpi=200)

    ns = [3, 8, 16]
    series = {
        "NeuroMesh_Full": ("NeuroMesh SNN", "#1565c0", "o"),
        "Baseline_GRU_GINE": ("GRU-GINE", "#00897b", "s"),
        "Baseline_AODV_Greedy": ("AODV+Greedy", "#fb8c00", "^"),
    }
    for vkey, (lbl, colr, mk) in series.items():
        ys = []
        for n in ns:
            with (RES_DIR / f"v10_scaling_N{n}" / "benchmark_summary.csv").open() as f:
                for r in csv.DictReader(f):
                    if r["variant"] == vkey:
                        ys.append(float(r["exfil_recall_median"]) * 100.0)
        ax1.plot(ns, ys, marker=mk, color=colr, lw=2.0, markersize=6, label=lbl)
    ax1.set_title("(a) Team-Size Scaling (Procedural Complex)", fontweight="bold")
    ax1.set_xlabel("Number of Robots ($N$)")
    ax1.set_ylabel("Median Casualty Recall (%)")
    ax1.set_xticks(ns)
    ax1.set_ylim(0, 100)
    ax1.grid(True, alpha=0.25)
    ax1.legend(frameon=True, facecolor="white")

    # Right: Ablation study on procedural_complex
    with (RES_DIR / "v10_ablations" / "benchmark_summary.csv").open() as f:
        ab_rows = {r["variant"]: r for r in csv.DictReader(f)}
    ab_order = [
        ("NeuroMesh_Full", "Full v1.0"),
        ("Ablation_FixedWeight", "Fixed Weights"),
        ("Ablation_NoRelayReuse", "No Relay Reuse"),
        ("Ablation_NoThermalRotation", "No Thermal Rot."),
        ("Ablation_NoLateralInhibition", "No Lat. Inhib."),
        ("NeuroMesh_BC_Only", "BC Only"),
    ]
    y_pos = np.arange(len(ab_order))
    recs = [float(ab_rows[k]["exfil_recall_median"]) * 100.0 for k, _ in ab_order]
    covs = [float(ab_rows[k]["portal_coverage_median"]) * 100.0 for k, _ in ab_order]
    ax2.barh(y_pos - 0.18, recs, height=0.35, color="#1565c0", label="Median Recall (%)")
    ax2.barh(y_pos + 0.18, covs, height=0.35, color="#4fc3f7", label="Portal Coverage (%)")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([lbl for _, lbl in ab_order])
    ax2.invert_yaxis()
    ax2.set_xlim(0, 100)
    ax2.set_xlabel("Percentage (%)")
    ax2.set_title("(b) Component Ablations (Procedural Complex)", fontweight="bold")
    ax2.grid(axis="x", alpha=0.25)
    ax2.legend(loc="lower right", frameon=True, facecolor="white")

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig5_scaling_and_ablations.pdf")
    fig.savefig(FIG_DIR / "fig5_scaling_and_ablations.png")
    plt.close(fig)


def make_fig6_efficiency_and_c_hil() -> None:
    """Left: Wire bytes vs firing rate. Right: Pure-C vs ONNX/PyTorch latency & live UDP watchdog."""
    eff = json.loads((RES_DIR / "efficiency_benchmark.json").read_text(encoding="utf-8"))
    hil = json.loads((RES_DIR / "khepera_hil" / "hil_summary.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.6), dpi=200)
    curve = eff["wire_bytes"]["curve"]
    fr = np.array(curve["fr_grid"])
    ax1.plot(fr, curve["fp16_framed_bytes"], "--", color="#e53935", lw=1.6, label="Dense FP16 (275 B)")
    ax1.plot(fr, curve["gru_2layer_fp16_framed_bytes"], "-.", color="#8e24aa", lw=1.6, label="GRU-GINE FP16 (195 B)")
    ax1.plot(fr, curve["int8_framed_bytes"], ":", color="#fb8c00", lw=1.8, label="Dense INT8 (147 B)")
    ax1.plot(fr, curve["naive_sparse_framed_bytes"], "-", color="#546e7a", lw=1.5, label="Naive Sparse Index")
    ax1.plot(fr, curve["bitpacked_framed_bytes"], "-", color="#1565c0", lw=2.3, label="Bit-Packed SNN (83 B)")
    fr_meas = eff["firing_rates_measured"]["fr_total"]
    ax1.axvline(fr_meas, color="#2e7d32", ls="--", lw=1.1)
    ax1.text(fr_meas + 0.01, 235, f"Measured\nFR={fr_meas:.3f}", fontsize=7.2, color="#2e7d32", fontweight="bold")
    ax1.set_title("(a) Per-Neighbor Wire Payload vs. Firing Rate", fontweight="bold")
    ax1.set_xlabel("Mean Firing Rate")
    ax1.set_ylabel("Framed Packet Size (Bytes)")
    ax1.set_xlim(0, 0.45)
    ax1.set_ylim(0, 295)
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", fontsize=6.9)

    # Right: Single-node inference latency comparison (log scale)
    lat1 = eff["latency_cpu_1thread"]["1"]
    names = ["Pure-C\nKhepera HIL", "ONNX\nSNN", "ONNX\nGRU-GINE", "ONNX\nDense-GNN", "PyTorch\nSNN"]
    vals = [
        hil["l4_step_ms_median"],
        lat1["onnx_snn"]["median_ms"],
        lat1["onnx_gru_gine"]["median_ms"],
        lat1["onnx_dense_gnn"]["median_ms"],
        lat1["pytorch_snn"]["median_ms"],
    ]
    colors = ["#2e7d32", "#1565c0", "#00897b", "#7cb342", "#90a4ae"]
    bars = ax2.bar(names, vals, color=colors, edgecolor="#222", linewidth=0.5)
    for b, v in zip(bars, vals):
        ax2.text(b.get_x() + b.get_width() / 2.0, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax2.set_title("(b) Single-Node Step Latency (1 CPU Thread)", fontweight="bold")
    ax2.set_ylabel("Median Step Latency (ms)")
    ax2.set_ylim(0, max(vals) * 1.18)
    ax2.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig6_efficiency_and_c_hil.pdf")
    fig.savefig(FIG_DIR / "fig6_efficiency_and_c_hil.png")
    plt.close(fig)


def make_fig7_snn_brain_xray() -> None:
    """Real live SNN spike raster (L1+L2, 4 substeps) & membrane voltage traces on a procedural cavern."""
    base_cfg = yaml.safe_load((ROOT / "configs" / "procedural_complex.yaml").read_text(encoding="utf-8"))
    base_cfg["map"]["procedural_kind"] = "caverns"
    mesh = MeshNetwork(config=PlasticityConfig(), portal_id="portal")
    sim = SimBackend(base_cfg, num_robots=12, seed=9105, mesh=mesh)
    ex = DecentralizedExecutor(seed=9105)

    snn = NeuroMeshSNNCell(hidden_dim=64)
    snn.load_state_dict(torch.load(ROOT / "checkpoints" / "neuromesh_snn_ppo.pt", map_location="cpu", weights_only=True))
    snn.eval()

    rng = np.random.default_rng(9105)
    dt = 0.2
    mesh.update_topology_and_heartbeats(sim.get_active_edges(), sim.robots, sim.time_s, dt, rng=rng, dv_rounds=2)
    u1, u2 = snn.init_membranes(len(sim.robots))
    prev_ids: list[str] = []

    s2_hist = []
    u2_hist = []
    t_hist = []
    target_rid = "R01"

    for step in range(80):
        sim.step(dt=dt, enable_random_faults=False)
        mesh.update_topology_and_heartbeats(sim.get_active_edges(), sim.robots, sim.time_s, dt, rng=rng)
        nids, x, ei, ea = build_local_graph_tensors(
            sim.robots, mesh, sim.tunnel_map.width_m, sim.tunnel_map.height_m,
            sim.r_comm_m, sim.hazard_field.ambient_temp_c, sim.hazard_field.temp_lethal_c,
            controllers=sim.controllers,
        )
        idx_map = {nid: i for i, nid in enumerate(prev_ids)}
        nu1 = torch.zeros((len(nids), 64))
        nu2 = torch.zeros((len(nids), 64))
        for j, nid in enumerate(nids):
            if nid in idx_map:
                nu1[j] = u1[idx_map[nid]]
                nu2[j] = u2[idx_map[nid]]
        with torch.no_grad():
            out = snn.forward_with_traces(x, ei, ea, nu1, nu2, torch.tensor(dt))
        u1, u2, prev_ids = out["u1_out"], out["u2_out"], nids
        if target_rid in nids:
            ti = nids.index(target_rid)
            # [4, 64]
            s2_hist.append(out["s2_trace"][:, ti, :].numpy())
            u2_hist.append(out["u2_trace"][-1, ti, :].numpy())
            t_hist.append(sim.time_s)
        roles = {rid: ROLE_ORDER[int(out["logits"][i].argmax().item())] for i, rid in enumerate(nids) if sim.robots[rid].is_mobile}
        ex.apply_roles(sim, mesh, roles, snn_model=snn, firing_rates={nid: out["fr_l2"][i] for i, nid in enumerate(nids)})

    s2_mat = np.concatenate(s2_hist, axis=0)  # [320, 64]
    u2_mat = np.stack(u2_hist, axis=0)        # [80, 64]
    t_arr = np.array(t_hist)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.8, 4.4), dpi=200, gridspec_kw={"height_ratios": [1.3, 1.0]})
    spk_t, spk_ch = np.where(s2_mat > 0.5)
    ax1.scatter(spk_t * (dt / 4.0), spk_ch, s=2.2, c="#1565c0", marker="|")
    ax1.set_xlim(0, t_arr[-1])
    ax1.set_ylim(-1, 64)
    ax1.set_ylabel("Layer-2 Channel")
    ax1.set_title("(a) Robot R01 Live Layer-2 Binary Spike Raster (4 Substeps / Step, Cavern Map)", fontweight="bold", loc="left")
    ax1.grid(axis="x", alpha=0.2)

    # Pick 4 intermittent (event-driven) channels that cross theta=1.0 rather than saturated tonic channels
    ch_fr = s2_mat.mean(axis=0)
    intermittent = [c for c in range(64) if 0.08 <= ch_fr[c] <= 0.75]
    if len(intermittent) >= 4:
        intermittent.sort(key=lambda c: abs(ch_fr[c] - 0.35))
        chosen = intermittent[:4]
    else:
        chosen = list(np.argsort(ch_fr)[-4:][::-1])
    cols = ["#1565c0", "#e53935", "#2e7d32", "#fb8c00"]
    y_min, y_max = 0.0, 1.5
    for ch, c in zip(chosen, cols):
        vals = u2_mat[:, ch]
        y_min = min(y_min, float(vals.min()))
        y_max = max(y_max, float(vals.max()))
        ax2.plot(t_arr, vals, lw=1.35, color=c, label=f"Ch {int(ch)} (FR={ch_fr[ch]:.2f})")
    ax2.axhline(1.0, color="#263238", ls="--", lw=1.1, label="Threshold $\\theta = 1.0$")
    ax2.set_xlim(0, t_arr[-1])
    span = max(y_max - y_min, 1.0)
    ax2.set_ylim(y_min - 0.1 * span, y_max + 0.35 * span)
    ax2.set_xlabel("Mission Time (s)")
    ax2.set_ylabel("Membrane $u_2$")
    ax2.set_title("(b) Intermittent Layer-2 Membrane Voltages Crossing Threshold $\\theta = 1.0$", fontweight="bold", loc="left")
    ax2.grid(True, alpha=0.25)
    ax2.legend(loc="upper center", ncol=5, frameon=True, facecolor="white", fontsize=6.8)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig7_snn_brain_xray.pdf")
    fig.savefig(FIG_DIR / "fig7_snn_brain_xray.png")
    plt.close(fig)


def main() -> None:
    print("Generating fig1_procedural_maps...")
    make_fig1_procedural_maps()
    print("Generating fig2_architecture...")
    make_fig2_architecture()
    print("Generating fig3_belief_map_replan...")
    make_fig3_belief_replan()
    print("Generating fig4_main_benchmark...")
    make_fig4_main_benchmark()
    print("Generating fig5_scaling_and_ablations...")
    make_fig5_scaling_and_ablations()
    print("Generating fig6_efficiency_and_c_hil...")
    make_fig6_efficiency_and_c_hil()
    print("Generating fig7_snn_brain_xray...")
    make_fig7_snn_brain_xray()
    print(f"All 7 figures saved to {FIG_DIR}")


if __name__ == "__main__":
    main()
