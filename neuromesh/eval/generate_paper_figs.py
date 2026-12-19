"""Generate IEEE-ready matplotlib PDF/PNG plots and LaTeX booktabs summary tables."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BREAK_EVEN_SPIKE_RATE = 0.375


def generate_figures_and_latex(summary_csv: Path, out_dir: Path) -> list[Path]:
    """Generate publication figures and LaTeX table from benchmark_summary.csv."""
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(summary_csv)
    generated: list[Path] = []

    # Backward-compatible column fallbacks for older summary CSVs
    rec_col = "exfil_recall_median" if "exfil_recall_median" in df.columns else "exfil_recall_mean"
    cov_col = "portal_coverage_median" if "portal_coverage_median" in df.columns else "portal_coverage_mean"
    dth_col = "thermal_deaths_median" if "thermal_deaths_median" in df.columns else "thermal_deaths_mean"
    gini_col = "relay_load_gini_median" if "relay_load_gini_median" in df.columns else "relay_load_gini_mean"
    p_col = "wilcoxon_p_holm" if "wilcoxon_p_holm" in df.columns else "wilcoxon_p_vs_full"

    # Focus plots on p_drop == 0.0 when multiple link-drop levels are present
    plot_df = df[df["p_drop"] == 0.0] if "p_drop" in df.columns and (df["p_drop"] == 0.0).any() else df

    maps = list(plot_df["map"].unique())
    variants = list(plot_df["variant"].unique())
    x = np.arange(len(variants))
    width = 0.36 if len(maps) > 1 else 0.55

    # Fig 1: Exfiltrated Casualty Recall (Median + Bootstrapped 95% CI)
    fig, ax = plt.subplots(figsize=(10.5, 4.3))
    for i, mname in enumerate(maps):
        sub = plot_df[plot_df["map"] == mname].set_index("variant").reindex(variants)
        offset = (i - 0.5 * (len(maps) - 1)) * width
        vals = sub[rec_col].fillna(0.0).to_numpy() * 100.0
        if "exfil_recall_ci95_lo" in sub.columns and "exfil_recall_ci95_hi" in sub.columns:
            lo = np.maximum(0.0, vals - sub["exfil_recall_ci95_lo"].fillna(0.0).to_numpy() * 100.0)
            hi = np.maximum(0.0, sub["exfil_recall_ci95_hi"].fillna(0.0).to_numpy() * 100.0 - vals)
            yerr = np.vstack([lo, hi])
        else:
            yerr = sub["exfil_recall_ci95"].fillna(0.0).to_numpy() * 100.0
        ax.bar(
            x + offset,
            vals,
            width,
            yerr=yerr,
            capsize=3,
            label=mname.replace("_", " ").title(),
        )
    ax.set_ylabel("Exfiltrated Casualty Recall (%)")
    ax.set_title("NeuroMesh-Rescue Benchmark (Median ± Bootstrapped 95% CI)")
    ax.set_xticks(x)
    ax.set_xticklabels([v.replace("_", "\n") for v in variants], fontsize=7)
    ax.set_ylim(0, 105)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()

    for ext in ("pdf", "png"):
        p = out_dir / f"fig_exfil_recall.{ext}"
        fig.savefig(p, dpi=220)
        generated.append(p)
    plt.close(fig)

    # Fig 2: Portal Coverage, Relay Load Gini, and S_bar vs 0.375 Break-Even
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.8))
    for mname in maps:
        sub = plot_df[plot_df["map"] == mname].set_index("variant").reindex(variants)
        axes[0].plot(x, sub[cov_col] * 100.0, marker="o", label=mname)
        axes[1].plot(x, sub[gini_col], marker="s", label=mname)
        axes[2].plot(x, sub["mean_firing_rate"], marker="^", label=mname)
    axes[0].set_ylabel("Portal Map Coverage (%)")
    axes[0].set_title("Coverage")
    axes[1].set_ylabel("Relay Load Gini")
    axes[1].set_title("Stigmergic Load Fairness")
    axes[2].axhline(BREAK_EVEN_SPIKE_RATE, color="red", linestyle="--", label="Break-even (0.375)")
    axes[2].set_ylabel(r"Mean Firing Rate $\bar{S}$")
    axes[2].set_title("Analytical AC/EMAC Bound")
    for ax_i in axes:
        ax_i.set_xticks(x)
        ax_i.set_xticklabels([v.replace("_", "\n") for v in variants], fontsize=6)
        ax_i.grid(alpha=0.3)
        ax_i.legend(frameon=False, fontsize=7)
    fig.tight_layout()

    for ext in ("pdf", "png"):
        p = out_dir / f"fig_coverage_gini.{ext}"
        fig.savefig(p, dpi=220)
        generated.append(p)
    plt.close(fig)

    # LaTeX booktabs table (Median, IQR, Wilcoxon Holm-Bonferroni p)
    tex_lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{NeuroMesh-Rescue Multi-Seed Benchmark Results (median [IQR], Holm--Bonferroni Wilcoxon $p$).}",
        r"\label{tab:neuromesh_bench}",
        r"\begin{tabular}{llccccc}",
        r"\toprule",
        r"Topology & Variant & Recall (\%) & Cov. (\%) & Deaths & Gini & $p_{\text{Holm}}$ \\",
        r"\midrule",
    ]
    for _, row in plot_df.iterrows():
        m = str(row["map"]).replace("_", r"\_")
        v = str(row["variant"]).replace("_", r"\_")
        iqr_val = float(row["exfil_recall_iqr"]) * 100 if "exfil_recall_iqr" in row else 0.0
        rec = f"{row[rec_col] * 100:.1f} [{iqr_val:.1f}]"
        cov = f"{row[cov_col] * 100:.1f}"
        deaths = f"{row[dth_col]:.2f}"
        gini = f"{row[gini_col]:.2f}"
        p_raw = row[p_col] if p_col in row else float("nan")
        p_str = "--" if pd.isna(p_raw) else f"{float(p_raw):.3f}"
        tex_lines.append(f"{m} & {v} & {rec} & {cov} & {deaths} & {gini} & {p_str} \\\\")
    tex_lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    tex_path = out_dir / "table_benchmarks.tex"
    tex_path.write_text("\n".join(tex_lines) + "\n", encoding="utf-8")
    generated.append(tex_path)
    return generated


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate paper figures and LaTeX tables")
    parser.add_argument("--summary", default="results/benchmark_summary.csv")
    parser.add_argument("--out-dir", default="results/figs")
    args = parser.parse_args()

    outputs = generate_figures_and_latex(Path(args.summary), Path(args.out_dir))
    for p in outputs:
        print(f"[Generated] {p}")


if __name__ == "__main__":
    main()
