"""Generate IEEE-ready matplotlib PDF/PNG plots and LaTeX booktabs summary tables."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def generate_figures_and_latex(summary_csv: Path, out_dir: Path) -> list[Path]:
    """Generate publication figures and LaTeX table from benchmark_summary.csv."""
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(summary_csv)
    generated: list[Path] = []

    # Fig 1: Exfiltrated Casualty Recall (grouped by topology)
    maps = list(df["map"].unique())
    variants = list(df["variant"].unique())
    x = np.arange(len(variants))
    width = 0.36 if len(maps) > 1 else 0.55

    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    for i, mname in enumerate(maps):
        sub = df[df["map"] == mname].set_index("variant").reindex(variants)
        offset = (i - 0.5 * (len(maps) - 1)) * width
        ax.bar(
            x + offset,
            sub["exfil_recall_mean"] * 100.0,
            width,
            yerr=sub["exfil_recall_ci95"] * 100.0,
            capsize=3,
            label=mname.replace("_", " ").title(),
        )
    ax.set_ylabel("Exfiltrated Casualty Recall (%)")
    ax.set_title("NeuroMesh-Rescue Benchmark (Mean ± 95% CI)")
    ax.set_xticks(x)
    ax.set_xticklabels([v.replace("_", "\n") for v in variants], fontsize=8)
    ax.set_ylim(0, 105)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()

    for ext in ("pdf", "png"):
        p = out_dir / f"fig_exfil_recall.{ext}"
        fig.savefig(p, dpi=220)
        generated.append(p)
    plt.close(fig)

    # Fig 2: Portal Coverage vs Relay Load Gini
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8))
    for mname in maps:
        sub = df[df["map"] == mname].set_index("variant").reindex(variants)
        axes[0].plot(x, sub["portal_coverage_mean"] * 100.0, marker="o", label=mname)
        axes[1].plot(x, sub["relay_load_gini_mean"], marker="s", label=mname)
    axes[0].set_ylabel("Portal Map Coverage (%)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([v.replace("_", "\n") for v in variants], fontsize=7)
    axes[0].grid(alpha=0.3)
    axes[0].legend(frameon=False)
    axes[1].set_ylabel("Relay Load Gini Coefficient")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([v.replace("_", "\n") for v in variants], fontsize=7)
    axes[1].grid(alpha=0.3)
    fig.tight_layout()

    for ext in ("pdf", "png"):
        p = out_dir / f"fig_coverage_gini.{ext}"
        fig.savefig(p, dpi=220)
        generated.append(p)
    plt.close(fig)

    # LaTeX booktabs table
    tex_lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{NeuroMesh-Rescue Multi-Seed Benchmark Results (mean $\pm$ 95\% CI).}",
        r"\label{tab:neuromesh_bench}",
        r"\begin{tabular}{llcccc}",
        r"\toprule",
        r"Topology & Variant & Recall (\%) & Cov. (\%) & Deaths & Gini \\",
        r"\midrule",
    ]
    for _, row in df.iterrows():
        m = str(row["map"]).replace("_", r"\_")
        v = str(row["variant"]).replace("_", r"\_")
        rec = f"{row['exfil_recall_mean'] * 100:.1f} $\\pm$ {row['exfil_recall_ci95'] * 100:.1f}"
        cov = f"{row['portal_coverage_mean'] * 100:.1f}"
        deaths = f"{row['thermal_deaths_mean']:.2f}"
        gini = f"{row['relay_load_gini_mean']:.2f}"
        tex_lines.append(f"{m} & {v} & {rec} & {cov} & {deaths} & {gini} \\\\")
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
