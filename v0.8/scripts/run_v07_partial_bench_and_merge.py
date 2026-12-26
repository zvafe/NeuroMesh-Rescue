"""v0.7 partial benchmark runner + clean merge with 5 unchanged v0.6 variants.

Re-runs ONLY the 6 affected variants (1,080 episodes) across 30 seeds (9001-9030),
both maps, and p_drop in {0.0, 0.10, 0.25} with workers=10:
  - NeuroMesh_Full
  - Ablation_FixedWeight
  - Ablation_NoRelayReuse
  - Ablation_NoThermalRotation
  - Ablation_NoLateralInhibition
  - Baseline_TE_AntHocNet

Merges with the 5 unaffected variants directly from v0.6/results/benchmark_raw.csv:
  - NeuroMesh_BC_Only
  - Ablation_DenseGNN
  - Baseline_GRU_GINE
  - Baseline_AODV_Greedy
  - Baseline_Global_Oracle

Asserts 1,980 unique (map, p_drop, variant, seed) rows, zero duplicates, zero NaNs
in exfil_recall / thermal_deaths, recomputes benchmark_summary.csv via summarize_results,
and updates run_metadata.json.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import time
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from neuromesh.eval.run_benchmarks import (
    BREAK_EVEN_SPIKE_RATE,
    DENSE_BITPACKED_BYTES,
    FP16_WIRE_BYTES,
    INT8_WIRE_BYTES,
    SPIKE_PAYLOAD_BITPACKED_BYTES,
    WIRE_FRAMING_BYTES,
    _worker_init,
    _worker_run_job,
    summarize_results,
)

AFFECTED_VARIANTS = (
    "NeuroMesh_Full",
    "Ablation_FixedWeight",
    "Ablation_NoRelayReuse",
    "Ablation_NoThermalRotation",
    "Ablation_NoLateralInhibition",
    "Baseline_TE_AntHocNet",
)

UNCHANGED_VARIANTS = (
    "NeuroMesh_BC_Only",
    "Ablation_DenseGNN",
    "Baseline_GRU_GINE",
    "Baseline_AODV_Greedy",
    "Baseline_Global_Oracle",
)

ALL_VARIANTS_ORDER = [
    "NeuroMesh_Full",
    "NeuroMesh_BC_Only",
    "Ablation_FixedWeight",
    "Ablation_NoRelayReuse",
    "Ablation_NoThermalRotation",
    "Ablation_NoLateralInhibition",
    "Ablation_DenseGNN",
    "Baseline_GRU_GINE",
    "Baseline_TE_AntHocNet",
    "Baseline_AODV_Greedy",
    "Baseline_Global_Oracle",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 6 affected v0.7 variants and merge with 5 unchanged v0.6 variants")
    parser.add_argument("--v06-raw", default="../v0.6/results/benchmark_raw.csv")
    parser.add_argument("--snn-ckpt", default="checkpoints/neuromesh_snn_ppo.pt")
    parser.add_argument("--snn-bc-ckpt", default="checkpoints/neuromesh_snn_bc.pt")
    parser.add_argument("--dense-ckpt", default="checkpoints/dense_gnn_bc.pt")
    parser.add_argument("--gru-ckpt", default="checkpoints/gru_gine_bc.pt")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--n-boot", type=int, default=10000)
    parser.add_argument("--out-dir", default="results")
    args = parser.parse_args()

    map_yamls = [Path("configs/momaia_tunnel.yaml"), Path("configs/branching_mine.yaml")]
    seeds = list(range(9001, 9031))
    p_drops = [0.0, 0.10, 0.25]

    jobs: list[dict[str, Any]] = []
    for myaml in map_yamls:
        with myaml.open("r", encoding="utf-8") as f:
            sim_cfg = yaml.safe_load(f)
        for p_drop in p_drops:
            for variant in AFFECTED_VARIANTS:
                for seed in seeds:
                    jobs.append(
                        {
                            "variant": variant,
                            "sim_cfg": sim_cfg,
                            "seed": seed,
                            "num_robots": 16,
                            "horizon_s": None,
                            "dt": 0.2,
                            "p_drop": p_drop,
                            "disable_plasticity": False,
                            "disable_thermal_rotation": False,
                            "disable_relay_reuse": False,
                            "disable_lateral_inhibition": False,
                        }
                    )

    assert len(jobs) == 1080, f"Expected 1080 jobs, got {len(jobs)}"
    print(f"[v0.7 Bench] Launching {len(jobs)} affected episodes with workers={args.workers}...")
    t0 = time.perf_counter()
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_worker_init,
        initargs=(
            str(args.snn_ckpt),
            str(args.snn_bc_ckpt),
            str(args.dense_ckpt),
            str(args.gru_ckpt),
            False,
        ),
    ) as ex:
        records = list(ex.map(_worker_run_job, jobs))
    wall_s = time.perf_counter() - t0
    new_df = pd.DataFrame(records)
    print(f"[v0.7 Bench] Finished {len(new_df)} affected episodes in {wall_s:.1f}s")

    v06_df = pd.read_csv(args.v06_raw)
    kept_df = v06_df[v06_df["variant"].isin(UNCHANGED_VARIANTS)].copy()
    assert len(kept_df) == 900, f"Expected 900 unchanged rows from v0.6, got {len(kept_df)}"

    # Ensure identical column alignment
    assert list(new_df.columns) == list(kept_df.columns), (
        f"Column mismatch: {list(new_df.columns)} vs {list(kept_df.columns)}"
    )

    merged_df = pd.concat([new_df, kept_df], ignore_index=True)

    # Strict integrity checks
    assert len(merged_df) == 1980, f"Expected 1980 merged rows, got {len(merged_df)}"
    key_cols = ["map", "p_drop", "variant", "seed"]
    dup_count = int(merged_df.duplicated(subset=key_cols).sum())
    assert dup_count == 0, f"Found {dup_count} duplicate (map, p_drop, variant, seed) rows!"
    assert int(merged_df.groupby(key_cols).ngroups) == 1980
    assert int(merged_df["exfil_recall"].isna().sum()) == 0, "NaNs found in exfil_recall!"
    assert int(merged_df["thermal_deaths"].isna().sum()) == 0, "NaNs found in thermal_deaths!"

    # Clean deterministic sort order matching ALL_VARIANTS_ORDER
    var_rank = {v: i for i, v in enumerate(ALL_VARIANTS_ORDER)}
    merged_df["_vr"] = merged_df["variant"].map(var_rank)
    merged_df = merged_df.sort_values(["map", "p_drop", "_vr", "seed"]).drop(columns=["_vr"]).reset_index(drop=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_out = out_dir / "benchmark_raw.csv"
    sum_out = out_dir / "benchmark_summary.csv"
    meta_out = out_dir / "run_metadata.json"

    summary_df = summarize_results(merged_df, ref_variant="NeuroMesh_Full", n_boot=args.n_boot)
    merged_df.to_csv(raw_out, index=False)
    summary_df.to_csv(sum_out, index=False)

    meta = {
        "version": "v0.7",
        "maps": [str(p) for p in map_yamls],
        "seeds": [9001, 9030],
        "n_seeds": 30,
        "num_robots": 16,
        "horizon_s": 240.0,
        "dt_s": 0.2,
        "p_drops": p_drops,
        "variants": ALL_VARIANTS_ORDER,
        "rerun_variants_v07": list(AFFECTED_VARIANTS),
        "merged_unchanged_variants_from_v06": list(UNCHANGED_VARIANTS),
        "v06_source_raw_csv": str(args.v06_raw),
        "fixes_applied": [
            "B-08: train_ctde_ppo.py sub_dt changed 0.2 -> 0.1 (5 x 0.1 == 0.5 == epoch_dt, true 120.0 s PPO physics) with exact assertion.",
            "M-15(1): te_anthocnet.py explicitly sets ttl=16 on MAP_PATCH and CASUALTY_REPORT packets.",
        ],
        "snn_ckpt": str(args.snn_ckpt),
        "snn_bc_ckpt": str(args.snn_bc_ckpt),
        "dense_ckpt": str(args.dense_ckpt),
        "gru_ckpt": str(args.gru_ckpt),
        "workers": args.workers,
        "n_jobs_rerun": len(jobs),
        "n_jobs_merged_total": len(merged_df),
        "n_boot": args.n_boot,
        "wall_time_s": wall_s,
        "framing_bytes": WIRE_FRAMING_BYTES,
        "spike_payload_bitpacked_bytes": SPIKE_PAYLOAD_BITPACKED_BYTES,
        "dense_bitpacked_bytes": DENSE_BITPACKED_BYTES,
        "int8_wire_bytes": INT8_WIRE_BYTES,
        "fp16_wire_bytes": FP16_WIRE_BYTES,
        "break_even_spike_rate": BREAK_EVEN_SPIKE_RATE,
        "note_no_thermal_rotation": "Ablation_NoThermalRotation disables both learned RETREAT role and 80C safety reflex.",
    }
    meta_out.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[v0.7 Merge] Saved {raw_out} ({len(merged_df)} rows), {sum_out}, {meta_out}")

    cols = [
        "map", "p_drop", "variant", "n_seeds",
        "exfil_recall_median", "exfil_recall_iqr", "exfil_recall_ci95_lo", "exfil_recall_ci95_hi",
        "exfil_recall_p_holm", "exfil_recall_r_biserial",
        "portal_coverage_median", "t80_s_median", "thermal_deaths_median",
        "relay_load_gini_median", "fault_recovery_latency_s_median", "mean_firing_rate",
    ]
    cols = [c for c in cols if c in summary_df.columns]
    print(summary_df[cols].to_string(index=False))


if __name__ == "__main__":
    main()
