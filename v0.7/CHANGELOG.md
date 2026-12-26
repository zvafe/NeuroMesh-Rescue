# Changelog — NeuroMesh Paper `v0.7`

Bumped forward from immutable `v0.6/` following **Iteration 3 Cynical Critique (`REJECT`)**.

## Triggering Critique Issue IDs
- `[BLOCKER]` `B-08` (`round(0.5 / 0.2) == 2` time-base bug in `train_ctde_ppo.py`: `96.0 s` physics vs. `120.0 s` nominal and `dt=0.5 s` membrane/GAE/reward mismatch)
- `[MAJOR]` `M-13` (2-layer `GRU-GINE` wire payload `195 B` FP16 / `107 B` INT8 vs. undercounted `107 B`; `naive_sparse` `1 B/spike` framing assumption)
- `[MAJOR]` `M-14` (`stiff_hot_90C` relabeled as `synthetic_stiff_1p2` with `eta=0.45`, `phi_rate=2.0`, unclipped `[0, 10]` disclosed)
- `[MAJOR]` `M-15` (`te_anthocnet.py` `ttl=12 -> 16`, `NoThermalRot.` dual-disable disclosure, physics explanation for 13–14 vs. 0–4 classical deaths)
- `[MAJOR]` `M-16` (tighten `ros2_khepera_adapter.py` topic/timeout claim in `main.tex` to match implemented bindings)
- `[MINOR]` `m-11` (`61.3 -> 61.2` rounding, Table II bolding rule, `2.4–2.8×` Stage 1 CUDA ratio across `N=8..20`), `m-12` (`fig1` arrows/padding + `fig2(a)` colorbar check), `m-13` (remove `Crucially,`, minor symbol polish, `lab_khepera_3robot.yaml` footnote), `m-10` (carried over camera-ready DOIs)

## Planned Changes (`v0.6` → `v0.7`)
- Fix `sub_dt = 0.1` (`5 × 0.1 = 0.5 s` exact) with assertion in `train_ctde_ppo.py` + regression test.
- Fix `ttl=16` explicitly in `te_anthocnet.py`.
- Re-run Stage 2 Semi-MDP PPO (`--device cuda`, RTX 5060 Ti), re-export `neuromesh_snn.onnx`.
- Re-run the 6 affected benchmark variants (`NeuroMesh_Full`, `Ablation_FixedWeight`, `Ablation_NoRelayReuse`, `Ablation_NoThermalRotation`, `Ablation_NoLateralInhibition`, `Baseline_TE_AntHocNet`) across all 30 seeds (`9001–9030`), both maps, and `p_drop ∈ {0.0, 0.10, 0.25}` (`1,080` episodes), merge cleanly with the 5 unchanged variants from `v0.6`, and recompute `benchmark_summary.csv`.
- Re-run `efficiency_benchmark.json` (adding 2-layer `GRU-GINE` `195 B` FP16 / `107 B` INT8), `integrator_invariance.csv` (relabeling `stiff_hot_90C` → `synthetic_stiff_1p2`), `seed9001_traces.json`, `decay_mode_ablation.csv`, and `rollover_sensitivity.csv`.
- Polish `fig1_architecture` (`e_ji` branch to `L1`, bolding, `\bar{s}^{(2)}` nudge, `DEAD` box padding, offset burnout label), `fig2(a)` colorbar top triangle, `fig4(a)` (`synthetic_stiff_1p2` label), `fig5(b)` (add `195 B` 2-layer `GRU-GINE` FP16 line), and regenerate `fig3`/`fig6` from `v0.7` data.
- Revise `main.tex`, `rebuttal_iter_3.md`, re-audit math + LaTeX, and run Iteration 4 Critique.
