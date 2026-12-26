# Paper State Tracker — NeuroMesh (SCSS FAC UNSTPB)

- **Active Version:** `v0.6` (branched from immutable `v0.5/` → `v0.4/`, `v0.3/` untouched)
- **Current Iteration:** 3 (running `critique_iter_3.md`)
- **MAX_ITERATIONS:** 5
- **Latest Critique Verdict:** Iter 2 was `REJECT` (on `v0.5`) — awaiting Iter 3 verdict on `v0.6`
- **LaTeX Compiler:** `/home/andy/Desktop/NeuroMesh/.tools/tectonic` (`Tectonic 0.17.0`)
- **Compile Status (`v0.6` post-build):** **PASS** (exit 0, **8 pages exact**, 0 errors, 0 BibTeX warnings, 0 non-font warnings, 0 undefined refs/cites, 0 overfull `\hbox`/`\vbox`, 0 badness-10000 underfull hboxes, 37/37 `refs.bib` entries cited; natural IEEEtran spacing with no `\baselinestretch` / `\linespread` hacks).
- **Static Quality Scan:** 0 banned AI-isms, 0 contractions, 0 prose em-dashes, 0 consecutive `Furthermore`/`Moreover`/`Additionally`, 0 `\unverified{}`, 10 `\todo{}` strictly inside `DATA_PENDING` Table IV (`tab:khepera`).

## Verified Artifacts in `v0.6/`
- `pytest`: **44 passed, 8 warnings in 12.50s** (incl. `tests/test_v06_fixes.py`).
- Checkpoints & ONNX: `neuromesh_snn_bc.pt`, `neuromesh_snn_ppo.pt` (CUDA RTX 5060 Ti, 4 accepted updates, val `38.2%->57.0%`), `dense_gnn_bc.pt`, `gru_gine_bc.pt`, symmetric ONNX opset 17 exports (`neuromesh_snn.onnx`, `dense_gnn.onnx`, `gru_gine.onnx`).
- Results: `benchmark_raw.csv` (1,980 eps; `DenseGNN` `175/180` nonzero, `NoLateralInhibition` `3/180`), `benchmark_summary.csv`, `run_metadata.json`, `training_history_stage1.json`, `training_history_ppo.json`, `integrator_invariance.csv` (15/15 `max>=final`), `efficiency_benchmark.json` (incl. RTX 5060 Ti CUDA + symmetric ONNX-1T + observed deg `5.20`), `rollover_sensitivity.csv`, `decay_mode_ablation.csv`, `seed9001_traces.json`.
- Figures: `fig1_architecture` .. `fig6_training_curves` (`.pdf` + `.png`, visually inspected).

## Post-Build Audit Catches in `v0.6` (Logged for Iter 3 Critique / `v0.7` Fix)
1. **[REAL BUG — `train_ctde_ppo.py`]:** `round(epoch_dt / sub_dt) = round(0.5 / 0.2) = round(2.5) = 2` (Python banker's rounding) → PPO physics advances `0.4 s`/epoch instead of `0.5 s` (**96.0 s** actual vs `120.0 s` nominal, 25% time-base mismatch!). Fix in `v0.7` using `sub_dt = 0.1` (`5 × 0.1 = 0.5 s`, exact, matching Stage 1!).
2. **`main.tex:289` Table I rounding:** `Mine / 0.25, Dense-GNN CI lo` is `0.6125` → should be `61.2` under half-to-even (printed `61.3`).
3. **`main.tex:316` Table II bolding:** clarifies bold = proposed reference (`73.2`), or bold `75.0` (`NoRelayReuse`).
4. **`integrator_invariance.csv`:** label `stiff_hot_90C` (`λ=1.2`) clearly as synthetic stiff regime (4–7× Eq. 4 at 90 °C: `0.168–0.248 s^-1`), and note unclipped integration (`w_true_T=3.959`).
5. **Wire bytes (`main.tex:391,394`):** 2-layer `GRU-GINE` FP16 is `195 B` (`19+2×44×2`), not 1-layer `107 B`; `naive_sparse` `1 B/spike` assumes per-layer/substep framing.
6. **`te_anthocnet.py:169,184`:** passes default `ttl=12` (vs `16` for others).
7. **Latency ratio scope:** Stage 1 CUDA/CPU is `2.4–2.8×` across `N=8..20` (`3.2×` only at `N=1` Dense-GNN); note `NoThermalRot.` disables both learned `RETREAT` and `80 °C` reflex; `ros2_khepera_adapter.py` topic subscription scope; minor symbol/clarity items (`d`/`H`/`I_ext`, `fig1` `e_ji` arrow to both layers, `s[k]=\Theta(...)`).

## Version History
| Version | Trigger / Critique IDs | Code, Data & Diagram Changes |
|---------|------------------------|------------------------------|
| `v0.3`  | Baseline (read-only)   | Untouched repo root (`paper/main.tex`, `paper/refs.bib`, `research_audit/`, `results/`, `checkpoints/`) |
| `v0.4`  | Iter 0 Bootstrap       | Branched `v0.3` + `fd5fa34` codebase; baseline audits; Iter 1 Critique (`REJECT`) |
| `v0.5`  | Iter 1 (`B-01..B-07`, `M-01..M-09`, `m-01..m-06`) | Fixed oracle leaks, mesh/channel/baseline bugs, ran 1,800-ep suite, drafted 8-p `main.tex`; Iter 2 Critique (`REJECT`) |
| `v0.6`  | Iter 2 (`B-06`, `M-02..M-04`, `M-09..M-12`, `m-07..m-10`) | Added `80->65°C` hysteresis to classical baselines, `60s` indep. on-policy DAgger, CUDA Stage 2 PPO (4 accepted updates), symmetric 3-model ONNX, 3/4 L1 ACs, uniform recovery tracker, fixed `integrator_invariance`, natural IEEEtran layout |
