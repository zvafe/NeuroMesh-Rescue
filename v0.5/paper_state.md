# Paper State Tracker — NeuroMesh (SCSS FAC UNSTPB)

- **Active Version:** `v0.5` (branched from immutable `v0.4/` → `v0.3/` untouched)
- **Current Iteration:** 2 (running `critique_iter_2.md`)
- **MAX_ITERATIONS:** 5
- **Latest Critique Verdict:** Iter 1 was `REJECT` (on `v0.4`) — awaiting Iter 2 verdict on `v0.5`
- **LaTeX Compiler:** `/home/andy/Desktop/NeuroMesh/.tools/tectonic` (`Tectonic 0.17.0`)
- **Compile Status (`v0.5` post-build):** **PASS** (exit 0, **8 pages exact**, 0 errors, 0 BibTeX warnings, 0 undefined refs/cites, 0 overfull `\hbox`/`\vbox`, 36/36 `refs.bib` entries cited; 3 `badness 10000` underfull hboxes + check lone bullet on p. 7–8 `main.tex:441`)
- **Static Quality Scan:** 0 banned AI-isms, 0 contractions, 0 prose em-dashes, 0 consecutive `Furthermore`/`Moreover`/`Additionally`, 0 `\unverified{}`, 10 `\todo{}` strictly inside `DATA_PENDING` Table IV (`tab:khepera`).

## Verified Results & Artifacts in `v0.5/`
- `pytest`: **38 passed, 4 warnings in 13.06s** (including `tests/test_v05_audit_fixes.py`).
- Checkpoints: `neuromesh_snn_bc.pt`, `dense_gnn_bc.pt`, `gru_gine_bc.pt`, `neuromesh_snn_ppo.pt` (val-gated, `accepted_updates=0` preserved BC+DAgger weights), `neuromesh_snn.onnx` (`max_abs_err=1.43e-06`, verified in `logs/export_onnx.log`).
- Raw/summary logs: `benchmark_raw.csv` (1,800 episodes, `16/180` nonzero `DenseGNN`, `0/180` `NoLateralInhibition`), `benchmark_summary.csv`, `run_metadata.json`, `integrator_invariance.csv`, `rollover_sensitivity.csv`, `decay_mode_ablation.csv`, `efficiency_benchmark.json` (incl. RTX 5060 Ti CUDA timings), `training_history_stage1.json`, `training_history_ppo.json`, `seed9001_traces.json`.
- Figures: `fig1_architecture` .. `fig6_training_curves` (`.pdf` + `.png`, visually inspected).

## Pending Polish Items Flagged by Iter 1 Post-Build Auditors
(To be checked alongside Iteration 2 Critique.)
1. `main.tex:117` Eq. (1): fire peak cap should be $T_{\text{core}} - T_{\text{amb}}$ (not $T_{\text{core}}$), and note Bresenham LOS for robot ODE vs. 24-sample ray march for heatmap.
2. `main.tex:296-297` Table I bolding: `Mine / 0.10` bolds `66.7` (`T-E-AntHocNet`) instead of `69.0` (`AODV+Greedy`).
3. `main.tex:166`: clarify $\dot{\Phi}_{ij}$ counts non-dropped *link-layer* acknowledged unicast AND flood hops (not end-to-end portal ACK).
4. `main.tex:219` Eq. (10): `H_k` counts `RUBBLE_ROLLOVER` events (not voluntary handoffs); `d_k` is total fleet distance (not deadhead).
5. `main.tex:375`: explicitly state assumed degree $d=4$ directed edges/node and that `gine1` uses $s^{(2)}[-1]=0$ on substep 0 (3 of 4 substeps receive spikes vs `1024 * fr_l2`).
6. Consistent rounding convention (half-up vs banker's rounding) on exact `.x5` ties in Tables I & II.
7. Minor notation/clarity: `L1+L2` -> `Layer 1+2` homeostatic loss; DAgger shared `snn` rollouts `N=14`, `lr*0.5`; PPO `H=120s`, detached per-step replay, mean log-prob; Table II `p_drop` vs Wilcoxon `p`; `k`/`r` overload; vector bolding in Eqs. (6)–(7); explicit $\hat{T}_{\text{safe}}$ and `relay_load_gini`; `on Momaia` qualifier on `p_Holm=1.5e-5`; `main.tex:441` bullet break across p. 7–8; 3 `badness 10000` underfull hboxes.

## Physical Hardware (`DATA_PENDING`)
- 3-robot K-Team Khepera IV ROS 2 Jazzy arena runs (`tab:khepera`, `main.tex:425-431`).

## Version History
| Version | Trigger / Critique IDs | Code, Data & Diagram Changes |
|---------|------------------------|------------------------------|
| `v0.3`  | Baseline (read-only)   | Untouched repo root (`paper/main.tex`, `paper/refs.bib`, `research_audit/`, `results/`, `checkpoints/`) |
| `v0.4`  | Iter 0 Bootstrap       | Branched `v0.3` + `fd5fa34` codebase; baseline TeX/bib/math audits; Iter 1 Critique (`REJECT`) |
| `v0.5`  | Iter 1 (`B-01..B-07`, `M-01..M-09`, `m-01..m-06`) | Fixed all sim/mesh/baseline/oracle-leak bugs; added Stage 2 PPO CLI; ran 1,800-ep 30-seed suite + sweeps + CUDA/ONNX latency; generated 6 vector figs; drafted complete 8-p IEEEtran `main.tex`, cleaned `refs.bib`, `rebuttal_iter_1.md` |
