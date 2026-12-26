# Paper State Tracker — NeuroMesh (SCSS FAC UNSTPB)

- **Active / Final Version:** **`v0.7`** (immutable baseline `v0.3` and earlier untouched; `v0.4`, `v0.5`, `v0.6` preserved)
- **Current Iteration:** **4** (of `MAX_ITERATIONS = 5`) — **LOOP TERMINATED**
- **Latest Critique Verdict:** **`PASS (Satisfied)`** (`v0.7/critique_iter_4.md` — **0 BLOCKER**, **0 MAJOR**, 2 non-blocking camera-ready MINORs: `m-10`, `m-14`)
- **LaTeX Compiler:** `/home/andy/Desktop/NeuroMesh/.tools/tectonic` (`Tectonic 0.17.0`)
- **Compile Status (`v0.7` final):** **PASS** (exit 0, **8 pages exact**, `545,757 B`, 0 errors, 0 BibTeX warnings, 0 undefined refs/citations, 0 overfull `\hbox`/`\vbox`, 37/37 `refs.bib` entries cited & matched; natural IEEEtran spacing)
- **Static Quality Scan:** 0 banned AI-isms, 0 `Crucially`, 0 contractions, 0 prose em-dashes, 0 consecutive `Furthermore`/`Moreover`/`Additionally`, 0 `\unverified{}`, 10 `\todo{}` strictly inside `DATA_PENDING` Table IV (`tab:khepera`), plus 2 literal `[TODO: ...]` author placeholders (`L29`, `L33`).

## Remaining `DATA_PENDING` / Camera-Ready Items (Non-Blocking)
- **Physical Hardware (`DATA_PENDING`):** 3-robot K-Team Khepera IV ROS 2 Jazzy live arena trials (`tab:khepera`, `main.tex:415-421`).
- **Author Metadata:** Replace `[TODO: Author Name(s)]` (`L29`) and `[TODO: author@upb.ro]` (`L33`).
- **`m-10` (Camera-ready DOI lookup):** 8 non-DOI refs (`chen2025graphgru`, `lu2026grunppo`, `kumar2026authority`, `erfaniantaghvayi2026antbp`, `xu2026tunnelfire`, `su2026dualtunnel`, `li2024spikegcl`, `cnair2026momaia`).
- **`m-14` (Optional cosmetic):** `fig1` subscript/`\bar{s}^{(2)}` nudge, `fig5(a)` title padding & `fig5(b)` legend position, `3.4 m -> 3.5 m` exact-ODE rounding (`2.0 * 1.7255 = 3.451 m`).

## Version History
| Version | Trigger / Critique IDs | Code, Data & Diagram Changes |
|---------|------------------------|------------------------------|
| `v0.3`  | Baseline (read-only)   | Untouched repo root (`paper/main.tex`, `paper/refs.bib`, `research_audit/`, `results/`, `checkpoints/`) |
| `v0.4`  | Iter 0 Bootstrap       | Branched `v0.3` + `fd5fa34` codebase; baseline audits; Iter 1 Critique (`REJECT`) |
| `v0.5`  | Iter 1 (`B-01..B-07`, `M-01..M-09`, `m-01..m-06`) | Fixed oracle leaks, mesh/channel/baseline bugs, ran 1,800-ep suite, drafted 8-p `main.tex`; Iter 2 Critique (`REJECT`) |
| `v0.6`  | Iter 2 (`B-06`, `M-02..M-04`, `M-09..M-12`, `m-07..m-10`) | Added `80->65°C` hysteresis to classical baselines, `60s` indep. on-policy DAgger, CUDA Stage 2 PPO, symmetric 3-model ONNX, uniform recovery tracker, natural IEEEtran layout; Iter 3 Critique (`REJECT`) |
| `v0.7`  | Iter 3 (`B-08`, `M-13..M-16`, `m-11..m-13`) | Fixed `sub_dt=0.1` (`120.0s` PPO clock) + assert, `ttl=16` in `T-E-AntHocNet`, 2L `GRU-GINE` `195 B`, `synthetic_stiff_1p2`, `ros2_khepera_adapter.py` scope, 47/47 pytest, polished `fig1`–`fig6`, exact `ROUND_HALF_EVEN` fixes → **Iter 4 Critique: `PASS (Satisfied)`** |
