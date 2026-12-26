# Rebuttal — Iteration 3 (`v0.6` -> `v0.7`)

Every `[BLOCKER]`, `[MAJOR]`, and `[MINOR]` issue from [`v0.6/critique_iter_3.md`](../v0.6/critique_iter_3.md) is mapped below to its resolution status in `v0.7/`, with exact file paths, line numbers, and reproducible evidence. All edits were performed strictly inside `v0.7/`.

## Summary Table

| ID | Severity | Status | Evidence / Key Changes |
| :--- | :--- | :--- | :--- |
| **`B-08`** | BLOCKER | `FIXED` | Fixed `sub_dt = 0.1` (`5 × 0.1 == 0.5 == epoch_dt`, asserted via `math.isclose`) in `train_ctde_ppo.py`; re-ran Stage 2 PPO (`actual_physics_s = 120.0`, 2 accepted updates), affected benchmarks (1,080 rerun jobs merged into 1,980 total), diagnostics, efficiency, and figures; updated all text/tables/captions in `v0.7/main.tex` to exact `v0.7` metrics. |
| **`M-13`** | MAJOR | `FIXED` | Reported 2-layer `GRU-GINE` messaging as **`195 B` FP16** (`19 + 2×44×2`) and **`107 B` INT8** (`19 + 2×44`), clarifying `107 B` FP16 covers single-tensor `h_prev` only; disclosed **`1 B/spike` per-(layer, substep) indexing** for `naive_sparse` (`99.5 B` at `fr_tot=0.157`); updated `main.tex`, `efficiency_benchmark.json`, and `fig5(b)`. |
| **`M-14`** | MAJOR | `FIXED` | Relabeled `stiff_hot_90C` -> `synthetic_stiff_1p2` in `scripts/run_v05_diagnostics.py`, `results/integrator_invariance.csv`, `fig4(a)`, and `main.tex:354`, disclosing $\lambda = 1.2\,\text{s}^{-1}$ is $4.8\text{--}7.2\times$ Eq. (4) at $90\,^\circ\text{C}$ ($0.168\text{--}0.248\,\text{s}^{-1}$) and documenting $\eta_w=0.45$, $\dot{\Phi}=2.0$, and unclipped $[0,10]$ (`w_true(10)=3.959 > 3.0`). |
| **`M-15`** | MAJOR | `FIXED` | Passed `ttl=16` explicitly in `neuromesh/baselines/te_anthocnet.py:169,184` and re-ran `Baseline_TE_AntHocNet`; disclosed `NoThermalRot.` disables **both** learned `RETREAT` and the $80\,^\circ\text{C}$ safety reflex in Table II footnote and Sec. V-C; added physics calculation explaining 13–14 vs. 1–4 classical deaths ($dT/dt \approx 9.3\,^\circ\text{C/s}$, burnout in $\approx 1.6\,\text{s}$ / $3.2\,\text{m}$ past $80\,^\circ\text{C}$). |
| **`M-16`** | MAJOR | `FIXED` | Tightened Sec. V-E (`main.tex:399-400`) to match `ros2_khepera_adapter.py:239-265,298-302` exactly: YAML declares 7 topics (`2.0 s` timeout), while current Python adapter binds `odom`, `battery_state`, and un-namespaced `/khepera4/turned_over` (mapped to `khepera_1` pending remapping), with remaining topics, publishing, and watchdog queued for live arena integration. |
| **`m-11`** | MINOR | `FIXED` | Verified every Table I, Table II, `decay_mode`, and Table III cell programmatically using exact `Decimal` IEEE 754 `ROUND_HALF_EVEN` (`Mine/0.25` `Dense-GNN` CI lo `0.6125` -> **`61.2`**); bolded ALL tied leaders in Table I (`Mine/0.10`: `73.2` for both `Full` and `T-E-AntHocNet`; `Mine/0.25`: `70.7` for `T-E-AntHocNet`); clarified Table II bolds the reference row; narrowed Stage 1 CUDA/CPU slowdown to `2.4--2.8×` across `N=8--20` (`3.2×` only at `N=1` `Dense-GNN`). |
| **`m-12`** | MINOR | `FIXED` | Regenerated `fig1_architecture.pdf`–`fig6_training_curves.pdf` in `v0.7/figures/` (08:46) with `e_{ji}` routed to both L1 and L2, `\Theta(...)` shown, adjusted `\bar{s}^{(2)}` and `DEAD` box padding, and updated `fig2` caption to match `v0.7` `seed9001_traces.json` (`3 DEAD` Momaia, `1 DEAD` Mine, no rollover by `t=120 s`). |
| **`m-13`** | MINOR | `FIXED` | Removed stray `Crucially,` (0 hits verified); disambiguated Eq. (10) `H_n -> R^{\text{roll}}_n` and `d_n -> \ell_n` (leaving `d` for mean directed degree); footnoted `lab_khepera_3robot.yaml:45` `p_drive: 1.2` for the simulated lab thermal ODE (Table IV footnote `^\ddagger`). |
| **`m-10`** | MINOR | `PARTIAL` | Carried over transparently and acknowledged in Sec. VI (`main.tex:432`): 6 URL-only references and `cnair2026momaia` await final archival DOI/PDF metadata before camera-ready. |

---

## Detailed Verification Notes

### `B-08` — Stage 2 PPO Clock Fix (`sub_dt = 0.1 s`, True `120.0 s` Physics)
- **Code & test:** `v0.7/neuromesh/training/train_ctde_ppo.py:195,205-207,284,341-350` sets `sub_dt: float = 0.1` (`5 × 0.1 = 0.5 == epoch_dt`) with `assert math.isclose(sub_steps * sub_dt, epoch_dt, abs_tol=1e-9)`.
- **PPO outcome (`v0.7/results/training_history_ppo.json`):** `epoch_dt=0.5`, `sub_dt=0.1`, `sub_steps=5`, `steps_per_ep=240`, `horizon_s=120.0`, `actual_physics_s=120.0`, `wall_time_s=296.0`. Accepted **2 updates** (iters 1–2): val recall `46.5% -> 47.7% -> 55.3%` (cov. `50.6% -> 55.2%`), val deaths `0.5 -> 0.8 -> 2.7`. Iters 3–6 were rejected (recall `46.6%--53.6%`, deaths `1.8--5.6`).
- **Updated `main.tex` locations:**
  - Abstract (`line 38`), Contribution 3 (`line 59`), Sec. IV-D (`lines 185-199`), Fig. 2/6 captions (`lines 209,227`), Sec. V-A (`lines 221-233`).
  - Table I (`lines 237-293`) & Sec. V-B (`lines 296-298`): Momaia `66.7% / 65.2% / 56.3%` (`4.0 / 3.5 / 2.0` deaths), beats `BC_Only` on all 6 blocks (`p_Holm <= 0.0036`), `T-E-AntHocNet` (`ttl=16`) on all 3 Momaia blocks (`p_Holm <= 0.034`), `Dense-GNN` on all 3 Momaia blocks (`p_Holm <= 0.046`), `GRU-GINE` on Momaia `0.00` (`0.0206`) and `0.25` (`0.0456`; non-sig at `0.10`, `0.3421`), and `AODV+Greedy` on Momaia `0.00` (`0.0016`) and `0.10` (`0.0158`; non-sig at `0.25`, `0.1061`). Zero-shot Mine `75.0% / 73.2% / 66.7%` (`1.0 / 2.0 / 1.0` deaths): statistically tied on recall with `T-E-AntHocNet`, `AODV+Greedy`, and `GRU-GINE` (`p_Holm >= 0.258`), and `Dense-GNN` (`0.1066` / `0.0449` / `1.0000`), with **5.3–12.5× fewer thermal deaths** (`1.0–2.0` vs. `10.5–12.5`, `p_Holm <= 2.2e-5`). Note: `Mine/0.10` ties `Full` and `T-E-AntHocNet` (`73.2%`, both bolded); `Mine/0.25` leader is `T-E-AntHocNet` (`70.7%`, bolded).
  - Table II (`lines 303-333`) & Sec. V-C (`lines 335-336`): `FixedWeight` (`p_Holm >= 0.342`), `NoRelayReuse` (`p_Holm >= 0.100`, `0.547` at Momaia `0.0`), `decay_mode` (`p=0.889` at `0.0`, `0.426` at `0.1`), and `rollover_sensitivity` (`63.1%--65.2%` vs. `59.8%--64.6%`, `p_Holm=1.00`, `0.90--1.37` rollovers/ep) remain null on single-mission recall. Fixed `NoLateralInhib.` nonzero run count from stale `3/180` to verified `9/180` (`benchmark_raw.csv`).
  - Sec. V-D (`lines 364-395`) & Table III (`lines 366-392`): `fr_l1=0.149`, `fr_l2=0.165`, `fr_tot=0.157`; `d=4.0` yields `279.7 ACs` (`126.7 L1 + 153.0 L2`) and `84,864 MACs`; seed-`9001` observed `d=5.66` (`5.64` Momaia, `5.69` Mine) yields `396.1 ACs` and `89,976 MACs`; ONNX parity `1.91e-6` (SNN), `4.01e-5` (`Dense-GNN`), `1.43e-6` (`GRU-GINE`); `N=16` ONNX SNN `0.083 ms` (`6.8×` faster than CPU PyTorch `0.561 ms`, `2.3--3.4×` slower than `GRU-GINE` `0.036 ms` and `Dense-GNN` `0.025 ms`).
  - Sec. VI (`lines 427-433`) & Sec. VII (`line 438`) updated consistently.

### `M-13` — 2-Layer `GRU-GINE` Wire Payload & Sparse Framing Assumption
- Updated `main.tex:38,349,391,394,438` and Table III footnote: full 2-layer `GRU-GINE` (`h_prev` + `g` from `gru_gnn.py:82-84`) is **`195 B` FP16** (`19 + 2×44×2`) and **`107 B` INT8** (`19 + 2×44`); `107 B` FP16 represents single-tensor `h_prev` only.
- Stated explicitly that `naive_sparse = 99.5 B` (`19 + 512 × 0.1572`) assumes `1 B/spike` per-(layer, substep) indexing (9-bit flat indexing across 512 slots needs `2 B/event` or uncounted count headers).
- Verified `v0.7/figures/fig5_efficiency_wire.pdf` displays `GRU-GINE 2L FP16 (195 B; INT8: 107 B)`, `Naive sparse (1 B/spike)`, and `Measured \bar{S}_tot = 0.157`.

### `M-14` — `synthetic_stiff_1p2` & Unclipped Bounds
- Verified `v0.7/scripts/run_v05_diagnostics.py:66-91` and `v0.7/results/integrator_invariance.csv:12-16` use `synthetic_stiff_1p2` (`lambda=1.2 s^-1`).
- Computed Eq. (4) verbatim at $T=90\,^\circ\text{C}$ in Momaia: $0.1676\,\text{s}^{-1}$ ($\text{SoC}=1$) to $0.2476\,\text{s}^{-1}$ ($\text{SoC}=0$), confirming $1.2\,\text{s}^{-1}$ is **$4.85\text{--}7.16\times$** stiffer (`4.8--7.2×`).
- Updated `main.tex:343,354` disclosing $\eta_w=0.45$, $\dot{\Phi}=2.0$, and unclipped $[0,10]$ (`w_true(10)=3.959 > w_max=3.0`).

### `M-15` — `ttl=16` Parity, `NoThermalRot.` Dual-Disable, & Classical Death Physics
- Confirmed `neuromesh/baselines/te_anthocnet.py:169,184` explicitly passes `ttl=16` (`run_metadata.json:51`).
- Added Table II footnote `$^\dagger$` (`main.tex:332`) and prose (`main.tex:336`) stating `NoThermalRot.` disables **both** the learned `RETREAT` role and the $80\,^\circ\text{C}$ safety reflex.
- Added physics explanation (`main.tex:296`): inside a $180\,^\circ\text{C}$ core plume, Eq. (2) gives $dT/dt \approx (180-80)/12 + 0.5\times 2.0 \approx 9.3\,^\circ\text{C/s}$ at $80\,^\circ\text{C}$, causing burnout in $\approx 1.6\,\text{s}$ ($\approx 3.2\,\text{m}$) after the latch trips, explaining why reactive hysteresis yields 13.0–14.0 Momaia deaths (10.5–12.5 Mine) vs. 1.0–4.0 for learned policies that observe $(T_i, \dot{T}_i)$ and preemptively rotate away.

### `M-16` — `ros2_khepera_adapter.py` Scope
- Inspected `v0.7/neuromesh/adapters/ros2_khepera_adapter.py:239-265,298-302`.
- Rewrote Sec. V-E (`main.tex:399-400`) accurately distinguishing the 7-topic YAML manifest (`lab_khepera_3robot.yaml`, `2.0 s` timeout) from the currently bound subscriptions (`odom`, `battery_state`, and un-namespaced `/khepera4/turned_over` mapped to `khepera_1` pending remapping). `cliff_alert`, `target/detection`, `goal_pose`/`cmd_vel` publishing, and the `2.0 s` watchdog remain queued for live arena integration. Table IV remains `DATA_PENDING`.

### `m-11`, `m-12`, `m-13`, `m-10`
- **`m-11`:** Programmatic exact `Decimal` `ROUND_HALF_EVEN` audit detected and fixed the sole binary64-vs-decimal rounding edge (`branching_mine`, `0.25`, `Ablation_DenseGNN`, `exfil_recall_ci95_lo` = `0.6125` -> **`61.2`**). Verified all Table I bold leaders (including ties). Added `Bold = reference row` to Table II caption. Updated CUDA/CPU slowdown to `2.4--2.8×` across `N=8--20` (`3.2×` only at `N=1` `Dense-GNN`; verified exact ratios: `N=8`: `2.59–2.82×`, `N=16`: `2.38–2.58×`, `N=20`: `2.46–2.61×`, `N=1` Dense: `3.19×`).
- **`m-12`:** Regenerated `fig1`–`fig6` verified visually; updated `fig2` caption to match `v0.7` `seed9001_traces.json` (`3 DEAD` Momaia, `1 DEAD` Mine, no rollover by `t=120 s`).
- **`m-13`:** Removed stray `Crucially,` (0 hits); disambiguated Eq. (10) `H_n -> R^{\text{roll}}_n` and `d_n -> \ell_n`; footnoted `lab_khepera_3robot.yaml:45` `p_drive: 1.2` (`Table IV` footnote `^\ddagger`).
- **`m-10` (`PARTIAL`):** Explicitly retained as pending archival DOI/PDF metadata before camera-ready (noted in Sec. VI).

---

## Final Build & Automated Lint Checks

- **Compiler:** `/home/andy/Desktop/NeuroMesh/.tools/tectonic main.tex --keep-logs --outdir logs && cp logs/main.pdf main.pdf`
- **Page count:** **8 pages exact** (visually inspected all 8 pages via `pdftoppm`; balanced References on page 8 `[4]–[22]` left / `[23]–[37]` right after `[1]–[3]` start at bottom of page 7 col 2).
- **Errors / Warnings:** `0` TeX errors, `0` BibTeX warnings/errors, `0` undefined refs/citations, `0` Overfull hboxes. (Two benign `Underfull \vbox (badness 10000)` notes from standard IEEEtran float/reference column breaks; visually clean.)
- **Natural spacing:** `\baselinestretch` / `\linespread` count = **`0`**; standard `\footnotesize` bibliography.
- **Lexical discipline:** `0` banned AI-isms, `0` `Crucially`, `0` contractions, `0` prose em-dashes, `0` `\unverified{}`.
- **Bibliography:** `37` cited / `37` defined in `v0.7/refs.bib` (`0` missing, `0` unused).
