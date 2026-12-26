# Paper State Tracker — NeuroMesh (SCSS FAC UNSTPB)

- **Active Version:** `v0.4` (branched from immutable `v0.3` + read-only `git archive fd5fa34`)
- **Current Iteration:** 1 (awaiting `critique_iter_1.md`)
- **MAX_ITERATIONS:** 5
- **Latest Critique Verdict:** PENDING (Iteration 1 running)
- **LaTeX Compiler:** `/home/andy/Desktop/NeuroMesh/.tools/tectonic` (`Tectonic 0.17.0`)
- **Compile Status (Iter 0 Baseline):** FAILED (`main.tex:24` `\\[TODO: author@upb.ro]` parsed as optional dimen arg; `main.tex:121` unescaped `&` inside `\todo{}`)
- **Page Count Target:** 6–8 pages (`IEEEtran` conference format)

## Iteration 0 Audit Summary (Verified Findings)
### Bib & Fact Audit (`fact-and-bib-verifier`)
- 36 entries in `refs.bib`; 35 cited in `main.tex` (0 missing keys), 1 unused (`sheikder2026martian`).
- 10 `refs.bib` entries contain printable `[UNVERIFIED: ...]` notes; 6 contain `{others}` truncated author lists; 2 brace bugs (`Byzantine`, `Martian`); 7 use `eprint`/`archivePrefix` (ignored by `IEEEtran.bst`).
- 5 `\todo{...}`, 1 `\unverified{...}` (`main.tex:39` Tunelul Momaia), 2 raw `[TODO: ...]` author placeholders (`main.tex:20,24`).
- Minor arithmetic wording note: `1,350 m / 120 m = 11.25` (nominally 1:10, approx 1:11.25).
- Banned AI-isms: 0 | Consecutive Furthermore/Moreover/Additionally: 0 | Contractions: 0.

### Math & Code Consistency Audit (`math-consistency-auditor`)
**CRITICAL BUGS in `v0.4/neuromesh/` (from `fd5fa34`) — MUST FIX in `v0.5/` before publishing any benchmark numbers:**
1. `run_benchmarks.py` lines 425–427 never load trained checkpoints — evaluates randomly initialized weights!
2. `run_benchmarks.py` lines 245, 300–310 leak `oracle.plan(sim)` waypoints (`goal_xy`, `task_id`) to `NeuroMesh_Full`, `DenseGNN`, and `GRU-GINE` (violates decentralized exploration rule — must replace with decentralized frontier/task assignment!).
3. Inconsistent thermal-retreat thresholds: `80°C` (NNs/AODV) vs. `68.4°C` (`OracleTeacher`/`Global_Oracle`) vs. `65°C` (`T-E-AntHocNet`).
4. `run_benchmarks.py` never calls `resolve_lateral_inhibition`; string-deduping `"THERMAL_RETREAT"` / `"MULE_EXFIL"` sends second retreating robot to random free cell!
5. `SimBackend._apply_fault` does not release `MeshNetwork` task leases or emit task-release packet on rollover.
6. `T-E-AntHocNet` double-penalizes heat/SoC (`update_stigmergic_weights` + `fatigue` multiplier in `composite_link_cost`).
7. `AODV+Greedy` omits `rng=self._rng` in `route_packets`; both classical baselines leak global `_claimed_goals`.
8. `train_ctde_ppo.py` has reward/GAE/PPO utilities only, NO rollout/training CLI loop yet!
9. `train_bc_dagger.py` trains SNN for `37` epochs vs. `DenseGNN`/`GRU-GINE` for `12` epochs (unequal training budget!); `epoch_dt=0.5 s` vs eval `dt=0.2 s`; `collect_demos.py` misaligns pre-step labels with post-step graphs.
10. Heartbeats bypass `p_drop` in `update_topology_and_heartbeats`; `horizon_s=90.0` vs YAML `240.0`; `SoC=0` does not disable robot; `norm_packet_scale` unused; `firing_rate` logs Layer 2 only; `PureGINEConv` uses float32 MLP/edge_proj (caveat needed for AC/MAC bound).
11. `main.tex` missing units (`P_drive` `°C/m`, `lambda_hit` `s^-1`, `4e-5` `s^-1 °C^-1`), symbol overloads (`T`, `p`, `eta`, `lambda`, `alpha`), and undirected edge decay `max(lam_i, lam_j)`.

## Data & Evidence Inventory
- `baseline_v03_results/benchmark_*.csv` (Dec 19 04:42): **STALE / INVALID** (pre-`fd5fa34`, random weights, 6 variants only, `p_drop=0.0` only). Do NOT cite in paper!
- Physical hardware data (`DATA_PENDING`): 3-robot K-Team Khepera IV ROS 2 Jazzy arena runs.

## Version History
| Version | Trigger / Critique IDs | Code, Data & Diagram Changes |
|---------|------------------------|------------------------------|
| `v0.3`  | Baseline (read-only)   | Untouched repo root (`paper/main.tex`, `paper/refs.bib`, `research_audit/`, `results/`, `checkpoints/`) |
| `v0.4`  | Iter 0 Bootstrap       | Branched `v0.3` + `fd5fa34` post-audit codebase; ran baseline TeX, bib, and math audits |
