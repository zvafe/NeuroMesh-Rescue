# Changelog — NeuroMesh Paper `v0.5`

Bumped forward from immutable `v0.4/` following **Iteration 1 Cynical Critique (`REJECT`)**.

## Triggering Critique Issue IDs
- `[BLOCKER]` `B-01`, `B-02`, `B-03`, `B-04`, `B-05`, `B-06`, `B-07`
- `[MAJOR]` `M-01`, `M-02`, `M-03`, `M-04`, `M-05`, `M-06`, `M-07`, `M-08`, `M-09`
- `[MINOR]` `m-01`, `m-02`, `m-03`, `m-04`, `m-05`, `m-06`

## Planned Changes (`v0.4` → `v0.5`)
- **Codebase fixes (`code-and-viz-engineer`):**
  - Remove oracle waypoint leakage from all non-oracle variants; require explicit trained checkpoint loading (`B-02`).
  - Eliminate global ACK teleportation, global `_claimed_goals` leak, and unseeded `AODV+Greedy` drops (`B-05`, `M-01`).
  - Add decentralized distance-vector routing option, heartbeat `p_drop`, rollover task-lease release + `SOS_STATIC_RELAY`, `SoC == 0` shutdown, and `horizon_s` from YAML (`B-05`, `M-01`).
  - Fix `T-E-AntHocNet` double-penalized fatigue, unify thermal-retreat thresholds across decentralized policies, wire `resolve_lateral_inhibition` for task claims only, align `collect_demos.py` obs/label ordering with active routing/plasticity, equalize BC+DAgger budgets across SNN/DenseGNN/GRU-GINE (`B-06`, `m-05`).
  - Implement runnable Stage 2 CTDE Semi-MDP PPO CLI loop with validation gating (`B-04`).
  - Track Layer 1 + Layer 2 firing rates, carry soft-reset state cleanly across epochs, calibrate `p_drive` and add wall-attenuated fire plumes, deduplicate/rate-limit casualty retransmissions, add `decay_mode` and rollover RF attenuation parameters, fix `fault_recovery_latency_s`, add Holm–Bonferroni + rank-biserial effect sizes on all metrics (`M-02`, `M-03`, `M-04`, `M-07`).
- **New Experiments & Data:**
  - Train SNN, DenseGNN, and GRU-GINE under matched BC+DAgger budgets (+ Stage 2 Semi-MDP PPO for SNN).
  - Run 30-seed (`9001–9030`) post-audit benchmark across `momaia_tunnel` and `branching_mine` with `p_drop ∈ {0.0, 0.10, 0.25}`.
  - Run exact-vs-Euler $\Delta t$-invariance experiment (`M-09`), rollover RF attenuation sensitivity sweep (`M-06`), `symmetric_max` vs. `downstream_to` decay ablation (`M-07`), and CPU/ONNX latency + framed wire-byte benchmark (`M-02`).
- **New Figures (`figures/*.pdf`, `*.png`):**
  - `fig1_architecture`, `fig2_topologies`, `fig3_benchmark_pdrop`, `fig4_integrator_and_rollover`, `fig5_efficiency_wire`, `fig6_training_curves`.
- **Manuscript (`builder`, after code/data complete):**
  - Complete Sections I–VII, equations, tables (including `DATA_PENDING` Khepera IV skeleton), cleaned `refs.bib`, and `rebuttal_iter_1.md`.
