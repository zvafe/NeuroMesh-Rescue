# Changelog — NeuroMesh Paper `v0.6`

Bumped forward from immutable `v0.5/` following **Iteration 2 Cynical Critique (`REJECT`)**.

## Triggering Critique Issue IDs
- `[BLOCKER]` `B-06` (false `80 -> 65 °C` retreat hysteresis parity in `aodv_greedy.py` & `te_anthocnet.py`, SNN-only DAgger rollouts, 20 s demo horizon)
- `[MAJOR]` `M-02` (`ac_msg_l1` substep-0 overcount, hidden `d=4` degree, asymmetric ONNX vs. PyTorch timings)
- `[MAJOR]` `M-03` (Eq. 1 peak cap `T_core - T_amb`, Bresenham vs. 24-sample ray march)
- `[MAJOR]` `M-04` (confounded `fault_recovery_latency_s` portal-vestibule false reclamation & asymmetric anchors; Table II `p_Holm` for thermal deaths)
- `[MAJOR]` `M-09` (`final_abs_err > max_abs_err` bug in `integrator_invariance.csv` & `fig4(a)` plotting only `~2e-16`)
- `[MAJOR]` `M-10` (Eq. 10 `H_k`, `d_k`, `P_k` definitions & PPO shortcut disclosure)
- `[MAJOR]` `M-11` (Table I `Mine / 0.10` bolding, `fig1` `h_i^(2)` typo & `\theta` clash, `fig3` CI95 vs. IQR caption)
- `[MAJOR]` `M-12` (link-layer unicast+flood hop wording for $\dot{\Phi}_{ij}$)
- `[MINOR]` `m-07`, `m-08`, `m-09`, `m-10`

## Planned Changes (`v0.5` → `v0.6`)
- Add exact `80 °C -> 65 °C` retreat hysteresis latch to `AODVGreedyBaseline` and `TEAntHocNetBaseline`.
- Extend demo horizon (`60 s`, `120 × 0.5 s`) and run **independent on-policy DAgger rollouts per model** (`snn`, `dense_gnn`, `gru_gine`) using CUDA GPU acceleration on RTX 5060 Ti.
- Run Stage 2 Semi-MDP PPO (GPU-accelerated) and export ALL three learned models (`snn`, `dense_gnn`, `gru_gine`) to ONNX for symmetric CPU ONNX Runtime latency benchmarking alongside PyTorch CPU and RTX 5060 Ti CUDA.
- Fix `fault_recovery_latency_s` to exclude `RETREAT` vestibule waypoints and measure identical orphaned-task/location takeover across all policies; compute `p_Holm` on `thermal_deaths` too.
- Fix `ac_msg_l1` to count 3 active feedback substeps (`s2[-1]=0` on substep 0) and log actual mean node degree from traces.
- Fix `integrator_invariance.csv` endpoint check with `assert max_abs_err >= final_abs_err`.
- Re-run full 30-seed (`9001–9030`) benchmark suite + regenerate all 6 polished figures (`fig1` typo fix, `fig2` colorbar `extend='max'`, `fig3` x-dodge, `fig4(a)` true max error, `fig5` corrected ACs, `fig6` updated training curves).
- Revise `main.tex`, `refs.bib`, and write `rebuttal_iter_2.md` with natural IEEEtran layout (no `\baselinestretch` or `\BIBdecl` crushing hacks).
