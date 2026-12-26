# NeuroMesh v1.0 Changelog (v0.8 -> v1.0)

## Summary of Upgrades

### 1. Decentralized Exploration & Procedural Maps (`neuromesh/sim/`)
- **Fixed frontier-goal thrashing (`decentralized_executor.py`):** Scouts previously checked whether the target frontier cell itself was unknown (`grid[cy, cx] != -1`). Because frontier cells are known-free cells bordering unknown space, this triggered unnecessary replanning every `0.2 s` step. v1.0 preserves goal hysteresis while the target cell remains adjacent to at least one unknown cell, cutting median lateral-inhibition conflicts by ~65% without retraining.
- **Complex procedural subterranean maps (`procedural_maps.py`, `tunnel_map.py`, `configs/procedural_complex.yaml`):** Added `TunnelMap.from_occupancy(...)` and `procedural_kind: auto` cycling across 7 subterranean layouts (`rooms`, `corridors`, `pillars`, `cross_wings`, `l_shape`, `caverns`, `organic_blobs`) at `84 m x 60 m`, `0.5 m` grid resolution, with BFS connectivity verification from the portal.

### 2. Pure-C99 Onboard Runtime for K-Team Khepera IV (`khepera_c/`)
- **Zero-dependency C99 inference engine (`snn_core.h`, `snn_core.c`, `export_c_weights.py`):** Exports all `27,047` trained float32 parameters to static C arrays (`snn_weights.h`) and executes the exact 2-layer 4-substep CT-LIF GINE cell with zero heap allocation and `< 1e-5` max logit error vs. PyTorch across 50 randomized graphs.
- **Bit-exact 83-byte CRC16 wire codec & standalone UDP daemon (`khepera_node.c`, `Makefile`):** Compiles to a `134.3 KiB` (`137,520 B`) host binary with `0.041 ms` median step latency (`0.049 ms` p95) and includes a `make khepera` target linking `libkhepera` (`kh4_set_speed`) via `arm-angstrom-linux-gnueabi-gcc` for Angstrom Linux 2.6.34 (Cortex-A8).
- **Automated 4-process UDP HIL drills (`tests/test_khepera_c_hil.py`):** Verified L1 (multi-hop target + ACK), L2 (`SIGKILL` to `2.088 s` watchdog eviction), L3 (immobilized relay `R2` commanding `0, 0` wheels while forwarding 129 spike frames and 2 relay frames with 0 CRC errors), and L4 (5 Hz real-time timing).

### 3. Publication Figures & 8-Page IEEE Conference Paper (`scripts/generate_v10_figures.py`, `paper/main.tex`)
- Generated 7 vector PDF figures directly from measured `v1.0/results/` CSVs, HIL JSON summaries, and live SNN rollouts (replacing all prototype sketches).
- Rewrote the IEEE conference paper (`v1.0/paper/main.pdf`) in clear, concise prose (median 16 words/sentence, zero sentences > 28 words), emphasizing complex procedurally generated maps, pure-C Khepera IV deployment, and clean Section II literature summaries.

### 4. Multi-Shape Generalization Retraining (`train_ctde_ppo.py`, `decentralized_executor.py`)
- **Fixed `task_head` CUDA/CPU mismatch (`decentralized_executor.py`):** Moved `task_feats` and `fr_i` to `snn_model`'s device inside `_score_with_task_head` and wired `snn_model` + `firing_rates` into PPO rollout calls so the task head actually executes during Stage 2 training.
- **Domain-randomized Multi-Shape PPO (`train_ctde_ppo.py`):** Added cycling across all 7 procedural subterranean shapes (`rooms`, `corridors`, `pillars`, `cross_wings`, `l_shape`, `caverns`, `organic_blobs`), team sizes `N ∈ {8, 12, 16}`, packet loss `p_drop ∈ {0.0, 0.05, 0.15}`, `180 s` rollout horizon, CLI reward overrides, firing-rate gating (`0.09–0.28`), thermal-death ceiling (`--max-val-deaths 4.2`), and rollback-on-regression guard.
- **Promoted winning balanced checkpoint (`neuromesh_snn_ppo_v10_balanced.pt` -> `neuromesh_snn_ppo.pt`):**
  - Old tunnel-trained checkpoint backed up to `checkpoints/neuromesh_snn_ppo_v08_tunnel.pt`.
  - Mixed validation recall rose `71.0% -> 76.7%` (`cov: 54.6% -> 57.2%`, `dth: 3.30 -> 3.50`, `fr=0.162`).
  - Re-exported `khepera_c/snn_weights.h`, updated `khepera_c/Makefile` so `make host` builds both `khepera_node` and `libsnn_core.so`, and re-verified `test_khepera_c_hil.py` (bit-exact parity, `0` CRC errors, `2.051 s` kill eviction, `0.043 ms` median step).

### 5. Unified 4-Tab Professor Showcase UI (`neuromesh/ui/swarm_dashboard.py`, `robot_inspector.py`)
- Consolidated `swarm_dashboard.py`, `robot_inspector.py`, and weight inspection from `weight_viewer.py` into one PyQt5 launcher (`python -m neuromesh.ui.swarm_dashboard`).
- Added 4 one-click demo presets (`1. Organic Cavern + Faults`, `2. Branching Mine Relay`, `3. Twin-Bore Fire`, `4. Toggle NeuroMesh <-> AODV`), all 7 procedural shapes + fixed reference maps, live `N` and `Drop%` controls, and live fault injection (`Kill`, `Immobilize [Static Relay]`, `Spike Temp`).
- Upgraded `RobotInspectorWidget` to 4 synchronized tabs: `Belief & Vitals` (private `LocalBeliefMap`, frontiers, optimistic A*), `Brain X-Ray` (4-substep L1+L2 spike raster, membranes vs. threshold, role logits), `83 B Wire & Links` (live CRC16 hex frame + 1-hop plasticity/liveness table), and `Weights` (parameter histogram + per-tensor table).

