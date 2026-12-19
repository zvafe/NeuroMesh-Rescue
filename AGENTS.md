# NeuroMesh Workspace Rules (Exploration & Fault Reintroduction)

## 1. Preserve Decentralized Exploration (No Oracle Crutches)
- Never put `OracleTeacher` back into policy rollouts, benchmarks, or live viewers to choose robot waypoints.
- Robots must extract candidate frontiers and run optimistic A* (`find_path_optimistic`) strictly on their own `LocalBeliefMap`, replanning whenever newly observed walls block a path.
- Keep `--no-map-share` and `--no-peer-intent` ablation flags working so emergent cooperation can be isolated from map sharing and explicit peer beacons.

## 2. Reintroduce Faults One Stage at a Time
When bringing back faulty robots, add **one** mechanism per stage and re-benchmark against the fault-free `explore_snn_ppo.pt` baseline before moving on:
1. **Stage A — Silent / dead node drops:** link liveness decays cleanly; dead nodes are excluded from actions and never keep stale frontiers blocked or assigned.
2. **Stage B — Immobilized static relays:** radio-active for spike/map forwarding, excluded from mobility/waypoint dispatch.
3. **Stage C — Debris / thermal hazards:** introduce progressive heat/hazard fields only after Stages A & B preserve coverage and return rates.

## 3. Prevent Freezing & Premature Return to N0
- Do not hard-code unconditional retreat to N0 on mild risk or temporary comms loss. Route caution/risk penalties through `ConservatismConfig` (`conservatism ∈ [0.0, 1.0]`, default `0.0` = courageous exploration).
- Preserve the **retreat-or-link-and-help** rule: a `REPORTING` robot that encounters a peer within `R_comm` merges belief maps and rejoins `EXPLORING` if reachable frontiers appear (or follows an actively exploring peer when `map_share=False`).
- Keep `BaseLinkHook` (`on_explore_complete`, `try_establish_base_link`, `recall_all_alive`) decoupled from the exploration policy until base-link exfiltration is explicitly implemented.
- Always test varying `N` (small teams like `N=2, 4` where losing 1–2 robots hurts most, up to `N=16, 20`).

## 4. Training & Environment Invariants
- **No spike-count penalty** in the CTDE PPO reward; monitor `mean_firing_rate` directly instead.
- Keep **GPU acceleration** intact in `.venv`: do not let `uv pip install` replace `torch==2.14.1+cu130` (RTX 5060 Ti, CUDA 13.0) with a CPU build.
- Keep pre-collated block-diagonal GPU batches, `CentralizedCritic.forward_batch(...)`, and detached (never reset) persistent `(u1, u2)` membranes across BPTT chunks.
- Keep cooperation metrics properly bounded (e.g., `frontier_conflict_rate ∈ [0, 1]`).
- Treat `SNN_Full` herding/pack behavior as a **training/credit-assignment issue** before scaling network width beyond `hidden_dim=64`. Only widen to `128` or `3` GINE layers when adding richer inputs (hazards, battery, raw occupancy patches) or running spike-only ablations.

## 5. Verification Before Moving to the Next Stage
- Run tests with `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/pytest -v` (avoids ROS Jazzy `launch_testing` plugin conflicts).
- Run `eval_scaling.py` across `procedural`, `momaia_tunnel`, and `branching_mine` for `N ∈ {1, 2, 4, 6, 8, 12, 16, 20}` against `GreedyNearest` and `RandomFrontier`, and visually inspect `results/explore/trajectory_comparison.png` (not just scalar coverage).
- Run `weight_viewer.py --raster` (and `--3d` when checking layer activity) to confirm the SNN has healthy non-collapsed spiking activity.
