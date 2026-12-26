# Changelog — NeuroMesh `v0.8`

Bumped forward from immutable `v0.7/` following the `v0.8` AI Coding Agent Handoff specification.

## Summary of Changes (`v0.7` → `v0.8`)

### Workstream 1: Zero Simulation Decentralization Leaks (P0)
- **Belief-Map Optimistic A\* (`neuromesh/sim/local_controller.py`, `neuromesh/sim/decentralized_executor.py`):**
  - Ported `find_path_optimistic`, `_astar_belief` (flat-bytes 8-connected A* with anti-corner-cutting and belief-only wall clearance penalty), `segment_blocked_by_wall`, `is_path_blocked`, and `nearest_passable_world` into `LocalBeliefMap`.
  - Replaced `tunnel_map.find_path()` and `tunnel_map.is_free()` planning/filtering calls with strictly local `LocalBeliefMap` queries and automatic `replan_if_blocked()` triggered via `wall_version` whenever FOV raycasts or merged patches reveal blocking walls.
  - Renamed sensor/collision-only map reference in `LocalController` to `_physics_map`.
- **Lateral-Inhibition Strict Total Order (`neuromesh/core/snn_cell.py`, `neuromesh/sim/decentralized_executor.py`):**
  - Updated `resolve_lateral_inhibition()` to accept optional `dist_to_target` (4-tuples, backward compatible with 3-tuples) and use strict total-order tie-breaking `(bid, -dist_to_target, -robot_id)`.
  - Removed dead variables `claims_by_cluster` and `seen_pairs`.
  - Wired `NeuroMeshSNNCell.score_tasks()` (`task_head`) into `DecentralizedExecutor._pick_frontier_candidates()` as a bounded `0.5 * tanh(...)` learned affinity term (preserving full `v0.7` checkpoint compatibility).
- **Partition-Tolerant TTL-Backed Task Leases (`neuromesh/core/mesh_plasticity.py`, `neuromesh/core/types.py`, `neuromesh/sim/sim_backend.py`):**
  - Added `PacketType.TASK_RELEASE` and explicit `Task` fields (`lease_seq`, `lease_ttl_s`, `state`).
  - Replaced global `_peer_leased_tasks` dict and global mutation in `release_all_task_leases()` with strictly local per-node tables (`node_local_lease`, `node_heard_leases`).
  - Leases are gossiped only across non-dropped live 1-hop heartbeats, decay locally per node via TTL, and expire/orphan independently across disconnected RF partitions.
  - On `RUBBLE_ROLLOVER` (`SOS_STATIC_RELAY`) or `RETREAT` (`TASK_RELEASE`), reachable neighbors receive exact released `task_coords` over RF hops and materialize orphaned tasks locally with a `+15.0` priority boost.

### Workstream 2: Power-Aware Task Allocation & Portal Charging Dock (P0)
- **Portal Charging Dock (`neuromesh/sim/sim_backend.py`):**
  - Added `is_charging_zone()`, `charging_rate_per_s = 0.025`, `charging_radius_m = 6.0`, `battery_drain_scale` (CLI `--battery-drain-scale`), and `RobotState.is_charging`.
  - Stationary `RETREAT` robots docked inside the portal vestibule recharge up to `100%`.
- **Low-SoC Hysteresis Latch & Power-Aware Bidding (`neuromesh/sim/decentralized_executor.py`):**
  - Added low-SoC latch triggering `RETREAT` + `TASK_RELEASE` at `SoC <= 0.25` or `SoC < est_return_cost + 0.10`, clearing only when `SoC >= 0.85` inside the portal dock.
  - Scaled `SCOUT` distance penalties by `1 - SoC` so healthier peers win deeper tasks via lateral inhibition.
  - Added per-step `role_history` telemetry (`SCOUT`, `RELAY`, `MULE`, `RETREAT`, `CHARGING`, `IMMOBILIZED_RELAY`, `DEAD`, `inhibited`, `released`, `reclaimed`) exported in `run_benchmarks.py`.

### Workstream 3: True Distributed Multi-Hop SNN for Khepera IV Hardware (P1)
- **83-Byte Spike-Exchange Codec & Local Node Update (`neuromesh/adapters/ros2_khepera_adapter.py`):**
  - Implemented `encode_spike_packet()` / `decode_spike_packet()` with exact `83 B` wire format (`6 B` header w/ magic & CRC16 + `1 B` node ID + `12 B` `6×float16` edge metadata + `32 B` L1 + `32 B` L2 bit-packed 4-substep binary spikes).
  - Rewrote `KheperaLocalBrain` to run ONLY the robot's own local CT-LIF update (`u1_self`, `u2_self`) using decoded 83 B neighbor spike packets (exact mathematical equivalence with centralized `NeuroMeshSNNCell`).
  - Wired live `MeshNetwork` weights/liveness (`w_ij`, `l_ij`), local `LocalBeliefMap` frontier counts, gossiped `op_bias`, namespace-parameterized `/{robot}/turned_over`, `/neuromesh/spikes` pub/sub, and real ROS 2 publishers for `/{robot}/goal_pose` (`PoseStamped`) and `/{robot}/cmd_vel` (`Twist`).

### Workstream 4: Dashboard & Brain X-Ray Upgrade (P1)
- **`neuromesh/ui/swarm_dashboard.py`:** Replaced `OracleTeacher` with `DecentralizedExecutor`, wired `casualty_ack_cb` + `2.0 s` ACK cooldown, connected all 6 policy dropdowns, and streamed full L1+L2 4-substep traces + 64-ch membrane vectors.
- **`neuromesh/ui/robot_inspector.py`:** Plots top-4 most active channels of `u1`/`u2` against `theta_m = 1.0`, renders all 4 substeps for both Layer 1 and Layer 2 (`[T*4, 128]`), and shows `[CHG]` charging badge.
- **`neuromesh/ui/master_canvas.py`:** Hides dead/timed-out robots in Belief-only mode once heartbeat liveness expires (`< theta_dead`), renders the Portal Charging Dock zone, and draws color-coded robot SoC rings.

## Verification
- `tests/test_v08_upgrades.py`: 8/8 passed (full `v0.8` suite: 55/55 passed).
