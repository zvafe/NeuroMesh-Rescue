# Research Blueprint & Google Antigravity Handoff Specification

**Project Codename:** `NeuroMesh-Rescue` (Fault-Tolerant Decentralized Spiking Swarm Task Allocation)

**Target Venue:** SCSS — UPB Faculty of Automatic Control and Computers (FAC UNSTPB), February 2027

**Physical Surrogate Platform:** 3× K-Team Khepera IV (ROS 2 Jazzy Jalisco)

**Simulation Scale:** $N \in [10, 40]$ Autonomous Micro-UGVs (Pure Python, Decoupled from Gazebo)

---

## 1. Research Paper Blueprint

### 1.1 Working Title

**NeuroMesh: Fault-Tolerant Decentralized Task Allocation via Thermal-Aware Plastic Spiking Swarm Networks for Confined-Space Emergency Reconnaissance**

### 1.2 Real-World Application & Motivation (The Pitch)

* **Primary Scenario — Post-Fire Highway Tunnel Reconnaissance:** Modeled on **Tunelul Momaia** (Romania’s first bored motorway tunnel on the A1 Sibiu–Pitești corridor): twin parallel tubes (~1.35 km scale-compressed in simulation) linked by three transverse cross-passages (two pedestrian, one vehicle; *verify exact bore names and cross-passage count against primary CNAIR documentation before camera-ready submission*). Following a severe **multi-vehicle passenger / EV fire** (*note: >7.5 t and dangerous-goods/ADR transports are currently banned in Momaia Tunnel since its Dec. 3, 2026 opening*), thick smoke, oxygen depletion, intense heat, and ceiling debris knock out local cameras/sensors and block full-sized fire trucks from entering.
* **Mission Objective:** Deploy a swarm of expendable, heat-hardened micro-UGVs from the tunnel portal (`Neuron 0`) to **explore occluded sectors, localize casualties and fire zones, and reliably exfiltrate the fused casualty map back to the portal** before units overheat, flip on rubble, or are destroyed by falling concrete.
* **Why Fixed Infrastructure & Centralized Control Fail:** Reinforced concrete, curved bores, and fire-damaged repeaters collapse Wi-Fi/GPS range to short line-of-sight hops ($R_{\text{comm}}$). A central orchestrator cannot assume continuous global connectivity—coordination, routing, and fault recovery must emerge strictly from local neighbor interactions.
* **Domain Generalization (Future Work / Cross-Topology Evaluation):** The exact same graph-structured architecture generalizes zero-shot to **flooded underground mines** (acoustic-range micro-ROVs), petrochemical ballast tanks, and post-earthquake collapsed structures.

### 1.3 Core Scientific Contributions

1. **Physically-Induced Collective Spiking Swarm Network (`NeuroMesh`):** Every robot acts as a stateful continuous-time leaky integrate-and-fire (CT-LIF) neuron unit connected dynamically only to peers within communication range $R_{\text{comm}}$ and line-of-sight. Multi-hop information propagation, fault detection, and task re-allocation occur through sparse spike exchange rather than global state synchronization.
2. **Three-Mode Fault Taxonomy with Degraded-Mode Reuse:** Models realistic confined-space failures and proves that immobile units remain valuable network assets:
* **Thermal Overheating (Gradual):** Escalating distress spike rate triggers *proactive* handoff to a cooler neighbor before thermal shutdown.
* **Ceiling Debris Impact (Sudden):** Total silence triggers continuous-time heartbeat membrane decay ($e^{-\Delta t/\tau_{\text{hb}}}$), automatically pruning dead synapses and disinhibiting peers to absorb orphaned tasks.
* **Rubble Rollover / Entrapment (Immobilized-but-Alive):** Robot masks its own motion/search outputs and releases its task, **but stays active in the SNN graph as a static RF relay repeater** bridging dead zones.


3. **Thermal- & SoC-Gated Stigmergic Link Plasticity (`Stigmergic Weight w_ij`):** Multi-hop relay links strengthen proportionally to ACKed downstream packet delivery progressing toward `Neuron 0` via an exact continuous-time exponential integrator over irregular Semi-MDP intervals `dt`, while a temperature- and battery-modulated decay term suppresses overheated relays—automatically shifting traffic across cross-passages into the cooler parallel tube to prevent single-hub burnout.
4. **Local-Gossip Supervisory Priority Biasing (`Portal Priority Bias`):** A master operator at `Neuron 0` can click *"Explore More Here"* (injecting excitatory bias current $I_{\text{ext}}$ that propagates hop-by-hop via local gossip) and reorder task priorities without violating decentralization or requiring global Wi-Fi.
5. **Sim-to-Real Verification Contract:** Large-scale multi-seed benchmarking ($N = 15\text{–}30$ robots, 30 disjoint test seeds `9001–9030`) in pure Python, paired with a ROS 2 Jazzy adapter demonstrating closed-loop **3-robot Khepera IV PoC validation** covering **2-hop virtual-RF relaying (`khepera_3 -> khepera_2 -> khepera_1`), continuous-time liveness-lease pruning, and immobilized-as-relay packet forwarding** (not simultaneous parallel cross-passage load balancing + spare explorer rotation).

> **Prior-Art Distinction (`thousif2026deals`, *IEEE TAES* 2026):** `DeALS` runs independent per-robot SNNs with external bidding consensus and zero inter-robot spiking message passing, relay routing, thermal modeling, or fault reuse. `NeuroMesh` couples spiking graph message passing, stigmergic link plasticity, and degraded-mode static-relay reuse inside one decentralized runtime.

### 1.4 Baselines, Ablations & Quantitative Metrics

All experiments run across **30 disjoint test seeds (`9001–9030`)** (strictly separated from training `1000–1299` / validation `2000–2009` seeds) on both the **Twin-Bore Tunnel** and an **Unseen Branching Mine** layout for zero-shot generalization, under a **Bernoulli link-drop sweep** ($p_{\text{drop}} \in \{0.0, 0.10, 0.25\}$). *Note: `CBBA` and `MAPPO/QMIX` baselines are explicitly deferred to post-SCSS / IEEE SSRR extensions.*

| System Variant | Description | Research Question Answered |
| --- | --- | --- |
| **NeuroMesh (Full, Ours)** | CT-LIF spiking mesh + thermal-/SoC-gated stigmergic link plasticity + immobilized relay reuse + CTDE-trained policy | Full system performance |
| **Ablation A: Fixed-Weight Mesh** | Stigmergic link plasticity disabled ($w_{ij} \equiv 1.0$) | Does stigmergic link plasticity improve map exfiltration & prevent relay burnout? |
| **Ablation B: No Relay Reuse** | Flipped/stuck robots treated as completely dead | What is the exact survival/exfiltration gain of keeping immobilized units as repeaters? |
| **Ablation C: Dense-GNN (Equal Capacity)** | Identical local graph & training pipeline with SiLU activations, no LIF state | Does continuous-time spiking match stateless dense accuracy at a fraction of synaptic operations? |
| **Baseline: GRU-GINE (Stateful Recurrent)** | Equal-capacity (`hidden_dim=44`, ~24.5k params) single-step `GRUCell` + GINE + matched CT decay | Isolates binary 4-substep CT-LIF spiking vs. continuous recurrent memory (`Graph GRU`, IROS 2025; `GRU-NPPO`, TNSE 2026) |
| **Baseline: T-E-AntHocNet** | Classical adaptive pheromone routing with identical quadratic $T_j$/SoC cost + greedy dispatch | Tests NeuroMesh vs. classical bio-inspired/thermal MANET routing (`AntHocNet`, `ACOLBR`, `Ant Backpressure`, `TARA`, `HTTRP`) |
| **Baseline 1: AODV + Greedy** | Classical shortest-path hop routing + nearest-unclaimed-task greedy dispatch | Does NeuroMesh outperform standard decentralized networking + heuristics? |
| **Baseline 2: Global Oracle (Upper Bound)** | Centralized Hungarian/min-cost solver assuming infinite Wi-Fi range and zero latency | How close does decentralized NeuroMesh get to the theoretical omniscient ceiling? |

**Primary Paper Metrics (medians, IQRs, bootstrapped 95% CIs, paired Wilcoxon signed-rank tests with Holm–Bonferroni correction):**

* **Exfiltrated Casualty Recall (% @ Portal `Neuron 0`):** Fraction of ground-truth casualties whose coordinates physically arrive at `Neuron 0` within the mission horizon $T_{\max}$ (discoveries lost on destroyed robots before relay count as **0**).
* **Time to 80% / 100% Casualty Exfiltration ($t_{80}, t_{100}$):** Seconds from launch until confirmed arrival at Portal.
* **Fault-Recovery Latency (s):** Elapsed time from a robot death/rollover event until a surviving robot claims its orphaned zone or re-establishes the broken relay bridge.
* **Thermal Burnout Rate & Relay Load Fairness:** Count of preventable overheat deaths + Gini coefficient of packet-forwarding load across robots.
* **Synaptic Efficiency, Wire Bytes & Analytical Energy Upper Bound:** Mean firing rate $\bar{S}$ compared explicitly against the **0.375 break-even threshold** ($T_{\text{sub}}=4$, conservative operand-dominated `1 AC = 0.667 EMAC`, giving ~`2.50x` at $S^\ast=0.15$, `3.75x` at $S^\ast=0.10$, `7.50x` at $S^\ast=0.05$). Citing `lemaire2022analytical`, `dampfhoffer2023snn` (>95% memory-dominated edge energy), and `yan2026energy` (`arXiv:2409.08290`), 45 nm MAC/AC figures are framed strictly as an **analytical arithmetic upper bound**, not measured CPU/hardware energy savings. Wire payloads use **dense bit-packed encoding** (`32 B` for `64 ch × 1 bit × 4 substeps` vs. `128 B` FP16 [`4.0x`] and `64 B` INT8 [`2.0x`]; naive 1-byte sparse spike-index encoding at 15% firing is `38.4 B > 32 B`).



### 1.5 Target IEEE Conference Paper Structure (6–8 Pages)

1. **Abstract & Keywords**
2. **Introduction:** Confined-space tunnel rescue scenario, failure of fixed infrastructure, why decentralized spiking meshes fit.
3. **Related Work:** Decentralized MRTA, delay-tolerant/multi-hop robotic swarms, spiking GNNs & neuromorphic plasticity.
4. **System Model & Hazard Physics:** Twin-bore ladder topology, 3-mode fault model, thermal ODE, RF line-of-sight graph.
5. **NeuroMesh Architecture:** Collective SNN formulation, heartbeat pruning, thermal-aware Hebbian plasticity, Portal neuromodulation, local deterministic control decoupling.
6. **Two-Stage CTDE Training Recipe:** Privileged-teacher BC/DAgger + Semi-MDP PPO with dense global critic and homeostatic loss.
7. **Experimental Evaluation:** 30-seed simulation benchmarks, ablations, cross-topology zero-shot transfer (tunnel $\to$ mine), Brain X-Ray interpretability case study, and 3-robot Khepera IV physical validation.
8. **Limitations & Conclusion.**

---

## 2. SNN Architecture, Local Control & Training Pipeline

### 2.1 Architectural Split: Local Control vs. Collective SNN

To prevent the low-level motor-control instability and membrane collapse documented in earlier end-to-end SNN controllers, the stack enforces a strict separation of concerns:

```
+-----------------------------------------------------------------------------+
|                    COLLECTIVE SPIKING SWARM NETWORK (SNN)                   |
|  Nodes: Portal (Neuron 0) + Robots (Neurons 1..N)                           |
|  Edges: Physical RF links d(i,j) <= R_comm & LOS(i,j)                       |
|  Dynamics:                                                                  |
|   • Tonic Heartbeat Decay  -> Dead neuron pruning                           |
|   • Thermal Distress Spike -> Proactive relay/scout handoff                 |
|   • Hebbian + Fatigue Rule -> Adaptive backbone strengthening               |
|   • Shared CT-LIF Policy   -> Role & Task Arbitration (Scout/Relay/Mule)    |
+--------------------------------------┬--------------------------------------+
                                       │ High-level intent only:
                                       │ (role, target_task_id, goal_xy)
                                       ▼
+-----------------------------------------------------------------------------+
|               PER-ROBOT LOCAL DETERMINISTIC CONTROL MODULES                 |
|  1. Local A* / Roadmap Navigator  (waypoint pathing around known rubble)    |
|  2. Local Obstacle & Cliff Reflex (hard safety stop / wall sliding)         |
|  3. Thermal & Battery Monitor     (ODE in sim / /battery_state in ROS 2)    |
|  4. Rollover & Stuck Detector     (hazard roll in sim / turned_over in ROS) |
|  5. Local Sensor & Belief Map     (local FOV cone + local occupancy buffer) |
+-----------------------------------------------------------------------------+

```

### 2.2 Mathematical Specification of the Collective SNN

#### A. Dynamic Topology & Heartbeat Fault Pruning

Let $V = \{0, 1, \dots, N\}$ be the set of neurons ($0$ = Portal Command Station, $1 \dots N$ = robots). An instantaneous communication edge exists when $\Vert{}p_i(t) - p_j(t)\Vert{}_2 \le R_{\text{comm}}$ and the line segment $\overline{p_i p_j}$ is unoccluded by tunnel concrete walls.

Each robot $i$ tracks a **neighbor liveness membrane** $L_{ij}(t) \in [0, 1]$ for every peer $j$:


$$L_{ij}(t_k) = \begin{cases} 1.0, & \text{if heartbeat spike received from } j \text{ in } (t_{k-1}, t_k] \\ L_{ij}(t_{k-1}) \cdot e^{-\Delta t_k / \tau_{\text{hb}}}, & \text{otherwise} \end{cases}$$


When $L_{ij}(t) < \theta_{\text{dead}}$ (e.g., $\tau_{\text{hb}} = 1.5\text{ s}, \theta_{\text{dead}} = 0.25$, ~2.1 s silence), robot $i$ prunes edge $(i, j)$, marks $j$'s leased tasks as **orphaned**, and emits a 1-hop `PEER_LOST` excitatory pulse.

#### B. Thermal-Aware Hebbian Homeostatic Synapses

Each active link $(i, j)$ maintains a plastic synaptic weight $w_{ij}(t) \in [0.1, 3.0]$ updated at each communication epoch:


$$w_{ij}(t_k) = \mathrm{clip}\!\Big(w_{ij}(t_{k-1}) + \eta_{\text{hebb}} \cdot \Phi_{ij}(t_k) - \lambda_{\text{eff}}(T_j, \text{SoC}_j) \cdot w_{ij}(t_{k-1}) \cdot \Delta t_k,\; 0.1,\; 3.0\Big)$$


where $\Phi_{ij}(t_k) \in [0, 1]$ is the normalized count of successfully forwarded map/casualty/control spikes across $(i, j)$, and the physiological fatigue decay is:


$$\lambda_{\text{eff}}(T_j, \text{SoC}_j) = \lambda_0 \Big(1 + \alpha_T \max\!\big(0, \hat{T}_j - \hat{T}_{\text{safe}}\big)^2 + \alpha_B (1 - \text{SoC}_j)\Big)$$


*Effect:* Heavily trafficked exfiltration chains rapidly potentiate ($w_{ij} \uparrow$), reducing hop-selection entropy and latency. As relay $j$ heats past $\hat{T}_{\text{safe}}$ (e.g., 65% of thermal limit), $\lambda_{\text{eff}}$ spikes quadratically—depressing $w_{ij}$ and causing upstream spikes to route around the hot robot via a cooler neighbor or cross-passage.

#### C. Parameter-Shared Decentralized CT-LIF Decision Cell

Every alive robot $i$ runs an identical, parameter-shared **2-layer Continuous-Time Spiking Message-Passing Cell** ($H = 64$, $T_{\text{sub}} = 4$ LIF substeps, `atan` surrogate with $\alpha = 2.0$, $\beta = 0.85$, subtractive reset, threshold $\vartheta = 1.0$):

* **Local Somatic Feature Vector $\mathbf{x}_i \in \R^{12}$:**
`[norm_x, norm_y, heading_sin, heading_cos, norm_temp, dT_dt, soc, is_mobile, unexfil_casualties, hop_dist_to_portal, local_frontier_count, operator_bias_I_ext]`
* **Edge Feature Vector $\mathbf{e}_{ij} \in \R^{6}$** (strictly for active 1-hop neighbors $j \in \mathcal{N}_i(t)$):
`[dist_ij / R_comm, w_ij, L_ij, neighbor_distress_rate_j, neighbor_hop_to_portal_j, neighbor_is_mobile_j]`
* **Inter-Epoch Continuous-Time Membrane Decay:**

$$U_i^{(l)}(t_k^-) = e^{-\Delta t_k / \tau_m} U_i^{(l)}(t_{k-1}^+), \qquad \tau_m = 5.0\text{ s}$$



Persistent membranes exist on robots and Portal `0`; ephemeral local task candidates reset each step.


* **Substep Dynamics ($s = 1 \dots T_{\text{sub}}$):**

$$\mathbf{h}_i^{(1)}[s] = \mathrm{GINE}_1\!\big(\mathbf{z}_i[s-1], \{(\mathbf{z}_j[s-1], \mathbf{e}_{ij})\}_{j \in \mathcal{N}_i}\big)$$


$$U_i^{(1)}[s] = \beta U_i^{(1)}[s-1] + \mathbf{x}_i^{\text{enc}} + \mathbf{h}_i^{(1)}[s] - \vartheta S_i^{(1)}[s-1], \quad S_i^{(1)}[s] = \Theta(U_i^{(1)}[s] - \vartheta)$$


$$\mathbf{h}_i^{(2)}[s] = \mathrm{GINE}_2\!\big(S_i^{(1)}[s], \{(S_j^{(1)}[s], \mathbf{e}_{ij})\}_{j \in \mathcal{N}_i}\big)$$


$$U_i^{(2)}[s] = \beta U_i^{(2)}[s-1] + \mathbf{x}_i^{\text{enc}} + \mathbf{h}_i^{(2)}[s] - \vartheta S_i^{(2)}[s-1], \quad S_i^{(2)}[s] = \Theta(U_i^{(2)}[s] - \vartheta)$$



Readout firing rate: $\mathbf{q}_i = \frac{1}{T_{\text{sub}}} \sum_{s=1}^{T_{\text{sub}}} S_i^{(2)}[s]$.
* **Decentralized Action & Task Pointer Head:**
Scores each locally known candidate task $m \in \mathcal{T}_i(t)$ (from local map + multi-hop gossip) plus 3 role-reflex actions (`HOLD_RELAY_BRIDGE`, `MULE_EXFIL`, `THERMAL_RETREAT`):

$$\lambda_{i, m} = \mathrm{MLP}_{\text{task}}([\mathbf{q}_i;\; \mathbf{x}^{\text{task}}_m;\; \text{path\_len}(i, m)/D;\; I_{\text{op}, m}])$$



*Lateral Inhibition (Deconfliction):* When robot $i$ selects task $m$, it broadcasts a 1-hop claim spike `(robot_id=i, task_id=m, bid=softmax_prob)`. If two neighbors claim the same $m$ within the same epoch, the lower bid is inhibited and falls back to its 2nd-highest unmasked action.
* **Hard Safety Reflex Masking:**
* If `state == IMMOBILIZED_RELAY`: mask all motion actions; robot remains stationary, forwards all mesh spikes, and broadcasts `SOS_STATIC_RELAY`.
* If `temp >= T_critical_retreat` (e.g., 88% of lethal temp): force `THERMAL_RETREAT` toward coolest known node + broadcast high-rate `THERMAL_DISTRESS` spike.



#### D. Portal-Injected Neuromodulation (Master Operator Hooks)

1. **"Explore More Here" Click $(x_c, y_c)$:** Creates a high-salience `OPERATOR_HOTSPOT` task node at `Neuron 0` with excitatory current $I_{\text{ext}} = +2.5$. Spikes carry this task hop-by-hop across active links ($w_{ij}$ weighted). Disconnected clusters do *not* magically receive it until a relay or data mule reconnects.
2. **Task Priority Reordering:** Master UI maintains an ordered list of portal-known tasks. Reordering assigns a normalized rank bias $b_{\text{rank}}(m) \in [-1.0, +2.0]$ propagated as a lightweight neuromodulatory tag into $I_{\text{op}, m}$, shifting task logits without overriding local thermal survival reflexes.

### 2.3 Training the SNN (Two-Stage CTDE Recipe)

All training lessons from prior SNN instability are enforced as hard invariants:

* **Stage 1 — Privileged-Teacher Behavior Cloning + DAgger Relabeling:**
* **Privileged Oracle Teacher:** Has full tunnel observability during data generation; computes optimal assignments (min-cost matching of scouts to frontiers/casualties, placing relays at high-centrality cut vertices, proactively rotating robots whose $T_i > 0.70\,T_{\max}$, and triggering mule exfiltration when partitioned).
* **Student Observation Masking:** Record 300 episodes across randomized tunnel fire/rubble placements and fleet sizes ($N \in [10, 25]$) so the policy is **fleet-size and map-size invariant**. Student sees *only* local 1-hop/2-hop neighborhood observations and locally received gossip.
* **Loss Function (Truncated BPTT, chunk = 16 steps, membranes detached—never reset—at chunk boundaries):**

$$\mathcal{L}_{\text{BC}} = \mathcal{L}_{\text{CE}}(\pi_\theta(\cdot \mid \mathcal{G}_{\text{local}, k}), a^{\ast}_k) + \lambda_h (\bar{S}_k - S^\ast)^2$$



with $S^\ast = 0.15$, $\lambda_h = 2.0$, AdamW ($\text{lr}=5\times10^{-4}$, weight decay $10^{-4}$, grad clip $1.0$).


* **DAgger Round (2 iterations):** Roll out the BC student, query the privileged teacher on visited states (including post-fault states where a robot just died or flipped), and append corrections to close covariate shift.


* **Stage 2 — CTDE Semi-MDP PPO Fine-Tuning:**
* **Centralized Critic $V_\phi(\mathcal{G}_{\text{global}})$:** Non-spiking HeteroGNN seeing global ground truth during training only (discarded at deployment).


* **Time-Aware GAE:** $\gamma_k = e^{-\eta \Delta t_k}$ ($\eta = 0.015\,\text{s}^{-1}$, $\lambda_{\text{GAE}} = 0.95$).


* **Team Reward (No spike-count penalty in reward!):**

$$r_k = +50\,\Delta n_{\text{exfil}} + 10\,\Delta n_{\text{discovered}} + 0.2\,\Delta A_{\text{portal\_map}} + 5\,n_{\text{proactive\_handoff}} - 30\,n_{\text{thermal\_death}} - 1.5\,n_{\text{partitioned\_casualties}}\,\Delta t_k - 0.05\,D_{\text{deadhead}}$$


* **Stability Gates:** KL early stopping ($\text{KL}_{\text{target}} = 0.02$), per-step gradient clipping ($0.5$), and **monotone validation gating** on a held-out 10-seed validation set (checkpoint saved only if exfiltration recall improves or matches with fewer thermal deaths).




* **Export:** Export trained local robot cell to **ONNX (opset 17)** with explicit membrane I/O tensors (`U1_in, U2_in, dt -> logits, U1_out, U2_out`) for sub-millisecond CPU inference on the laptop or future edge devices.



---

## 3. Environment Requirements & Dependencies

### 3.1 Python Version Selection

* **Selected Runtime: `Python 3.12.3+` (3.12.x)**
* **Rationale:** Exact binary and API parity with **Ubuntu 24.04 LTS** and **ROS 2 Jazzy Jalisco** (`khepera4-ros2-stack`), guaranteeing that the pure-Python simulator, trained SNN inference runtime, PyQt5 dashboard, and ROS 2 hardware adapter can run in the same host ecosystem without version shims.



### 3.2 Core Dependency Stack (`pyproject.toml` / `requirements.txt`)

| Category | Package | Version Pin | Purpose |
| --- | --- | --- | --- |
| **Deep Learning & SNN** | `torch` | `>=2.4.0,<2.7.0` | Core tensor engine & CUDA training (CPU fallback supported) |
| **Spiking Primitives** | `snntorch` | `>=0.9.1` | Continuous-time LIF neurons (`Leaky`) & `atan` surrogate gradients

 |
| **Graph Operations** | `torch-geometric` *(optional)* or **Pure PyTorch scatter** | Pure PyTorch preferred for ONNX export | Implementing GINE message passing with native `index_add_` avoids PyG C++ wheel headaches and exports cleanly to ONNX |
| **Numerics & Graphs** | `numpy`, `scipy`, `networkx` | `numpy>=1.26,<2.2`, `scipy>=1.13`, `networkx>=3.3` | Spatial fields, Hungarian teacher (`linear_sum_assignment`), A* roadmap, Wilcoxon stats |
| **Interactive X-Ray UI** | `PyQt5`, `pyqtgraph`, `matplotlib` | `PyQt5>=5.15`, `pyqtgraph>=0.13.7`, `matplotlib>=3.9` | 60 FPS zoomable swarm canvas + live oscilloscope traces (matches existing ROS 2 Qt5 stack)

 |
| **Deployment & Export** | `onnx`, `onnxruntime`, `pyyaml`, `pandas` | `onnx>=1.16`, `onnxruntime>=1.19` | Sub-ms inference export & CSV/LaTeX paper table generation |
| **Testing & Lint** | `pytest`, `ruff` | `pytest>=8.0`, `ruff>=0.6` | Automated unit/integration tests & deterministic seed verification |

*Note:* Keep `rclpy` strictly **optional** (lazy-imported only inside `adapters/ros2_khepera_adapter.py`) so the entire research simulator, trainer, and dashboard run cleanly on any Windows/Linux machine without ROS 2 installed.

---

## 4. Simulation Engine & Interactive Dashboard Specification

### 4.1 Pure-Python Tunnel Simulation Engine

* **Default Map — Scaled Tunelul Momaia Twin-Bore Arena (`maps/momaia_tunnel.yaml`):**
* Geometry: **120 m × 26 m** (scaled 1:10 from real bore length for 3–5 minute simulation episodes; fully parameterized in YAML so lab-scale 5 m × 5 m or branching mine maps load identically).
* Two parallel 8 m-wide bores (*Tube A: Daniela* — crash/fire bore; *Tube B: Alina* — smoke-light bypass bore) separated by a 6 m concrete divider wall (blocks RF line-of-sight).
* **3 Transverse Cross-Passages** at $x = 30\text{ m}, 60\text{ m}, 90\text{ m}$ (allow robot passage and RF propagation through openings).
* **Portal Command Station (`Neuron 0`)** pinned at $x = 2\text{ m}$ outside the tunnel mouth.
* **Grid Resolution:** `0.5 m/cell` (240 × 52 occupancy/hazard grid) for fast vectorized raycasting.


* **Stochastic Environment & Hazard Fields:**
1. **Fire & Thermal Field $T_{\text{env}}(x, y, t)$:** 2–3 fire epicenters (primarily in Tube A) radiating Gaussian heat plumes that slowly grow over time ($T_{\text{ambient}} = 25^\circ\text{C}$, core up to $180^\circ\text{C}$). Robot chassis temperature follows a 1st-order ODE:

$$\frac{dT_i}{dt} = \frac{T_{\text{env}}(x_i, y_i, t) - T_i}{\tau_{\text{heat}}} + P_{\text{drive}} \|v_i\|$$



*Thresholds:* $T_{\text{safe}} = 65^\circ\text{C}$ (plasticity decay begins), $T_{\text{distress}} = 80^\circ\text{C}$ (high-rate distress spikes + retreat reflex), $T_{\text{lethal}} = 95^\circ\text{C}$ (permanent thermal burnout $\to$ `DEAD`).
2. **Rubble / Entrapment Zones:** Polygons/patches of debris with per-second rollover hazard rate $\lambda_{\text{stuck}}(x, y)$. Triggering transitions robot to `IMMOBILIZED_RELAY` (0 velocity, task released, radio & SNN relay active).
3. **Ceiling Spalling / Impact Zones:** Elevated near fires ($\lambda_{\text{hit}}(x, y) \propto T_{\text{env}}$) plus low ambient rate. Triggering transitions robot instantly to `DEAD` (total radio silence).
4. **Casualties:** 6–12 casualty targets hidden across both bores (some behind rubble or near fires). A robot detects a casualty when inside its **local sensor FOV cone** ($r_{\text{fov}} = 6\text{ m}$, $\text{FOV} = 110^\circ$, wall-occluded via Bresenham raycast) for $\ge 1.0\text{ s}$.


* **Decentralized Belief & Gossip Mechanics (Crucial for Authenticity):**
* Each robot $i$ maintains its own **Local Map Belief** (grid cells it scanned + merged map patches received via multi-hop spikes from neighbors) and **Local Casualty List**.
* **Portal `Neuron 0` Belief Map** updates *only* when map/casualty packets physically hop across active RF edges to `Neuron 0`.



### 4.2 Interactive Master Dashboard & Robot Zoom X-Ray UI (`ui/swarm_dashboard.py`)

Built with **PyQt5 + PyQtGraph** (dark engineering theme matching `khepera4-ros2-stack` and `sgnn_inspector.py`) targeting 30–60 FPS:

#### Pane 1 — Master Tunnel & Neural Mesh View (Center, 60% width)

* **View Mode Toggle:**
* **`Portal Belief View` (Default for Demo):** Shows *only* the collaboratively built occupancy map, heat contours, and casualty pins that have actually arrived at `Neuron 0`, plus where the swarm *believes* each robot is (with fading ghost icons for robots whose heartbeats timed out).
* **`Ground Truth Debug Overlay` (Toggle / Split):** Overlays true walls, undiscovered casualties, live fire plumes, rubble zones, and actual locations of disconnected/dead robots.


* **Live Collective SNN Overlay:**
* Robots rendered as color-coded neuron nodes (`#00e676` Scout, `#ff9100` Relay, `#2979ff` Mule, `#ffea00` Immobilized Static Relay Beacon, `#ff1744` Overheating Distress, `#616161` Dead/Pruned).
* **Synaptic Edges:** Lines between connected robots whose **thickness scales with Hebbian weight $w_{ij}$** and whose **animated pulse dots** show real-time spike packets hopping toward `Neuron 0` (green = map/casualty data, amber = distress, cyan = operator current $I_{\text{ext}}$).


* **Interactive Mouse Controls:**
* **Left-click any robot:** Locks **Robot Zoom Micro-Inspector** onto that neuron.
* **Right-click (or Shift+Click) anywhere on tunnel:** Triggers **"Explore More Here"** — spawns an `OPERATOR_HOTSPOT` marker and visibly injects an excitatory spike wave starting at `Neuron 0`.
* **Middle-click / Context menu on a robot:** Live **Fault Injection** buttons (`Kill Robot [Debris]`, `Flip Robot [Stuck Relay]`, `Spike Temp [+40°C]`) for interactive testing and demos.



#### Pane 2 — Master Operator Control & Task Queue Panel (Left, 20% width)

* **Mission KPI Strip:** Exfiltrated Casualties (`4 / 8`), Portal Map Coverage (`68%`), Alive / Immobilized-Relay / Dead counts, Active Mesh Connectivity %, Mean Firing Rate $\bar{S}$.
* **Interactive Task Queue (Drag-and-Drop Reorderable `QListWidget`):**
* Displays all tasks known to `Neuron 0` (`VERIFY_CASUALTY`, `OPERATOR_HOTSPOT`, `EXPLORE_ZONE`, `RELAY_BRIDGE`) with current priority current $I_{\text{op}}$, assigned robot ID (if known), and age.
* Dragging a task up/down immediately updates its neuromodulatory priority bias and dispatches a spike update from `Neuron 0`.


* **Simulation Controls:** Play/Pause, Speed (`0.5x`–`10x`), Seed selector, Layout selector (`Momaia Tunnel`, `Branching Mine`, `Lab 5x5`), Policy switcher (`NeuroMesh`, `Fixed-Weight`, `AODV+Greedy`, `Dense-GNN`).

#### Pane 3 — Robot Zoom & Brain Micro-Inspector (Right, 20% width — opens/focuses on selected robot)

When zoomed into Robot $i$, shows four stacked live diagnostics:

1. **Local Egocentric View ("What It Sees & Where It Wants to Go"):**
* Zoomed mini-canvas centered on Robot $i$ rendering its **live FOV sensor cone**, raycast hits, visible walls/fire/rubble/casualties, its **planned A* path polyline**, and its **selected goal beacon** (plus ghost arrows to its top-3 alternative candidate tasks sized by logit score).


2. **State & Vitals Card ("What It's Doing"):**
* Current Role (`SCOUT` / `RELAY` / `MULE` / `RETREAT` / `IMMOBILIZED_RELAY`), Assigned Task ID, Hop Count to Portal, Chassis Temperature bar ($^\circ\text{C}$), Battery %, Active Neighbor List with live $(w_{ij}, L_{ij})$ badges.


3. **Neural Activity Oscilloscope ("What It's Thinking"):**
* Scrolling real-time `pyqtgraph` plots of:
* Layer 1 & Layer 2 mean **membrane potential $U_i(t)$** vs. firing threshold $\vartheta = 1.0$.
* **Spike Raster Plot** (last 50 steps across hidden channels + outgoing heartbeat/distress/claim spikes).
* **Action/Task Logit Bar Chart** showing exact firing-rate probabilities across competing tasks + lateral inhibition markers.




4. **Local Event Log:** Timestamped micro-feed (`[42.1s] Heartbeat timeout on R07 -> pruned edge`, `[42.3s] Reclaimed Zone_14`, `[45.0s] Relayed Casualty_3 via R02 (w=2.14)`).

---

## 5. ROS 2 Jazzy & 3-Robot Physical Khepera IV Integration Hooks

The simulator and SNN runtime MUST communicate with robots exclusively through an abstract `SwarmBackend` interface so swapping from Python Sim to the 3 physical Khepera IVs requires **zero changes** to the SNN core or Master Dashboard.

### 5.1 Backend Abstraction Contract (`core/backend_interface.py`)

```python
class SwarmBackend(ABC):
    def get_robot_telemetry(self) -> Dict[str, RobotTelemetry]: ...
    def get_local_detections(self) -> Dict[str, List[TargetSighting]]: ...
    def get_local_occupancy_patch(self, robot_id: str) -> Optional[OccupancyPatch]: ...
    def send_waypoint_goal(self, robot_id: str, x: float, y: float, role: str) -> None: ...
    def stop_robot(self, robot_id: str) -> None: ...

```

### 5.2 Exact Mapping to Existing `khepera4-ros2-stack` Topics

When running with `--backend ros2_physical` (for the live February 3-robot SCSS demo), `adapters/ros2_khepera_adapter.py` binds directly to the existing ROS 2 Jazzy topics:

| NeuroMesh Signal | Existing `khepera4-ros2-stack` Topic / Interface | Adaptation / Live Demo Hook |
| --- | --- | --- |
| **Robot Pose $(x, y, \theta)$** | `/khepera_{1..3}/odom` (`nav_msgs/Odometry`) & `/khepera4/odom`

 | Transformed into unified `world` frame via existing `tf2` spawn offsets

 |
| **Battery SoC** | `/khepera_{1..3}/battery_state` (`sensor_msgs/BatteryState`)

 | Maps directly into $\text{SoC}_i$ and plasticity decay $\lambda_{\text{eff}}$ |
| **Rollover / Stuck Fault** | `/khepera4/turned_over` (`std_msgs/Bool`) + `/cliff_alert`

 | Physically flipping a Khepera or lifting it triggers `IMMOBILIZED_RELAY` or `DEAD` (if powered off / TCP heartbeat drops > 2.0 s) |
| **Thermal Field (Virtual Overlay)** | Software-projected thermal field onto lab floor coordinates | Allows demonstrating overheating distress & proactive handoff safely on real Kheperas without real fire |
| **Casualty Detection** | `khepera_visual_pursuit` (`/target/detection` via YOLO-World + DINOv2)

 | Physical red boxes act as casualties; blue boxes act as distractors (already calibrated to 0 FP)

 |
| **Virtual RF Range Gate** | Software distance filter inside `NeuroMesh` (`R_comm = 1.2 m`) | Enforces multi-hop relaying inside a small lab room: `khepera_3` (scout) must hop through `khepera_2` (extender) to reach `khepera_1` / laptop (`Neuron 0`)

 |
| **Waypoint Execution** | `/khepera_{1..3}/goal_pose` or existing `closed_loop_controller` / `cmd_vel`

 | Local Lyapunov controller drives each physical robot to its SNN-assigned waypoint

 |

---

## 6. Antigravity Handoff Specification

### 6.1 Target Repository Structure

```text
neuromesh_rescue/
├── pyproject.toml                  # Python 3.12+, pinned dependencies, ruff & pytest config
├── configs/
│   ├── momaia_tunnel.yaml          # Twin-bore tunnel geometry + hazard params
│   ├── branching_mine.yaml         # Unseen generalization topology
│   ├── lab_khepera_3robot.yaml     # 5m x 5m physical demo config (R_comm=1.2m)
│   └── train_default.yaml          # BC + DAgger + CTDE PPO hyperparameters
├── neuromesh/
│   ├── core/
│   │   ├── types.py                # Dataclasses: RobotState, Task, SpikePacket, SynapseEdge
│   │   ├── backend_interface.py    # Abstract SwarmBackend (Sim <-> ROS 2 swap boundary)
│   │   ├── mesh_plasticity.py      # Heartbeat pruning + thermal-aware Hebbian updates
│   │   ├── snn_cell.py             # Shared CT-LIF message-passing policy (PyTorch + ONNX export)
│   │   ├── critic.py               # Centralized non-spiking HeteroGNN critic (CTDE only)
│   │   └── neuromodulator.py       # Portal Neuron 0 current injection & task queue ranking
│   ├── sim/
│   │   ├── tunnel_map.py           # Twin-bore/mine occupancy grid, LOS raycaster, A* roadmap
│   │   ├── hazards.py              # Fire thermal ODE, rubble entrapment, spalling impacts
│   │   ├── local_controller.py     # Per-robot A* tracking, obstacle reflex, local belief map
│   │   ├── sim_backend.py          # Concrete SwarmBackend for N=3..40 pure-Python sim
│   │   └── oracle_teacher.py       # Privileged global solver for Stage 1 BC/DAgger & upper bound
│   ├── baselines/
│   │   ├── aodv_greedy.py          # Classical multi-hop routing + greedy allocation
│   │   └── dense_gnn.py            # Equal-capacity non-spiking ablation
│   ├── training/
│   │   ├── collect_demos.py        # Multi-seed privileged teacher rollout generator
│   │   ├── train_bc_dagger.py      # Stage 1 truncated-BPTT BC + homeostatic loss + DAgger
│   │   ├── train_ctde_ppo.py       # Stage 2 semi-MDP PPO with validation gating
│   │   └── export_onnx.py          # Explicit membrane I/O ONNX exporter + parity test
│   ├── eval/
│   │   ├── run_benchmarks.py       # 30-seed parallel runner across all baselines & ablations
│   │   └── generate_paper_figs.py  # Publication-ready matplotlib plots + LaTeX tables
│   ├── ui/
│   │   ├── theme.py                # Dark engineering palette
│   │   ├── master_canvas.py        # PyQtGraph tunnel map, belief/GT toggle, synaptic mesh
│   │   ├── robot_inspector.py      # Zoomed FOV/path view, U(t) traces, spike raster, logits
│   │   └── swarm_dashboard.py      # Main PyQt5 window + task reorder + fault injection
│   └── adapters/
│       └── ros2_khepera_adapter.py # Lazy-imported rclpy bridge to khepera4-ros2-stack
└── tests/
    ├── test_tunnel_and_hazards.py
    ├── test_plasticity_and_pruning.py
    ├── test_snn_forward_and_onnx.py
    ├── test_decentralization_invariants.py
    └── test_dashboard_smoke.py

```

### 6.2 Phased Implementation Milestones & Acceptance Gates

| Milestone | Scope | Hard Acceptance Gate (Must Pass Before Proceeding) |
| --- | --- | --- |
| **M0: Repo & Sim Core** | `types.py`, `tunnel_map.py`, `hazards.py`, `local_controller.py`, `sim_backend.py` | `pytest` verifies LOS occlusion through twin-bore divider wall, thermal ODE heating/cooling, all 3 fault transitions, and 100 FPS headless stepping for $N=20$ robots. |
| **M1: Mesh & Baselines** | `mesh_plasticity.py`, `neuromodulator.py`, `oracle_teacher.py`, `aodv_greedy.py` | Verified strict decentralization test (disconnected cluster cannot see `Neuron 0` clicks until reconnected); immobilized robot forwards spikes; thermal decay shifts traffic off hot relay. |
| **M2: Collective SNN & Training** | `snn_cell.py`, `critic.py`, `dense_gnn.py`, `train_bc_dagger.py`, `train_ctde_ppo.py`, `export_onnx.py` | Mean firing rate $\bar{S} \in [0.10, 0.22]$ (no silent/saturated collapse); ONNX output matches PyTorch within $10^{-5}$ max abs error; single-step inference $< 1.5\text{ ms}$ on CPU. |
| **M3: Master & Zoom X-Ray Dashboard** | `master_canvas.py`, `robot_inspector.py`, `swarm_dashboard.py` | 30+ FPS UI with $N=20$ robots; Portal Belief vs. GT toggle works; clicking any robot updates local FOV/path + live $U(t)$ & spike raster; right-click *"Explore More Here"*, drag-reorder task queue, and live fault injection all operate cleanly. |
| **M4: Paper Benchmarks & Figures** | `run_benchmarks.py`, `generate_paper_figs.py` | Complete 30-seed CSVs + Wilcoxon p-values comparing NeuroMesh vs. all 5 baselines/ablations on both Momaia Tunnel and unseen Branching Mine; auto-generated IEEE-ready PDF/PNG figures and LaTeX tables. |
| **M5: ROS 2 Khepera IV Hook** | `ros2_khepera_adapter.py`, `lab_khepera_3robot.yaml` | Verified in `--mock` mode against `khepera4_hardware_bridge` topic signatures (`/khepera_{1..3}/odom`, `/cmd_vel`, `/battery_state`, `/khepera4/turned_over`), ready for physical lab testing. |

### 6.3 Hard Engineering Invariants (Do Not Violate)

1. **Strict Information Locality:** During evaluation and deployment, `snn_cell.py` and `local_controller.py` must **never** read global simulator state (`sim.ground_truth_*`). A dedicated unit test (`test_decentralization_invariants.py`) must verify that mutating out-of-range robots or hidden casualties produces **zero** change in a robot's SNN logits.
2. **No Spike-Count Penalty in RL Reward:** Sparsity is regulated *solely* through $\mathcal{L}_{\text{homeo}} = \lambda_h (\bar{S} - S^\ast)^2$.


3. **Disjoint Seed Splits:** Training seeds (`1000–1299`), validation gating seeds (`2000–2009`), and paper evaluation seeds (`9001–9030`) must never overlap.


4. **Zero Hardcoded Paths:** All configs, checkpoints, and outputs must resolve relative to project root or CLI arguments.


5. **Headless-Safe Imports:** All `sim/`, `core/`, `training/`, and `eval/` modules must import and execute with zero GUI (`PyQt5`) or `rclpy` dependency.

---