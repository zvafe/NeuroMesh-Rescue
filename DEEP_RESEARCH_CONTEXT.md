# Deep Research Handoff Context — NeuroMesh-Rescue

## 1. Project & Publication Snapshot
- **Working Title:** *NeuroMesh: Fault-Tolerant Decentralized Task Allocation via Thermal-Aware Plastic Spiking Swarm Networks for Confined-Space Emergency Reconnaissance*
- **Target Venue:** SCSS (Student Scientific Communication Session), Faculty of Automatic Control and Computers (FAC), UNSTPB Bucharest, Romania — IEEE 2-column conference format (6–8 pages).
- **Timeline:** Current date is December 19, 2026. Final submission deadline is early February 2027 (~6–7 weeks remaining).
- **Research Mode:** Pure-Python multi-agent simulation (N = 10–40 robots, 30 disjoint test seeds) for main quantitative results + a scaled 3-robot physical proof-of-concept using K-Team Khepera IV mobile robots (ROS 2 Jazzy, virtual RF range limit) as a cyber-physical surrogate for heat-hardened micro-UGVs.

## 2. Target Real-World Scenario & Topology
- **Primary Scenario:** Post-fire highway tunnel emergency reconnaissance, modeled on Romania's **Tunelul Momaia** (A1 Sibiu–Pitești Section 4, opened December 2026): twin parallel unidirectional bores (*Daniela* and *Alina*, ~1.35 km long) connected by transverse cross-passages (modeled as a 1:10 scaled 120 m × 26 m sparse ladder graph with 3 cross-passages at x = 30 m, 60 m, 90 m).
- **Operational Failure of Fixed Infrastructure:** Intense vehicle/tanker fire, smoke, low oxygen, and ceiling debris destroy/occlude local tunnel cameras and sensors, block full-sized fire trucks, and collapse RF/GPS propagation to short line-of-sight hops ($R_{\text{comm}}$).
- **Mission Objective:** Deploy expendable micro-UGVs from a pinned **Portal Command Station (`Neuron 0`)** to explore unknown/occluded sectors, localize casualties and fire plumes, and **exfiltrate the fused casualty map back to `Neuron 0`**. (Discoveries lost on destroyed robots before relay count as zero.)
- **Planned Cross-Topology Generalization:** Zero-shot evaluation on an unseen branching **underground / flooded mine** topology (acoustic-range micro-ROV analog).

## 3. Core Technical Architecture & Proposed Claims (Evaluate Each Independently)
1. **Collective Spiking Swarm Network (Robot-as-Neuron Mesh):**
   - Each robot $i \in \{1..N\}$ runs deterministic local control modules (A* roadmap tracking, local obstacle/cliff reflex, thermal/battery monitor, rollover detection, local FOV belief map) and acts as a stateful continuous-time leaky integrate-and-fire (**CT-LIF**) neuron node in a dynamic RF graph (edge $(i, j)$ exists iff $d_{ij} \le R_{\text{comm}}$ and wall-unoccluded line-of-sight).
   - Shared 2-layer edge-conditioned message-passing spiking cell (pure PyTorch scatter/GINE, hidden dim 64, 4 LIF substeps, `atan` surrogate, threshold $\vartheta = 1.0$, $\beta = 0.85$) with inter-epoch analytical membrane decay $U(t_k^-) = e^{-\Delta t_k / \tau_m} U(t_{k-1}^+)$ ($\tau_m = 5.0$ s) handles high-level task/role arbitration: `EXPLORE_ZONE`, `VERIFY_CASUALTY`, `OPERATOR_HOTSPOT`, `HOLD_RELAY_BRIDGE`, `MULE_EXFIL`, and `THERMAL_RETREAT`.
   - Single-hop lateral-inhibition claim spikes resolve duplicate task assignment conflicts locally (no central scheduler).
2. **Tonic Heartbeat Decay & Automatic Fault Pruning:**
   - Every live robot emits periodic heartbeat spikes; neighbor liveness membrane decays exponentially $L_{ij}(t_k) = L_{ij}(t_{k-1}) e^{-\Delta t_k / \tau_{\text{hb}}}$ upon silence. Crossing below threshold prunes the dead synapse, emits a 1-hop `PEER_LOST` pulse, and orphans the dead unit's claimed tasks for neighbor reclamation.
3. **Three-Mode Physical Fault Taxonomy with Degraded-Mode Relay Reuse:**
   - **Overheating (Gradual):** 1st-order chassis thermal ODE driven by Gaussian fire heat plumes; approaching $T_{\text{distress}}$ ramps up distress spikes to trigger *proactive* handoff/rotation to a cooler peer before burnout ($T_{\text{lethal}}$).
   - **Ceiling Debris Impact (Sudden):** Instant silence -> heartbeat pruning -> reactive rerouting & task takeover.
   - **Rubble Rollover / Entrapment (Immobilized-but-Alive):** Robot masks all motion/search outputs and releases its task, **but keeps its radio active as a static SNN relay repeater** bridging dead zones.
4. **Thermal- and Battery-Aware Hebbian Homeostatic Plasticity:**
   - Active link weights $w_{ij}(t) \in [0.1, 3.0]$ update via:
     $$w_{ij}(t_k) = \mathrm{clip}\!\Big(w_{ij}(t_{k-1}) + \eta_{\text{hebb}} \Phi_{ij}(t_k) - \lambda_{\text{eff}}(T_j, \text{SoC}_j)\, w_{ij}(t_{k-1})\, \Delta t_k,\; 0.1,\; 3.0\Big)$$
   - Where $\Phi_{ij}$ is normalized forwarded spike traffic and $\lambda_{\text{eff}}(T_j, \text{SoC}_j) = \lambda_0 (1 + \alpha_T \max(0, \hat{T}_j - \hat{T}_{\text{safe}})^2 + \alpha_B (1 - \text{SoC}_j))$.
   - Purpose: strengthen reliable multi-hop backbones while suppressing hot/low-battery relays to prevent single-hub burnout and naturally shift traffic through cross-passages into the cooler parallel tube.
5. **Portal-Injected Neuromodulation (Human-on-the-Loop Without Global Wi-Fi):**
   - Master operator interacts solely through `Neuron 0`: clicking *"Explore More Here"* injects excitatory current $I_{\text{ext}}$ creating a task that propagates hop-by-hop over live links (severed clusters cannot see it until reconnected). Drag-reordering tasks shifts priority biases $I_{\text{op}, m}$ without overriding local thermal survival reflexes.
6. **Two-Stage CTDE Training Recipe:**
   - Stage 1: Privileged-teacher Behavior Cloning (truncated BPTT, chunk=16, detached membranes) + DAgger relabeling across randomized maps/fleet sizes ($N=10..25$) with student observation strictly masked to local graph + gossip, plus auxiliary homeostatic firing-rate loss $\mathcal{L}_{\text{homeo}} = \lambda_h (\bar{S} - 0.15)^2$ (no spike-count penalty in RL reward).
   - Stage 2: Semi-MDP PPO with centralized dense non-spiking critic (discarded at deploy), time-aware GAE ($\gamma_k = e^{-\eta \Delta t_k}$), KL early stopping, and monotone validation gating. Exported to ONNX opset 17 with explicit membrane I/O.

## 4. Prior Internal Iteration (Superseded — Do Not Review as Target Paper)
An earlier proof-of-concept draft (`CT-SGNN`) trained a *centralized* spiking HeteroGNN on a single static factory layout (10.4 m × 5.0 m, 6 robots, Hungarian teacher, no faults, no RF limits). Key lessons retained: (a) never output low-level motor commands from SNN (avoids membrane collapse), (b) keep firing-rate homeostasis outside the RL reward, (c) enforce strict train/val/test seed separation, and (d) frame any Horowitz-style 45nm MAC vs. AC energy ratio strictly as an analytical upper bound rather than measured hardware savings.

## 5. Planned Baselines, Ablations & Metrics
- **Baselines/Ablations:** (1) Fixed-Weight Mesh ($w_{ij}\equiv 1$, no plasticity), (2) No-Relay-Reuse (stuck robots treated as dead), (3) Equal-Capacity Dense-GNN (SiLU, stateless), (4) Classical AODV/Dijkstra multi-hop routing + Greedy dispatch, (5) Centralized Global Oracle (infinite Wi-Fi upper bound).
- **Metrics:** Exfiltrated casualty recall at `Neuron 0` (%), time to 80%/100% exfiltration, fault-recovery latency (s), thermal burnout count, relay-load Gini fairness, spike packets per exfiltrated casualty, mean firing rate $\bar{S}$, CPU inference latency (ms).

## 6. Explicitly Out of Scope (Do Not Drift Here)
- End-to-end spiking low-level motor control / velocity commands
- Single-robot SLAM algorithms, 3D Gaussian Splatting, or open-vocabulary detector architectures
- Neuromorphic silicon fabrication / physical Loihi 2 chip measurements (analytical upper bound only)

## 7. Key Vulnerability Hypotheses ("Kill-Shot" Questions to Stress-Test)
1. Is **thermal-aware Hebbian synaptic plasticity** substantively distinct from **energy-/temperature-aware Ant Colony Optimization (ACO), pheromone routing, or bio-inspired MANET protocols (e.g., E-AODV / T-AODV / BEE-based routing)**?
2. Does **spiking message passing** offer a defensible research advantage over a **stateless/recurrent GNN, CBBA (Consensus-Based Bundle Algorithm), or MAPPO/QMIX** for high-level swarm task allocation when running on standard CPUs?
3. Has **reusing immobilized/fallen robots as static communication relays** already been thoroughly explored in **DARPA Subterranean Challenge (SubT)** or USAR papers?
4. Has the **exact combination** (SNN/spiking-GNN + Hebbian/plastic routing + multi-mode fault tolerance + decentralized rescue task allocation) already been published between **2023 and December 2026**?
5. Is the paper still **relevant and publishable** at an undergraduate/student IEEE-style conference (SCSS) — or at a stronger robotics/neuromorphic venue (ICRA/IROS/RAL/Swarm Intelligence) — and which claims should be sharpened, renamed, or dropped?
