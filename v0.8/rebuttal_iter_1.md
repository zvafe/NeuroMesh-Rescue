# Rebuttal & Resolution Matrix — Iteration 1 (`v0.5`)

**Target Manuscript:** `v0.5/main.tex` (8 pages exact, IEEEtran conference, zero compilation errors, zero `Overfull \hbox`, zero undefined citations/references)
**Bibliography:** `v0.5/refs.bib` (36 verified entries, 0 unused, 0 missing, 0 `[UNVERIFIED]`, 0 `{others}`, 0 `eprint`)
**Build Verified With:** `/home/andy/Desktop/NeuroMesh/.tools/tectonic --keep-logs main.tex` (`Pages: 8`, `main.pdf` = 517 KiB)

---

## Blockers (`B-01` – `B-07`)

| ID | Status | Exact Resolution & File / Line References |
| :--- | :--- | :--- |
| **`B-01`** | `FIXED` | Fixed `\\[TODO: author@upb.ro]` optional-arg syntax crash using `\mbox{[TODO: author@upb.ro]}` (`v0.5/main.tex:39-43`), keeping `[TODO: Author Name(s)]` and `[TODO: author@upb.ro]` untouched. Removed all stub `\todo{}` sections and unescaped `&`. Drafted complete Sections I–VII (`main.tex:54-447`) compiling cleanly to exactly 8 balanced IEEEtran two-column pages. |
| **`B-02`** | `FIXED` | Evaluated checkpoints (`checkpoints/neuromesh_snn_ppo.pt`, `checkpoints/dense_gnn_bc.pt`, `checkpoints/gru_gine_bc.pt`) recorded in `results/run_metadata.json:31-34`. Strictly decentralized role execution via `neuromesh/sim/decentralized_executor.py` (zero oracle leakage) documented in Sec. IV-C (`main.tex:199-203`) and Sec. V-A (`main.tex:241-247`). |
| **`B-03`** | `FIXED` | Populated full post-audit 30-seed (`9001--9030`, `N=16`, `H_max=240 s`, `dt=0.2 s`, `p_drop ∈ {0.0, 0.10, 0.25}`) results directly from `v0.5/results/benchmark_summary.csv`, `benchmark_raw.csv`, `efficiency_benchmark.json`, `integrator_invariance.csv`, `rollover_sensitivity.csv`, `decay_mode_ablation.csv`, `training_history_stage1.json`, `training_history_ppo.json`, and `run_metadata.json`, with **41** `% source:` provenance comments inside `main.tex`. |
| **`B-04`** | `FIXED` | Documented runnable Stage 2 Semi-MDP PPO (`neuromesh/training/train_ctde_ppo.py`) with Eq. (10) reward (NO spike penalty), time-aware GAE ($\gamma_k = e^{-\eta_\gamma \Delta t_k}$), Schulman $k_3$ KL early stopping, and monotone validation gating on seeds `2000--2009` (`main.tex:212-220`). Candidly reported risk-aversion collapse (`accepted_updates = 0`; val recall dropped `39.8% -> 4.3--6.7%`, deaths `1.3 -> 0.0`) so gating kept Stage 1 BC+DAgger weights (`main.tex:254-255`, `fig6_training_curves.pdf`, Abstract). |
| **`B-05`** | `PARTIAL` | Global ACK teleportation replaced by routed RF `CASUALTY_ACK` (`mesh_plasticity.py:733-745`, `main.tex:101`). Global BFS/Dijkstra replaced by local split-horizon 12-hop `distance_vector` routing (`mesh_plasticity.py:233-321`, `main.tex:106-107`). Global `_claimed_goals` replaced by 1-hop claim deconfliction (`decentralized_executor.py:338-364`, `main.tex:201`). **Remaining disclosed scope:** synchronous GINE tensor aggregation across $K_{\text{sub}}=4$ substeps lacks per-substep neural packet drops; documented explicitly in Sec. VI (`main.tex:441`). |
| **`B-06`** | `FIXED` | Standardized `80 °C -> 65 °C` hysteresis retreat threshold across all decentralized policies (`main.tex:128, 247`), matched 37-epoch BC+DAgger budgets (25 BC + 2×6 DAgger, full 36-episode aggregated set) across SNN, `Dense-GNN`, and `GRU-GINE` (`main.tex:205-207`, `training_history_stage1.json:13-16`), fixed `T-E-AntHocNet` constant baseline evaporation $\lambda_0$ (`te_anthocnet.py:65-87`, `main.tex:246`), wired 1-hop lateral inhibition to `SCOUT` claims only (`decentralized_executor.py:337-376`, `main.tex:201`), and verified pre-step demo observations with active packet routing (`main.tex:205`). |
| **`B-07`** | `FIXED` | Added complete numbered Eqs. (1)–(11) matching `v0.5/neuromesh/` exactly: fire plume (`eq:fire_field`), thermal ODE (`eq:thermal_ode`), liveness lease (`eq:liveness`), fatigue decay (`eq:lambda_eff`), exact exponential integrator (`eq:exact_integrator`), CT-LIF L1/L2 substeps with `gine1(s2)` feedback & soft-reset carry (`eq:ctliff1`, `eq:ctliff2`), ATan surrogate (`eq:atan`), homeostatic loss (`eq:homeo_loss`), Stage 2 reward (`eq:reward`), and break-even bound (`eq:breakeven`). Included all 6 vector figures (`fig1`–`fig6`) and all 4 `booktabs` tables (`tab:main_bench`, `tab:ablations`, `tab:efficiency`, `tab:khepera`). |

---

## Major Issues (`M-01` – `M-09`)

| ID | Status | Exact Resolution & File / Line References |
| :--- | :--- | :--- |
| **`M-01`** | `FIXED` | Documented `p_drop` applied to both data packets and heartbeats (`main.tex:105`), rollover lease release + 2-hop `SOS_STATIC_RELAY` (`main.tex:130`), `SoC == 0 -> DEAD` power shutdown (`main.tex:125`), YAML-aligned `H_max = 240 s` and train-vs-eval `dt` (`0.5 s` vs `0.2 s`, `main.tex:244-245`), and seeded `AODV+Greedy` RNG (`main.tex:246`). |
| **`M-02`** | `FIXED` | Derived $\bar{S}_{\text{break-even}} = \frac{1}{4 \times (2/3)} = 0.375$ (`main.tex:369-374`). Reported separate L1 (`0.141`), L2 (`0.161`), and total (`0.151`) firing rates, explicitly separated binary synaptic ACs (`309.1/node`: `165.0` L1 + `144.1` L2) from non-spiking FP32 MACs (`84,864/node`: `4,864` encoder + `2,176` role head + `77,824` dense GINE), and computed framed wire payloads (`83 B` = `19 B` framing + `64 B` L1+L2 spikes vs `147 B` INT8 / `275 B` FP16 / `96.3 B` sparse; `main.tex:375-404`, `tab:efficiency`, `fig5_efficiency_wire.pdf`). |
| **`M-03`** | `FIXED` | Added exact SI/engineering units (`P_drive = 0.5 °C·m^-1`, steady-state `+12 °C` rise -> `37 °C` in `25 °C` air; $\lambda_{\text{hit}}$ in `s^-1` and `4×10^-5 s^-1 °C^-1`), exact sublinear fire plume $\sigma(t)=\sigma_0\sqrt{1+0.0025t}$ with `0.2` wall attenuation (`eq:fire_field`), immediate soft-reset carry across epochs, and exact `gine1(s2[k-1], ...)` feedback (`eq:ctliff1`–`eq:ctliff2`, `main.tex:110-124, 178-197`). |
| **`M-04`** | `PARTIAL` | Explicitly scoped learned module to 4-way role arbitration (`task_head` unused, 2,305 params) and justified deferred `CBBA` / `MAPPO` / `QMIX` in Sec. VI (`main.tex:438`). Reported fixed per-fault reclamation latency (`fault_recovery_latency_s`: `0.44 s` vs `2.52 s` `NoThermalRot.`, `3.14 s` `AODV+Greedy`, `3.96 s` `T-E-AntHocNet`; `tab:ablations`, `main.tex:337-338`, noting `n=11/30` on `NoLateralInhibition`). Reported Holm--Bonferroni $p_{\text{Holm}}$ and rank-biserial effect sizes $r$ consistently (`tab:main_bench`, `main.tex:299-307`). |
| **`M-05`** | `PARTIAL` | Cleaned `v0.5/refs.bib`: stripped all 10 `[UNVERIFIED: ...]` notes, replaced all braced `{others}` with verified full author lists (`yan2026energy`, `narasimhan2025ecosnnrfd`, `zanatta2024spikegym`) or unbraced `and others` (`tranzatto2022cerberus`, `hudson2022csiro`, `biggie2023marble`), moved all arXiv IDs to `howpublished`/`note`, added verified DOIs/volumes/pages (`wu2025split`, `zhu2024snnswarm`, `dholey2022acolbr`, `dahachinanon2023sparse`, `lemaire2022analytical`), braced `{Byzantine}`, removed unused `sheikder2026martian`, added `cnair2026momaia` for Tunelul Momaia facts (removing `\unverified{}`), and moved `xu2026tunnelfire,su2026dualtunnel` to fire dynamics (`main.tex:57-58`). Manual Scopus/WoS archival verification of URL-only publisher entries (`chen2025graphgru`, `lu2026grunppo`, `kumar2026authority`, `erfaniantaghvayi2026antbp`, `xu2026tunnelfire`, `su2026dualtunnel`) and primary CNAIR PDF indexing remain transparently noted in Sec. VI (`main.tex:442`). |
| **`M-06`** | `FIXED` | Added concrete-bore waveguide/multipath/polarization omissions in Sec. VI (`main.tex:437`) and reported the 30-seed rollover RF attenuation sensitivity sweep (`range_scale ∈ {0.5, 0.7, 1.0}`, `drop_penalty ∈ {0.0, 0.15, 0.30}`) from `results/rollover_sensitivity.csv` (`main.tex:361-365`, `fig4_integrator_and_rollover.pdf`), candidly noting null recall differences (`55.6--56.3%`, `p_Holm = 1.00`) due to ~1 rollover/episode at `N=16`. |
| **`M-07`** | `FIXED` | Documented `2.0 s` per-(robot, casualty) retransmission cooldown (`main.tex:101`) and ablated `symmetric_max` vs `downstream_to` edge decay from `results/decay_mode_ablation.csv` (`tab:ablations`, `main.tex:342-343`, `p=0.365` at `p_drop=0.0`, `p=1.000` at `p_drop=0.10`). |
| **`M-08`** | `FIXED` | Disambiguated all overloaded symbols: position $\mathbf{q}_i(t)$ vs `p_drop`, horizon $H_{\max}$ vs substeps $K_{\text{sub}}=4$ vs temperature $T$, plasticity gain $\eta_w$ vs PPO rate $\eta_\gamma$, $\lambda_{\text{hit}}$ vs $\lambda_0, \lambda_{\text{eff}}$ vs $\lambda_h$ vs $\lambda_{\text{GAE}}$, $\alpha_{\text{atan}}$ vs $\alpha_T, \alpha_B$. Corrected scale compression to `1:11.25 (nominally 1:10)` (`main.tex:97`). Removed `\unverified{}` using `cnair2026momaia`. Clarified SubT drop-off wireless mesh beacons (`tranzatto2022cerberus`, `hudson2022csiro`, `biggie2023marble`) vs healthy mobile relays (`feoflushing2016ssrr`) without misattributing tethered hubs (`main.tex:86`). Defined `1.0 s` unobstructed LOS dwell requirement (`main.tex:99`). |
| **`M-09`** | `FIXED` | Scoped interval invariance explicitly to $w_{ij}(t)$ and inter-epoch membrane decay while noting fixed inner LIF leak $\beta = 0.85$ (`main.tex:176`), and reported exact-vs-Euler invariance across $\Delta t \in \{0.1, 0.2, 0.5, 1.0\}\,\text{s}$ and jittered $[0.05, 1.0]\,\text{s}$ steps (`<= 1.02e-14` vs Euler `0.1608`, `results/integrator_invariance.csv`, `main.tex:361-363`, `fig4_integrator_and_rollover.pdf`). |

---

## Minor Issues (`m-01` – `m-06`)

| ID | Status | Exact Resolution & File / Line References |
| :--- | :--- | :--- |
| **`m-01`** | `FIXED` | Eliminated all formulaic em-dash appositive pairs in body prose (`0` hits verified via regex), replaced automated "retrieved IEEE/SpringerLink/ScienceDirect" wording, and removed defensive "We state plainly that..." throat-clearing (`main.tex:72-91`). |
| **`m-02`** | `FIXED` | Tightened Abstract to **218 words** with crisp 15–28 word sentences (`main.tex:46-48`), split long semicolon chains across Intro and Sec. II-D, and switched to short plain terms after introducing module names once. |
| **`m-03`** | `FIXED` | Deleted drafting placeholder comments and added **41** `% source:` provenance comments mapping every numeric table, hyperparameter, and claim to exact files/keys inside `v0.5/`. |
| **`m-04`** | `FIXED` | Moved the `5 m × 5 m` Khepera IV arena and `1.2 m` virtual RF gate out of Sec. III-B (`main.tex:104` cross-references cleanly) into Sec. V-E (`main.tex:406-412`). |
| **`m-05`** | `FIXED` | Documented exact activations (`ReLU` in SNN vs `SiLU` in `GRU-GINE`/`Dense-GNN`, `main.tex:246`), inactive `task_head` (`2,305` params retained for API compatibility, `main.tex:248`), and full 36-episode aggregated DAgger dataset (`main.tex:207`). |
| **`m-06`** | `FIXED` | Included complete `DATA_PENDING` Table IV skeleton (`tab:khepera`, `main.tex:414-432`) with ROS 2 Jazzy topic bindings from `configs/lab_khepera_3robot.yaml` and explicit `\todo{DATA REQUIRED: live 3-robot Khepera~IV arena trials}` placeholder. Zero fabricated hardware metrics. |

---

## Automated Hygiene Audit Summary

- **Banned AI-isms (`delve`, `underscore`, `paramount`, `tapestry`, `multifaceted`, `seamless`, `cutting-edge`, `groundbreaking`, `holistic`, `paradigm shift`, `leverages`, `utilizes`, `pivotal`, `testament to`, `in the realm of`, `it is worth noting that`, `plays a crucial role`, `paves the way`, `serves as a`, `noteworthy`, `comprehensive overview`):** `0` hits
- **Contractions:** `0` hits
- **Body prose em-dashes (`---`):** `0` hits
- **Abstract length:** `218` words
- **Provenance comments (`% source:`):** `41`
- **Author placeholders preserved:** `[TODO: Author Name(s)]` (`True`), `[TODO: author@upb.ro]` (`True`)
- **BibTeX integrity:** `36` cited / `36` present / `0` missing / `0` unused / `0` `[UNVERIFIED]` / `0` `{others}` / `0` `eprint`
- **ONNX parity verified directly:** `/home/andy/.venv/bin/python` calling `verify_onnx_parity_and_latency` on `checkpoints/neuromesh_snn_ppo.pt` & `checkpoints/neuromesh_snn.onnx` -> `max_abs_err = 1.43e-06`
- **PDF build:** `Pages: 8` exact, `0` errors, `0` undefined references/citations, `0` `Overfull \hbox`
