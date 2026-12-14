# Relevant Literature (`papers/`)

Curated reading list for **root-level mixed-outcome failure attribution ($\mathbf{L1}_{\mathrm{MC}}$)**, organized around Implicit PRMs, generative log-ratio verifiers, RL temporal credit assignment / group-rollout decomposition, and math/agent failure benchmarks.

---

## 1. Implicit PRMs & Outcome-to-Process Supervision

| File | Paper | Key Relevance to $\mathbf{L1}_{\mathrm{MC}}$ |
| :--- | :--- | :--- |
| [yuan2025_implicit_prm.pdf](yuan2025_implicit_prm.pdf) | **Free Process Rewards without Process Labels** (Yuan et al., ICML 2025, `arXiv:2412.01981`) | Core Implicit PRM: log-likelihood ratio $\beta\log(\pi_\theta/\pi_{\mathrm{ref}})$ trained strictly on outcome labels yields step rewards for free. |
| [cui2025_prime.pdf](cui2025_prime.pdf) | **Process Reinforcement through Implicit Rewards (PRIME)** (Cui et al., 2025, `arXiv:2502.01456`) | Scales Implicit PRMs online for RL; practical training recipes and stability insights. |
| [gao2026_ipvrm.pdf](gao2026_ipvrm.pdf) | **Unleashing Implicit Rewards: Prefix-Value Learning for Distribution-Level Optimization (IPVRM)** (Gao et al., 2026, `arXiv:2604.13197`) | Diagnoses Implicit PRM train–inference mismatch and derives step signals via TD differences of learned prefix values; evaluated on ProcessBench. |
| [li2024_pqm.pdf](li2024_pqm.pdf) | **Process Reward Model with Q-Value Rankings (PQM)** (Li & Li, 2024, `arXiv:2410.11287`) | Frames PRM step scoring via MDP $Q$-value rankings rather than independent step classification. |
| [cheng2025_pure.pdf](cheng2025_pure.pdf) | **Stop Summation: Min-Form Credit Assignment Is All Process Reward Model Needs for Reasoning (PURE)** (Cheng et al., NeurIPS 2025, `arXiv:2504.15275`) | Shows additive return summation smears credit / causes reward hacking; proposes min-form aggregation matching weakest-link errors. |
| [setlur2025_pav.pdf](setlur2025_pav.pdf) | **Rewarding Progress: Scaling Automated Process Verifiers for LLM Reasoning (PAV)** (Setlur et al., ICLR 2025, `arXiv:2410.08146`) | Formalizes process reward as step-level *progress* (advantage $V_t - V_{t-1}$) under a prover policy. |

---

## 2. Generative Classifiers & Contrastive Log-Ratio Scoring

| File | Paper | Key Relevance to $\mathbf{L1}_{\mathrm{MC}}$ |
| :--- | :--- | :--- |
| [krause2021_gedi.pdf](krause2021_gedi.pdf) | **GeDi: Generative Discriminator Guided Sequence Generation** (Krause et al., EMNLP Findings 2021, `arXiv:2009.06367`) | Foundational Bayes-rule generative discriminator using class-conditional LMs $\log P(s_t \mid h_{t-1}, Y{=}1)/P(s_t \mid h_{t-1}, Y{=}0)$. |
| [liu2021_dexperts.pdf](liu2021_dexperts.pdf) | **DExperts: Decoding-Time Controlled Text Generation with Experts and Anti-Experts** (Liu et al., ACL 2021, `arXiv:2105.03023`) | Foundational two-SFT-model ("expert" on positive traces vs. "anti-expert" on negative traces) log-ratio formulation. |

---

## 3. RL Temporal Credit Assignment & Group-Rollout Decomposition

| File | Paper | Key Relevance to $\mathbf{L1}_{\mathrm{MC}}$ |
| :--- | :--- | :--- |
| [arjonamedina2019_rudder.pdf](arjonamedina2019_rudder.pdf) | **RUDDER: Return Decomposition for Delayed Rewards** (Arjona-Medina et al., NeurIPS 2019, `arXiv:1806.07857`) | Classic sequence value predictor $V(h_t)$ + contribution differences $V(h_t) - V(h_{t-1})$ for delayed episodic outcomes. |
| [harutyunyan2019_hca.pdf](harutyunyan2019_hca.pdf) | **Hindsight Credit Assignment (HCA)** (Harutyunyan et al., NeurIPS 2019, `arXiv:1912.02503`) | Assigns step credit via hindsight outcome-conditioned action likelihoods $P(a_t \mid s_t, Y)$ instead of purely forward value prediction. |
| [ren2022_rrd.pdf](ren2022_rrd.pdf) | **Learning Long-Term Reward Redistribution via Randomized Return Decomposition (RRD)** (Ren et al., ICLR 2022, `arXiv:2111.13485`) | Scalable least-squares return decomposition for long-horizon episodic feedback. |
| [feng2025_gigpo.pdf](feng2025_gigpo.pdf) | **Group-in-Group Policy Optimization (GiGPO)** (Feng et al., 2025, `arXiv:2505.10978`) | Retroactively groups shared *anchor states* across $K$ root rollouts to extract step-level relative advantages without branching. |
| [cheng2026_graphgpo.pdf](cheng2026_graphgpo.pdf) | **Beyond Trajectory-Level Attribution: Graph-Based Credit Assignment (GraphGPO)** (Cheng et al., ICML 2026, `arXiv:2605.26684`) | Merges $K$ root rollouts into a unified state-transition graph to compute per-edge credit / distance-to-goal without replay. |
| [li2026_hsd.pdf](li2026_hsd.pdf) | **Localizing Credit at the Divergence: Path-Conditioned Self-Distillation (HSD)** (Li et al., 2026, `arXiv:2606.15576`) | Uses winning peer rollouts from the same $K$-group to localize token/step supervision right at the divergence point. |
| [lin2026_dwdpo.pdf](lin2026_dwdpo.pdf) | **dwDPO: Training Multi-Turn LLM Agents via Divergence-Weighted DPO** (Lin et al., EMNLP 2026, `2026.emnlp-main.2406`) | Detects the first divergence step between winning/losing trajectories via implicit rewards and concentrates DPO loss around it. |
| [huang2026_etro.pdf](huang2026_etro.pdf) | **Distill Until Divergence: Error-Truncated Hindsight Distillation (ETRO)** (Huang & Zhu, 2026, `arXiv:2610.23048`) | Truncates failed rollouts at the earliest divergence from winning paths to avoid penalizing valid prefixes or noisy suffixes. |
| [zhu2026_lvrl.pdf](zhu2026_lvrl.pdf) | **LLM Value Functions for Credit Assignment in Agentic RL (LVRL)** (Zhu et al., 2026, `arXiv:2610.15840`) | Conditions an LLM value estimator on group summaries and pass rates across $K$ rollouts. |

---

## 4. Math PRM Datasets, Benchmarks & Label-Free Failure Attribution

| File | Paper | Key Relevance to $\mathbf{L1}_{\mathrm{MC}}$ |
| :--- | :--- | :--- |
| [lightman2024_prm800k.pdf](lightman2024_prm800k.pdf) | **Let's Verify Step by Step (PRM800K)** (Lightman et al., ICLR 2024, `arXiv:2305.20050`) | Primary human step-labeled math benchmark & dataset. |
| [wang2024_mathshepherd.pdf](wang2024_mathshepherd.pdf) | **Math-Shepherd** (Wang et al., ACL 2024, `arXiv:2312.08935`) | Branched MC rollout supervision ($\mathbf{L1}^+$) contrast baseline. |
| [zheng2025_processbench.pdf](zheng2025_processbench.pdf) | **ProcessBench** (Zheng et al., ACL 2025, `arXiv:2412.06559`) | Gold-standard benchmark specifically evaluating *earliest-error localization* in math reasoning. |
| [zeng2025_versaprm.pdf](zeng2025_versaprm.pdf) | **VersaPRM** (Zeng et al., ICML 2025, `arXiv:2502.06737`) | Multi-domain PRM dataset & synthetic reasoning verification pipeline. |
| [duan2025_actprm.pdf](duan2025_actprm.pdf) | **ActPRM: Efficient Process Reward Model Training via Active Learning** (Duan et al., 2025, `arXiv:2504.10559`) | Active-learning PRM training & step-labeled math datasets. |
| [zhang2025_whowhen.pdf](zhang2025_whowhen.pdf) | **Who&When** (Zhang et al., ICML 2025, `arXiv:2505.00212`) | Multi-agent failure attribution benchmark (earliest decisive error step & agent). |
| [yeh2026_oat.pdf](yeh2026_oat.pdf) | **Tracing Agentic Failure from the Flow of Success (OAT)** (Yeh et al., NeurIPS 2026, `arXiv:2607.12747`) | Label-free *success-only* (one-class) failure attribution baseline. |
| [do2026_soap.pdf](do2026_soap.pdf) | **Can Failed Trajectories Reveal Where Agents Go Wrong? (SOAP)** (Do et al., 2026, `arXiv:2610.13105`) | Label-free *failure-only* attribution + backward propagation to undo downstream contamination. |
