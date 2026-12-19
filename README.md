# Awesome Credit Assignment in LLM RL [![Awesome](https://awesome.re/badge.svg)](https://awesome.re)

[![arXiv](https://img.shields.io/badge/arXiv-2604.09459-b31b1b.svg)](https://arxiv.org/abs/2604.09459)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](https://github.com/xxzcc/Awesome-Credit-Assignment-in-LLM-RL/pulls)

**Which token, tool call, memory operation or agent changed the outcome?** Explore credit assignment in reasoning, interactive agents and multi-agent RL.

[Latest additions](#202612-refresh) · [Start here](START_HERE.md) · [Choose a method](method_decision_tree.md) · [Browse offline](docs/index.html) · [CSV](data/papers.csv) · [JSON](data/papers.json) · [CA-ID Card](templates/ca-id-card.json)

| What you need | Where to look |
|---|---|
| All **107 catalog entries** | [Living catalog](data/README.md) including related work and evaluations. Open `docs/index.html` from a local checkout to search and export results. |
| The **69 papers** in the survey | [Published v3 inventory](data/survey-v3.csv) through July 31, 2026. 56 core methods and 13 adjacent or boundary papers. |
| Diagnostic evidence | [Six diagnostics and the 42-paper subset](docs/survey.md). The full-text subset is part of the 69. |
| Team rewards | [Multi-agent methods](#multi-agent-credit-assignment) · [Companion MAS catalog](https://github.com/xxzcc/awesome-llm-mas-rl) |

[**From Reasoning to Agentic: Credit Assignment in Reinforcement Learning for Large Language Models**](https://arxiv.org/abs/2604.09459v3) · Chenchen Zhang

The 47 numbered entries and the historical figures below preserve the original reading order. The v3 inventory has its own row numbers and labels. Join the two by paper ID. The living catalog includes the v3 corpus, so the counts overlap.

---

## Contents

- [Recent Additions](#recent-additions)
- [Foundational & Background](#foundational--background)
  - [Surveys & Overviews](#surveys--overviews)
  - [Classical RL Foundations](#classical-rl-foundations)
  - [RL Algorithms for LLMs](#rl-algorithms-for-llms)
  - [PRM Foundations](#prm-foundations)
- [Credit Assignment in Reasoning RL](#credit-assignment-in-reasoning-rl)
  - [Token-Level Methods](#token-level-methods)
  - [Segment-Level Methods](#segment-level-methods)
  - [Step-Level Methods](#step-level-methods)
- [Credit Assignment in Agentic RL](#credit-assignment-in-agentic-rl)
  - [Turn-Level Process Reward Models](#turn-level-process-reward-models)
  - [Hindsight & Counterfactual Methods](#hindsight--counterfactual-methods)
  - [Critic-Free Step-Level Methods](#critic-free-step-level-methods)
  - [Hierarchical Methods](#hierarchical-methods)
  - [Information-Theoretic Methods](#information-theoretic-methods)
  - [Implicit & DPO-Based Methods](#implicit--dpo-based-methods)
  - [Infrastructure & Practical Methods](#infrastructure--practical-methods)
- [Multi-Agent Credit Assignment](#multi-agent-credit-assignment)
- [Benchmarks](#benchmarks)
- [Citation](#citation)

---

## Overview

The figures show the original taxonomy. For current titles and the v3 classification, use the [inventory guide](docs/survey.md).

<p align="center">
  <img src="assets/taxonomy.png" width="90%" alt="Taxonomy Grid">
</p>

<p align="center">
  <img src="assets/taxonomy_tree.png" width="90%" alt="Taxonomy Tree">
</p>

Credit assignment (CA) in LLM RL addresses a fundamental question: when the only feedback is a sparse terminal reward, **which actions were responsible for the outcome?** This problem manifests in two regimes:

- **Reasoning RL**: Credit must be distributed across tokens and steps within a single chain-of-thought generation (500--30K+ tokens)
- **Agentic RL**: Multi-turn environment interaction introduces stochastic transitions, partial observability, and horizons of 100+ turns (100K--1M tokens)

Our taxonomy organizes methods along two axes:
- **Granularity**: Token / Segment / Step-Turn / Multi-Agent
- **Methodology**: Monte Carlo / Temporal Difference / LLM-as-Critic / Game-theoretic / Information-theoretic / uncertainty-control / verifiable-feedback shaping

Recent agentic-RL papers increasingly move beyond generic trajectory-level rewards toward **turn/action-aware optimization**: execution feedback for coding agents, response-level entropy or uncertainty control, information-gain normalization across turns, and structured action credit for CLI-style environments.

---

## Updates

- **[2026.12]** Added Memory-R2 and AutoResearch to complete v3 coverage. The earlier 28-entry refresh included SPADER (PR #5), Interleaved Reasoning (PR #6), graph-based credit, tool credit and critic comparisons.
- **[2026.09]** Added DRACO as a core Agentic RL method for rubric-attributed step-level credit assignment.
- **[2026.08]** Backfilled $\Delta$Belief-RL as a core turn-level method for intrinsic belief-change credit assignment.
- **[2026.07]** Added the grouped paper refresh, method decision guide, machine-readable catalog, release notes, and contribution workflow.
- **[2026.05]** Added recent agentic, coding-agent, uncertainty-control, multi-agent orchestration, and adjacent credit-assignment papers.
- **[2026.04]** First version of the survey released on arXiv. Repository created.

---

## Recent Additions

Recent additions are newly added to this repository, not necessarily newly published papers. We mark papers as **core** when the method directly changes how sparse outcome signal is assigned to tokens, turns, actions, or agents. Some core papers are backfilled; non-core entries are listed as **near-core**, **related signals**, or **evaluation** resources.

### 2026.12 Refresh

#### Survey v3 backfill

| Paper | Year | Type | Granularity | Why it is relevant |
|---|---|---|---|---|
| **Memory-R2: Fair Credit Assignment for Long-Horizon Memory-Augmented LLM Agents** [[Paper]](https://arxiv.org/abs/2605.21768v1) | 2026 | Core | Memory operation | Memory-R2 compares rerollouts from matched memory states to credit individual memory operations. |
| **Auto Research with Specialist Agents Develops Effective and Non-Trivial Training Recipes** [[Paper]](https://arxiv.org/abs/2605.05724v1) | 2026 | Adjacent | Trial | AutoResearch traces feedback through a lineage of training trials. The relevant decision unit is a trial. |

#### Core Methods

| Paper | Year | Type | Granularity | Why it is relevant |
|-------|------|------|-------------|--------------------|
| **SPADER: Step-wise Peer Advantage with Diversity-Aware Exploration Rewards for Multi-Answer Question Answering** [[Paper]](https://aclanthology.org/2026.emnlp-main.894/) | 2026 | Core | Step | Aligns parallel search trajectories by decision step and estimates critic-free step advantages from peer returns; a separate diversity-aware reward encourages finding rare correct answers. |
| **PACT: From Credit Assignment to Critic Alignment** [[Paper]](https://arxiv.org/abs/2609.26355) | 2026 | Core | Token | Uniquely characterizes token-level credit via Completeness, Prefix Consistency, and Neutrality, connects OPD and RLOO to expected token credit, and introduces Actor-then-Critic importance-sampled critic alignment (PACT). |
| **Back to the Definition: Estimating Step-Level Advantages via Trajectory Graphs for Agentic Reinforcement Learning (GRAFT)** [[Paper]](https://arxiv.org/abs/2609.28963) | 2026 | Core | Step | Grafts rollout trajectories into a shared trajectory graph (GRAFT), recovers state values via Bellman iteration, and computes edge-level step advantages with Graph GAE without per-state resampling. |
| **GraphHCA: Closed-Form Hindsight Credit Assignment for Long-Horizon LLM Agents** [[Paper]](https://arxiv.org/abs/2609.35084) | 2026 | Core | Step | Realizes hindsight credit assignment without an auxiliary hindsight model by reducing the hindsight probability ratio to log-success-potential increments solved via discounted recursion on the pooled transition graph. |
| **Cross-Rollout Bellman Closure for Long-Horizon Agentic Reinforcement Learning (CRBC)** [[Paper]](https://arxiv.org/abs/2609.35082) | 2026 | Core | Step | Merges a rollout group into a finite empirical process with absorbing outcome boundaries and solves its behavior-policy Bellman fixed point in one linear solve to propagate step-level credit across shared anchor states. |
| **Credit Where It Matters: Dependency-Aware Policy Optimization for Terminal Agents (DepGPO)** [[Paper]](https://arxiv.org/abs/2610.03634) | 2026 | Core | Step | Builds a command read-write dependency graph from terminal execution traces (DepGPO), traces backward from verifier-inspected resources, and redistributes trajectory advantages to causally relevant writes and supporting reads. |
| **LLM Value Functions for Credit Assignment in Agentic RL (LVRL)** [[Paper]](https://arxiv.org/abs/2610.15840) | 2026 | Core | Step | Estimates policy-aware state values in-context with a frozen LLM calibrated against known initial and terminal values (LVRL), deriving step-level credit from value differences and extending it to value-guided distillation (LVOPD). |
| **Of Errors and Echoes: Responsibility-Aware Credit Assignment for Tool-Use Agents (ECHO)** [[Paper]](https://arxiv.org/abs/2610.16027) | 2026 | Core | Action | Separates error responsibility from credit allocation (ECHO) by distinguishing newly introduced errors, inherited consequences, and recoveries, counting shared downstream penalties once and bounding self-repair rewards. |
| **TPPO: Tracking-Value PPO For Language Model Reasoning** [[Paper]](https://arxiv.org/abs/2610.16794) | 2026 | Core | Token | Decomposes successive prefix values into additive Bayesian log-odds updates and trains a cumulative value critic from terminal outcomes so token-level value evolution and advantages remain trackable. |
| **ProAS: A Progress-Aware Advantage Shaping Framework for Multi-Turn Agentic Reinforcement Learning** [[Paper]](https://arxiv.org/abs/2610.18683) | 2026 | Core | Turn | Uses a dynamically evolving Agentic Reference Graph to mask structurally unreasonable incentives in preferred trajectories and asymmetrically redistribute penalties in failed multi-turn rollouts without a learned critic. |
| **Each Reward to Its Relevant Tokens: Reward-Specific Token-Level Credit Assignment for Multi-Reward RL (MRTPO)** [[Paper]](https://arxiv.org/abs/2610.21439) | 2026 | Core | Token | Replays each response with and without a reward's verifier information (MRTPO) and uses per-token Jensen-Shannon distance between next-token distributions to route each reward's advantage only to its relevant tokens. |
| **Self-Credit: Credit Assignment for Long-Horizon Agentic RL via Intra-group Rescaling** [[Paper]](https://arxiv.org/abs/2610.28388) | 2026 | Core | Turn | Has the policy cite earlier evidence-bearing turns during rollouts, refines those self-generated credits by comparing cited actions across successful and failed rollouts in the same prompt group, and reweights turn advantages. |
| **Hindsight Credit Assignment over Trees for Agentic RL (TriGRPO)** [[Paper]](https://arxiv.org/abs/2611.02706) | 2026 | Core | Step | Builds rollout trees via hindsight-guided sibling branching at matched decision states (TriGRPO) and combines root-group, parent-sibling node-group, and cross-task group advantages for long-horizon agents. |
| **When Credit Turns Against Tools: Transition-Aware Credit Assignment in Agentic Reinforcement Learning (TACA)** [[Paper]](https://arxiv.org/abs/2611.11330) | 2026 | Core | Token/Turn | Diagnoses tool-use suppression under outcome-level RLVR and introduces TACA, combining nonnegative tool-token Advantage Projection, tool-vs-direct Decision Contrast, and supervised replay to preserve tool credit. |
| **AgentOPSD: Turn-Level Credit Assignment via Recursive Belief Revision** [[Paper]](https://arxiv.org/abs/2611.12587) | 2026 | Core | Turn | Aggregates token-level log-probability gaps between a skill-conditioned self-teacher and student within each turn and applies recursive Bayesian log-odds updates to reallocate outcome advantages across turns with sign-preserving bounded multipliers. |
| **Turning Multi-Agent Communication into Token-Level Credit with On Policy Self Distillation (OPSD4MAS)** [[Paper]](https://arxiv.org/abs/2611.16206) | 2026 | Core | Token/Agent | Converts downstream multi-agent communication facts into per-agent token-level credit via On-Policy Self Distillation (OPSD4MAS) with coarse relation filtering and fine-grained leave-one-out influence filtering alongside GRPO. |
| **AnchorCredit: Output-Anchored Credit Assignment for Structured Generation with Multiple Verifiable Rewards** [[Paper]](https://arxiv.org/abs/2611.30881) | 2026 | Core | Sentence/Component | Uses policy-model attention from structured output anchors to preceding reasoning sentences to estimate sentence-component associations and route component-specific advantages without extra discriminators. |
| **SPRM: From Cooperative Games to Marginal-Contribution Process Reward Modeling** [[Paper]](https://arxiv.org/abs/2611.37191) | 2026 | Core | Step | Models a reasoning trace as an ordered cooperative game and redistributes terminal correctness payoffs to steps via Aumann-Shapley-style Step Value Integration to train a dual-head PRM from outcome-only data. |
| **ProCAP: Decomposing Credit Assignment for Long-Horizon Agentic Reinforcement Learning** [[Paper]](https://arxiv.org/abs/2611.37624) | 2026 | Core | Turn | Decomposes turn-level evaluation into Compliance, Adaptation, and Progress using a frozen judge plus programmatic execution checks, then aggregates them into compliance-capped bounded turn credits combined with GRPO. |
| **Beyond the Rollout Group: Training Language Agents with Credit from Past Decisions (CRISP)** [[Paper]](https://arxiv.org/abs/2612.03272) | 2026 | Core | Turn | Retrieves comparable historical turns across past rollouts (CRISP) and relates past action-outcome pairs to the current choice via a policy-conditioned action kernel to supply signed step-level credit beyond the current group. |

#### Near-Core / CA-Adjacent Optimization

| Paper | Year | Type | Granularity | Why it is relevant |
|-------|------|------|-------------|--------------------|
| **Interleaved Reasoning for Large Language Models via Reinforcement Learning** [[Paper]](https://arxiv.org/abs/2505.19640) | 2025 | Near-Core | Step | Uses pure-RL training (PPO, GRPO, REINFORCE++) with rule-based verifiable rewards on intermediate answers across interleaved thinking and answering turns without external tools or length penalties. |
| **Surprising Success, Repeated Failure: Entropy-Guided Credit Assignment for Exploration in LLM Reasoning (EAPO)** [[Paper]](https://arxiv.org/abs/2609.33781) | 2026 | Near-Core | Token | Couples normalized token entropy with the sign of response advantage (EAPO) to reinforce high-entropy tokens in successful rollouts and penalize low-entropy confident failures while sparing uncertain recovery positions. |
| **DTCA: Denoising Token Credit Assignment for Reinforcement Learning in Diffusion Language Models** [[Paper]](https://arxiv.org/abs/2610.35201) | 2026 | Near-Core | Token | Extends token-level credit assignment to diffusion language models by scoring committed tokens via prediction-confidence gains on remaining masked positions, POS grouping, and update-induced entropy calibration. |
| **S3AC: Stabilized, Selective, and Scalable Actor-Critic for LLM Reasoning** [[Paper]](https://arxiv.org/abs/2610.35518) | 2026 | Near-Core | Token | Provides a practical critic-training recipe for long-CoT reasoning across 1.5B-397B models that restores token-specific critic advantages and uses prompt-level value baselines for Difficulty-Aware Prompt Sampling. |
| **SAEPO: Sparse-Autoencoder-Guided Credit Assignment for Policy Optimization** [[Paper]](https://arxiv.org/abs/2611.29936) | 2026 | Near-Core | Token | Uses pretrained sparse autoencoder (SAE) concept representations to score intermediate reasoning vs. answer tokens and shape token-level advantages as a plug-in module for GRPO and GSPO. |
| **Token-Level Credit Assignment via In-Context Value Learning** [[Paper]](https://arxiv.org/abs/2611.35388) | 2026 | Near-Core | Token | Conditions a value model in-context on multiple auxiliary rollouts and their rewards so counterfactual futures yield denser, lower-variance per-token advantage estimates for downstream policy fine-tuning. |

#### Related Signals

| Paper | Year | Type | Granularity | Why it is relevant |
|-------|------|------|-------------|--------------------|
| **Chunks as Arms: Multi-Armed Bandit-Guided Sampling for Long-Context LLM Preference Optimization (LongMab-PO)** [[Paper]](https://aclanthology.org/2026.acl-long.161/) [[Code]](https://github.com/NEUIR/LongMab-PO) | 2026 | Related Signal | Chunk | Models long-context document chunks as multi-armed bandit arms and updates chunk-level expected reward scores via UCB from response reward feedback to attribute evidence utility and construct diverse DPO preference pairs. |

#### Evaluation / Benchmark

| Paper | Year | Type | Granularity | Why it is relevant |
|-------|------|------|-------------|--------------------|
| **When Fine-Grained Credit Assignment Helps and Hurts: Multimodal Agentic Reinforcement Learning through Video Editing** [[Paper]](https://arxiv.org/abs/2610.35497) | 2026 | Evaluation | Turn/Token | Evaluates outcome-only GRPO, fixed vs. decaying LLM-judge PRMs, and OPSD across 30-60+ turn video-editing horizons, showing decaying PRMs help longest horizons while fixed PRMs trigger reward hacking and OPSD suffers signal dilution. |
| **To Critic Or Not To Critic** [[Paper]](https://arxiv.org/abs/2611.32013) | 2026 | Evaluation | Token/Trajectory | Compares critic-based PPO and critic-free GRPO across 1,200+ runs in control, math, and long-horizon terminal agents, showing critics win at small batches and longer horizons while GRPO catches up at larger batch and compute budgets. |

### 2026.09 Additions

#### Core Methods

| Paper | Year | Type | Granularity | Why it is relevant |
|-------|------|------|-------------|--------------------|
| **DRACO: Fine-Grained Credit Assignment with Dynamic Rubrics for Long-Horizon Agent Training** [[Paper]](https://arxiv.org/abs/2609.04094) | 2026 | Core | Step | Scores dynamically generated per-trajectory rubrics once per rollout with an LLM judge, then redistributes the group-relative advantage in closed form over the steps the judge attributes to each criterion; uses no ground-truth task-success reward, verifier, or learned attribution module. |

### 2026.08 Additions

#### Backfilled Core

| Paper | Year | Type | Granularity | Why it is relevant |
|-------|------|------|-------------|--------------------|
| **Intrinsic Credit Assignment for Long Horizon Interaction ($\Delta$Belief-RL)** [[Paper]](https://arxiv.org/abs/2602.12342) | 2026 | Core | Turn | Uses changes in the policy's log-probability of the known target as dense per-turn rewards, then computes turn-wise group-relative advantages without a separate critic or PRM. |

### 2026.07 Refresh and Gap-Fill

#### Backfilled Core

| Paper | Year | Type | Granularity | Why it is relevant |
|-------|------|------|-------------|--------------------|
| **GRPO-$\lambda$: Credit Assignment improves LLM Reasoning** [[Paper]](https://arxiv.org/abs/2510.00194) | 2025 | Core | Token/Sequence | Extends GRPO with critic-free lambda-return and eligibility-trace style weighting for finer token-sequence credit. |

#### Core Methods

| Paper | Year | Type | Granularity | Why it is relevant |
|-------|------|------|-------------|--------------------|
| **DelTA: Discriminative Token Credit Assignment for Reinforcement Learning from Verifiable Rewards** [[Paper]](https://arxiv.org/abs/2605.21467) | 2026 | Core | Token | Reweights RLVR updates with discriminative token coefficients to amplify token-gradient directions associated with reward differences. |
| **From Reasoning Chains to Verifiable Subproblems: Curriculum Reinforcement Learning Enables Credit Assignment for LLM Reasoning (SCRL)** [[Paper]](https://arxiv.org/abs/2605.22074) | 2026 | Core | Subproblem/Span | Converts reasoning chains into verifiable subproblems and assigns normalized advantages to corresponding answer spans. |
| **TRIAGE: Role-Typed Credit Assignment for Agentic Reinforcement Learning** [[Paper]](https://arxiv.org/abs/2606.32017) | 2026 | Core | Segment/Turn | Adds semantic role labels to outcome credit and maps them to bounded segment-level process rewards for agentic RL. |
| **Outcome-Grounded Advantage Reshaping for Fine-Grained Credit Assignment in Mathematical Reasoning (OAR)** [[Paper]](https://arxiv.org/abs/2601.07408) | 2026 | Core | Token/Step | Redistributes GRPO advantages using outcome-sensitivity signals from counterfactual perturbations or gradient proxies. |
| **CRAFT: Counterfactual Credit Assignment from Free Sibling Rollouts for Self-Distilled Agentic Reinforcement Learning** [[Paper]](https://arxiv.org/abs/2606.29476) | 2026 | Core | Token/Step | Uses free sibling rollouts to estimate signed counterfactual token credit for self-distilled agentic RL. |
| **Learning from Own Solutions: Self-Conditioned Credit Assignment for Reinforcement Learning with Verifiable Rewards (SC-GRPO)** [[Paper]](https://arxiv.org/abs/2606.18810) | 2026 | Core | Token | Uses verified self-conditioned trajectories to weight GRPO gradients with per-token KL-based credit. |
| **GRAIL: Gradient-Reweighted Advantages for Reinforcement Learning with Verifiable Rewards** [[Paper]](https://arxiv.org/abs/2606.04889) | 2026 | Core | Token | Applies gradient-activation saliency to reweight sequence-level advantages into intrinsic token-wise advantages. |
| **Verifiable Process Rewards for Agentic Reasoning (VPR)** [[Paper]](https://arxiv.org/abs/2605.10325) | 2026 | Core | Turn (verifiable feedback) | Converts intermediate symbolic or algorithmic oracles into dense turn-level supervision for long-horizon agentic credit assignment. |
| **Agent Reinforcement Learning via Pivotal-Aware Self-Feedback Retry (PivoARL)** [[Paper]](https://arxiv.org/abs/2607.03702) | 2026 | Core | Turn/Action | Identifies the pivotal erroneous turn via structured self-reflection and retries locally from that state, assigning cross-episode credit that rewards correct prefixes while isolating erroneous suffixes. |

#### Near-Core / CA-Adjacent Optimization

| Paper | Year | Type | Granularity | Why it is relevant |
|-------|------|------|-------------|--------------------|
| **APPO: Agentic Procedural Policy Optimization** [[Paper]](https://arxiv.org/abs/2606.12384) | 2026 | Near-Core | Decision/Procedure | Moves agent optimization toward fine-grained procedure decisions and procedure-level advantage scaling. |
| **OPID: On-Policy Skill Distillation for Agentic Reinforcement Learning** [[Paper]](https://arxiv.org/abs/2606.26790) | 2026 | Near-Core | Token/Skill | Extracts episode- and step-level hindsight skills from on-policy trajectories to form token-level self-distillation advantages. |
| **Entropy Polarity in Reinforcement Fine-Tuning: Direction, Asymmetry, and Control (PAPO)** [[Paper]](https://arxiv.org/abs/2605.11775) | 2026 | Near-Core | Token/Entropy | Uses signed token-level entropy polarity to adaptively reweight advantages across entropy-expanding and entropy-contracting updates. |

#### Related Signals

| Paper | Year | Type | Granularity | Why it is relevant |
|-------|------|------|-------------|--------------------|
| **Neglected Free Lunch from Post-training: Progress Advantage for LLM Agents** [[Paper]](https://arxiv.org/abs/2606.26080) | 2026 | Related Signal | Step/Turn | Derives an implicit progress signal from the log-probability ratio between an RL-trained policy and its reference policy for step-level scoring and failure attribution. |

#### Evaluation / Benchmark

| Paper | Year | Type | Granularity | Why it is relevant |
|-------|------|------|-------------|--------------------|
| **QVal: Cheaply Evaluating Dense Supervision Signals for Long-Horizon LLM Agents** [[Paper]](https://arxiv.org/abs/2606.32034) | 2026 | Evaluation | State/Action | Provides a training-free benchmark for testing whether dense supervision scores align with reference-policy Q-values in long-horizon agent tasks. |

Additional related threads kept out of the main method lists: **STARE: Surprisal-Guided Token-Level Advantage Reweighting for Policy Entropy Stability** [[Paper]](https://arxiv.org/abs/2606.19236) for entropy-aware token advantage reweighting; **Not only where, But when: Temporal Scheduling for RLVR** [[Paper]](https://arxiv.org/abs/2605.25381) for scheduling credit-allocation criteria over training; and **Self-Distilled Agentic Reinforcement Learning (SDAR)** [[Paper]](https://arxiv.org/abs/2605.15155) as a self-distillation background line for agentic dense supervision.

### Earlier 2026.05 Additions

| Paper | Year | Type | Granularity | Why it is relevant |
|-------|------|------|-------------|--------------------|
| **AT$^2$PO: Agentic Turn-based Policy Optimization via Tree Search** [[Paper]](https://arxiv.org/abs/2601.04767) | 2026 | Core | Turn | Uses turn-level tree structure, entropy-guided expansion, and turn-wise credit assignment for multi-turn agentic RL. |
| **GVPO: Group Verification-based Policy Optimization for Interactive Coding Agents** [[OpenReview]](https://openreview.net/forum?id=RY47Tq0VsV) | 2026 | Core | Step/Action | Shapes advantages using both outcome-verifiable rewards and process-verifiable execution feedback for interactive coding agents. |
| **AEM: Adaptive Entropy Modulation for Multi-Turn Agentic Reinforcement Learning** [[Paper]](https://arxiv.org/abs/2605.00425) | 2026 | Core | Response/Turn | Uses response-level entropy dynamics to modulate advantages without external process supervision. |
| **T$^2$PO: Uncertainty-Guided Exploration Control for Stable Multi-Turn Agentic Reinforcement Learning** [[Paper]](https://arxiv.org/abs/2605.02178) | 2026 | Core | Token/Turn | Controls exploration through token-level uncertainty interventions and turn-level resampling. |
| **Reinforcement Learning for LLM-based Multi-Agent Systems through Orchestration Traces** [[Paper]](https://arxiv.org/abs/2605.02801) | 2026 | Related | Trace/Agent/Team | Frames reward and credit-bearing units from token to team in LLM-based multi-agent orchestration. |
| **A$^2$TGPO: Agentic Turn-Group Policy Optimization with Adaptive Turn-level Clipping** [[Paper]](https://arxiv.org/abs/2605.06200) | 2026 | Core | Turn | Refines information-gain credit with turn-group normalization, variance-rescaled accumulation, and adaptive turn-level clipping. |
| **Learning CLI Agents with Structured Action Credit under Selective Observation** [[Paper]](https://arxiv.org/abs/2605.08013) | 2026 | Core | Turn/Action | Introduces Action Advantage Assignment (A$^3$) for CLI agents using structured action sub-chain residuals and trajectory margins. |
| **Rubric-Grounded RL: Structured Judge Rewards for Generalizable Reasoning** [[Paper]](https://arxiv.org/abs/2605.08061) | 2026 | Adjacent | Criterion/Step | Provides structured partial-credit judge rewards; relevant as reward shaping and process-supervision infrastructure. |
| **In-Context Credit Assignment via the Core** [[Paper]](https://arxiv.org/abs/2605.06920) | 2026 | Related | Contributor/Coalition | Applies cooperative game theory to in-context credit assignment for AI-generated content; related to game-theoretic CA but not LLM-policy RL. |

---

## Foundational & Background

### Surveys & Overviews

1. **A Survey of Temporal Credit Assignment in Deep Reinforcement Learning** (2023)

   *Eduardo Pignatelli, Johan Ferret, Matthieu Geist, Thomas Mesnard, Hado van Hasselt, Olivier Pietquin*

   [[Paper]](https://arxiv.org/abs/2312.01072) -- Comprehensive review of temporal CA in classical deep RL (56 pages), predates the LLM era.

2. **The Landscape of Agentic Reinforcement Learning for LLMs: A Survey** (2025)

   *Guibin Zhang, Luyang Zheng, Zhiwei Zhang, Guang Yu, Zongxin Wen, Kun Li*

   [[Paper]](https://arxiv.org/abs/2509.02547) -- 100-page overview of agentic RL for LLMs (500+ papers), treats CA as one sub-topic.

3. **A Survey of Reinforcement Learning for Large Reasoning Models** (2025)

   *Kaiyan Zhang, Yuxin Zuo, Bingxiang He, Youbang Sun, et al.*

   [[Paper]](https://arxiv.org/abs/2509.08827) -- Covers RL algorithms broadly for reasoning LLMs.

### Classical RL Foundations

4. **Proximal Policy Optimization Algorithms** (2017)

   *John Schulman, Filip Wolski, Prafulla Dhariwal, Alec Radford, Oleg Klimov*

   [[Paper]](https://arxiv.org/abs/1707.06347) -- PPO: the workhorse of RLHF with learned value functions for token-level baselines.

5. **High-Dimensional Continuous Control Using Generalized Advantage Estimation** (ICLR 2016)

   *John Schulman, Philipp Moritz, Sergey Levine, Michael Jordan, Pieter Abbeel*

   [[Paper]](https://arxiv.org/abs/1506.02438) -- GAE: interpolation between TD and MC advantage estimation.

6. **Direct Preference Optimization: Your Language Model is Secretly a Reward Model** (NeurIPS 2023)

   *Rafael Rafailov, Archit Sharma, Eric Mitchell, Stefano Ermon, Christopher D. Manning, Chelsea Finn*

   [[Paper]](https://arxiv.org/abs/2305.18290) -- DPO: bypasses explicit reward modeling via preference pairs.

7. **Hindsight Credit Assignment** (NeurIPS 2019)

   *Anna Harutyunyan, Will Dabney, Thomas Mesnard, et al.*

   [[Paper]](https://proceedings.neurips.cc/paper/2019/hash/6a3e71b816233a307a8e928bc31f0244-Abstract.html) -- Reweights past actions based on observed outcomes.

8. **RUDDER: Return Decomposition for Delayed Rewards** (NeurIPS 2019)

   *Jose A. Arjona-Medina, Michael Gillhofer, Michael Widrich, et al.*

   [[Paper]](https://arxiv.org/abs/1806.07857) -- Decomposes episodic return into per-step contributions.

### RL Algorithms for LLMs

9. **Training language models to follow instructions with human feedback** (NeurIPS 2022)

   *Long Ouyang, Jeffrey Wu, Xu Jiang, et al.*

   [[Paper]](https://arxiv.org/abs/2203.02155) -- InstructGPT / RLHF: established the paradigm of PPO-based LLM alignment.

10. **DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models** (2024)

    *Zhihong Shao, Peiyi Wang, Qihao Zhu, et al.*

    [[Paper]](https://arxiv.org/abs/2402.03300) -- Introduces GRPO: group relative policy optimization, episode-level credit.

11. **DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning** (2025)

    *DeepSeek-AI*

    [[Paper]](https://arxiv.org/abs/2501.12948) -- Demonstrates GRPO with binary rewards can elicit sophisticated chain-of-thought reasoning.

12. **Toolformer: Language Models Can Teach Themselves to Use Tools** (NeurIPS 2024)

    *Timo Schick, Jane Dwivedi-Yu, et al.*

    [[Paper]](https://arxiv.org/abs/2302.04761) -- Foundational work on tool-using LLMs.

13. **WebArena: A Realistic Web Environment for Building Autonomous Agents** (ICLR 2024)

    *Shuyan Zhou, Frank F. Xu, Hao Zhu, et al.*

    [[Paper]](https://arxiv.org/abs/2307.13854) -- Realistic web navigation benchmark for LLM agents.

### PRM Foundations

14. **Math-Shepherd: Verify and Reinforce LLMs Step-by-step without Human Annotations** (ACL 2024)

    *Peiyi Wang, Lei Li, Zhihong Shao, et al.*

    [[Paper]](https://arxiv.org/abs/2312.08935) -- Pioneered automatic step-level labeling via MC sampling.

15. **Improve Mathematical Reasoning in Language Models by Automated Process Supervision** (OmegaPRM, 2024)

    *Liangchen Luo, Yinxiao Xu, Anirudh Sahoo, et al.*

    [[Paper]](https://arxiv.org/abs/2406.06592) -- Scaled PRM via divide-and-conquer exploration.

---

## Credit Assignment in Reasoning RL

### Token-Level Methods

1. **VinePPO: Refining Credit Assignment in RL Training of LLMs** (ICML 2025) `MC` `Token`

   *Amirhossein Kazemnejad, Milad Aghajohari, Eva Portelance, Alessandro Sordoni, Siva Reddy, Aaron Courville, Nicolas Le Roux*

   [[Paper]](https://arxiv.org/abs/2410.01679) [[Code]](https://github.com/McGill-NLP/VinePPO) -- Replaces learned value network with unbiased MC value estimates at each token position via "vine" rollouts.

2. **RED: Unleashing Token-Level Rewards from Holistic Feedback via Reward Redistribution** (2024) `Redistribution` `Token`

   *Jiahui Li, Lin Li, Tai-wei Chang, Kun Kuang, et al.*

   [[Paper]](https://arxiv.org/abs/2411.08302) -- Probes reward model internals via linear regression for token-level credit signals.

3. **T-REG: Preference Optimization with Token-Level Reward Regularization** (2024) `Self-generated` `Token`

   *Wenxuan Zhou, Shujian Zhang, Lingxiao Zhao, Tao Meng*

   [[Paper]](https://arxiv.org/abs/2412.02685) -- Contrastive self-prompting to identify discriminative tokens without external models.

4. **From r to Q\*: Your Language Model is Secretly a Q-Function** (2024) `Implicit` `Token`

   *Rafael Rafailov, Archit Sharma, Eric Mitchell, Stefano Ermon, Christopher D. Manning, Chelsea Finn*

   [[Paper]](https://arxiv.org/abs/2404.12358) -- Shows DPO implicitly learns token-level Q-values; theoretical foundation for implicit CA.

### Segment-Level Methods

5. **SPO: Segment Policy Optimization** (2025) `MC` `Segment`

   *Yiran Guo, Lijie Xu, Jie Liu, Dan Ye, Shuang Qiu*

   [[Paper]](https://arxiv.org/abs/2505.23564) -- Partitions reasoning chains at semantic cutpoints; MC advantages per segment.

6. **SCAR: Shapley Credit Assignment Rewards** (2025) `Game-theoretic` `Segment`

   *Meng Cao, Shuyuan Zhang, Xiao-Wen Chang, Doina Precup*

   [[Paper]](https://arxiv.org/abs/2505.20417) -- Shapley value decomposition across reasoning segments; theoretically principled.

7. **TEMPO: Exploiting Tree Structure for Credit Assignment in RL Training of LLMs** (2025) `Tree-TD` `Token/Segment`

   *Hieu Tran, Zonghai Yao, Hong Yu*

   [[Paper]](https://arxiv.org/abs/2509.18314) -- Branch-gated TD corrections on a tree of reasoning paths; critic-free.

### Step-Level Methods

8. **PURE: Stop Summation: Min-Form Credit Assignment Is All Process Reward Model Needs for Reasoning** (ICML 2025) `Min-form PRM` `Step`

   *Jie Cheng, Gang Xiong, Ruixi Qiao, Lijun Li, et al.*

   [[Paper]](https://arxiv.org/abs/2504.08662) -- Min-form credit prevents reward hacking in step-level PRMs.

9. **SPRO: Self-Guided Process Reward Optimization** (2025) `Masked Advantage` `Step`

   *Wu Fei, Hao Kong, Shuxian Liang, Yang Lin, et al.*

   [[Paper]](https://arxiv.org/abs/2507.01551) -- Leave-one-out masked step advantage; 3.4x efficiency over GRPO.

10. **CAPO: Credit Assignment Policy Optimization** (2025) `LLM-as-Critic` `Step`

    *Guofu Xie, Yunsheng Shi, Hongtao Tian, Ting Yao, Xiao Zhang*

    [[Paper]](https://arxiv.org/abs/2508.02298) -- LLM as Generative PRM: self-critiques each reasoning step.

11. **ACPO: Pinpointing Crucial Steps: Attribution-based Credit Assignment for Verifiable Reinforcement Learning** (2025) `Attribution` `Step`

    *Junxi Yin, Haisen Luo, Zhenyu Li, Yihua Liu, Dan Liu, Zequn Li, Xiaohang Xu*

    [[Paper]](https://arxiv.org/abs/2510.08899) -- Gradient-based attribution + difficulty-aware curriculum.

12. **HICRA: Emergent Hierarchical Reasoning in LLMs through Reinforcement Learning** (2025) `Hierarchy` `Step`

    *Haozhe Wang, Qixin Xu, Che Liu, Junhong Wu, Fangzhen Lin, Wenhu Chen*

    [[Paper]](https://arxiv.org/abs/2509.03646) -- Focuses credit on planning tokens over procedural tokens.

13. **PRL: Process Reward Learning** (2026) `Entropy-RL` `Step`

    *Jiarui Yao, Ruida Wang, Tong Zhang*

    [[Paper]](https://arxiv.org/abs/2601.10201) -- Derives optimal step-level process rewards from entropy-regularized RL.

14. **InT: Self-Proposed Interventions Enable Credit Assignment in LLM Reasoning** (2026) `Intervention` `Step`

    *Matthew Y. R. Yang, Hao Bai, Ian Wu, Gene Yang, Amrith Setlur, Aviral Kumar*

    [[Paper]](https://arxiv.org/abs/2601.14209) -- Model proposes counterfactual interventions to assess step importance.

15. **FinePO: Fine-Grained Process Reward via SketchVL** (2026) `Fine PRM` `Sub-step`

    *Muye Huang, Lingling Zhang, Yifei Li, Yaqiang Wu, Jun Liu*

    [[Paper]](https://arxiv.org/abs/2601.05688) -- Sub-step granularity PRM for domain-specific (visual) reasoning.

---

## Credit Assignment in Agentic RL

### Turn-Level Process Reward Models

16. **AgentPRM: Process Reward Models for LLM Agents via Step-Wise Promise and Progress** (2025) `TD+GAE` `Step/Turn`

    *Zhiheng Xi, Chenyang Liao, Guanyu Li, Yajie Yang, et al.*

    [[Paper]](https://arxiv.org/abs/2511.08325) -- TD+GAE for turn-level value estimation; 8x sample efficiency vs MC-based PRM.

17. **SWEET-RL: Training Multi-Turn LLM Agents on Collaborative Reasoning Tasks** (2025) `Privileged Critic` `Turn`

    *Yifei Zhou, Song Jiang, Yuandong Tian, Jason Weston, Sergey Levine, Sainbayar Sukhbaatar, Xian Li*

    [[Paper]](https://arxiv.org/abs/2503.15478) -- Asymmetric critic with privileged training-time information (Meta/FAIR).

18. **Reinforcing Multi-Turn Reasoning in LLM Agents via Turn-Level Reward Design** (NeurIPS 2025) `Hybrid` `Turn`

    *Quan Wei, Siliang Zeng, Chenliang Li, William Brown, et al.*

    [[Paper]](https://arxiv.org/abs/2505.11821) -- Hybrid reward: automated verification for verifiable turns + LLM-judge for subjective turns.

19. **Turn-PPO: Turn-Level Optimized Policy Optimization for Multi-Turn LLM Agents** (EACL 2026) `Turn-level MDP` `Turn`

    *Junbo Li, Peng Zhou, Rui Meng, Meet P. Vadera, Lihong Li, Yang Li*

    [[Paper]](https://arxiv.org/abs/2512.17008) -- Reformulates multi-turn RL as turn-level MDP; turn-level importance ratios.

20. **SORL: Stabilizing Off-Policy RL for Long-Horizon Agent Training** (2025) `Bias-corrected` `Turn`

    *Chenliang Li, Adel Elmahdy, Alex Boyd, et al.*

    [[Paper]](https://arxiv.org/abs/2511.20718) -- Turn-level importance sampling with clipping-triggered normalization (SO-PPO/SO-GRPO).

21. **TARL: Process-Supervised Reinforcement Learning for Interactive Multimodal Tool-Use Agents** (2025) `LLM-Judge` `Turn`

    *Weiting Tan, Xinghua Qu, Ming Tu, et al.*

    [[Paper]](https://arxiv.org/abs/2509.14480) -- LLM-as-judge for turn-level evaluation + mixed-task curriculum.

22. **ITPO: Implicit Turn-Wise Policy Optimization for Proactive User-LLM Interaction** (2026) `Implicit` `Turn`

    *Haoyu Wang, Yuxin Chen, Liang Luo, et al.*

    [[Paper]](https://arxiv.org/abs/2603.23550) -- Derives implicit turn-level rewards from model's own log-probability changes.

### Hindsight & Counterfactual Methods

23. **HCAPO: Hindsight Credit Assignment for Long-Horizon LLM Agents** (2026) `Hindsight` `Turn`

    *Hui-Ze Tan, Xiao-Wen Yang, Hao Chen, Jie-Jing Shao, Yi Wen, Yuteng Shen, Weihong Luo, Xiku Du, Lan-Zhe Guo, Yu-Feng Li*

    [[Paper]](https://arxiv.org/abs/2603.08754) -- Retrospective LLM critic with counterfactual continuation analysis.

24. **The Trace Is the State: Exact Credit Assignment for LLM Agent Teams** (2026) `Counterfactual` `Message`

    *Yanjun Chen, Yirong Sun, Hanlin Wang, Jinghan Wang, Xinming Zhang, Xiaoyu Shen, Wenjie Li, Wei Zhang*

    [[Paper]](https://arxiv.org/abs/2603.06859v4) -- C3 replaces one message in a shared trace and reruns downstream decisions to estimate its contribution to the terminal reward.

25. **Counterfactual Credit Policy Optimization for Multi-Agent Collaboration** (2026) `Counterfactual` `Agent/Role`

    *Zhongyi Li, Wan Tian, Jinju Chen, Huiming Zhang, Yang Liu, Yikun Ban, Fuzhen Zhuang*

    [[Paper]](https://arxiv.org/abs/2603.21563v5) [[Code]](https://github.com/bhai114/ccpo) -- CCPO compares the team outcome with a rerun that removes an agent. SEPO uses verifier-anchored self and peer evaluations for role-specific credit.

26. **CriticSearch: Fine-Grained Credit Assignment for Search Agents via a Retrospective Critic** (2025) `Retrospective Critic` `Turn`

    *Yaocheng Zhang, Haohuan Huang, Zijun Song, Yuanheng Zhu, Qichao Zhang, Zijie Zhao, Dongbin Zhao*

    [[Paper]](https://arxiv.org/abs/2511.12159) -- Retrospective asymmetric critic specialized for search agent turn-level credit.

### Critic-Free Step-Level Methods

27. **GiGPO: Group-in-Group Policy Optimization for LLM Agent Training** (NeurIPS 2025) `MC (group)` `Step`

    *Lang Feng, Zhenghai Xue, Tingcong Liu, Bo An*

    [[Paper]](https://arxiv.org/abs/2505.10978) [[Code]](https://github.com/langfengQ/verl-agent) -- Two-level advantage: outer trajectory group + inner anchor state group; critic-free.

28. **POAD: Reinforcing Language Agents via Policy Optimization with Action Decomposition** (2024) `Action Decomposition` `Token/Turn`

    *Muning Wen, Ziyu Wan, Weinan Zhang, Jun Wang, Ying Wen*

    [[Paper]](https://arxiv.org/abs/2405.15821) -- Intra-action (token-level) + inter-action (turn-level) credit decomposition.

### Hierarchical Methods

29. **ArCHer: Training Language Model Agents via Hierarchical Multi-Turn RL** (ICML 2024) `TD (hierarchical)` `Turn`

    *Yifei Zhou, Andrea Zanette, Jiayi Pan, Sergey Levine, Aviral Kumar*

    [[Paper]](https://arxiv.org/abs/2402.19446) [[Code]](https://github.com/YifeiZhou02/ArCHer) -- Pioneering hierarchical CA: off-policy turn-level critic + on-policy token-level actor.

30. **PilotRL: Global Planning-Guided Progressive Reinforcement Learning** (2025) `Progressive` `Step`

    *Keer Lu, Chong Chen, Xili Wang, Bin Cui, Yunhuai Liu, Wentao Zhang*

    [[Paper]](https://arxiv.org/abs/2508.00344) -- Three-stage progressive CA: plan-level -> step-level -> token-level.

31. **CARL: Focusing Agentic Reinforcement Learning on Critical Actions** (NeurIPS 2025) `Entropy-based` `Step`

    *Leyang Shen, Yang Zhang, Chun Kai Ling, Xiaoyan Zhao, Tat-Seng Chua*

    [[Paper]](https://arxiv.org/abs/2512.04949) -- Identifies critical bifurcation points via action entropy; 72% fewer gradient updates.

### Information-Theoretic Methods

32. **IGPO: Information Gain-based Policy Optimization** (2025) `Info-theoretic` `Turn`

    *Guoqing Wang, Sunhao Dai, Guangze Ye, Zeyu Gan, et al.*

    [[Paper]](https://arxiv.org/abs/2510.14967) -- Turn-level credit = information gain about task success probability.

### Implicit & DPO-Based Methods

33. **iStar: Agentic Reinforcement Learning with Implicit Step Rewards** (2025) `Implicit DPO` `Step`

    *Xiaoqian Liu, Ke Wang, Yuchuan Wu, Fei Huang, et al.*

    [[Paper]](https://arxiv.org/abs/2509.19199) -- Extracts implicit step-level rewards from trajectory-level DPO; multi-level advantage fusion.

34. **StepAgent: From Novice to Expert: LLM Agent Policy Optimization via Step-wise Reinforcement Learning** (2024) `Implicit+IRL` `Step`

    *Zhirui Deng, Zhicheng Dou, Yutao Zhu, Ji-Rong Wen, Ruibin Xiong, Mang Wang, Weipeng Chen*

    [[Paper]](https://arxiv.org/abs/2411.03817) -- Inverse RL from expert demonstrations + novice-to-expert curriculum.

### Infrastructure & Practical Methods

35. **Agent Lightning: Train ANY AI Agents with Reinforcement Learning** (2025) `Decoupled Architecture` `Step`

    *Xufang Luo, Yuge Zhang, Zhiyuan He, Zilong Wang, Siyun Zhao, Dongsheng Li, Luna K. Qiu, Yuqing Yang*

    [[Paper]](https://arxiv.org/abs/2508.03680) [[Code]](https://github.com/microsoft/agent-lightning) -- Microsoft Research. Decoupled training architecture for RL-based LLM agent training.

36. **RAGEN: Understanding Self-Evolution in LLM Agents via Multi-Turn Reinforcement Learning** (2025) `Uncertainty` `Step`

    *Zihan Wang, Kangrui Wang, Qineng Wang, Pingyue Zhang, Linjie Li, Zhengyuan Yang, et al.*

    [[Paper]](https://arxiv.org/abs/2504.20073) [[Code]](https://github.com/RAGEN-AI/RAGEN) -- StarPO framework; identifies "echo trap" failure mode; open-source benchmark.

37. **SPA-RL: Reinforcing LLM Agents via Stepwise Progress Attribution** (2025) `MLP estimator` `Step`

    *Hanlin Wang, Chak Tou Leong, Jiashuo Wang, Jian Wang, Wenjie Li*

    [[Paper]](https://arxiv.org/abs/2505.20732) -- Lightweight MLP progress estimator; minimal computational overhead.

38. **LaRe: Latent Reward: LLM-Empowered Credit Assignment in Episodic Reinforcement Learning** (AAAI 2025) `LLM-Critic` `Step`

    *Yun Qu, Yuhang Jiang, Boyuan Wang, Yixiu Mao, Cheems Wang, Chang Liu, Xiangyang Ji*

    [[Paper]](https://arxiv.org/abs/2412.16989) -- Natural language credit explanations converted to scalar rewards.

39. **SCRIBE: Structured Mid-Level Supervision for Tool-Using Language Models** (2026) `Skill-prototype` `Step`

    *Yuxuan Jiang, Francis Ferraro*

    [[Paper]](https://arxiv.org/abs/2601.03555) -- Skill prototype library for semantic-level credit assignment.

40. **PRS: Enhancing Agentic RL with Progressive Reward Shaping and VSPO** (2025) `Progressive` `Step`

    *Jianghao Su, Xia Zeng, Luhui Liu, Chao Luo, Ye Chen, Zhuoran Zhuang*

    [[Paper]](https://arxiv.org/abs/2512.07478) -- Progressive reward densification from format to accuracy.

41. **Adaptive Segment-Level Reward: Bridging the Gap Between Action and Reward Space in Alignment** (2024) `Segmentation` `Segment`

    *Yanshi Li, Shaopan Xiong, Gengru Chen, Xiaoyang Li, et al.*

    [[Paper]](https://arxiv.org/abs/2411.00809) -- Semantic segmentation for consistent reward granularity across trajectory lengths.

---

## Multi-Agent Credit Assignment

Also see [C3 and CCPO](#hindsight--counterfactual-methods) for message and agent interventions.

42. **M-GRPO: Multi-Agent Deep Research: Training Multi-Agent Systems with M-GRPO** (2025) `Hierarchical` `Multi-Agent`

    *Haoyang Hong, Jiajun Yin, Yuan Wang, Jingnan Liu, et al.*

    [[Paper]](https://arxiv.org/abs/2511.13288) -- Two-level credit: inter-agent (team compositions) + intra-agent (GRPO); decoupled training.

43. **LLM-MCA: Leveraging Large Language Models for Effective and Explainable Multi-Agent Credit Assignment** (2025) `LLM-Critic` `Multi-Agent`

    *Kartik Nagpal, Dayi Dong, Jean-Baptiste Bouvier, Negar Mehr*

    [[Paper]](https://arxiv.org/abs/2502.16863) -- LLM centralized critic reads full interaction history; semantic credit reasoning.

44. **QLLM: Do We Really Need a Mixing Network for Credit Assignment in Multi-Agent Reinforcement Learning?** (2025) `LLM-generated` `Multi-Agent`

    *Yuanjun Li, Zhouyang Jiang, Bin Zhang, Mingchao Zhang, Junhao Zhao, Zhiwei Xu*

    [[Paper]](https://arxiv.org/abs/2504.12961) -- LLM generates a Python credit assignment function; training-free.

45. **SHARP: Shapley Credit-based Optimization for Multi-Agent System** (2026) `Shapley` `Multi-Agent`

    *Yanming Li, Xuelin Zhang, WenJie Lu, Ziye Tang, Maodong Wu, Haotian Luo, Tongtong Wu, Zijie Peng, Hongze Mi, Yibo Feng, Naiqiang Tan, Chao Huang, Hong Chen, Li Shen*

    [[Paper]](https://arxiv.org/abs/2602.08335) -- Three-component Shapley decomposition; +23.7% over single-agent baselines.

46. **MAPPA: Scaling Multiagent Systems with Process Rewards** (2026) `Per-action PRM` `Multi-Agent`

    *Ed Li, Junyu Ren, Cat Yan*

    [[Paper]](https://arxiv.org/abs/2601.23228) -- Per-action process rewards from AI feedback; +5.0--17.5pp on AIME.

47. **Dr. MAS: Stable Reinforcement Learning for Multi-Agent LLM Systems** (2026) `Agent-wise Advantage` `Multi-Agent`

    *Lang Feng, Longtao Zheng, Shuo He, Fuxiang Zhang, Bo An*

    [[Paper]](https://arxiv.org/abs/2602.08847) [[Code]](https://github.com/langfengQ/DrMAS) -- Agent-wise advantage normalization to stabilize multi-agent GRPO; +5.6% avg@16.

---

## Benchmarks

### Reasoning RL Benchmarks

| Benchmark | Domain | Scale | Verifiable |
|-----------|--------|-------|------------|
| GSM8K | Grade-school math | [7,473 train / 1,319 test](https://github.com/openai/grade-school-math/tree/master/grade_school_math/data) | Yes |
| MATH | Competition math | 5K, 5 levels | Yes |
| MATH-500 | MATH subset | 500 | Yes |
| AIME'24/'25 | Competition math | 30 problems | Yes |
| AMC | Competition math | ~25 problems | Yes |
| CodeContests | Competitive programming | Varies | Yes |

### Agentic RL Benchmarks

| Benchmark | Domain | Typical Turns | Typical Tokens |
|-----------|--------|---------------|----------------|
| ALFWorld | Embodied/simulated | 5--20 | 5K--30K |
| WebShop | Tool-use / shopping | 5--15 | 5K--20K |
| WebArena | Web navigation | 10--30 | 30K--100K |
| SWE-bench | Software engineering | 20--100+ | 100K--500K+ |
| AppWorld | Interactive coding / tool use | 5--50+ | 20K--200K+ |
| ShellOps | CLI repository tasks | 5--50+ | 20K--200K+ |
| TextCraft | Tool-use crafting | 5--20 | 5K--30K |
| HotpotQA | Multi-hop QA | 5--15 | 5K--20K |
| Search QA | Search-based tool use | 5--30 | 10K--100K |
| ColBench | Collaborative coding | 10--30 | 30K--100K |

---

## Citation

If you find this repository useful, please cite our survey:

```bibtex
@article{zhang2026reasoning,
  title={From Reasoning to Agentic: Credit Assignment in Reinforcement Learning for Large Language Models},
  author={Zhang, Chenchen},
  journal={arXiv preprint arXiv:2604.09459},
  year={2026}
}
```

---

## Contributing

We welcome carefully reviewed paper suggestions, metadata corrections, and taxonomy improvements. Please read the [contribution guidelines](CONTRIBUTING.md) before opening an issue or pull request.

For any questions or suggestions, feel free to contact: **zcc1959339538@gmail.com**
