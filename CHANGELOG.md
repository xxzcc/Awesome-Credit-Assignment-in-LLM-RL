# Changelog

This file records additions and changes to the repository's editorial taxonomy. Dates refer to repository updates, not necessarily paper publication dates.

## Unreleased

### Added

- Published v3 inventory crosswalk, diagnostic guide, CA-ID Card, offline explorer and two backfills (Memory-R2 and AutoResearch).
- Corrected six multi-agent categories, refreshed C3 and CCPO against pinned versions and corrected the GSM8K split.

- 2026.12 Refresh (28 entries covering Q4 2026 plus PR #5 and PR #6):
  - Twenty core methods: SPADER (PR #5), PACT, GRAFT, GraphHCA, CRBC, DepGPO, LVRL, ECHO, TPPO, ProAS, MRTPO, Self-Credit, TriGRPO, TACA, AgentOPSD, OPSD4MAS, AnchorCredit, SPRM, ProCAP, and CRISP.
  - Six near-core methods: Interleaved Reasoning (PR #6), EAPO, DTCA, S3AC, SAEPO, and In-Context Value Learning.
  - Two empirical evaluation studies: When Fine-Grained Credit Assignment Helps and Hurts, and To Critic Or Not To Critic.
- A concise `Start Here` introduction to the credit-assignment problem and repository scope.
- A constraint-driven method decision guide for reasoning, coding, web/GUI, and multi-agent settings.
- A machine-readable JSON catalog, generated CSV export, and catalog consistency validator.
- PivoARL as a core Agentic RL method for pivotal-aware cross-episode credit assignment.
- DeltaBelief-RL as a backfilled core Agentic RL method for intrinsic belief-change rewards and turn-wise credit assignment.
- DRACO as a core Agentic RL method for rubric-attributed step-level credit assignment.
- Standalone contribution guidelines, a paper-submission issue form, and a pull request template.
- Prepared release notes for the first dated repository release.

### Changed

- Reframed the README opening around the research question and concrete repository utilities.
- Replaced the stale `47+` summary with separate survey-snapshot, recent-entry, and benchmark counts.

## 2026.07 - 2026-07-22

### Added

- One backfilled core method: GRPO-lambda.
- Eight core methods: DelTA, SCRL, TRIAGE, OAR, CRAFT, SC-GRPO, GRAIL, and VPR.
- Three near-core methods: APPO, OPID, and PAPO.
- Progress Advantage as a related signal and QVal as an evaluation resource.
- Three related research threads: STARE, Temporal Scheduling for RLVR, and SDAR.

### Editorial Decisions

- Defined core methods as methods that directly change how sparse outcome signal is assigned to tokens, turns, actions, or agents.
- Kept Progress Advantage outside the core taxonomy because it provides an attribution signal rather than policy credit allocation.
- Kept QVal outside the method taxonomy because it evaluates dense supervision signals.
- Classified VPR as core verifiable-feedback shaping while distinguishing it from general token reweighting.

## 2026.05

### Added

- Nine entries covering turn-based policy optimization, coding-agent execution feedback, entropy and uncertainty control, orchestration traces, structured action credit, rubric rewards, and related game-theoretic attribution.

## 2026.04

### Added

- Initial repository and survey taxonomy with 47 credit-assignment methods.
- Reasoning RL, agentic RL, multi-agent, benchmark, and background sections.
