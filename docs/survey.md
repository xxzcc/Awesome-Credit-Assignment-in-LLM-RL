# Reproducing the v3 inventory

[Paper v3](https://arxiv.org/abs/2604.09459v3) · [69 rows](../data/survey-v3.csv) · [Living catalog](../data/papers.csv) · [Blank CA-ID Card](../templates/ca-id-card.json)

The CSV transcribes both tables in **Complete Paper Inventory** from the [v3 source](https://arxiv.org/src/2604.09459v3). It preserves the published labels and adds a stable catalog ID and a subset flag. Join on `id`. README numbers and CSV positions differ.

| Selection | Rows | Core | Adjacent or boundary |
|---|---:|---:|---:|
| Original reading list, reclassified in v3 | 1–47 | 39 | 8 |
| Additional audited methods | 48–50 | 3 | 0 |
| Frontier additions | 51–69 | 14 | 5 |
| Total through July 31, 2026 | 1–69 | 56 | 13 |

Use `full_text_subset=yes` for the 42 core rows through row 50. Selecting all rows with an evidence label would include enablers. The inventory identifies the subset. It does not contain the original 92 screening decisions, individual ratings or annotation locations.

- `type` uses C for core and E for adjacent or boundary.
- `setting` uses R for reasoning, A for agentic and M for multi-agent. A/M spans both.
- `baseline` uses G for GRPO, P for PPO, D for DPO, O for ORM and T for TD. A dash means unspecified.
- `evidence` uses S for strong empirical, L for limited, A for primarily analytical and NC for outside the coding exercise. These are the published labels.

LLM-MCA and QLLM are boundary methods in v3. C3 and CCPO retain the original A/M and Turn labels in the snapshot. The living catalog follows [C3 v4](https://arxiv.org/abs/2603.06859v4) and [CCPO v5](https://arxiv.org/abs/2603.21563v5). Its editorial scope can also differ from v3, for example for APPO and T²PO.

## Six diagnostic questions

Use these before choosing an estimator. Counts come from the paper's six-diagnostic table and can overlap within the same 42 papers.

| Diagnostic | Papers | Check before attributing an effect |
|---|---:|---|
| Transition non-closure | 24 | Can you restore the environment and hidden execution state? |
| Partial observability | 10 | Which state variables are missing from the log? |
| Limited replay | 19 | Is this a text re-feed, decoder resume or checkpoint restore? Measure replica noise. |
| Heterogeneous actions | 20 | Would a token, tool or message intervention change the result? |
| Weak local verifiability | 32 | Can continuation outcomes calibrate the judge or critic? |
| Agent coupling | 7 | What changes if another agent receives a different message? |

Copy the [JSON template](../templates/ca-id-card.json) once per claim. Fill missing fields with an explicit reason. State what result would invalidate the claimed direction of effect and compare against a budget-matched baseline.
