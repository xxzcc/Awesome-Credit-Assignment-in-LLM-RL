# Machine-Readable Catalog

This directory contains the structured catalog behind the curated method list.

- [`papers.json`](papers.json) is the source of truth for machine-readable metadata.
- [`papers.csv`](papers.csv) is generated for spreadsheets and data analysis.
- The main [`README.md`](../README.md) remains the editorial view, with longer explanations and grouping.

The catalog currently contains 107 entries, including 47 original entries and 60 later additions or related resources. The [v3 inventory](survey-v3.csv) is a separate, overlapping selection of 69 papers. See the [field guide](../docs/survey.md).

## Schema

| Field | Meaning |
|---|---|
| `id` | Stable arXiv or OpenReview identifier. |
| `collection` | Original 47-entry collection (`survey_snapshot`) or a later repository addition. Use survey-v3.csv for v3 membership. |
| `update_batch` | Repository update in which the entry was added. |
| `scope` | Editorial scope such as Core, Near-Core, Related Signal, or Evaluation. |
| `setting` | Reasoning RL, Agentic RL, Multi-Agent RL, or an explicitly related setting. |
| `category` | README taxonomy section or update group. |
| `granularity` | Token, segment, step, turn, action, agent, or a combination. |
| `methodology` | Main mechanism used to estimate or redistribute credit. |
| `code_url` | Official implementation when verified; empty otherwise. |
| `code_status` | Verification state for code availability. |
| `venue` | Venue stated in the curated README. |
| `publication_status` | Cataloged source status such as arXiv record, OpenReview record, or venue listed; not a quality score. |

The catalog intentionally avoids a single subjective "evidence score." Publication status, code availability, and evaluation scope should be tracked separately as verifiable facts.

## Update And Validate

Edit `papers.json`, update the corresponding curated README entry, and then run:

```bash
python3 scripts/build_catalog.py
python3 scripts/build_explorer.py
python3 scripts/build_catalog.py --check
python3 scripts/build_explorer.py --check
```

The validator rejects missing required fields, duplicate identifiers or URLs, unsupported paper URLs, stale CSV output, and mismatches between the catalog and the method sections in the README.
