# Tel Aviv radar forecast study

The [registered study](STEERING.md) defines the dataset, the central Tel Aviv weighting, the promotion gates and the stopping rule. The [methods review](METHODS.md) links the tested ideas to source publications.

| File | Purpose |
|---|---|
| `research/prepare.py` | Collects the scheduled IMS input and target frames. |
| `research/models.py` | Produces candidate forecasts and per-zone counts. |
| `research/study.py` | Runs the two development rounds, selection and blind comparison. |
| `research/judge.py` | Estimates paired uncertainty and applies the promotion rule. |
| `research/runs.jsonl` | Records completed and failed configurations with code and dataset fingerprints. |
| `research/01-results/locked-finalist.json` | Identifies the challenger chosen before the blind test. |
| `research/01-results/01-development-motion.json` through `04-blind-test.json` | Banked metrics and daily sufficient statistics for every stage. |
| `research/01-results/blind-hourly.json` | Stores the ordered paired counts for episode consistency. |
| `research/01-results/judge-input.json` and `verdict.json` | Store the inputs and verdict for the mechanical promotion rule. |
| `research/build_report.py` | Checks that the run ledger matches stage evidence, banks the report data and renders a standalone HTML report. |

After the study closes, run `uv run research/build_report.py` from the repository root. Open `research/01-results/report.html` to review the decision, all horizon and area scores, wet episodes, data completeness and delivery lag. The sibling `report-data.json` freezes the inputs to the report. Use `uv run research/build_report.py --rebuild` to render that same snapshot later.
