# Overnight rain-probability research journal

[Open the interactive history](progress.html) · [View the chart](progress.png) · [Read individual rounds](rounds.jsonl)

The top chart tracks 15-minute Brier error on a fixed panel of 788 coastal-gauge forecasts. Lower is better. A forecast uses a ten-minute-old scan and verifies the single gauge minute ending 15 minutes after the simulated request. The green line is the lowest **selection** Brier so far. Scores are directly comparable only on this specific panel, with the same inverse-sampling weights. The lower chart shows each verification panel's relative Brier reduction against its own reference. Gray bars have a paired interval for the absolute Brier gain spanning zero. Hover for the reference and interval. Some panels share storms or forecast origins. The PNG shows the latest eight verification results below the full selection history. The interactive HTML retains the full verification chart.

The initial history contains 27 original probability trials, 16 curve trials, 16 mixture trials, and the related verification results. Trials that completed together share a recorded local batch time. The importer uses the embedded lock timestamp where one exists and the saved local artifact's modification timestamp elsewhere. The journal keeps the initially imported timestamp when a file is moved or rerun. Individual iterations within a batch have no separately verified completion time.

## Update

From the repository root, run the following command. It requires Python with Plotly and a local Chromium or Google Chrome executable. The command imports known phase-07 and phase-08 evidence, appends newly discovered event IDs, then refreshes the offline HTML and PNG. It can be rerun after a failed chart render.

```sh
uv run --no-project --with 'plotly>=6,<8' python research/08-point/progress.py
```

For a new experiment, pass one JSON object with `--append /path/to/event.json` or `--append -` for standard input. An invocation can record one round or one confirmation panel. Give each a stable event ID. Repeating the same event is safe. Changed content requires a new event ID. When a run encounters a blocker or yields no score, record its observation with stage `note`. Notes update the chart's latest evidence time and remain readable in the journal. Record a note only for work actually performed.

| Field | Meaning |
|---|---|
| `id`, `time` | Stable unique string, and actual ISO 8601 reporting time with UTC offset. |
| `stage` | `selection`, `confirmation`, or `note`. |
| `model`, `panel` | Candidate name and evaluation panel. Use `coast_20251222_20260118_point15_age10_ipw` for the fixed selection panel only. Other selection panels stay in the journal. |
| `hypothesis`, `finding`, `decision` | Record the change being tested, the observed outcome and the resulting decision. For a confirmed primary winner, use `CONFIRMED` as the decision on its confirmation event. A positive secondary result alone does not confer that status. |
| `brier`, `reference_brier`, `reference` | Paired candidate and reference scores and the reference name. Use null for notes without scores. |
| `gain_ci` | Two bounds on **absolute** Brier gain, reference minus candidate, or null when unavailable. |
| `n`, `source` | Number of paired queries, and repo-relative path to the evidence. |

The journal uses a file lock and append-only records. Each chart is replaced after the new render completes. Within each score view the visible selection and verification results retain their separate scales; new findings can be inspected in detail in the source artifacts.
