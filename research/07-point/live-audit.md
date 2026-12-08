# Logged scan timing on 7 December 2026

Replay of rows logged from noon through 21:20:59 Jerusalem time. Each row uses its log timestamp as the issue-time proxy, its recorded radar scan, and only four input frames ending at that scan. Its gauge label is the minute ending at the nearest minute to 15 minutes after the log timestamp. The logger records a result after network work, so the request start time is unknown. These research probabilities were reconstructed afterwards at the coastal gauge location.

Of 116 log entries, 112 named a scan. The median named scan age was 10.1 minutes, range 5.1–21.4. Entries by logged status: unknown scan 4, observation logged 30, stale 18, binary forecast logged 61, unknown observation 3.

91 attempts had healthy operational observations, admissible age and all four archived inputs for both frozen models. 87 had a matching gauge observation, comprising 86 distinct target minutes, 1 wet. Exclusions at each stage: unknown scan 4, stale 18, unknown observation 3, missing gauge label 4.

The gauge was retrieved at 21:27:55, with available readings through 21:05. Missing matched targets: 21:10, 21:15, 21:25, 21:30.

The radar models operate on five-minute forecast steps. For intermediate target minutes we linearly interpolated between the two bracketing projections from the same four input scans. The +15-minute calibration was fitted at scan ages of 5 and 10 minutes. We interpolate these probability mappings within that age range and hold the nearest mapping for older eligible scans. This explicit extension has no separate calibration claim.

| Matched cohort | Entries | Wet | Reference Brier | Finalist Brier | Mean reference / finalist |
|---|---:|---:|---:|---:|---:|
| All matched entries | 87 | 1 | 0.011845 | 0.011436 | 0.75% / 0.63% |
| One per target minute, earliest log entry | 86 | 1 | 0.011983 | 0.011569 | 0.75% / 0.63% |
| Exact frozen lead (20 or 25 min), including seconds in log age | 56 | 1 | 0.017729 | 0.017543 | 0.59% / 0.55% |
| Inside fitted age range (5–10 min) | 10 | 0 | 0.000020 | 0.000019 | 0.43% / 0.42% |

This diagnostic measures publication timing and conditional availability on one date. Adjacent logger entries overlap in time. No comparative confidence interval or model decision is warranted from this day alone. The scored forecasts concern the coastal gauge. The recorded binary home forecasts refer to a different location and model.

[Per-attempt probabilities and labels](cache/live/replay.csv) · [Frozen log entries](cache/live/attempts.json) · [Frame retrieval outcomes](cache/live/frames.json)
