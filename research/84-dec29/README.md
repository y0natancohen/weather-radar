# December 29 Coast rain

For the selected policy, native replay and rollout steps, see the [Coast motion release](RELEASE.md). The study below describes the comparison before promotion. Reproduce it at commit `89c8654`.

See the [full champion comparison](REVIEW.md) for the fixed-cutoff experiment across the archive. The table below refits cutoffs for each model.

The proposed correction caught **34 of 43 wet five-minute windows**, up from 26. It also signaled rain for **49 dry windows**, up from 32. The extra fitting data come from one storm group. These are retrospective results. The forecast archive, production policy and official benchmark remain unchanged.

## What happened

The Coast gauge measured 11.1 mm across 1,440 complete minute-ending readings on December 29, 2026 in Israel. The 288 centered targets included 25 Light, 14 Moderate and four Heavy windows. The existing history already had these observations. The new extract adds 281 archived forecasts from v6 and v7, including 11 issued before local midnight for targets on December 29. Of these, 259 used the matched station and 22 used the regional grid. An archive entry records a forecast, without proving what appeared on a particular phone.

| Lead | Available | Wet without a forecast | Missed / wet with forecast | Revised misses | False alarms before → after |
|---|---:|---:|---:|---:|---:|
| Now | 270 | 3 | 2 / 40 | 2 | 31 → 31 |
| +15 | 270 | 3 | 18 / 40 | 9 | 11 → 18 |
| +30 | 270 | 0 | 27 / 43 | 18 | 12 → 20 |
| +60 | 269 | 2 | 29 / 41 | 24 | 19 → 29 |

The opening counts credit a target once if any available +15, +30 or +60 forecast signaled rain. They exclude Now. The table counts each lead separately. Use the exact archived wet probability and each release’s inclusive station or grid cutoff. Applying the current thresholds to those probabilities gave identical calls.

At 03:30 the gauge recorded Heavy rain. The +15 forecast gave 46.2% rain probability, below its 57.5% cutoff. The proposed correction gave 46.7% against 37.6% and caught the rain. At 17:45 all three original forecasts gave less than 8% and the correction stayed below 10%. The hour forecast still missed all four heavy windows.

## What changed

The [candidate](candidate84.py) gives the existing radar motion network 25% weight at matched Coast for +15, +30 and +60. The remaining 75% comes from the released wet forecast. Preserve the conditional distribution over the four wet classes, the grid fallback and Now. Recompute intermediate probabilities from the corrected anchors and existing motion. The network originally trained at intermediate leads. This replay applies the same parameters at the anchor times. The +55 control reproduces the earlier timeline. The live predictor remains unchanged.

[The decision pipeline](../coast-benchmark/DECISIONS.md) ranked the candidate on the fixed 561 issues. Normalized five-class RPS fell from 0.06421029 to **0.06388986**, a 0.50% reduction. The paired storm and dry-day bootstrap interval for the change was −0.000435 to −0.000081. This benchmark has informed earlier experiments. The interval omits model selection uncertainty. The motion blend also appeared in the earlier occurrence investigation. Smoothing adjacent anchors and exploratory radar-only logistic and tree blends did not beat this score.

After selection, refit the three Coast future decisions using the original 656 issues, then separately with 126 additional matched issues. The additional issues require all four radar receipts by issue time and all four target centers on December 29. The 782-issue proposal uses archived wet probabilities and local motion reconstruction. The wider replay includes 131 issues with a late radar receipt. An archive receipt can lag publication. Keep those reconstructed results separate from confirmed on-time radar. Missing forecast slots stay missing.

| Retrospective comparison | +15 / +30 / +60 cutoffs | Wet targets caught | Dry targets flagged |
|---|---|---:|---:|
| Current | 55.23% / 45.22% / 39.05% | 26 | 32 |
| Motion with original fitting dates | 49.00% / 43.95% / 40.69% | 24 | 24 |
| Refit only, including December 29 | 39.53% / 39.54% / 39.05% | 32 | 41 |
| Motion and expanded fit | 37.59% / 30.92% / 30.79% | 34 | 49 |

With on-time radar only, the expanded fit caught 29 of 40 wet targets versus 20, and flagged 34 dry targets versus 21. On the earlier benchmark, pooled future rain F1 rose from 0.6152 to 0.6691 and Heavy misses fell from 46 to 34 of 113. On the original cutoff fitting dates, F1 fell from 0.6561 to 0.6353. The improvements on December 29 depend on including the storm in the refit. They do not estimate performance on unseen storms.

The decision status is pending approval. Only the three matched future cutoffs are proposed. Ignore the generic pipeline's Now diagnostic. Keep the regional Now policy. Activation requires explicit approval of the fit expansion, predictor and thresholds, plus review, CI and serving checks.

## Reproduce the comparison

Use the private December 30 history, the Phase 82 direct replay, the archived Coast extract and the directory containing the v3-peak3 benchmark. Keep every output outside Git. The read-only collector query in `capture.py` exports the station cell of production snapshots for this interval. The study checks the digest of the original capture. Run from the weather-radar checkout with Python 3.12.

```sh
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
r=research/84-dec29
uv run --locked python "$r/project.py" "$HISTORY" "$WORK/motion.npz"
uv run --locked python "$r/dec29.py" "$HISTORY" "$CAPTURE" "$DIRECT" "$WORK/motion.npz" "$OUT" --data "$BENCH"
uv run --locked python -m unittest discover -s "$r"
```

Use a new motion path. The analysis accepts identical reruns and rejects conflicting output. The original history and benchmark hashes remain pinned. In `coast-dec29.npz`, join `history_index` to the existing issue axis and check `history_sha256` before use. `wet` holds the recorded probabilities. `motion` holds three reconstructed estimates. `corrected` preserves Now and grid fallback. `proposed_fit` marks the additional fitting rows only. In `targets.csv`, a missing issue has blank forecast fields. The gauge class and local target time remain available. No individual forecast or personal data belongs in Git.
