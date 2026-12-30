# Coast receipt audit after December 18

**1,501 issues meet the stored-forecast input rule for extending the matched cutoff replay.** This count uses the same station expert and four exact radar scans as the [Phase 82 replay](../82-quarter/replay82.py). It does not change the approved 656 fit issues, thresholds or benchmark. Prior use and storm overlap still matter when assessing independent evidence. See the [regional exclusions](REGIONAL.md) and [original schedule](SPLITS.md).

From December 18 at 05:25 through December 30 at 05:40 UTC, the [December 30 history](README.md) has 2,779 additions. Each has a supported quartet on the five-minute grid. All fall after the last benchmark verification window. The table applies the checks in order and counts each issue once.

| Outcome | Issues | With an archived station prediction |
|---|---:|---:|
| At least one incomplete anchor | 18 | 18 |
| Complete anchors, at least one late radar scan | 1,257 | 1,197 |
| Complete anchors, unconfirmed radar receipt | 3 | 2 |
| Complete anchors, timely radar and same-issue station prediction | 1,501 | 1,501 |

The 1,501 issues have all 65 gauge minutes from issue −2 to +62. At +15, +30 and +60 they contribute 47, 52 and 59 wet labels. Of those, 14, 11 and 10 are Heavy+ by peak three-minute rate. These 35 Heavy+ forecasts verify at 21 distinct target times in **one storm**.

## What the archive establishes

The station archive has 2,718 forecasts in this interval. All carry the expected motion model, a station cutoff of issue −30 minutes, and a publication time within the five-minute slot. The motion and Phase 51 input clocks equal issue time. The audit checks each listed weather revision against the source ledger by ID, source, key, observation time and receipt time. All 19,661 listed references point to the latest revision received by issue for the given source, key and observation time. A future GFS valid hour is permitted when the forecast was available by issue.

For each timely quartet, the station motion record identifies the same −25, −20, −15 and −10 minute scans as the history. The audit checks the image bytes against their SHA-256 digests. It checks the station fit hashes, reproduces the [Phase 49 blend](../../serving/coast_blend.py) from archived requests, and reproduces the [Phase 51 correction](../51-coast-aux-replay/challenger.py) from its archived weather packet. The absolute tolerance for these two checks is 10⁻¹². An older motion sequence or a fallback forecast cannot replace the exact quartet.

## Direct station and gauge evidence

The [live client](../49-coast-combinations/live_client.py) can fetch station and gauge observations directly during the publication slot. None of these station predictions has the separate raw-input manifest used by the cached path. The [original transfer decision](../coast-transfer/DECISION.md) also distinguished direct observations from receipt-timed weather and motion. A timely archived forecast proves what the station model predicted. It cannot establish when each direct observation arrived.

The stricter check uses only collector revisions received by the issue second. It selects the latest eligible revision for each observed station and minute, ending station observations at issue −30 and Coast gauge inputs at issue −20. It runs the original observation panel, three feature requests and reference model. Station agreement requires exact equality of the features and both subset dictionaries at all three leads. Reference agreement requires the same activation flags and rain probabilities within 10⁻¹⁰ at all three leads. Agreement establishes reproducibility from those records. A discrepancy cannot identify which direct reading or receipt was responsible.

| Independent collector check | Issues | Wet future labels | Heavy+ future labels |
|---|---:|---:|---:|
| Station features and subsets agree | 732 | 39 | 6 |
| Gauge and radar reference agrees | 752 | 15 | 4 |
| Both agree | 349 | 1 | 0 |
| Both agree and the previous gauge hour is complete | 50 | 0 | 0 |

Only 70 of the 1,501 had every minute of the hour ending at issue −20 recorded by issue. The [gauge feature code](../38-forward/live_gauge.py) explicitly represents an incomplete hour. Of the 349 agreements, 299 include that missing-hour path. **The 349 agreements include no Heavy+ target.** Treat this as a reproducibility check. Restricting the historical analysis to those agreements would remove all 35 Heavy+ examples.

Numerical differences also matter. Starting from each stored Phase 51 probability and the same four images, a local motion rerun differs from the recorded station output by more than 10⁻⁷ on 182 issues. The largest absolute difference is 0.000522. Two of the 349 agreements have a motion difference above 10⁻⁷. The reference includes projected radar, so a mismatch cannot establish missing observations or late receipt on its own. The [release checks](../82-quarter/RELEASE.md) distinguish identical inputs at the predictor from independently reconstructed radar fields.

## Publication and replay

Across all 2,779 additions the champion archive has 2,603 station matches, 112 grid-only publications and 64 issues without a stored champion. For the 1,501 eligible issues, all have a same-slot grid and station prediction. The archived champion used the station in **1,450**. For the other 51 the station prediction was published 1–159 seconds after the grid-only champion, with a median lag of 31 seconds. These 51 issues cover five of the 35 Heavy+ pairs. The archived record cannot establish what a phone displayed.

The historical model IDs on the 1,501 eligible keys are v4 on 11, v5 on 2, v6 on 1,318 and v7 on 170. None carries the current quarter-weight model. The original replay uses synthetic publication times to combine the expert measurements. It can therefore produce matched retrospective forecasts even for those 51 grid-only publications.

The archive comparison uses the exact stored grid and station probabilities at Now, +15 and +30. It uses the private Phase 64 +30 expert when required. At +60 it compares only the 1,488 v6 and v7 issues that used the current occurrence model. The 13 earlier forecasts had a different +60 expert. All comparable matched anchors reconstructed from the recorded experts agree with the corresponding archived champion within 10⁻¹².

## Local replay checks

The unchanged Phase 82 serving code generated 19,513 five-minute forecasts across 1,501 issues. In the local replay, the v7 and quarter-weight dry probabilities agree exactly for all 13 leads. Each equals one minus the direct wet probability. The phone reader returned the same fixed-policy decisions for the two predictors. This check holds the expert inputs fixed.

The following check compares the local grid reconstruction against the archived grid, using the stored station prediction in both. It uses the current inclusive cutoff on both probabilities, including retrospective station matches for the 51 grid-only publications.

| Anchor | Comparable | Absolute difference above 10⁻⁷ | Maximum absolute difference | Changed decisions |
|---|---:|---:|---:|---:|
| Now | 1,501 | 26 | 0.004400 | 0 |
| +15 | 1,501 | 0 | 0 | 0 |
| +30 | 1,501 | 121 | 0.000479 | 0 |
| +60 | 1,488 | 252 | 0.002300 | 0 |

These 5,991 comparisons show decision agreement at the released cutoffs. The differences matter for probability comparisons and could matter for other cutoffs. The flow library reported singular matrices during outlier detection. The replay returned finite probabilities and complete timelines for every eligible issue. No issue was dropped or filled from another issue.

## Reproduce offline

Use the verified December 30 history as `HISTORY`. Set `OUT` to a private directory with the original `station.gz`, `revisions.gz`, `grid.gz` and `champion.gz` captures. The [audit script](receipt_audit.py) checks their SHA-256 digests. The replay requires a fresh `direct.npz` destination.

```sh
umask 077
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
r=research/coast-history/receipt_audit.py
for task in audit raw replay verify
do
    uv run --locked --offline python "$r" "$task" "$HISTORY" "$OUT" || exit 1
done
```

The original acquisition used the script's `capture` command over verified SSH. A read-only SQLite transaction exported each product separately. The `coast` product yielded `station.gz`. The remaining capture names match their file stems. The query bounds are fixed. No source polling or model fitting is part of this audit.

Join all outputs on UTC epoch seconds in `issue`. `status.csv` and `publication.csv` cover all 2,779 additions. `raw.csv` records station and reference agreement and the maximum absolute motion error per eligible issue. `direct.npz` contains the native direct probabilities at 13 leads in five-minute order, both class distributions and the conditional station rates. `parity.csv` compares compatible anchors using the original expert snapshots. Keep individual records and predictions outside Git.
