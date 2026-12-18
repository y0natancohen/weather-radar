# Phase 67 · Can delayed radar recover a missed issue?

**Keep the current release.** Advancing radar motion for older scans improved Brier at all three leads against ignoring the delay. The largest gain came at +15. Testing against a prior forecast for the identical target gave a weaker result. Use archived same-target forecasts to assess any proposed fallback separately. Test the surface observations separately for alerts.

## Frozen design

Use the measured regional issue panel from the [location audit](../location/CALIBRATION.md), December 12–17. At each of the 1,236 archived issues choose the freshest four consecutive scans ending 10, 15, 20 or 25 minutes before issue for which every receipt is on time. Use the rain gauge at the Coast pixel only for verification. Keep the actual matched Coast expert outside this regional comparison. Do not infer a production outage from a gap in the collector.

1. Replay Phase 64 regional +15, +30 and +60 with projections advanced by all additional scan age. Preserve the frozen lead-specific rain weights, network head and spatial kernels. Compare the strict policy on 10-minute scans against stored Phase 64 probabilities. Compare the extension against the previous regional model on the same age-adjusted scans. Isolate the effect of advancing flow with a second control that leaves Phase 64 projections at nominal steps on the same late scans.
2. Fit separate regularized logistic corrections to the frozen regional log odds, comparing calibration alone, scan age, local weather, and both. Use only weather observations received by issue. Exclude target gauge inputs. Report all fixed variants. Do not select a fit using later labels.
3. Use the earlier issues with all target windows strictly before the six-hour gap, and evaluate from December 15 06:00 UTC. Keep only complete centered five-minute gauge windows at each lead. Compare paired Brier, alert precision, recall and F1 at earlier-fit thresholds. Report strict and recovered rows separately. This small, previously inspected sample supports retrospective diagnostics only. The primary comparison is mean Brier across the three future leads. No promotion from this replay.

Use the same dry separation as the location study. Train each correction on the earlier block by minimizing binary log loss plus 0.5 × 25 × the squared coefficient norm, including intercept and shift from the unit logit slope. Standardize nonconstant predictors on that block and clip to four standard deviations. Fix one exploratory weather ablation each for nearby gauge measurements, humidity and wind plus METAR, and the four available GFS fields. Include source availability and age, never the missing GFS cloud channel. Primary weather contrast compares scan age plus all weather against age alone. Fit each model’s alert thresholds on its earlier predictions only. Show sensitivity by omitting one UTC target date at a time. Split and controls are fixed before scoring.

Record coverage by scan age. For a secondary check, break down the +60 Brier contrast between nominal and adjusted projection for each additional delay. Keep each of these subgroups descriptive.

## Data and reproduction

For the historical delayed-scan replay, use the v5 checkout at `e9b3761069fb151f0772e01d15ffe8b35ead5dbb`. Phase 67 calls the shared tracker helper for the hour. The v6 helper changed the default precision on that path. Replaying 13 sampled grids changed delayed probabilities by up to about 4.2 × 10⁻¹¹. The live v6 path explicitly selects the neural calculation. This study does not change the ten-minute input lag.

The private inputs are the Phase 62 December radar ledger `LEDGER` and the [location replay](../location/CALIBRATION.md) directory `CAL` containing `extended.npz` and `native.json.gz`. The scripts check their hashes and [the fixed issue schedule](../coast-transfer/decision/coast.json.gz). Use a private, ignored output directory `OUT`. No network or station access is needed with the archived inputs.

```sh
set -e
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
s=research/67-latency
uv run --locked python -m unittest discover -s "$s"
uv run --locked python "$s/features.py" "$LEDGER" "$CAL/extended.npz" "$OUT/forecasts.npz"
uv run --locked python "$s/latency.py" "$CAL" "$OUT/forecasts.npz" "$LEDGER" "$OUT/results.json"
```

Use the last revision that arrived by issue time. The regional replay uses the [Phase 64 model](../../serving/regional.py) at the Coast pixel. It advances the issue and all forecast projections, including the neural inputs, in five-minute increments. The +60 lead therefore projects 70–85 minutes from the latest usable scan. The nominal control always projects 70 minutes at +60, even when scans are old. The v1 comparison comes from the age-adjusted location replay.

The station inputs exclude all Coast readings. The [receipt-time code](../location/receipt_calibration.py) requires neighboring measurement periods ending 30–75 minutes earlier, METAR reports 20–120 minutes old and GFS previous-day forecasts for the target hour. GFS supplies onshore and offshore rain, humidity, wind and CAPE. The station and airport inputs include availability flags. The [results](results.json) include class counts, thresholds, scores, and paired changes with each UTC target day left out. Alert thresholds maximize F1 on the pooled earlier block for each model and lead, with higher thresholds winning ties. The same thresholds apply to both strict and delayed subsets.

## Results

The strict replay matched all 569 × 3 archived regional forecasts to 1e−12. Allowing late scans raised usable issues from 569 to 1,158 of 1,236. Exclude 78 without a quartet. Of the rest, 543 precede the gap, 78 overlap the gap or its boundary and 537 enter the later block. Of 566 scheduled later issues, 276 qualified under strict timing and 261 more qualified with older scans. The later block contains 99/529, 95/526 and 89/520 wet windows at the three leads. Only 20, 23 and 22 earlier wet windows support calibration.

### Later block Brier

| Model | +15 | +30 | +60 | Mean |
|---|---:|---:|---:|---:|
| Previous grid v1 | .106784 | .113819 | .132002 | .117535 |
| Phase 64 nominal | .079645 | .081376 | .123124 | .094715 |
| Phase 64 adjusted | .065222 | .079841 | .121038 | .088700 |
| Adjusted + calibration | .071671 | .079144 | .131173 | .093996 |
| Adjusted + age | .071700 | .078134 | .129974 | .093269 |
| Adjusted + neighboring rain | .071636 | .118078 | .173851 | .121188 |
| Adjusted + humidity, wind and METAR | .072209 | .078098 | .123024 | .091110 |
| Adjusted + GFS | .078419 | .094103 | .127865 | .100129 |
| Adjusted + all weather | .079265 | .119042 | .137432 | .111913 |
| Adjusted + age and all weather | .079380 | .116489 | .140085 | .111985 |

All correction rows include calibration. Neighboring measurements were available for 1,114 issues and METAR for 686. Adding all weather to the age correction increased mean loss by .018716.

### Late scans alone

| Lead | Eligible / wet | Nominal → adjusted Brier | Nominal → adjusted F1 |
|---|---:|---:|---:|
| +15 | 256 / 55 | .110984 → .081181 | .6435 → .7429 |
| +30 | 254 / 51 | .102079 → .098901 | .6144 → .6242 |
| +60 | 252 / 51 | .140853 → .136548 | .5333 → .5189 |

Mean Brier fell from .117972 to .105543 on these rows. Removing any one target day preserved the advantage at +15 and +60. The +30 difference reversed without December 16. At +60, the 20-minute scan subset worsened slightly (.137435 → .138125). The oldest scans had only 19 complete examples and adjusted loss .263754. No age cutoff follows from these results. Thresholds differ between models, so even identical strict probabilities can produce different alert scores.

### Exploratory alert check

Using the surface correction as an alert score while retaining adjusted probabilities warrants an independent test. We identified this option after viewing these results. Its F1 advantage survived each single-day omission, but all three omissions reuse the same small sample.

| Lead | Adjusted → surface precision | Recall | F1 | False positives |
|---|---:|---:|---:|---:|
| +15 | .5938 → .6174 | .9596 → .9293 | .7336 → .7419 | 65 → 57 |
| +30 | .4643 → .5141 | .9579 → .9579 | .6254 → .6691 | 105 → 86 |
| +60 | .3387 → .3767 | .9438 → .9438 | .4985 → .5385 | 164 → 139 |

### What an older published forecast means

The [cached grid refresh](../../serving/grid.py) tries the current slot and two previous five-minute slots. Each requires its own four scans received by that slot. A failed update preserves the previous snapshot. The [Worker](../../serving/public/worker.ts) retains issue and target times, flags delays after six minutes and expires regional cells at 30 minutes and fused Coast at 15. The nominal experiment can use newly arrived revisions from an older scan. It does not reproduce what appeared on the screen.

For a post hoc proxy, locate the most recent strictly feasible regional slot aged 5–25 minutes using only receipts known at that earlier slot. Use the archived Phase 64 probabilities. This assumes immediate publication. It cannot establish what the user saw. Of 261 late cases, 235 had such a slot. Hypothetically carrying that slot’s same-lead value forward to a new target versus using adjusted projections gave .123262 → .086284 at +15 (230 pairs), .120680 → .105987 at +30 (228) and .134146 → .124807 at +60 (226).

The only exact target overlap was a 15-minute-old +30 against the new +15. The prior forecast scored **.126242 versus .135880** for the new forecast on 39 complete pairs with 10 wet outcomes. A delivery comparison needs both issued versions and their original target timestamps. Report availability separately from error on matched targets.
