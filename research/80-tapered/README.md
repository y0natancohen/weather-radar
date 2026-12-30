# Tapered spatial intensity at Coast

[One Coast dataset](../coast-history/SPLITS.md) supplies all matched rows. **Benchmark** identifies the 561 issues used for model selection. **Cutoff fit** identifies the 656 issues used for fitting rain decisions. Scores on those rows are diagnostic.

**Superseded.** Retire #70 without merging its serving path. [The controlled comparison](../81-wet-center/README.md) selected quarter-weight mean through +30 for verification. The findings below record the earlier experiment.


Tapered qualified for review on the official score. For a person trying to avoid getting caught in a downpour, the largest regression is at +15. Do not claim improved burst detection. The experiment leaves the rain signal unchanged. PR #68 remains a separate alternative.

## What wins

[Full results](results.json) · [Registered benchmark](../coast-benchmark/DECISIONS.md) · [Serving contract](../../serving/UNIFIED.md)

Lower normalized RPS is better in every column. Only the benchmark mean over Now, +15, +30 and +60 ranks candidates. Every row uses the same complete windows at the same gauge. Benchmark has 561 issues. The cutoff fit has 656. These observations informed prior exploration, including selection from 72 forecasts. This replay checks implementation on those same observations.

| Forecast | Benchmark | Cutoff fit | Burst benchmark | Burst cutoff fit | Actual Heavy+ benchmark | Actual Heavy+ cutoff fit |
|---|---:|---:|---:|---:|---:|---:|
| v7 | .06534854 | .02364068 | .263283 | .238980 | .341731 | .398347 |
| v7 with +15 radar | .06530613 | .02362081 | .264320 | .238344 | .339816 | .393256 |
| Fixed midpoint | .06506986 | .02258997 | .279702 | .256696 | .372372 | .425826 |
| PR #68 | .06495160 | .02255476 | .280134 | .255832 | .369432 | .418712 |
| Wet-center spatial through +30 | .06500083 | .02339341 | **.257431** | **.231381** | **.323149** | **.380934** |
| Tapered spatial | **.06439279** | **.02206831** | .283384 | .258725 | .366918 | .420734 |

Tapered reduced RPS by 1.46% on benchmark rows and 6.65% on cutoff fit rows against v7. Its lead over #68 was 0.86% and 2.16%. Paired 95% intervals for tapered minus v7 were [−.001184, −.000095] and [−.003122, −.000030]. Against #68 they were [−.001199, +.000222] and [−.000981, +.000002]. These 10,000 whole-group resamples use eight and nine storm or quiet-day groups. They do not account for model selection. The ordering relative to #68 is uncertain.

| Lead | Benchmark v7 | Benchmark tapered | Cutoff fit v7 | Cutoff fit tapered | Burst rows benchmark / cutoff fit | Burst error increase benchmark / cutoff fit |
|---|---:|---:|---:|---:|---:|---:|
| Now | .056658 | .056658 | .017217 | .017217 | — | — |
| +15 | .056255 | .053187 | .022848 | .018680 | 16 / 8 | 19.24% / 28.87% |
| +30 | .067349 | .066678 | .026409 | .024929 | 16 / 5 | 8.20% / 2.28% |
| +60 | .081133 | .081048 | .028089 | .027448 | 18 / 6 | 2.12% / 2.94% |

## Why the burst experience differs

On benchmark future dry windows, RPS fell from .019556 to .016725. On wet windows it rose from .207500 to .210678. On cutoff fit rows both improved. Heavy+ Brier across all anchors fell from .054009 to .052586 benchmark and .013240 to .011038 cutoff fit. During actual Heavy+ rain, mean predicted Heavy+ probability fell from 19.16% to 15.84% benchmark and 17.99% to 14.69% cutoff fit. A forecast can place less mass on heavy rain during both false alarms and real events. Scoring only observed downpours omits the false alarms and cannot establish calibration.

A burst has one or two Heavy+ minutes and at least one dry minute. Aligned bursts account for 50 and 19 future forecasts, 23 and 13 target times and only three and two storm groups. Just 18 and seven of these rows verify as Heavy+ under the strongest three-minute mean. A 0.2 mm isolated minute verifies as Moderate when averaged with two dry minutes. Tapered raises burst error by 7.63% and 8.26%. Its mean Heavy+ probability during bursts falls from 17.04% to 12.25% and from 19.19% to 14.35%.

None of these aligned bursts has dry readings at both ends. For the closer dry–burst–dry check, look within two minutes of each forecast target for a five-minute window with both endpoints dry and the same burst criterion. Score the original aligned target once. At +60 only earlier or aligned centers fit. Eleven and three forecasts qualify, covering five and three distinct targets. Tapered raises error 7.56% and 15.36%. Wet-center reduces it 1.48% benchmark and raises it 3.80% cutoff fit. This tiny subset cannot establish a reliable winner for that exact experience.

Wet-center improved both broader event slices and overall RPS against v7. It lost overall to both #68 and tapered. It changes three things, training directly on peak classes only when the center is wet and using full learned weight through +30 with none at +60. We cannot attribute its advantage to one change alone. Prioritize the +15 issue in the [research queue](../../RESEARCH_TODO.md). Keep the official RPS rule unless the owner explicitly revises it.

## One forecast

Use a single weighted multinomial fit shared across the three future leads. The 47 inputs combine lead, local change, radar projections, motion and projected neighborhood summaries at 5×5, 11×11 and 25×25. The same four scans end ten minutes before issue. Fit the scaler, classifier and class conversion on historical training windows only. Exclude development and all comparison rows. The training label uses five-minute mean rate for any wet window. The training-only transition table maps its four wet probabilities to the common three-minute peak.

The class order is Dry, Light, Moderate, Heavy, Violent. Dry means zero. Positive rates below 1/24 mm/min are Light. Moderate begins at 1/24, Heavy at 1/6 and Violent at 5/6. The evaluation target uses the strongest three consecutive minutes inside the complete centered five minutes.

Translate v7 after station and regional probabilities have been combined. At the matched station, blend the learned conditional wet distribution into the translated one with weight 15 divided by the future lead in minutes. This gives 100%, 50% and 25%. Preserve v7 rain probability. Now, unmatched stations and other cells use the translated v7 distribution alone. The conversion changes the meaning of displayed categories throughout the grid. Only matched Coast has outcome evidence here. No client selects an expert.

For each intermediate lead, interpolate the two surrounding wet class masses. Normalize and apply the existing motion-blended rain probability. Two dry anchors use interpolated conditional shares. The intermediate comparison uses the same procedure on translated v7 anchors because the benchmark translation exists only at the four anchors. Mean intermediate RPS fell from .066538 to .066234 benchmark and .023238 to .022145 cutoff fit. Benchmark +5, +45, +50 and +55 got worse. All nine cutoff fit leads improved. The results file lists each pair in v7, tapered order.

## Serving checks

- Rebuilt the grid from archived frames. Matched historical Coast probabilities with simulated publication times. All 15,821 rows had identical dry probabilities and rain signals between the two serving implementations at existing cutoffs. The largest candidate class difference from independent research calculations was 7.84e−9 or less. Learned shares agreed within 2.23e−16. This replay assumes a matched station and does not measure delivery reliability.
- In a separate directory with the candidate configuration and matching policy identity, checked matched strong echo, matched low echo and missing station. The publisher waited until the fallback deadline, stripped private inputs and reused the same issue on retry. The local Worker with in-memory storage and the Python reader agreed exactly on 78 rows across two locations. Checked the five rate labels and accessible bar text in the browser.
- On the Jetson, used six archived cases with a network-disabled grid container, separate files and the native Python publisher. Cases covered low and high projected rank, two burst windows, a high total and another rank. No production files or services changed. On identical feature arrays the conditional model differed by at most 1.12e−16. On identical grids, the publisher and local forecast agreed within 8.33e−17. Building independently from identical decoded scans exceeded the initial 1e−6 tolerance. The worst delivered difference was 0.000337 or less for both models and the private wet shares differed by up to 0.000381. No rain decision flipped in these cases. The discrepancy is present before publication. We have not isolated a specific numerical kernel.
- The added model took 1.62 ms median, 1.94 ms p95 and 3.05 ms or less over 300 warmed calls with existing features. The first six paired grid runs took 19.83 s median for v7 and 25.94 s for tapered. Across nine completed pairs the medians were 15.32 s and 14.55 s. Maxima were 39.36 s or less and 63.58 s or less. Combined process peak RSS was about 328 MiB. Stopped extra repeats to leave capacity for live work. Only three cases ran in both orders. No reliable speed difference follows. Native candidate assembly from a grid file through local write and public serialization took 2.62 s median on the six paired grids. Remote upload, startup, acquisition and end-to-end deadlines remain unmeasured.

The initial Linux check against Mac projections differed by up to 1.053e−5. The grid integration test exercises real frames and checks the station coordinates on the local projections. A separate numeric test uses the same benchmark station inputs on every platform with a 1e−10 probability tolerance. Its small fixture stores only the Coast point, local and area means, tracks, projected rank patches and center channels from the four archived frames for the grid test. Unused patch channels away from the center are zero.

## Reproduce

Use the archived implementation at commit `02266d1cdad06faf97a4773f8640a5b069372a12` from `refs/pull/70/head` in a separate worktree. Run the commands below there. The current tree retains the findings and aggregate results only.

Use Python 3.12. Keep the private files inside the ignored .radar-week directory. Use the Phase 65 historical panel as train.npz, Phase 63 patch bank as patches.npz, matched panel as eval.npz, historical benchmark directory as v2, and Phase 62 and 70 ledgers as recent.gz and latest.gz. Use fresh output paths. Keep the tracked weights unchanged unless reviewing a new fit.

```sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
r=research/80-tapered
d=.radar-week
uv run --locked python research/coast-benchmark/freeze_rate.py "$d/eval.npz"
uv run --locked python "$r/replay.py" --patches "$d/eval.npz" "$d/v2" "$d/recent.gz" "$d/latest.gz" "$d/patch_eval.npz"
uv run --locked --with scikit-learn==1.9.1 python "$r/export_fit.py" "$d" "$d/fit.json" "$d/reference.npz"
cmp serving/tapered.json "$d/fit.json"
uv run --locked python "$r/replay.py" "$d/eval.npz" "$d/v2" "$d/recent.gz" "$d/latest.gz" "$d/out.npz"
uv run --locked python "$r/compare.py" "$d" "$d/review"
cmp "$r/results.json" "$d/review/results.json"
```

The official decision is pending approval. The benchmark refit gives .153996, .552275, .452153 and .390527 for the four Coast anchors. These are review artifacts. Do not copy a station-specific Now threshold into grid policy. Any approved replacement requires a coordinated predictor, policy, readers and benchmark migration. Use separate staging and receipt directories, issue a fresh grid and retain v7 for rollback.
