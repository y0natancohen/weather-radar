# Quarter-weight mean through +30 at Coast

[One Coast dataset](../coast-history/SPLITS.md) supplies all matched rows. **Benchmark** identifies the 561 issues used for model selection. **Cutoff fit** identifies the 656 issues used for fitting rain decisions. Scores on those rows are diagnostic.

**[Approved for promotion](RELEASE.md).** This report records the comparison before refitting rain decisions. The candidate beats v7 for both roles and all nine intermediate leads. It still increases +15 burst error. It has no way to recover a missed rain signal.

[Aggregate results](results.json) · [Selection study](../81-wet-center/README.md) · [Scoring contract](../coast-benchmark/DECISIONS.md) · [Serving contract](../../serving/UNIFIED.md)

## What changed

Keep every complete wet training window. Multiply its historical training weight by 0.25 if the middle minute is dry. Fit the classifier on five-minute mean rates. Keep the training-only mean-to-peak conversion at its original weights. Do not use future center observations at inference. The historical four-scan inputs and fitted parameters are fixed across both roles.

After v7 fusion, translate the four anchors for all cells with the fixed v7 map. Replace conditional wet probabilities at matched Coast for +15 and +30 only. Preserve occurrence and the existing rain cutoffs. Now and +60 retain translated v7. Without a matching station issue all anchors retain translated v7. Each intermediate forecast uses the bounding class masses and existing motion-based rain probability. Output one five-category forecast in the common vocabulary.

## Replayed comparison

Lower is better. The first column alone ranks candidates. Each entry uses the same target and matched issue keys. The serving replay rebuilds the candidate and native v7 from decoded scans. At the time the official reference was translated v7. Other configurations use their Phase 81 forecasts. The same issues contributed to previous research, including model selection.

| Forecast | Benchmark RPS, 561 issues | Cutoff fit RPS, 656 issues |
|---|---:|---:|
| v7 | .06534854 | .02364068 |
| v7 with +15 radar | .06530613 | .02362081 |
| 50/50 station | .06506986 | .02258997 |
| #68 | .06495160 | .02255476 |
| #70 | .06439279 | **.02206831** |
| Wet-center peak through +30 | .06500083 | .02339341 |
| Shifted peak through +30 | .06493436 | .02336655 |
| Shifted mean through +30 | .06458569 | .02307161 |
| **Quarter weight through +30** | **.06421029** | .02242272 |

Benchmark RPS falls 1.74% versus v7 and 0.28% versus #70. Cutoff fit RPS falls 5.15% versus v7 but rises 1.61% versus #70. Paired 95% bootstrap intervals for the difference versus v7 are [−.001479, −.000081] and [−.002496, −.000015]. Against #70 the intervals are [−.000343, +.000020] and [+.000014, +.000627]. These 10,000 draws resample eight and nine groups and do not adjust for selection. Small differences from Phase 81 interval endpoints reflect the replay bootstrap seed.

| Lead | Benchmark v7 | Benchmark candidate | Cutoff fit v7 | Cutoff fit candidate |
|---|---:|---:|---:|---:|
| Now | .056658 | .056658 | .017217 | .017217 |
| +15 | .056255 | .053290 | .022848 | .019377 |
| +30 | .067349 | .065760 | .026409 | .025008 |
| +60 | .081133 | .081133 | .028089 | .028089 |
| Mean of nine intermediate leads | .066538 | .065831 | .023238 | .022439 |

## Error analysis

A brief burst has one or two Heavy+ minutes and at least one dry minute. Score the unchanged centered peak-three target. Only 18 of 50 benchmark and 7 of 19 cutoff fit burst forecasts verify as Heavy+. The narrow dry-bracketed proxy has just 11 and three forecasts. The full burst sample covers three and two storm groups. Avoid inferring a general effect from one storm.

| Change in forecast error versus v7 | Benchmark | Cutoff fit |
|---|---:|---:|
| Dry future windows | −8.37% | −9.28% |
| Wet future windows | −0.57% | −4.24% |
| Heavy+ future windows | +0.91% | +0.001% |
| Brief bursts | +3.31% | +2.20% |
| Brief bursts at +15 | +8.92% | +9.32% |
| Brief bursts at +30 | +4.88% | +0.58% |
| Brief bursts at +60 | unchanged | unchanged |
| Nearby dry-bracketed bursts | +4.36% | +10.72% |

Versus #70 the candidate reduces the burst penalty for both roles. At the v7 cutoffs the candidate and v7 both miss 25 of 50 and 6 of 19 bursts, plus 46 of 113 and 10 of 25 actual Heavy+ forecasts. Investigate missed occurrence separately. Keep shifted peak and shifted mean as diagnostic controls.

## Verification

The 1,217 matched issues include all 15,821 forecast rows for each model. Maximum absolute differences from the independent replay were below 7.84e−9 for the candidate and 9.29e−9 for native v7. The private +15/+30 conditional probabilities agreed within 1.12e−16. Rain probabilities and decisions matched between models at every lead on this replay. Publication times in the replay are simulated. The matched archive cannot measure source arrival or live publication latency.

The isolated publisher checked high and low echoes, station absence, fallback timing and retry. No private inputs reached the public snapshot. The Python and Worker readers agreed on 78 rows at two locations. The staged browser displayed Dry, Light, Moderate, Heavy and Violent with accessible percentage labels. The benchmark suggests cutoffs of .153996, .552275, .452153 and .390527 at matched Coast. These are diagnostics. Keep the approved policy and do not transfer the matched Now cutoff to the grid.

## Reproduce

Use Python 3.12 and the same private inputs as [Phase 80](../80-tapered/README.md#reproduce). Keep all per-issue files in a fresh ignored directory. Use the archived pre-promotion commit `b76c0bc2c8a9ce418315dd3be8f5e9f8f8894bcb` for this historical comparison. See the [release](RELEASE.md) for the new reference. Commands assume the repository root.

```sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=.radar-week
r=research/82-quarter
uv run --locked python research/coast-benchmark/freeze_rate.py "$d/eval.npz"
uv run --locked --with scikit-learn==1.9.1 python research/81-wet-center/models81.py "$d" "$d/fits"
uv run --locked --with scikit-learn==1.9.1 python "$r/export82.py" "$d" "$d/fit82.json"
cmp "$d/fit82.json" serving/quarter.json
uv run --locked python "$r/replay82.py" "$d/eval.npz" "$d/v2" "$d/recent.gz" "$d/latest.gz" "$d/replayed.npz"
uv run --locked --with scikit-learn==1.9.1 python "$r/compare82.py" "$d" "$d/review82"
uv run --locked --with scikit-learn==1.9.1 python -m unittest discover -s "$r"
uv run --locked python "$r/check_reader.py" "$d"
bun "$r/check_worker.ts" "$d"
```

Check results against the [archived metrics](results.json). Independent radar projections can differ by platform. The fixture in serving/fixtures/quarter.npz fixes archived station features to separate model arithmetic from projection differences. The fixture stores the station point, local and area values, motion tracks and relevant radar channels only.
