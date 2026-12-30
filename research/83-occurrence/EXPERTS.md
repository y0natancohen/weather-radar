# Where the rain signal first appears

[Architecture](ARCHITECTURE.md) · [Reconstruction](experts.py) · [Phase 82 replay](../82-quarter/replay82.py)

**At +60 the matched blend suppressed some stronger radar calls, but most misses started with weak evidence from both final experts.** In 21 of 25 Benchmark misses and four of five Cutoff fit misses both inputs fell below the matched cutoff. A convex weight change alone cannot move these forecasts over that cutoff. At +15 there is a different mechanism. The station motion blend lowered three Benchmark station forecasts from above the cutoff to below. The +15 regional forecast has zero weight at matched Coast.

## Compare like with like

These counts condition on a missed Heavy+ forecast. At each stage apply the **same matched cutoff** to its wet probability. This shows where the probability crossed that level. Only the last fused probability actually triggered a decision. The earlier station fits learned a wider ten-minute target, the internal models have different scales, and no individual expert has a separately tuned matched policy here.

| Issue role | Lead | Missed windows | Phase 43 | Phase 47 | Phase 49 | Phase 51 | Station after motion | Regional input¹ | Both final experts below cutoff |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Benchmark | +15 | 9 | 1 | 2 | 3 | 3 | 0 | 1 | 8 |
| Benchmark | +30 | 12 | 0 | 0 | 1 | 1 | 1 | 0 | 11 |
| Benchmark | +60 | 25 | 1 | 1 | 1 | 0 | 0 | 4 | 21 |
| Cutoff fit | +15 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| Cutoff fit | +30 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 4 |
| Cutoff fit | +60 | 5 | 0 | 0 | 0 | 0 | 0 | 1 | 4 |

¹ At +15 the column shows the unused ordinary grid. At +30 it shows Phase 64, which differs from the ordinary grid at the same location. At +60 both grid and matched fusion use the neural expert. Of the four Benchmark +60 misses with a neural call above the matched cutoff, three reached 50%. The single Cutoff fit case also reached 50%.

Applying the **grid's own +60 cutoff** instead would classify the neural forecast as wet in 17 of 25 Benchmark misses and three of five Cutoff fit misses. The apparent gain from four to 17 on benchmark rows changes only a comparison against a cutoff. Attributing all 17 misses to fusion would overstate what reweighting can do.

### How the +60 probabilities evolve

Mean probability on Heavy+ windows by the champion's final call. Rows have 25, 13, five and three forecasts. All ten-minute station stages use the original parameters. Interpreting these means as calibration tests would select on the realized outcome.

| Panel and final call | Phase 43 | Phase 47 | Phase 49 | Phase 51 | Station after motion | Regional | Radar pixel² | Radar average² |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Benchmark miss | .151 | .193 | .217 | .249 | .256 | .275 | .061 | .100 |
| Benchmark hit | .502 | .582 | .643 | .672 | .649 | .311 | .520 | .408 |
| Cutoff fit miss | .107 | .101 | .104 | .145 | .155 | .256 | .045 | .114 |
| Cutoff fit hit | .153 | .220 | .278 | .340 | .345 | .549 | .106 | .137 |

² These probabilities come from the Phase 57 projection map used by the station correction. The station adds the average minus the pixel to the log odds at +60. The ordinary regional forecast uses a different fit. A higher neighborhood mean raises the station forecast only gradually. It can also suppress a strong center. These are diagnostics of the deployed model and cannot measure the true motion error.

At +60 the Phase 51 weather adjustment raised the probability in 18 of 25 Benchmark misses and all five Cutoff fit misses, while pushing one Benchmark case below the matched cutoff. No Phase 51 value reached the cutoff on those 30 misses. On the 13 Benchmark hits only two had *both* final experts above cutoff. On the three Cutoff fit hits none had both. Complementary expert behavior matters even when one input looks weak in an average.

For the three-seed neural expert, average onset and continuation masses on missed +60 benchmark forecasts were .153 and .122. On hits they were .100 and .211. On cutoff fit rows misses the corresponding values were .247 and .009, versus .021 and .528 on hits. These internal transition probabilities use the network's own training semantics. They do not establish that a new cell formed. The median range in wet probability across seeds on missed +60 forecasts was .123 Benchmark and .056 Cutoff fit. The three-seed range measures sensitivity to initialization.

### Smaller internal experts and missing weather data

All 56 misses had the active station gate. On Benchmark, at least one of the 23 [Phase 49 members](../49-coast-combinations/RESULTS.md) exceeded or equaled the matched +60 cutoff on 13 of 25 misses, and at least 12 did on six misses. On cutoff fit rows no member did on any of five +60 misses. At least one member also crossed the same level in 111 of 341 active dry +60 windows on benchmark rows and 75 of 450 on cutoff fit rows. Members share data, and some serve as training-transfer specialists. Taking the maximum would treat disagreement as evidence of rain. These counts do not estimate incremental false alarms since some are already false alarms under the champion.

No Phase 51 weather input was absent on any Benchmark miss. All ten Cutoff fit misses lacked the airport rain code and both GFS low-cloud fields. The cloud fields and their availability flags have zero fitted coefficients. Every Cutoff fit issue lacked both cloud fields. Rain code was missing for 582 of 656 issues, including seven of 15 Heavy+ hits and 1,635 of 1,800 dry future windows. The fit gives this field and its availability flag nonzero coefficients. Absence alone cannot establish that the missing report would have changed the outcome. The [source audit](ARCHITECTURE.md) describes the handling of unknown weather codes.

## Reconstruction and limits

- The replay checks the panel digest, the two byte-identical direct archives, the decision refit, the station release archives, individual historical snapshots, image digests, radar exports and the 656-key private station export. It joins on issue time. No labels enter inference.
- On Benchmark the [historical station replay](../coast-benchmark/previous_experiments.py) reproduced each stored Phase 51 prediction exactly. For Cutoff fit the archived station requests supply the Phase 43 probability and active gate. Applying Phases 47, 49 and 51 reproduced the stored Phase 49 and Phase 51 values to 1e−12. These records establish what the earlier station model consumed. They do not independently verify each direct sensor's receipt time.
- All 569 early Cutoff fit issues used a ten-minute-old quartet for the retrospective station motion correction. Their original station archive had emitted Phase 51. For the last 87, the archive supplied the motion model's original Phase 51 inputs. Station archive times can describe the older station path only. The Phase 82 replay's publication times are synthetic.
- Replaying the grid from decoded scans and combining it with archived station values reproduced **all 15,821 direct probabilities exactly** here. All 13 inclusive decisions per issue matched. The +60 pre-translation class mixture agreed with native v7 within 1e−12.
- Replacing the recorded station probabilities with a fresh local motion calculation changed the three station outputs by at most 1.16e−8, 1.14e−6 and 4.81e−6. After fusion, the largest difference was 3.43e−6 or less. None of the 3,651 matched future anchor calls changed. This holds the grid fixed and does not test all possible device differences.

## Reproduce privately

Set `Q` to the Phase 82 archive root containing `v2/` and `v83/`. Set `HISTORY` to the [Coast archive](../coast-history/README.md) containing the matched rows. Use the retained [station export](station_archive.py) for the 656 Cutoff fit issue keys, SHA-256 `59f4892e09775cd27818d21ba7cc48100244a4f13c6e6dcf1538cd665ba69854`. Set `O` to a private ignored directory with that export and use a fresh output name. Run from the repository root.

```sh
umask 077
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
uv run --locked --offline python research/83-occurrence/experts.py \
  "$Q" "$HISTORY" "$O/experts.npz" "$O/jetson-station.json.gz"
```

The private arrays use the matched issue order in Coast history and UTC epoch seconds. Future stages follow +15, +30, +60. Missing internal member values denote inactive gates. No Benchmark station archive timestamps exist in these inputs.

| Arrays | Interpretation |
|---|---|
| `issue`, `station_archived_at`, `active` | Issue time, original station archive time where available, active gate by future lead |
| `phase43`, `phase47`, `phase49`, `phase51`, `station`, `station_reprojected` | Pre-correction probabilities through archived motion and independent local reprojection |
| `members`, `member_names`, `missing_aux`, `aux_absent`, `aux_names` | Active Phase 49 members and actual Phase 51 missing-data counts and masks |
| `pixel`, `smooth`, `velocity` | Station correction map center, kernel mean and four two-component velocities including Now |
| `base`, `regional`, `grid`, `fields` | Phase 64 future probabilities, matched regional inputs, ordinary grid at four anchors, and its 25×25 crop centered at [12,12] |
| `features`, `neural_classes` | +15 and +60 transition inputs and probabilities by seed for dry, onset, clearance and continuation |
| `shares60`, `motion` | Regional conditional wet shares in the original v7 vocabulary and nine intermediate motion probabilities in ascending lead order |
