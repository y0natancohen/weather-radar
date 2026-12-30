# Radar tracking results · December 17, 2026

**Keep the current motion estimator.** Backtracking outperformed repeating the last image at all three horizons. No alternative established a consistent direction advantage. The five-path candidate improved +60 overlap on selection, then missed more incoming echoes on the independent calendar. Treat projected strength and uncertainty as separate inputs to a rain model.

[Protocol](PROTOCOL.md) · [Reproduction](README.md) · [Direction](VECTORS.md) · [Timing](TIMING.md) · [Point rain](TRANSFER.md)

## Does this help predict surface rain?

The [paired rain experiment](TRANSFER.md) is separate from the radar rankings. The regional replay scores the phone-grid model at the Coast gauge on 3,465 eligible cases per horizon, with the original sampling weights. The Coast product is a different model. It already incorporates weather and motion. Both comparisons use the sum of five complete gauge minutes around each target. Brier is probability error. Lower is better.

| Horizon | Served grid | Phase 61 feature refit | Refit + frozen radar | Grid → candidate F1 | Coast incumbent → 25% mixture on registered v2 |
|---|---:|---:|---:|---:|---:|
| +15 | .044112 | .026187 | .027134 | .698 → .749 | .091757 → .092898 |
| +30 | .045059 | .035402 | .033127 | .542 → .558 | .117306 → .117618 |
| +60 | .057115 | .050233 | .049710 | .318 → .368 | .152167 → .153504 |

Regional Brier fell **24.8%** overall against the served grid, from .048762 to .036657. The refit alone reached .037274. Adding projected coverage and rank to that refit made +15 worse by 3.6%, improved +30 by 6.4% and improved +60 by 1.0%. At +15 and +30 the projection used the original motion and growth operator. At +60 the five-path change alone reduced Brier by .000065, paired 95% interval −.000742 to +.000529. The previous Phase 61 proposal still had lower pooled error (.036327), though its +30 choice had already seen that sample.

**When the gauge was wet at both endpoints.** The grid forecast below 1% on 22 of 193 such cases at +15, 26 of 148 at +30 and 38 of 138 at +60. The new regional fit did so on 2, 3 and 0 respectively. These are raw counts on common rows. The issue-time gauge label is a retrospective diagnostic. It includes two minutes after issue and never enters the forecasts. A wet reading at both ends cannot establish uninterrupted rain. The same change increased error when rain ended. At +15, weighted Brier on the 133 wet-to-dry cases rose from .0096 to .1851.

**Coast decision.** Keep the current motion model. The new mixture lost on every benchmark horizon over 561 issues. The receipt replay improved mean Brier by 1.06% but a simpler coverage input within the same 25% mixture did better. That receipt analysis covered only three wet storm groups. The [full comparison](TRANSFER.md) reports precision, recall, earlier-fitted thresholds, reliability and sensitivity to timely inputs.

## What the radar test measured

Use echoes in withheld IMS images as truth. No gauges, phone tags, weather forecasts, rain-trained adjustment or incident-specific sample entered the radar comparison. We verified every available five-minute step to 70 minutes on a 66×66 field. A 9×9 Fractions Skill Score (FSS) rewards placing echo patches in the right neighborhood. A pixel critical success index (CSI) requires exact overlap. Both range from 0 to 1, higher is better. Pixel Brier measures probability error, lower is better.

A named scan establishes its measurement time. Nominal issue time is ten minutes later. The four input images end at that scan. The table shows forecast issue horizons, so +60 requires 70 minutes of movement. These are retrospective comparisons, and older studies have examined some of the storms.

| Block | Complete histories | Purged across cuts | Retained | Active blocks | Verified +15 / +30 / +60 |
|---|---:|---:|---:|---:|---:|
| 2024 fixtures | 3,038 | 3,038 | 0 | 0 | 0 / 0 / 0 |
| 2025 development | 29,771 | 7,315 | 22,456 | 37 | 21,964 / 21,956 / 21,930 |
| Jan–Feb 2026 selection | 12,323 | 2,778 | 9,545 | 17 | 9,307 / 9,262 / 9,186 |
| Mar 1–Nov 25 confirmation | 8,579 | 6,007 | 2,572 | 3 | 2,480 / 2,446 / 2,375 |

[Inventory](inventory.json) covers 75,346 deduplicated scan keys. The decoder excluded 533 unsupported images and one clock error. Six observed clear hours separate storms. Sparse gaps merge many periods, leaving development only in the first quarter and strict confirmation in March. Just two confirmation groups support the full weighted neighborhood score. Only 89.8% of 5,000 paired bootstrap draws have both zones defined. The intervals below omit undefined draws and fail the required 95% support gate. Hundreds of overlapping images do not supply hundreds of independent storms.

## Iterations

Run all fixed arms with common inputs, interpolation and target masks. Columns show FSS for issue +15 / +30 / +60. The freeze uses the [selection bank](selection.csv). The [confirmation bank](confirmation.csv) supplies every lead for transparency. The winner never changes after seeing that bank.

| Round and method | Selection | Confirmation | Interpretation |
|---|---|---|---|
| 0 · Last image | .447 / .304 / .183 | .270 / .164 / .102 | Baseline without movement |
| 0 · Global translation | .754 / .621 / .429 | .533 / .355 / .321 | A single translation captures much of the gain |
| 0 · Mask Lucas–Kanade (LK) | .789 / .662 / .455 | .563 / .391 / .310 | Pure motion control |
| 0 · LK with existing blur and growth | .778 / .645 / .447 | .493 / .314 / .275 | Coverage reference with shared boundary rule |
| 1 · Rank LK | .781 / .649 / .455 | .562 / .405 / .322 | No consistent early direction gain |
| 1 · Farnebäck | .739 / .561 / .272 | .432 / .208 / .050 | Weak long extrapolation |
| 2 · Aligned prior flow | .789 / .660 / .453 | .563 / .391 / .307 | Similar to the simpler LK |
| 2 · Round-trip guard | .790 / .662 / .456 | .563 / .391 / .310 | Highest short selection FSS, fails central CSI |
| 3 · Five paths | .781 / .649 / .468 | .513 / .344 / .205 | Lost +60 overlap on confirmation |
| 3 · Matched isotropic blur | .776 / .636 / .445 | .492 / .309 / .171 | Better Brier than five paths at all three leads |
| 4 · Upstream rank trend | .789 / .662 / .455 | .563 / .391 / .310 | Negligible change in extent |
| 4 · Lead-dependent blur | .776 / .636 / .450 | .499 / .294 / .178 | Lowest selection Brier at +30 and +60 |

**Development.** Across the [2025 bank](development.csv), pure mask LK scored .813 / .700 / .506. Rank LK scored .812 / .701 / .508. Growth achieved .792 / .682 / .473 and five paths .801 / .687 / .475. The five-path +60 change was below .002. Across the three scored blocks, each arm received exactly 471,528 eligible origin–lead pairs, including dry cases. That gives 5,658,336 map comparisons. The unit of uncertainty remains the storm block.

**Selection.** The guard's central CSI was .410 vs .448 at +15 and .310 vs .338 at +30. Both exceeded the allowed .01 loss. The [freeze](freeze.json) therefore chose existing growth at the shorter leads. At +60 the five-path FSS gain was .0215, paired 95% interval −.0014 to +.0346. The five-path map also lost to isotropic blur on radar Brier. It remained an exploratory field candidate.

**Confirmation.** The five-path +60 FSS change was **−.0698** (−.0764 to +.0048). Omitting individual groups gave −.0764 to +.0047. Central CSI fell from .099 to .062. The candidate predicted 29% of the observed echo area at the 0.5 cutoff versus 51% for growth. Recall fell from .121 to .072. The +60 advantage failed on the 2,315 common origins. Across the 1,790 origins with every sampled endpoint in bounds, the score fell from .318 to .214. A different winner on this calendar is a hypothesis for a future study.

| Frozen arm on confirmation | FSS | CSI | Precision | Recall | F1 | Radar Brier |
|---|---:|---:|---:|---:|---:|---:|
| +15 growth | .493 | .190 | .470 | .243 | .320 | .01063 |
| +30 growth | .314 | .107 | .298 | .142 | .191 | .01249 |
| +60 five paths | .205 | .059 | .248 | .072 | .112 | .01339 |
| +60 growth control | .275 | .087 | .236 | .121 | .159 | .01422 |

Each ratio is calculated inside the central square and outer ring before 60/40 weighting. A small Brier score can coexist with poor overlap. Five paths reduced the mean squared error on clear pixels from .0040 to .0032 at +60. Wet-pixel error remained .775. The matched blur scored .01261 overall, also better than five paths. None of these scores measure rain at ground level.

**Timing.** At the nine fixed points, five paths caught 148 of 510 sustained arrivals through S+70. Growth caught 182. False arrivals fell from 225 to 170. On the 123 arrivals that both forecasts matched, mean absolute timing error was 5.93 vs 5.77 minutes. Comparing only each method's own matches reverses that ordering. See [the transition counts](timing.json) and the [historical nine-point reproduction](LATTICE.md).

**Direction.** In the denser confirmation check, 49 moving cores survived 15 minutes from scan time. Both rank LK and mask LK landed within 30° on 93.9%. Equal-event median endpoint error was 2.86 km for rank and 2.28 km for mask LK. Guarded LK reached 1.84 km. Only one changed path accounted for that gain. At 25, 40 and 70 minutes the identifiable moving sample shrank to 20, five and zero. No direction claim at +60 is supported. [Known movements and blind readings](VECTORS.md) explain the separate checks and their limits.

## Additional radar-only fits

A separate [probability blend](weights.json) minimized radar Brier on half-hourly 2025 development images. The training windows covered 3,662 / 3,670 / 3,667 origins. Among four component fields, the optimizer assigned effectively all weight to growth at +15 and +30. At +60 it assigned 58.45% to growth and 41.55% to five paths. No rain readings entered the fit.

On the quarter-hour [selection](consensus-selection.json) subset, the +60 blend scored .011003 vs .011502 for growth. On [confirmation](consensus-confirmation.json), 793 matched +60 origins yielded .013216 vs .013948 for growth and .013269 for five paths. The interval for the Brier improvement over growth was −.000003 to +.001727. Neighborhood overlap fell from .273 to .261. This supports testing the probability blend separately from movement. The training set did not include the adaptive or matched-blur arms. These figures cannot rank the blend above those alternatives.

For [endpoint uncertainty](uncertainty.json), scaling a nominal 90% circle with travel distance raised S+40 selection coverage from 61% to 90% across 41 moving tracks. Mean area rose from 743 to 2,392 square pixels. Only five moving tracks reached that lead on confirmation and both circles contained all five. This limits the case for using a wider region.

## Sensitivity

- **Boundary behavior.** The main comparison extends the last supported value at the crop boundary. The original feature generator samples zero beyond the crop. The shared research operator therefore reproduces the growth rule with a different exterior. [A separate replay](boundary.json) runs the original feature generator, expanding the output grid only to supply eight real pixels of scoring halo. The comparison uses coverage metrics only. Both rules produced identical aggregate FSS and radar Brier at +15 and +30. At +60 the original rule changed thresholded field statistics on 30 of 2,375 cases. Its FSS was .2742 vs .2749 with edge extension and .2051 for five paths.


- [Alternative gap rule](stress.json). Allowing 24-hour archive gaps to separate events produced 12 active blocks. On the half-hour subset at +60, five paths scored .647 vs .624 for growth across 556 cases. The sign differs from the strict analysis. The broader replay changes both event membership and origin spacing, so it cannot overrule the freeze.
- [Scan age](latency.json). Hold issue and verification times fixed, remove the latest three scans and recompute. At +15 the existing field fell from .496 to .370 FSS across 395 cases. At +30 it changed from .334 to .340 across 389. The +60 five-path score changed from .152 to .240 across 377. The +30 and +60 intervals for change span zero. Fresher inputs had lower radar Brier at all three leads.
- [Runtime and recovery](audit.json). Repeated forecasts matched all ten sampled hashes. A simulated interrupted write recovered. A mismatched signature failed. Seven motion estimates together took 89 ms median and 834 ms p90 on 100 sampled issues during parallel work. Fifty-three mask LK fields were stationary, four reached the clip limit. These timings exclude decoding, field rendering, rain prediction and delivery.
- [Warnings](stress.json). Within 829 sampled origins, 63 raised a covariance degrees-of-freedom warning and five a singular-matrix warning. These are overlapping categories. All scored maps were finite. The warning counts apply to this instrumented sample only.

## Visual review

The private atlas contains 14 selection and six confirmation cases. Look for broad, fast arrivals in particular. In the largest qualifying confirmation loss the middle 66-square had zero echo pixels at the last scan and 1,228 at verification. Growth scored .561 against .084 for five paths. Both saw the same surrounding context. The five-path treatment changed their predicted coverage, while the center path used the same motion. In another confirmation case the central frame had 198 echo pixels and the future field had 309. Five paths improved .183 to .278. The [historical control](LATTICE.md) isolates smoothing separately. Restoring one Gaussian kernel while keeping vectors fixed eliminated all 907 threshold disagreements in 86,571 point-times.

## Limits of the evidence

The primary methods ran as a shared fixed batch. Development and selection were computed concurrently. We did not run an adaptive tournament informed by confirmation. The original plan called for independent human tracks and full physical birth, split and merge labels. We used automatic mutual matches plus an independent two-agent reading of a sample. An ambiguous link cannot distinguish every physical process. Some scans have no reliable direction reference. The map benchmark still includes them. The 2024 scans support fixtures, not a separate fit. The field bank stores per-issue sufficient statistics and digests, with selected maps regenerated for the private atlas. Archive coverage cannot establish the weather at every missing timestamp or at a phone. This study does not diagnose a specific morning forecast.
