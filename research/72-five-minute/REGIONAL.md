# Regional v6 replay at the Coast gauge

The regional comparison evaluates one location using the grid predictor without the matched station adjustment. The [matched Coast track](COAST.md) evaluates that adjustment separately. The regional test includes 244 issue timestamps from the matched calibration panel and 570 from the matched test panel. Pooling the two tracks would double-count weather events.

## Reproduce

Use the Phase 65 archive `panel.npz` described in [panel.py](../65-transitions/panel.py) and the [Phase 62](../62-radar-tracking/TRANSFER.md) private directory with `manifest.json`, the linked historical radar tiles and `recent.gz`. The loader checks the panel, gauge and receipt archive digests. The [spatial replay](spatial72.py) checks the timestamp and four source images of each issue against their combined digest.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
uv run --locked python research/72-five-minute/regional72.py "$PANEL" "$RADAR" .radar-week/72/regional.npz
uv run --locked python -m unittest discover -s research/72-five-minute -p test_regional72.py
```

[regional72.py](regional72.py) reads four scans at −25, −20, −15 and −10 minutes. Historical rows assume these images were available at issue time. Receipt rows use only revisions logged by issue time. Every input to the forecast comes from that issue. The earlier panel does not cover later Phase 69 and 70 release extensions.

- **Now** uses the 3,460 saved smoothed probabilities from [the Phase 59 replay](../coast-transfer/now_replay.py) and repeats that projection for the other 8,198 issues. The model smooths the wet probability spatially and retains the conditional class shares at the center.
- **Future forecasts** use the v6 serving fits at +15, +30 and +60 with the Phase 64 conditional intensity shares. Check all eligible validation and test probabilities against the Phase 69 and 70 reference arrays to within 1e−10.
- **Verification** uses [rain_target.labels](../rain_target.py) on the historical minute gauge series and the receipt archive's minute readings. A label of −1 excludes that target only. All four anchor labels, including missing windows, match the Phase 65 panel.
- **Resampling** uses [Phase 62 clusters](../62-radar-tracking/transfer.py). Positive IDs identify nearby storms. Other issues use the negative UTC day. The group at issue time stays the same for all leads in a paired draw. The file also contains groups at the individual target times for diagnostics.

## Replay checks

The four existing anchors give weighted test Brier scores of 0.027683, 0.025048, 0.032243 and 0.047047 at 0, +15, +30 and +60 minutes. The Now score includes eight additional labeled receipts beyond the original Phase 59 replay. The source archive for the three future leads includes 3,465 test rows at each lead.

As a separate spot check, order validation, historical test and receipt test issues by the sum of the first 14 point features. In each block take the first, 75th percentile and last rows among those with at least one verified future anchor. Replaying the nine grids with [build_grid](../../serving/grid.py) reproduced all four anchors with a largest absolute class probability difference below 1e−15. During Now replay pySTEPS warned about singular matrices during outlier detection. All 8,198 reconstructed center projections agreed with the saved radar panel, with a maximum local-rank difference of 4.24 × 10⁻⁷ from the float32 neighborhood mean.

## Sampling and limits

Apply the +60 split to every lead. The latest training target closes before the January 2026 boundary in Israel local time. Validation inputs start after that boundary and targets close before July. Test inputs start after July. This removes seven boundary issues from 11,658. The samples are discontinuous. Actual test issues span October 12 to December 17, 2026 UTC. The receipt subset spans December 10–17.

| Partition | Issues | Complete at all nine new leads | Eligible issue–lead pairs | Wet pairs |
| --- | ---: | ---: | ---: | ---: |
| Training | 5,460 | 5,397 | 49,067 | 5,359 |
| Validation | 2,721 | 2,721 | 24,489 | 1,810 |
| Test | 3,470 | 3,459 | 31,194 | 2,919 |

The test includes 801 receipt issues and 2,669 historical issues. Of 71 issue groups, 11 have at least one wet intermediate target. Only three such groups are present in the receipt subset. Historical sampling weights of 1 or 30 match the earlier grid replay. Receipt rows have weight 1. Of the 3,470 test issues, 97 carry weight 30. Inspect unweighted and receipt-only results separately.

The [Now fit](../59-local/README.md) used both training and validation outcomes. Validation serves model development only. The [tracker training safeguard](../63-learned-radar/rain_study.py) substitutes rank transport for dual-flow channels before April 2, 2025. Accordingly, pre-2026 training anchor predictions are not independent v6 evaluations. The dedicated models use issue-time radar features and omit those learned tracker channels. The held-out test has full v6 anchor inputs but earlier model studies inspected those storms.

## Output contract

The compressed archive stores UTC issue seconds, split codes 0/1/2, receipt mask, weight, issue and target groups, thirteen centered rain classes, four wet probabilities, four five-class distributions and a target ID. The 59 radar columns concatenate the 23 Phase 65 point and neighborhood features with the flattened 3 × 3 × 4 tracker array in horizon, method and feature order.
