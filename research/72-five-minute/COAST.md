# Matched Coast replay

This Phase 72 replay uses the 1,217 matched rows in [Coast history](../coast-history/README.md). The table gives their historical roles in this experiment. The regional study scores the same gauge and overlaps these storms. Never add their sample sizes.

| Role | UTC issue range in 2026 | Issues | Source |
|---|---|---:|---|
| Calibration | Nov 26 05:10 – Dec 6 21:05 | 561 | Registered v2-centered evaluation rows |
| Test | Dec 12 19:15 – Dec 18 05:20 | 656 | Matched receipt replay from Phase 70 |

Use unit weights. Each of the 1,217 issues has all 13 complete five-minute outcomes. Each outcome sums minute readings from two minutes before its target through two minutes after it, using [rain_target.py](../rain_target.py). The benchmark scorer checks the historical input manifest and all 1,683 benchmark rain labels. The receipt replay also checks the archived verification values against both full minute exports. These exports fill gaps between the previously verified leads. A missing reading would invalidate the corresponding target. Phase 62 assigns each issue a storm or quiet-day group at the issue minute.

The nine intermediate leads for the 656 receipt-eligible issues yield 5,904 forecast pairs across 1,494 distinct target times. Of these, 139 target times are wet. Three storm groups contribute 101, 4 and 393 of the 498 wet forecast pairs. The largest group accounts for 79% of these pairs.

## Forecast reconstruction

- [Phase 70](../70-dual-hour/decision70.py) reproduces the selected v6 motion and radar blends and checks the decision record. Use those exact +15, +30 and +60 probabilities. The station blend weights were fitted on the 561 benchmark issues.
- The [smoothed Now replay](../coast-transfer/now_replay.py) provides 244 benchmark and 568 receipt forecasts. Reconstruct the other 405 with the same projection on four scans dated 25, 20, 15 and 10 minutes before issue. Check benchmark image digests and require receipt revisions available by issue time for the receipt sample.
- Use the central Phase 59 intensity shares at Now and the original station shares at +15. For +30 and +60 combine station and regional class masses using the serving weights. Recover the regional shares from Phase 65 point features on benchmark issues, Phase 64 logits on the first 569 receipt issues and the Phase 70 release bank on the remaining 87. The six checks against full-grid inference used the lowest and highest peak probability in each of those three samples. The maximum absolute difference across the five classes was 3.53 × 10⁻⁹.
- This is a retrospective comparison on the matched schedule. The [December 17 replay](../coast-transfer/DECISION.md) records incomplete original receipt histories for direct station inputs. Newer v6 production snapshots form a separate check. No forecast uses another issue to fill an intermediate horizon.

## Reproduce

Set `V2` to the verified v2-centered directory, `RECENT` to Phase 62 recent.gz, `LATEST` to the Phase 70 radar and gauge export recorded in [decision.json](../70-dual-hour/decision.json), and `PANEL` to the Phase 65 coast.npz feature bank. The script validates the input digests. Keep private exports and generated arrays outside Git.

```sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
uv run --locked python research/72-five-minute/coast72.py \
  "$V2" "$RECENT" "$LATEST" "$PANEL" .radar-week/72/coast.npz
uv run --locked python -m unittest discover -s research/72-five-minute -p test_coast72.py
```
