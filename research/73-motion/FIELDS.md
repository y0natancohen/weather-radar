# Five-minute motion fields

[fields73.py](fields73.py) reconstructs model inputs for the [Phase 73 study](PLAN.md). It reads the same four issue-time images for every projection. The [Phase 72 reader](../72-five-minute/spatial72.py) checks the ordered input fingerprint and rejects receipt revisions newer than issue time. Each quartet ends ten minutes before issue. The 13 targets from Now through +60 therefore require 2 through 14 five-minute steps from the latest scan. No field uses a verifying image.

## Field construction

1. Run the [Phase 62 tracker](../62-radar-tracking/transport.py) on the last three scans using echo presence and radar rank separately. Reuse these two velocity fields for all leads. **Combined** uses the registered mask-flow projection, its original blur and the decaying growth residual computed from the earlier scans.
2. Keep the combined fields at 0, 15, 30 and 60 minutes. For each missing lead, find the adjacent anchors in the same issue. **Stationary** averages their two values at the target pixel. The later weight is elapsed time since the earlier anchor divided by the anchor spacing.
3. **Warped** follows the mask velocity backward from the target pixel to locate the earlier field value, then forward to locate the later value. Both paths take one advective step per five minutes. Use the same temporal weights as stationary. **Rank warped** uses the same combined anchors with rank velocity on both paths. All three methods leave every anchor unchanged.
4. For each field, sample coverage and rank at the gauge. Average each over a 25 × 25 patch using the [Phase 72 Gaussian](../72-five-minute/SPATIAL.md) for that target time. The neighborhood width in pixels is (lead + 10) / 10. Store the raw values. The rain network applies the square root.
5. For the dual network, reproduce all 15 [Phase 63 channels](../63-learned-radar/learned.py) independently at each of the 13 steps. This includes projected rank, echo mask, multiscale neighborhoods, past motion and disagreement between rank and mask trajectories. Preserve the original 24-pixel halo, quantization and channel order.

The interpolation operates on 82 × 82 forecasts. The Phase 62 bilinear sampler replicates edge cells for paths leaving this domain. For every lead, the boundary diagnostic measures the total Gaussian weight of cells with either source location outside the forecast. This measures support, not error. Stored velocities and outputs are forecasts of spatial echo patterns. A separate rain model converts features to a chance of rain at the gauge.

## Reproduction

Set `PANEL65` to Phase 65 panel.npz and `RADAR62` to the directory containing manifest.json and recent.gz. Keep the manifest's input files accessible. Reproduce the [regional issue calendar](../72-five-minute/REGIONAL.md) first. Run from the repository root.

```sh
set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
D=.radar-week/73
R=research/73-motion
mkdir -p "$D"
uv run --locked python "$R/test_fields73.py"
uv run --locked python -u "$R/fields73.py" "$PANEL65" "$RADAR62" .radar-week/72/regional.npz "$D" > "$D/fields.log" 2>&1
```

The script uses eight processes and one OpenCV thread per process. Rerun the extraction command to resume from a valid checkpoint. It records progress every 512 issues in `part-fields.npz`. It checks the extraction source, issue sequence, patch dimensions and SHA-256 of completed patches before resuming. Use a new output directory if the implementation, data or dependencies change. The input bank and intermediate arrays stay outside Git.

## Outputs

| Array | Shape | Meaning |
|---|---|---|
| fields.npz / issue | 11,651 | UTC epoch seconds in the regional panel order |
| fields.npz / combined, stationary, warped, rank_warped | 11,651 × 13 × 4 each | Point coverage, point rank, neighborhood coverage, neighborhood rank |
| fields.npz / edges | 11,651 × 2 × 13 | Gaussian weight with out-of-domain paths, mask then rank |
| patches.npy | 11,651 × 13 × 25 × 25 × 15 | Unsigned 8-bit dual-flow channels in issue, lead, row, column, channel order |

The patch file is preallocated. Wait for successful extraction before reading it. Check the SHA-256 digest of its C-order array bytes against `fields.npz` key `digest`.

## Extraction checks

The full run took 646.5 seconds after input validation with eight local workers. This measures offline replay throughput only. The installed pySTEPS implementation reported singular covariance matrices during outlier detection. It retains those vectors, as in the [Phase 72 replay](../72-five-minute/SPATIAL.md).

Across all 11,651 issues, all three interpolation variants preserved their combined anchors exactly. The largest absolute difference between combined features and the original Phase 65 values at +15, +30 and +60 was 1.78 × 10⁻¹⁵ after squaring the archived square-root features. At those same leads every 25 × 25 × 15 input patch matched the frozen Phase 63 archive byte for byte. The full patch array digest was `4ffd84e808febce386e755ff31af02fd26e69d0dcfaea4a7be4a7f9396abfc10`. The `fields.npz` file digest was `b59fd5d3cfafc90f66a877a1b0c568d1be7d1b7d5ae8d6dd071aa9bf5bfb333b`. Both use SHA-256. The completed checkpoint predates the atomic write and lint changes. A second extraction with the final code on 18 historical and receipt issues reproduced all four fields, boundary diagnostics and patches exactly. Rebuild in a fresh directory to repeat the complete extraction.

### Interpolation near the domain edge

Of 31,194 eligible intermediate test pairs, 706 used a replicated edge for at least one cell in the mask warp and 672 in the rank warp. No pair needed it before +35. The percentages below are the mean affected Gaussian weight across all eligible pairs at that lead, without historical sampling weights. They count a cell if either anchor path exceeded the grid, regardless of its temporal blend weight.

| Lead | Mask pairs | Mask weight | Rank pairs | Rank weight |
|---|---:|---:|---:|---:|
| +35 | 107 | 1.07% | 106 | 1.09% |
| +40 | 48 | 0.27% | 44 | 0.28% |
| +45 | 37 | 0.08% | 39 | 0.08% |
| +50 | 95 | 0.71% | 93 | 0.72% |
| +55 | 419 | 2.04% | 390 | 2.01% |

For 16 mask pairs and 14 rank pairs, more than 99.9999% of the neighborhood weight was affected. At +55 the earlier anchor is 25 minutes away and carries one sixth of the blend. These edge cases limit what this interpolation experiment can establish about longer paths on a wider radar map.
