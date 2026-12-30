# Four-lead Coast benchmark migration

**Retain v7.** On 561 identical issues, v7 had the lowest mean normalized RPS. The [new review rule](DECISIONS.md) scores 2,244 forecasts. Each lead has equal weight. Serving code, tracker, thresholds and the published accumulation classes stay unchanged.

## Matched replay

| Forecast | Mean RPS | Now | +15 | +30 | +60 | Future rain Brier |
|---|---:|---:|---:|---:|---:|---:|
| Translated v7 | **0.06534854** | 0.05665810 | 0.05625490 | 0.06734859 | 0.08113257 | 0.11845705 |
| Same architecture, rate labels | 0.06550804 | 0.05656828 | 0.05692590 | 0.06735525 | 0.08118271 | 0.11841026 |
| Rate labels and refitted +30 blend | 0.06550314 | 0.05656828 | 0.05692590 | 0.06733568 | 0.08118271 | 0.11840956 |
| V7 rain probability with new conditional shares | 0.06554424 | 0.05668712 | 0.05692590 | 0.06738123 | 0.08118271 | 0.11845705 |
| Rate labels and any-wet calibration | 0.06555934 | 0.05656828 | 0.05589651 | 0.06849502 | 0.08127754 | 0.11841026 |
| V8 direct rate model | 0.06899062 | 0.05650376 | 0.05814573 | 0.07570836 | 0.08560462 | 0.13092938 |

Lower scores are better. The last column reproduces the binary comparison at +15, +30 and +60. The recalibrated blend used these observations to fit its +30 weight. Treat that row as an in-sample sensitivity check. The any-wet variant changes which station calibration examples qualify. Its +15 improvement came with larger errors at +30 and +60. Isolate eligibility in a separate experiment.

## Which boundaries explain the ranking?

| Four-lead Brier | V7 | Rate refit | Rate and refitted blend |
|---|---:|---:|---:|
| Any rain | 0.11539986 | 0.11526364 | 0.11526311 |
| Moderate or stronger | 0.09062013 | 0.09124939 | 0.09123386 |
| Heavy or stronger | 0.05400860 | 0.05415881 | 0.05415532 |
| Violent | 0.00136558 | 0.00136031 | 0.00136028 |

The refit improved rain occurrence and Now. The larger Moderate+ and Heavy+ errors outweighed those gains. There were only three Violent labels across the four leads, potentially from overlapping weather. This replay cannot establish Violent reliability.

## V7 error analysis

These figures use a fixed diagnostic rain threshold of 0.5. The production F1 cutoffs remain separate.

| Lead | Precision | Recall | F1 | Onset F1 | Cessation F1 | Missing prior window |
|---|---:|---:|---:|---:|---:|---:|
| Now | 0.901 | 0.514 | 0.655 | 0.372 | 0.566 | 22 |
| +15 | 0.814 | 0.672 | 0.736 | 0.508 | 0.543 | 0 |
| +30 | 0.838 | 0.561 | 0.672 | 0.415 | 0.490 | 0 |
| +60 | 0.729 | 0.285 | 0.410 | 0.255 | 0.458 | 0 |

The judge emits per-lead reliability bins and confusion counts for each submission. Missing prior observations affect only transition counts. The matched gauge and storms have informed previous model choices. Treat the ranking as retrospective. V7 predicts five-minute totals, so its intensity score depends on a training-only conversion. This conversion preserves the probability of rain exactly and cannot recover the original minute sequence.

## Evidence and reproduction

Use the matched rows in [Coast history](../coast-history/README.md) and the raw submissions from the controlled label study. For the original v7 scores, use the [pre-promotion scoring commands](https://github.com/y0natancohen/weather-radar/blob/b76c0bc2c8a9ce418315dd3be8f5e9f8f8894bcb/research/coast-benchmark/DECISIONS.md#build-and-score) in a clean checkout of that revision with the matched export reconstructed from history. The current builder verifies the quarter-weight reference. The history, model inputs and per-issue predictions remain outside Git. The v7 reference digest is `75ce036afaab2261f601c581d632c3bd7f8b4ee2aa85700660b1f3caee2db8c9`. Use the released v7 anchor distributions and the fixed lead matrices estimated from regional training examples only. The v8 submission uses its own five-class output. The four refit submissions use the original v7 inputs and the indicated changes.

To create the private v7 input in this checkout, set HISTORY to the canonical archive and PANEL to a new file outside Git. Pass PANEL to the historical commands above.

~~~sh
umask 077
PYTHONPATH=research/coast-benchmark:research uv run --locked python - "$HISTORY" "$PANEL" <<'PYTHON'
import sys
from pathlib import Path
import numpy as np
from coast_data import matched_rows

data = matched_rows(Path(sys.argv[1]))
with Path(sys.argv[2]).open("xb") as output:
    np.savez_compressed(output, **data)
PYTHON
~~~

The replay matched the original experiment's four individual RPS values and sixteen boundary Briers per model within 1e-14. Self-comparison returned HOLD. All five alternatives returned HOLD. Replaying the incumbent on 656 eligible issues exercised the F1 sweep separately. No threshold from that check was deployed.
