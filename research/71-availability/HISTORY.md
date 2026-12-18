# What older scans would change at Coast

**Keep strict v6.** On 39 identical future targets, advancing an older quartet lost to the last feasible regional forecast. It missed two wet windows that the prior forecast caught. On the subset where exact inputs arrived within two minutes, advancing the older quartet improved +15 but lost at Now, +30 and +60. Neither comparison establishes a delivery gain.

## Reproduction and eligibility

The [Phase 67](../67-latency/README.md) rerun at v5 commit `e9b3761069fb151f0772e01d15ffe8b35ead5dbb` rebuilt 1,305 projection jobs and reproduced [results.json](../67-latency/results.json) byte for byte (SHA-256 prefix `6a90613f6457`). This baseline uses Phase 64 at all three future leads. Its prior +30 beat the adjusted +15, .126242 to .135880. Use that checkout for the historical run because v6 changed tracker arithmetic.

The [v6 replay](history.py) uses the same hash-checked ledger and Coast schedule. At `441f2ed`, all 276 strict rows at each future lead matched the frozen Phase 69/70 regional probabilities to 1e−10 with zero threshold flips. We held model weights, tracking and inclusive cutoffs fixed. We fitted nothing. The cutoffs and matched weights have seen some of this evidence. Treat these as retrospective diagnostics. We used the 566 later issues from December 15 06:00 UTC on the December 12–17 Coast calendar, before #57. This calendar selects issues with archived station forecasts. It cannot estimate station availability, transfer beyond Coast or the direct grid's publication rate.

| Selection rule | Eligible issues | Added to strict | Still missing |
|---|---:|---:|---:|
| Exact scans received by issue T | 276 | 0 | 290 |
| Also admit exact scans by T + 120 seconds on strict misses | 340 | 64 | 226 |
| Instead allow 15–25 minute ages at T | 537 | 261 | 29 |

The later exact rule measures sensitivity to the decision clock. It makes no new requests. The archive lacks the direct cache history needed to simulate extra retries. We cannot attribute any of the 64 to a retry policy. The two extensions overlap on 60 issues. Each choice takes the latest revision by its cutoff and breaks receipt ties by ledger order. We freeze successful strict choices. Of the additional older quartets, 171 ended 15 minutes before T, 69 ended 20 minutes before T and 21 ended 25 minutes before T. All use consecutive five-minute scans. We add one to three steps to growth, both flow trackers and dual-flow inputs inside the v6 grid calculation. Only point probabilities enter scoring. No synthetic grid leaves the experiment.

## Identical targets

For each older-quartet case we found the latest strict slot aged 5–25 minutes using receipts available at that earlier slot. We found 235 such slots, 41 aged exactly 15 minutes. Only these 41 can share a target with a new forecast. This assumes immediate publication. The replay predates v6 and has no corresponding v6 delivery records. A 15-minute-old fused cell would already have expired. Regional forecasts at that age are delayed with alerts suppressed. Threshold counts below describe classification only.

The second comparison uses the 60 issues eligible for both extensions. Over the three future grid leads the equal-lead Brier mean rose from .094935 to .098544. Lower is better. The table gives advanced minus comparator differences. Each pair uses the same verification target and the [centered five-minute label](../rain_target.py). Each missing minute excludes its entire window.

| Comparator → advanced | Complete / wet | Comparator Brier | Advanced Brier | Paired 95% interval | Omit each storm |
|---|---:|---:|---:|---:|---:|
| Prior +15 → Now | 40 / 9 | .119810 | .116416 | −.003993 to .000006 | −.003879, .000005 |
| Prior +30 → +15 | 39 / 10 | .117554 | .119442 | −.000007 to .002232 | .002166, −.000007 |
| Later exact Now → Now | 58 / 12 | .030819 | .050137 | 0 to .028009 | .026055, .000002 |
| Later exact +15 → +15 | 58 / 10 | .060596 | .045762 | −.021502 to −.000000017 | −.020002, −.000017 |
| Later exact +30 → +30 | 58 / 11 | .101640 | .117245 | −.001673 to .023254 | .021632, −.001394 |
| Later exact +60 → +60 | 57 / 13 | .122569 | .132624 | −.000029 to .014340 | .013657, −.000026 |

We reused [Phase 62 clusters and bootstrap](../62-radar-tracking/transfer.py) with 5,000 draws. Rain tips separated by more than six hours or missing measurements start new groups. Distant dry windows group by UTC date. Only two storm groups contribute to each contrast. The +15 comparison against prior reverses after one omission. On five continuations the loss grew from .19211 to .32329, on five onsets from .17669 to .20352. On four clearances it fell from .26946 to .18009. False positives fell from eight to five. These results give little support for changing the age contract or reconstructing missing scans.

## Coverage and quality by product

These are different populations. Compare each extension on matched targets above. The station calculation holds the archived same-issue [motion expert](../coast-transfer/candidate.py) fixed and uses v6's private Phase 64 +30 and neural +60 in the blends. Its underlying direct receipt times are [incomplete](../location/CALIBRATION.md). Treat the matched rows as a conditional sensitivity only. They cannot establish timely station inputs and do not enter the regional decision. On the two extensions' overlapping rows, matched Brier stayed .056398 at +15 and worsened .108319 → .113516 at +30 and .123923 → .126359 at +60. Now always uses the grid.

Bias is mean wet probability minus wet frequency. The JSON output includes confusion counts and wet, dry, onset, continuing, clearing and persistently dry Brier by cohort. Transition slices compare complete centered Now and target windows. Neither gauge window enters the grid.

| Cohort | Product | Lead | Complete / wet | Brier | Bias | Precision | Recall | F1 | Misses / false positives |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Strict | Grid | Now | 275 / 47 | 0.067295 | -0.020 | 0.661 | 0.830 | 0.736 | 8 / 20 |
| Strict | Grid | +15 | 273 / 44 | 0.056568 | 0.002 | 0.655 | 0.818 | 0.727 | 8 / 19 |
| Strict | Grid | +30 | 272 / 44 | 0.064034 | 0.006 | 0.568 | 0.955 | 0.712 | 2 / 32 |
| Strict | Grid | +60 | 268 / 38 | 0.096581 | 0.055 | 0.330 | 0.947 | 0.490 | 2 / 73 |
| Strict | Matched | +15 | 273 / 44 | 0.051735 | 0.056 | 0.804 | 0.932 | 0.863 | 3 / 10 |
| Strict | Matched | +30 | 272 / 44 | 0.064627 | 0.045 | 0.677 | 0.955 | 0.792 | 2 / 20 |
| Strict | Matched | +60 | 268 / 38 | 0.097915 | 0.073 | 0.439 | 0.763 | 0.558 | 9 / 37 |
| Later exact | Grid | Now | 62 / 14 | 0.044268 | -0.057 | 1.000 | 0.929 | 0.963 | 1 / 0 |
| Later exact | Grid | +15 | 62 / 11 | 0.056874 | -0.010 | 0.727 | 0.727 | 0.727 | 3 / 3 |
| Later exact | Grid | +30 | 62 / 11 | 0.096599 | -0.002 | 0.435 | 0.909 | 0.588 | 1 / 13 |
| Later exact | Grid | +60 | 61 / 14 | 0.134265 | -0.021 | 0.452 | 1.000 | 0.622 | 0 / 17 |
| Later exact | Matched | +15 | 62 / 11 | 0.053321 | 0.050 | 0.714 | 0.909 | 0.800 | 1 / 4 |
| Later exact | Matched | +30 | 62 / 11 | 0.103843 | 0.050 | 0.471 | 0.727 | 0.571 | 3 / 9 |
| Later exact | Matched | +60 | 61 / 14 | 0.131835 | 0.003 | 0.538 | 0.500 | 0.519 | 7 / 6 |
| Advanced | Grid | Now | 257 / 53 | 0.072762 | -0.040 | 0.723 | 0.887 | 0.797 | 6 / 18 |
| Advanced | Grid | +15 | 256 / 55 | 0.083572 | 0.004 | 0.662 | 0.891 | 0.760 | 6 / 25 |
| Advanced | Grid | +30 | 254 / 51 | 0.099384 | 0.022 | 0.500 | 0.922 | 0.648 | 4 / 47 |
| Advanced | Grid | +60 | 252 / 51 | 0.137327 | 0.041 | 0.383 | 0.961 | 0.547 | 2 / 79 |
| Advanced | Matched | +15 | 256 / 55 | 0.075261 | 0.044 | 0.721 | 0.800 | 0.759 | 11 / 17 |
| Advanced | Matched | +30 | 254 / 51 | 0.089614 | 0.053 | 0.608 | 0.882 | 0.720 | 6 / 29 |
| Advanced | Matched | +60 | 252 / 51 | 0.115282 | 0.051 | 0.521 | 0.725 | 0.607 | 14 / 34 |

## Run offline

Follow [Phase 67's commands](../67-latency/README.md#data-and-reproduction) at the pinned v5 checkout and compare its output with the tracked results. Then use this checkout and the same private ledger. Keep output outside Git.

```sh
set -eo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
uv run --locked python -m unittest discover -s research/71-availability
uv run --locked python research/71-availability/history.py "$LEDGER" "$OUT/v6.json"
```

The offline v6 command used three workers on the development Mac. It took 147.12 seconds wall time, 427.37 seconds user CPU and 3.49 seconds system CPU. The local time utility reported 487,047,168 bytes maximum RSS. Aggregate JSON SHA-256 began `d5516b5562a3`. These numbers describe the entire local batch. They do not establish a Jetson deadline or a public delivery time.
