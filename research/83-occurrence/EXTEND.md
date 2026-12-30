# Does the motion input need a five-minute timing offset?

[Offline extractor](extend.py) · [Network and training](../72-five-minute/SPATIAL.md) · [Serving implementation](../../serving/timeline_motion.py)

A +55 auxiliary forecast could help the +60 anchor for two reasons. Its earlier projection might compensate for timing error, or the network could provide useful evidence even at the exact target. To distinguish them, hold the issue, scans, fit, fusion weight, conditional shares and decision policy fixed. Compare the raw network estimate at +55 with the same network queried at +60, both evaluated against **+60** observations. Compare each with the released hour forecast. A comparable gain from the exact-time query would weaken the claim that an earlier target is necessary. An advantage for +55 would leave timing and extrapolation uncertainty entangled.

The [released fit](../../serving/timeline_motion.json) has SHA-256 `925fd117d823f4856873838d7cb4e63abd031234856ca0f055cc21fe4248cf3e`. Phase 72 fitted a shared three-seed transition network on 49,067 complete pairs from 5,460 training issues at +5, +10, +20, +25, +35, +40, +45, +50 and +55. It used 42 inputs per pair. The +15 and +30 queries interpolate within the range of training leads. **+60 extrapolates beyond its largest fitted lead.** All three exact anchor queries are experimental. No fitting occurs here.

## Input timing and controls

The extractor inherits the [Phase 82 input checks](EXPERTS.md). For each issue it uses the same four radar scans ending ten minutes earlier and the same Coast pixel. No verification reading or future scan enters the network. Rank and echo-mask velocity fields propagate the last scan for 5, 8, 13 and 14 five-minute steps. Their physical prediction times are +15, +30, +55 and +60 respectively. The local, temporary change to the lead list ends when each worker exits the prediction call.

| Feature indices | Source |
|---|---|
| 0 | Lead in hours |
| 1–5 | Now projection and two recent local radar ranks |
| 6–8 | Point projection at the requested time |
| 9–33 | Neighborhood summary, rank and combined-flow trackers, and spatial patch features |
| 34–41 | Point and Gaussian neighborhood coverage and rank for each of two pure trajectories |

The +55 point and context use the usual interpolation between +30 and +60. At each exact anchor the interpolation reaches the corresponding endpoint. Changing the lead updates its numerical value, point and patch context, trajectory horizon and Gaussian width together. This test cannot isolate any single channel or identify a physical timing error. Selection followed inspection of both roles, including the +55 result.

The extractor checks that the archived motion output and linear interpolation reproduce the +55 direct probability. It repeats the +55 query alongside the new times and requires exact equality to the raw network value. A separate pass through the network using the captured inputs must match within 1e−13.

On all 1,217 issues the raw +55 comparison was exact. Reapplying the network to the captured anchor inputs reproduced all 3,651 probabilities exactly on this machine. The first 19 non-lead channels at +15 and +60 agreed with the corresponding inputs of the independent regional transition path within 1e−14. At +55, channels 6–33 agreed with one sixth of +30 plus five sixths of +60 within 1e−13.

## Reproduce privately

Use the same private `Q`, `HISTORY` and `O` as [the expert replay](EXPERTS.md). Provide a fresh output path.

```sh
umask 077
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
uv run --locked --offline python research/83-occurrence/extend.py \
  "$Q" "$HISTORY" "$O/experts.npz" "$O/extend.npz"
```

The private archive preserves all 1,217 issue keys in order. `p` contains three raw network wet probabilities at +15, +30 and +60. `p55` is the existing raw comparison. `inputs` has shape (1217, 4, 42) and uses `leads` ordered +15, +30, +55 and +60. These estimates precede the timeline's 50/50 mixture. They do not replace the served product.
