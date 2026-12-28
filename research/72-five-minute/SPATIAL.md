# Neural forecasts for nine intermediate leads

The two models in [spatial72.py](spatial72.py) predict the chance of measurable rain. Each trains one shared network for +5, +10, +20, +25, +35, +40, +45, +50 and +55. The experiment leaves all four published forecasts unchanged. The [main comparison](README.md) scores the models on the same issues as probability interpolation.

## Inputs

**Spatial context** uses 34 predictors from the issue-time radar. The lead in hours identifies the target. Five issue-time features describe the Now projection and the latest two local strengths. Three point features interpolate between the four original radar projections. The other 25 features interpolate between +15, +30 and +60. They hold the +15 features for earlier targets. These include neighborhood radar summaries, rank and combined Lucas–Kanade tracks and [Phase 63](../63-learned-radar/RAIN.md) patch features for coverage, intensity, past motion and disagreement between flows. We omit the trained tracker channel, whose fitting period overlaps early rain training. The network sees radar features before conversion to rain probability. This arm requires server-side inputs.

**Spatial flow** adds eight predictors. We take the same four input scans at −25, −20, −15 and −10 minutes. We estimate two [Lucas–Kanade](../62-radar-tracking/transport.py) velocity fields using the last three, one based on radar rank and one based on echo presence. At each five-minute step we trace the target cells back along both fields to the newest scan. For example, +5 needs three steps from the −10 scan. For each field we use the square root of coverage and rank at the gauge and their Gaussian averages on a 25 × 25 patch. The Gaussian width in pixels is (lead + 10) / 10. Both arms reuse the same input scans. Computing the additional trajectories requires no extra radar requests.

## Fitting and checks

The original panel has 11,658 issues. The 10,857 historical issues use the archived lag assumption. The 801 receipt issues use only revisions received by issue time. We pin the Phase 65 panel, Phase 63 patch bank and the ordered scan inputs by SHA-256. The largest absolute difference between rank summaries at +15, +30 and +60 and the frozen Phase 65 features on their original scale was 1.78 × 10⁻¹⁵. No observed gauge reading enters the feature matrix. During extraction pySTEPS reported singular covariance matrices in local outlier detection. Its standard behavior retains those motion vectors. We keep this behavior consistent with the original tracker.

The common split excludes seven boundary issues. All 5,460 training issues and their full +60 verification windows end before 2026 in Israel. The [regional assembly](REGIONAL.md) uses the shared centered five-minute labels. Seventy-three incomplete intermediate windows drop from training, leaving 49,067 pairs. They include 40,814 dry-to-dry, 2,808 onset, 2,894 clearing and 2,551 continuing wet transitions before sample weighting. Each pair has its original historical weight divided by nine. We fit the means, scales and models on these pairs alone.

We reuse the [Phase 65](../65-transitions/NEURAL.md) four-state cross-entropy objective, eight hidden tanh units, linear skip connection and L2 penalty of 3. Training uses L-BFGS-B with a convergence check. We sum onset and continuing rain probabilities and average three initializations with seeds 65, 165 and 265. Each spatial context network has 452 parameters. Each spatial flow network has 548. Neither model needs a current observed rain state at prediction time. The output includes in-sample rows for alignment only. Validation and test contain 2,721 and 3,470 issues respectively before lead-specific missing labels.

## Reproduction

Set PANEL65 to the original Phase 65 panel.npz, PATCH63 to the Phase 63 rain patches.npz and RADAR62 to the Phase 62 directory containing manifest.json and recent.gz. Build regional.npz using the [regional replay](REGIONAL.md). Keep the original scan files accessible at the manifest paths. Run from the repository root.

```sh
set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
D=.radar-week/72
R=research/72-five-minute
uv run --locked python "$R/test_spatial72.py"
uv run --locked python "$R/spatial72.py" "$PANEL65" "$D/trajectories.npz" --extract "$RADAR62"
uv run --locked python "$R/spatial72.py" "$PANEL65" "$D/trajectories.npz" --fit "$PATCH63" "$D/regional.npz" "$D/spatial.npz"
```

The local run produced a SHA-256 digest of `c4b1993fcf6d58024cec281986426b025b60a82a975488f564f3e66d70ea341e` for the uncompressed NumPy motion array in C order. Reuse the trajectory archive only with the same extraction code, scan inputs and panel. It stores issue minutes, the scan fingerprint and an array indexed by issue, five-minute lead, flow and feature. The prediction archive stores UTC issue seconds and one matrix for each arm, with columns in the order above.
