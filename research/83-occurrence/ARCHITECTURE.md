# How a radar image becomes a rain signal

Audited on `6370e2545fb6849186d212405348cfba4b2b93fd`. The only change since `2c2250d` was in the research TODO. [Configuration](../../serving/champion.json) selects one `quarter82_spatial` forecast, implemented by `station_grid_quarter`. The regional and station calculations below are inputs to that forecast. The [thresholds](../../serving/thresholds.json) apply after probability estimation.

**Three questions have different answers.** How much wet probability did the predictor assign? Did that probability meet the inclusive cutoff for this cell and lead? Could the browser display that signal at the time of viewing? The matched benchmark measures the first two. A clock intervention below shows why a positive API decision can disappear from view.

## Forecast at one five-minute issue

```mermaid
flowchart TD
    A["IMS radar at −25, −20, −15 and −10 min"] --> B["Echo mask, rank, motion, growth, neighborhoods"]
    A --> C["Phase 43 growth and gauge specialists"]
    D["Coast minute history through −20"] --> C
    E["Radar sectors and five-station weather through −30 for gauges"] --> F["Phase 47 residual and Phase 49 role blend"]
    C -->|"active leads"| F
    F --> G["Phase 51 auxiliary correction"]
    H["Receipt archive as of issue"] -->|"weather"| G
    H -->|"newest eligible radar quartet"| I["Motion correction"]
    G --> I
    C -->|"quiet leads bypass 47, 49 and 51"| I
    B --> J["Regional Now and +15, +30, +60 plus private Phase 64 +30"]
    J --> K["Final anchors at each cell"]
    I -->|"same issue and Coast pixel only"| K
    B --> L["Nine radar motion estimates"]
    K --> M["Peak-rate shares, with matched +15 and +30 overrides"]
    K --> N["Linear wet interpolation"]
    L --> O["50/50 intermediate wet probability"]
    N --> O
    M --> P["One immutable issue"]
    O --> P
    P --> Q["Cell lookup and five-class masses, direct wet cutoff"]
    Q --> R["Rolling browser rows, freshness and expiry"]
```

Here `S` is the station forecast **after** the motion correction. `B` is the original Phase 64 grid. `N` is the joint neural transition model. `G` is the current grid. The [predictor](../../serving/predictor.py) and [grid assembly](../../serving/regional.py) implement the following rules.

| Lead | Regional cell or unmatched Coast | Matched Coast | Grid cutoff | Matched cutoff |
|---|---|---|---:|---:|
| Now | Spatially smoothed Phase 59 | Same | 0.11306379352728507 | 0.11306379352728507 |
| +15 | 0.25 B + 0.75 N | S | 0.3010741730082093 | 0.5522745219188876 |
| +30 | Conditional gate, onset and continuation | (1−w) S + w B, w = 0.43068643150024627 | 0.15644919597714851 | 0.45215309234592216 |
| +60 | N | 1 − [(1−w)(1−S) + w(1−N)], w = 0.28895068330204615 | 0.16328606096086296 | 0.39052715096511903 |
| Other multiples of five | Half linear interpolation of G and half radar motion | Same rule with final matched endpoints | Per lead | Per lead |

Two easy ways to change an archived call by mistake are using the current grid +30 instead of the private `station_radar_30`, and changing the floating-point reduction at +60. Readers compare direct wet probability with the cutoff before display rounding. The +60 complement form above is the actual operation order. The matched +15 station forecast already contains radar.

**There is a hard limit on a regional-only fix.** At fixed station value and weight, even regional certainty cannot reach cutoff `t` when `S < (t−w)/(1−w)`. This floor is 3.77% at +30 and 14.29% at +60. At +60 a station probability of 10% yields at most 36.01% after blending. Conversely if regional probability is zero, station probability must reach 54.92% at +60 and 79.42% at +30. These are arithmetic constraints, independent of forecast skill. The [Phase 66](../66-coast-transfer/README.md) and [Phase 70](../70-dual-hour/README.md) weights minimize constrained squared error on the 561 Benchmark rows. They optimize average binary accuracy over that sample. Heavy cases have no extra weight.

For each original Heavy+ miss, solve `R_required = [t−(1−w)S]/w` using [the checked station replay](experts.py). Values above one remain in the distribution as infeasible requirements. Both experts face the **same matched cutoff** here so the comparison isolates the mixture. The regional product normally has a different threshold.

| Issue role | Lead | Original misses | Both experts below matched cutoff | Regional certainty still misses | Median required regional probability |
|---|---:|---:|---:|---:|---:|
| Benchmark | +30 | 12 | 11 | 0 | 71.03% |
| Benchmark | +60 | 25 | 21 | 3 | 67.56% |
| Cutoff fit | +30 | 4 | 4 | 0 | 90.59% |
| Cutoff fit | +60 | 5 | 4 | 2 | 89.97% |

When both experts fall short, even a hypothetical perfect choice of convex weight between these two predictions misses. At +60 this leaves at most four Benchmark and one Cutoff fit miss recoverable by reweighting alone. Those ceilings ignore false alarms and newly lost hits. The feasibility calculation does not propose an issue-time rule.

## What inputs can reach the predictor?

| Feed | Clock and content | Eligibility, gaps and revisions |
|---|---|---|
| Grid and station radar core | Four five-minute IMS palette PNGs spanning 15 minutes. The newest precedes issue by 10 minutes. The grid projects 10, 25, 40 and 70 minutes. | The [grid cron](../../serving/mobile.cron) and [Coast cron](../../serving/coast-client.cron) run direct core acquisition with a shared download cache. A valid direct download can finish after the nominal issue. The scheduled station job adds `--auxiliary-cache`. Its alternative `--source-cache` mode would constrain core receipts as well. |
| Coast minute gauge | [Minute reader](../38-forward/live_gauge.py) interprets IMS winter wall time as fixed UTC+02 even under a summer suffix. It accepts nonnegative finite 0.1 mm ticks. The 60 minutes from −79 through −20 supply recent 15-minute and hour sums and age of last rain. | A single missing minute invalidates that hour. The vector becomes [0,0,0,1], with an explicit missing flag that opens the correction gate. Complete dry history uses age 61 and flag zero. Invalid values and contradictory duplicates fail. |
| Station network | [Live client](../49-coast-combinations/live_client.py), [features](../47-gauge-fusion/features47.py). Coast and Kfar at five-minute cadence, Bet Dagan, Ashdod and Hadera at ten. End by −30. Native, 30, 60 and 120 minute rates, log-transformed. Pooled peer means weighted by (distance in km + 2) to power −1.5, nearest, peak and western summaries. Surface humidity, wind speed and direction components, pressure and tendency, temperature when available. | The latest complete history must be less than one reporting interval old relative to the cutoff. Long Coast windows can use coarse rain when minute aggregates are incomplete. Kfar needs a reading exactly at −30. Named subsets can be empty. In the [historical 1,112-packet audit](../coast-transfer/FLOW.md), 1,070 lacked that Kfar subset. That count describes a different population. |
| Station radar features | [Patch extractor](../47-gauge-fusion/radar_panel.py) uses −10 and −20. Coverage at 3×3, 9×9 and 25×25, seven displaced sectors, local and western rank and three ten-minute coverage changes. | These sectors are fixed relative to Coast. Additional Phase 47 training fields for airport, IR, sounding and GFS stay empty in the direct core. The next correction handles the live weather feed separately. |
| Auxiliary archive | [Phase 50 features](../50-live-inputs/auxiliary.py) take revisions received by issue. Airport reports aged 20–120 min supply humidity, visibility, wind and rain. IR uses a half-hour boundary at least 30 minutes old and its predecessor. Upper air uses 850 hPa humidity and wind from 210–1,320 minutes earlier. Previous-day GFS uses the target UTC hour rounded down, onshore and offshore precipitation, humidity, wind, CAPE and low cloud. | Numerical values and presence flags are separate. The [Phase 51 fit](../51-coast-aux-replay/fit.json) gives zero coefficients to IR, sounding and both low-cloud fields including availability. Airport and GFS matter. [Live METAR ingestion](../../serving/optional_sources.py) stores observed CAVOK separately and leaves rain unknown when weather code is absent. Phase 51 reads the rain field. The [historical snapshot](../coast-benchmark/README.md) accepts observed CAVOK for dry coding. Revisions and feature vintages can differ. |
| Motion correction radar | [Production selector](../coast-transfer/production.py) separately requests the newest complete quartet received by issue, ending 10, 15, 20 or 25 minutes earlier. Add the extra steps to hit the same target. | Without a timely quartet, retain Phase 51 and record the gap. With no auxiliary database at all, the explicit Phase 49 fallback packet counts as missing for fusion. No station-only publication can replace a missing grid. |

[Collector](../../serving/collect_sources.py) and [source store](../../serving/source_store.py) handle provider cooldowns, rate limits, revision history and per-scan caching. A negative cache entry concerns one scan. [Grid refresh](../../serving/grid.py) can inspect earlier slots after failure. The champion compiler still enforces the five-minute issue deadline and strictly increasing snapshots. A late input can remove an issue from coverage without changing any probability on the matched schedule.

### Spatial coordinates and transport

[Image decoding](../models.py) requires the 940×940 indexed product with transparent zero. It rejects unsupported formats and opaque grayscale overlays. The central 328×328 crop yields binary echo presence and nearest legend rank 1–16, with zero for no echo. These are display ranks, with no direct surface rain-rate measurement. [Geometry](../../serving/geometry.py), [training pixel lookup](../../evaluate.py), the private reader and Worker use longitude and Mercator latitude. The configured gauge falls in pixel (461,463). Inverting the overlay at that pixel's center gives about 151 m east and 202 m north of the gauge, with dimensions about 611×601 m using 111.2 km per degree and the local longitude cosine. That is ordinary within-pixel quantization. Coordinate agreement cannot check beam height, physical co-registration or wind drift between the beam and ground. The guest city default is a different pixel. Station fusion applies to one of the 62×62 cells.

[Phase 05](../05-sequence/features.py) and the [flow helper](../round2_variants.py) construct a dense Lucas–Kanade field from the latest three masks, clipping each component to ±10 pixels per five minutes. They trace a backward path with bilinear sampling under one fixed field. A second estimate from the first three masks predicts the newest mask. The smoothed residual measures what changed. The combined coverage uses a Gaussian with width 2 pixels at Now and 4 at future anchors. Its residual coefficient is `0.5 × 2^(-(step−1)/3)` at the three future anchors, about 0.198, 0.099 and **0.025** respectively. Coverage is clipped to [0,1]. Rank and persistence also follow the path. Persistence here transports the preceding mask one extra step. The grid uses zero primary projection fields when both latest masks are empty.

The [Phase 62 tracker](../62-radar-tracking/transport.py) separately transports masks and normalized ranks with two fields. Its pure, combined and neural-derived summaries are continuous. Clock and support matter at long leads. The Phase 05 remap assumes zero outside the crop, while Phase 62 sampling replicates edges. The earliest to latest scan history is 15 minutes long against a +60 extrapolation of 70 minutes. All current paths compress evolution heavily. Whether a specific cell developed after issue requires separate evidence.

## Fitted components and their training populations

The station stack carries several historical labels and sampling rules. Neural radar coverage and gauge wet probability have different targets. The model artifacts check those contracts separately.

| Component and implementation | Estimate and fit | Training and selection |
|---|---|---|
| [Phase 43 reference](../49-coast-combinations/extra_reference.py) | Two per-lead five-class softmax fits. Average nonlinear projected growth with a growth, live coverage, 5×5 maximum, gauge and interaction model. Standardized inputs, RPS loss with 0.001 ridge on slopes. Collapse to 1−dry. | [Ten-minute maximum](../43-peak/RESULTS.md) from −4 through +5. [Phase 42 procedure](../42-centered/PROTOCOL.md) uses available archive rows through 2025 at equal weight, February 2026 active-weather selection, November 23–December 6 retrospective confirmation. The archive inherits sampling from earlier exact-minute work. |
| [Phase 47 correction](../../serving/coast_binary.py) | If any reference radar feature is positive, delayed hour wet or hour missing, correct the reference log odds. Use 63 fields, their missing flags, clipped probability logit and lead. Standardize and clamp at ±8. Missing standardized values contribute zero. [Full weight, ridge 1](../47-gauge-fusion/correction.py). | [24,057 active earlier-only predictions](../47-gauge-fusion/RESULTS.md) on 2025 blocks in January–March and November–December. Binary ten-minute gauge label. February selected shrinkage and strength. |
| [Phase 49 role blend](../../serving/coast_blend.py) | On active leads, compute eight role means minus Phase 47. Add lead indicators and clipped anchor logit. Standardize predictors, clip signed log-odds adjustment to ±1. Inactive leads bypass both corrections. | [2025 component training and February combination](../49-coast-combinations/PROTOCOL.md). Four weekly folds with 24-hour buffers. Signed residual uses equal-lead log loss plus 0.05 squared-coefficient penalty. Refit on February. [Promotion](../49-coast-combinations/RESULTS.md) used a retrospective pooled Brier aggregation after seeing results. |
| [Phase 51 weather correction](../51-coast-aux-replay/challenger.py) | Active leads use the full logistic residual with intercept, baseline logit divided by four, bounded meteorology and presence flags. Fit per lead, summed log loss with ridge 8. Holding weather fixed, effective slopes on the clipped input logit are 0.980, 0.915 and 0.894. This term can compress extremes. The other terms can raise or lower a forecast. | [2,897 active March 7–31, 2026 pairs](../51-coast-aux-replay/README.md), ten-minute wet labels. Half strength was primary, full strength secondary. Selected after historical comparisons. |
| [Station motion](../coast-transfer/coast_spatial.py) | On a 25×25 patch compute center C and kernel mean A of radar wet probability. Gaussian covariance in pixels is σ²I + vvᵀ/4 for five-minute velocity v. σ = (lead+10)/10, giving 2.5, 4 and 7. At +15 use 0.75 Phase 51 + 0.25 A. At +30/+60 add A−C to the Phase 51 log odds, with absorbing 0 and 1. | No new classifier fit. At +15 use [Phase 58 projected and Now fields](../58-future/README.md). At +30/+60 apply [Phase 57 Now](../57-now/README.md) to future projections. Both use pre-2026 centered five-minute softmax fits. The [hybrid choice](../coast-transfer/EXTENSIONS.md) used Benchmark. It reduced total Brier while raising wet error in every one of four groups. |
| [Now](../../serving/nowcast.py) | Phase 59 five-class softmax on square-root projected coverage, projected rank, persistence and square roots of the two latest unprojected 3×3 mean ranks. Smooth wet probability alone on a 25×25 Gaussian of σ=1 with reflected boundaries. | [5,464 pre-2026 examples plus 2,721 January–June validation examples](../59-local/README.md) in the final refit. Weighted log likelihood, L2 0.25 selected by validation binary log loss. |
| [Phase 63 echo network](../63-learned-radar/learned.py) | A per-pixel network consumes 15 byte-quantized summaries of mask and rank flow, multiscale blurs, previous echo, unshifted coverage and path disagreement, plus three lead indicators. ReLU widths 24 and 12, sigmoid output. The rain model sees the continuous result. | [Radar-only training](../63-learned-radar/README.md) used 5,613 development issues in 2025, every 20 min, 96 random pixels per lead, 1,580,640 available pixel labels, 45,389 positives. Cross entropy for 16 epochs. January–February 2026 selection used spatial FSS. |
| [Phase 64 grid B](../../serving/regional.py) | Per-lead five-class softmax. Target and Now triplets of square-root coverage, rank and persistence. At +30 add local ranks and combined tracker point and area coverage and rank. At +60 add local ranks, motion-weighted area triplet and dual coverage with rank-flow rank. B supplies regional wet shares at all future anchors. | [Weighted multinomial log loss](../57-now/fit.py), unit ridge on slopes. [Training masks](../coast-history/README.md) contain 5,460 / 5,456 / 5,456 pre-2026 cases. Earlier than April 2, 2025 UTC, rank transport replaces learned coverage during fitting. January–June validation, subsequent historical and receipt comparisons. |
| [Joint transition N](../../serving/transitions.py) | One shared network at +15 and +60. 24 inputs include lead indicators, Now triplet, latest two local ranks, target and area triplets, eight rank and combined transport summaries and dual coverage at point and area. Weighted standardization, scale floor 0.2, clip ±6. Eight tanh units and linear skip. Average onset plus continuation across three seeds. | [Phase 65 training](../65-transitions/neural.py) uses four complete gauge windows, intersection of the three lead masks from April 2, 2025 UTC through 2025. Four-state cross entropy, issue weight divided by three, L2 3, seeds 65/165/265. The [neural hour](../70-dual-hour/README.md) emerged after inspection. |
| [Conditional +30](../65-transitions/transitions.py) | Three weighted logistic fits with C=0.5 and 12 Phase 64 nonconstant inputs. Estimate current rain gate g, onset a and continuation b. Return (1−g)a + gb. No observed current gauge label enters inference. | Pre-2026 +30 mask, complete Now and future. Gate uses all eligible rows, onset and continuation use observed dry or wet Now subsets respectively. [Phase 69](../69-regional-release/README.md) adopted this for the grid. The matched station path still uses B. |
| [Intermediate motion](../../serving/timeline_motion.py) | 42 features. Lead in hours, Now and local fields, interpolated point, area, tracker and patch summaries plus eight rank and mask trajectory features at the requested lead. For +5/+10 the area, tracker and patch context stays at +15. Same four-state model family with three seeds. | [Phase 72](../72-five-minute/SPATIAL.md) used 5,460 pre-2026 issues and 49,067 complete pairs, original weight divided by nine. Validation on 2,721 issues. [Phase 74](../74-timeline/README.md) fixed the equal blend after retrospective comparisons. |

Regional historical design weights are 1 or 30, with regular scans at unit weight. Recent receipt rows use unit weight. The archived regional and matched sets share 814 issues. Pooling their rows would double count evidence. [Panel construction](../coast-history/README.md) preserves both memberships.

**Class balance at +60.** On the [regional rows](../coast-benchmark/coast_data.py) in Coast history, applying `training(panel, "nn_dual")` yields 4,502 joint training issues. The +60 states count 3,880 dry-to-dry, 231 onset, 251 clearance and 140 continuing. That gives 371 wet targets (8.24% raw and 3.87% at design weights). Applying the same mask to `features(x, tracks, "nn_dual")`, flattening the three leads and weighting each by one third of its issue weight exactly reproduced all 24 means and scales in [transitions.json](../../serving/transitions.json). The older Phase 64 +60 fit includes 575 wet labels among 5,456 examples (10.54% raw and 2.87% weighted). Training weights recover the sampling design. Changing those weights also changes the frequency the model sees, so any such experiment needs a separate calibration check.

### Inside the station combination

The [exported model](../49-coast-combinations/coast-blend.json.gz) contains 23 expert outputs. Twenty use 80-tree ensembles, including repeated fits evaluated under different input masks. Three average two 32-unit neural networks each. [Group membership](../49-coast-combinations/blends.py) and [fitting code](../49-coast-combinations/experts.py) give the following decomposition.

| Role | Expert outputs |
|---|---|
| Radar | Radar alone |
| Network | Radar with local, neighboring, both, masked both, masked both with local hidden |
| Strict transfer | Coast excluded during fitting, radar alone, all full, all masked |
| Location | Relative radar fits with Coast or Kfar labels |
| Donor | Kfar exposed alone or all gauges hidden |
| All inputs | Full and masked fits, each with and without local inputs |
| Distillation | Matched hard and teacher labels plus hard labels on all eligible 2025 data |
| Auxiliary targets | Matched gauge labels, gauge plus future radar labels and unrestricted gauge labels |

[Ordinary tree fits](../47-gauge-fusion/experiment.py) sample up to 120,000 eligible rows without replacement at natural class frequency. [Masked training](../47-gauge-fusion/features47.py) hides local observations 35% of the time and randomly hides a station subset in another 20% of cases. [Distillation](../48-source-roles/e07.py) uses chronological teacher predictions. [Future echoes](../48-source-roles/e08.py) serve as training targets only. The station and regional errors can be correlated because both use the same radar product. None of these models receives an oracle choice of which expert to trust at issue.

## Label and sample audit

[The official verifier](../rain_target.py) requires all five nonnegative minute-ending depths. All five positions belong to at least one three-minute subwindow. A positive total therefore implies a positive maximum three-minute mean, and conversely. The old `observed` implementation rounds accumulated depth to tenths of a millimeter. Its binary equivalence holds on this gauge's 0.1 mm increments and could break for much smaller positive amounts from another instrument. A single tick gives a minimum positive peak rate of 2 mm/h. The exact Moderate, Heavy and Violent boundaries correspond to 0.125, 0.5 and 2.5 mm in the strongest three minutes. The verifier resolves decimal ties without moving those cuts. A single 0.2 mm minute crosses the burst diagnostic's minute threshold but alone gives only 4 mm/h under peak-three.

The [Phase 43 maximum](../43-peak/ground_truth.py) and [Phase 47–49](../49-coast-combinations/panels.py) and [Phase 51](../51-coast-aux-replay/replay.py) wet labels instead cover **ten minute endings, −4 through +5**. This older target remains embedded in the station expert. The five-minute regional fits, blend weights and decision labels have narrower support. The ten-minute target rewards predictions of adjacent rain and needs five more observations. It cannot directly turn a complete Heavy+ target into a dry training example. The effect of retraining that stack on the narrower outcome remains unmeasured.

The old five-minute accumulation and peak-three binary decisions agree on **15,821 of 15,821** verified issue–lead pairs. Requiring the ten-minute historical window changes the following paired counts. This check uses only readings recoverable from the same panel's tick arrays. Extending +60 by three minutes can exhaust that support. The check leaves the official schedule intact.

| Issue role | Lead | Complete ten-minute pairs | Five-minute wet among those | Ten-minute wet | Additional wet under old label |
|---|---:|---:|---:|---:|---:|
| Benchmark | +15 | 561 | 137 | 166 | 29 |
| Benchmark | +30 | 561 | 148 | 178 | 30 |
| Benchmark | +60 | 539 | 151 | 184 | 33 |
| Cutoff fit | +15 | 656 | 58 | 72 | 14 |
| Cutoff fit | +30 | 656 | 62 | 81 | 19 |
| Cutoff fit | +60 | 651 | 47 | 66 | 19 |

The [original full-input train split](../coast-benchmark/README.md) had 144 wet forecasts in 3,999 future pairs. Benchmark has 436 in 1,683. The cutoff fit has 168 in 1,968. These are roughly 3.6%, 25.9% and 8.5% on distinct mixtures of issue dates and data availability. The full-input train split is separate from the individual components' training splits above. Sparse support, weather selection, source completeness and season may all shift calibration.

### Reproduce the label audit

From the checkout root set `HISTORY` to the Coast `history.npz` path. These checks use the existing verifier and the builder's pinned digest.

```sh
PYTHONPATH=research/coast-benchmark:research uv run --locked python - "$HISTORY" <<'PY'
import sys
from pathlib import Path
import numpy as np
from coast_data import open_history, reconstruct
from rain_target import observed, rate_observed

path = Path(sys.argv[1])
with open_history(path) as bank:
    data = reconstruct(bank, "matched")
    for split in (1, 2):
        use = data["split"] == split
        issues = data["issue"][use]
        gauge = {}
        for t, row in zip(issues, data["ticks"][use], strict=True):
            for i, tick in enumerate(row, -2):
                depth = float(tick) / 10
                assert depth >= 0 and gauge.setdefault(t + 60*i, depth) == depth
        for h in range(0, 61, 5):
            paired = []
            for t in issues + 60*h:
                old = observed(gauge, t, unit=60)
                new = rate_observed(gauge, t, unit=60)
                assert (old > 0) == (new > 0)
                keys = [t + 60*i for i in range(-4, 6)]
                if all(k in gauge for k in keys):
                    ten = any(gauge[k] > 0 for k in keys)
                    assert ten or new == 0
                    paired.append((new > 0, ten))
            if h in (15, 30, 60):
                print(split, h, len(paired), np.sum(paired, axis=0))
PY
```

## Distribution, decision and delivery

1. **Estimate probability.** At matched +30 and +60, the parent predictor mixes class masses before conditioning. For old station shares `s` and regional shares `r`, the wet-category mass vector is `(1−w) S s + w R r`. Divide by its total when positive. At zero total the parent keeps station shares. [Station shares](../../serving/calibration.py) originate in [wet-center fitting](../76-station-calibration/README.md). [QuarterPredictor](../../serving/predictor.py) applies the training-only [v7 translation](../coast-benchmark/v7-rate-map.json) to the conditional distributions after fusion.
2. **Set intensity.** Only at matched +15 and +30 does [quarter](../../serving/quarter.py) replace the translated conditional distribution. The [export](../82-quarter/export82.py) uses all 1,828 complete wet historical future examples, with a 0.25 multiplier for dry centers. The [shared four-class logistic fit](../81-wet-center/spatial_fit.py) uses C=0.05, weighted scaling, standardized predictors clipped at ±6, lead indicators, local, projected, temporal, motion and spatial patch summaries. The mean-to-peak transition table uses original weights and half-count smoothing. No observed center enters inference. Final anchor masses are `[1−p, p q]`. Changing a fusion weight upstream can change both p and +60 q. Changing p downstream while keeping q fixed isolates occurrence.
3. **Build intermediate leads.** For between-anchor fraction u, `p = ((1−u)pL + u pR + pMotion)/2`. [Python](../../serving/mobile.py) and [Worker](../../serving/public/worker.ts) condition the interpolated endpoint wet class masses on their sum, then multiply by this p. If that sum is zero they interpolate the endpoint conditional shares directly. A downstream anchor-only change therefore also changes intermediate q in general. The raw motion matrices and private station fields never appear in the public issue.
4. **Apply the policy.** [Threshold fitting](../coast-benchmark/decisions.py) ranks descending direct probabilities, takes ties together and keeps the higher cutoff for equal F1. Each wet sample counts equally within the supplied sampling weights, regardless of intensity. [Release refit](../82-quarter/RELEASE.md) uses 656 Cutoff fit issues for matched future anchors. The earlier +15 policy used a broader historical motion archive. At +15 the new fit adds three hits and two false alarms on the very same Cutoff fit rows. +30 moves about 1.1×10⁻¹⁶ with unchanged calls. +60 stays fixed. The regional [Now](../coast-transfer/DECISION.md), [+15 and +30](../69-regional-release/README.md) and [+60](../70-dual-hour/README.md) retain their own weighted cohorts. [Phase 74](../74-timeline/decision74.py) fits each intermediate lead on the complete nontraining rows of its product, including **both** matched roles for Coast. The released thresholds measure fitted decisions on those rows. The official judge's 0.5 diagnostic is a separate rule.
5. **Compile and publish.** [Publisher](../../serving/public/publish.py) acquires a lock and waits through the first 120 seconds for a matching station input. In the final minute it can poll for a missing grid up to six times at nine-second intervals through second 294. Once the grid is present after the station wait, it can publish regional-only. It rejects invalid inputs and requires publication before age 300 s. It writes the validated local snapshot atomically, strips private fields, skips an already acknowledged digest, rejects conflicting or older issues and retries unacknowledged delivery on subsequent ticks. An issued regional-only snapshot cannot be revised with late station data. A failure can leave the prior valid forecast visible until expiry.
6. **Read and display.** Readers select the cell and calculate decisions by direct `wet >= threshold`. They mark the issue delayed beyond 360 s. At 900 s the fused cell and station view expire. At 1,800 s regional cells expire. The [app](../../serving/app.js) requests the versioned peak-rate scale, uses the grid field, rounds the probability for display and suppresses signal styling when delayed. Elapsed time since issue, time since last scan, local build time, edge visibility and time of a particular screen view are different clocks.

[Phase 82 replay](../82-quarter/replay82.py) uses the archived station probability and reconstructs the grid. It sets grid, station and champion publication to issue +10, +20 and +30 **seconds** respectively. Benchmark assumes historical delays. Cutoff fit requires as-of radar revisions and uses 569 earlier plus 87 additional matched station values. Earlier direct station receipt histories are incomplete. A matched replay cannot measure missed publications, actual viewing times, or the accuracy of regional-only fallback on unpaired issues.

## The browser can show probabilities without signals

A controlled clock check held all 13 input rows at 90% rain with positive decisions. Changing only the view minute in the actual `forecastRows` function produced the following. The rows roll forward every minute in 15-minute steps. On interpolated minutes they have no decision field.

| Whole minutes after issue | Visible leads relative to issue | Rows carrying positive signals |
|---|---|---:|
| 0 | 0, 15, 30, 45, 60 | 5 of 5 |
| 1 | 1, 16, 31, 46 | 0 of 4 |
| 2 | 2, 17, 32, 47 | 0 of 4 |
| 3 | 3, 18, 33, 48 | 0 of 4 |
| 4 | 4, 19, 34, 49 | 0 of 4 |
| 5 | 5, 20, 35, 50 | 4 of 4 |
| 6 | 6, 21, 36, 51 | 0 of 4 |

The exact +60 row is visible in the issue minute under normal clock alignment. A build finishing 182 seconds after issue misses that opportunity. This demonstrates an exposure limitation. It cannot explain the benchmark's below-cutoff decisions. No screen-view frequency follows from this fixture. A useful separate product test would compare a persistent summary of the next exact published positive target against the current presentation, with stale suppression and the existing policy held fixed.

Run `bun test serving/location.test.js` for the existing renderer tests. To reproduce the additional clock intervention from the checkout root use the following local fixture.

```sh
bun -e '
const src = await Bun.file("serving/app.js").text();
const forecastRows = new Function("colors", "quarterModel",
  src.slice(src.indexOf("const anchors"), src.indexOf("let displayed")) +
  src.slice(src.indexOf("function forecastRows("), src.indexOf("function renderGrid(")) +
  "return forecastRows;")([0,1,2,3,4], "quarter82_spatial");
const row = lead_minutes => ({lead_minutes, rain_signal:true,
  probabilities:[.1,.4,.3,.1,.1], target_at:new Date(60000*lead_minutes).toISOString()});
const grid = {issued_at:new Date(0).toISOString(), forecasts:[0,15,30,60].map(row),
  intermediate:[5,10,20,25,35,40,45,50,55].map(row), model:"quarter82_spatial"};
for (let m=0; m<=6; m++) {
  const result = forecastRows(grid, 60000*m);
  console.log(m, result.map(r => Date.parse(r.target_at)/60000), result.filter(r => r.rain_signal).length);
}'
```

## What earlier experiments already tested

| Question | Historical evidence and consequence |
|---|---|
| Can we rely on new external observations? | [Phase 53](../53-input-freshness/RESULTS.md) found zero eligible five-minute radar or ten-minute Coast upgrades in 640 scheduled issues. [Municipal residuals](../54-municipal-residuals/RESULTS.md) missed their decision criterion and [INCA](../55-inca/RESULTS.md) lacked a matched precipitation archive. Check actual receipt support before attributing value to a new source. |
| Could a regime selector or generic ensemble suffice? | [Phase 52](../52-coast-regime/RESULTS.md) lost 1.7% on historical binary Brier. The fixed threshold reduced +60 false alarms by 51 and lost 30 hits. [Phase 56](../56-radar-ensembles/RESULTS.md) found only dry outcomes where all STEPS outputs were finite. Dropping nonfinite fields would bias a comparison. |
| Is a different motion estimate enough? | [Phase 62](../62-radar-tracking/RESULTS.md) found inconsistent transfer from five paths. [Phase 63](../63-learned-radar/README.md) dual-flow +60 March FSS was .13371 versus .32239 for rank motion. [Phase 66](../66-evolution/README.md) showed large area shifts across seasons. [Phase 73](../73-motion/README.md) tested 96 combinations without displacing the equal timeline blend. Score rain and false alarms on the same issues before interpreting echo overlap. |
| Does freshness explain long-lead errors? | [Phases 67–68](../68-transfer/FINDINGS.md) found on-time neural +60 gains and a slight late-pair regression. Removing one day reversed the on-time gain. [Phase 71](../71-availability/README.md) reproduced coverage gaps from missing scans. Coverage and fixed-schedule probability accuracy require different comparisons. |
| Does the ensemble consistently favor wet windows? | [Phase 66](../66-coast-transfer/README.md) found most aggregate benefit from dry windows under the older +60 blend. The subsequent [Phase 70](../70-dual-hour/README.md) substitution improved onset but worsened continuation on the 656 matched rows. Omitting one date reversed the aggregate gain. The exact comparator matters. |
| Can intensity improvements rescue a wet call? | [Phase 76](../76-station-calibration/README.md), [77](../77-radar-intensity/README.md), [81](../81-wet-center/README.md) and [82](../82-quarter/README.md) changed conditional shares. Their improvements and burst regressions concern the class distribution. None added a route from higher conditional intensity back to wet probability. |
