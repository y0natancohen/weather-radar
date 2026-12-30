# Regional rain experiments 65–68

[Findings across studies](FINDINGS.md) · [Implementation, champion selection and production plan](PROMOTION.md)

This replay used the Phase 64 grid from PR #51. PR #52 subsequently changed matched Coast +60 and PR #53 changed matched +30. The regional scores below remain applicable to the grid. They do not evaluate the new matched blend.

**Advance the +15 neural blend and +30 transition model to a regional release evaluation. Keep the existing +60 forecast in the primary comparison.** The weighted Brier gains at +15 and +30 survived every single wet-storm omission. They reversed on the smaller receipt-only subset. The +60 neural model is a separate exploratory challenger. These experiments changed no production forecasts, thresholds or tracking registries.

## Rain at the Coast gauge

The [protocol](../65-transitions/PROTOCOL.md) fixed the choice procedure before the receipt replay. We compared seven statistical models, [four neural models](../65-transitions/NEURAL.md) and three tracker transfers against the [Phase 64 regional grid](../64-regional/README.md). We used complete five-minute totals from target −2 through +2. Present gauge state was available for training and analysis only. We trained on pre-2026 issues and selected on 2,721 January–June 2026 issues per lead. We allowed no scan or target to cross a split boundary.

Each model predicts rain probability. The direct logistic fit learns the future event. The joint fit adds the probabilities of onset and continuing rain from a four-class regression. The conditional model learns different regressions for starts and continuation. It mixes them using a radar estimate of whether rain is already falling. The neural network shares parameters across leads. The tracker transfer refits the regional five-class model using projected coverage and rank at the point and in a neighborhood. It uses continuous scores before the FSS cutoff.

[Validation choices and cutoffs](selection.json) use Brier for ranking and F1 for alert thresholds. The mixture search used steps of 25 percentage points with ties favoring the incumbent. The candidate at each lead was fixed before scoring the following rows.

| Lead | Selected forecast | Brier, current → selected | Difference and paired 95% interval | Current precision / recall / F1 | Selected precision / recall / F1 |
|---|---|---|---|---|---|
| +15 | 25% current + 75% dual-flow neural | .026187 → .025048 | −.001138 [−.002696, +.000374] | .7391 / .7537 / .7463 | .7217 / .7537 / .7373 |
| +30 | Conditional | .033127 → .032243 | −.000885 [−.002274, +.000382] | .4164 / .8466 / .5583 | .4545 / .6986 / .5508 |
| +60 | 50% conditional + 50% selected tracker transfer | .047974 → .048213 | +.000240 [−.000082, +.000533] | .3002 / .6079 / .4020 | .3127 / .6030 / .4119 |

[All results](results.json) include 3,465 matched issues per lead. Equal-lead mean Brier fell 1.66%, from .035763 to .035168. Each comparison retains historical sampling weights. Unweighted Brier improved at +15 (.041058 → .038501) and worsened at +30 (.046909 → .047555) and +60 (.057487 → .058060). We resampled storms and quiet days together 5,000 times. Only 8 / 9 / 9 storms had wet verifications. All three intervals include zero. Previous experiments inspected these storms. The intervals omit selection uncertainty.

F1 in this table uses January–June thresholds for both sides. The separate refit section uses 6,186 eligible out-of-training issues per lead and reproduces all current serving cutoffs exactly. No refitted threshold contributed to these test scores.

### When it is already raining

As a post hoc diagnostic, 326 issues had measured rain in the centered window at issue. The current model called under 1% at +15 on 14 of them and at +30 on 16. Three at each lead verified wet. The selected forecast called under 1% three times per lead, all dry. Neither made such a call at +60. These are unweighted counts and may involve the same storms. They cannot identify a specific phone forecast.

At +15 the mean forecast on observed onsets rose from .454 to .507. It also rose on clearances, from .271 to .307. The selected model lost precision. At +30 its Brier improved on clearances (.1013 → .0831) while it missed more onsets at the alert cutoff (155 → 133 hits out of 188). A better weighted probability score can accompany fewer useful alerts.

### Transfer checks

| Sample | Issues per lead | +15 Brier | +30 Brier | +60 Brier |
|---|---:|---|---|---|
| Historical, simulated scan availability | 2,666–2,669 | .025236 → .023846 | .032060 → .030873 | .048091 → .048424 |
| Confirmed receipts | 796–799 | .032705 → .033292 | .040446 → .041638 | .047169 → .046765 |
| Registered v2-centered fallback | 561 | .108506 → .094678 | .120181 → .120923 | .163726 → .164949 |
| [Bet Dagan](secondary.json), wet windows only | 13 / 18 / 15 | .142221 → .075492 | .282481 → .302631 | .579370 → .565808 |

The first two rows partition the pooled sample. The registered regional fallback shares 244 issues with it and none with training or validation. We kept the matched Coast expert outside this comparison. At Bet Dagan the 46 windows cover just 22 distinct wet targets. No dry target qualifies. This cannot measure false alarms across the region.

### A separate +60 lead

The dual-flow neural model alone lost on validation (.013831 versus .013197 for conditional). After replay, it stood out at +60. Pooled Brier fell from .047974 to .047047 and F1 rose from .4020 to .4304. Precision rose from .3002 to .3785 while recall fell from .6079 to .4988. Its Brier advantage survived each single wet-storm omission, but the paired interval was −.003651 to +.002031. Confirmed receipt Brier fell from .047169 to .045250. Benchmark fallback Brier fell from .163726 to .162334 while F1 fell from .6092 to .5559. Treat this as an exploratory finding. We did not change the primary selection.

The [post hoc December 15–17 transfer](delayed.json) reuses the [Phase 67](../67-latency/README.md) holdout. It applies January–June cutoffs to both models, unlike Phase 67's earlier December cutoffs. We checked every current-model probability against the independent delay replay. With on-time scans at +60, the neural model improved Brier from .106453 to .096581 and F1 from .4865 to .5280 on 268 pairs. Omitting one of three dates reversed the Brier gain. With older scans on 252 pairs it worsened Brier from .136548 to .137327 and F1 from .5581 to .5479. The primary +60 mixture improved delayed Brier to .13234. Neither shorter-lead selection improved Brier on either December subset. These dates overlap earlier comparisons.

## Independent conclusions

- [Standalone tracking](../66-evolution/README.md) improved December mean FSS from .71962 to .74541 and lost March .36055 → .35823. March failed storm-count and bootstrap-support requirements. Keep the reference. The selected tracker transfer alone slightly improved pooled +60 rain Brier to .047912 and F1 to .4222. It lost Brier at +15 and +30.
- [Scan delay and weather](../67-latency/README.md) recovered 261 additional possible issue times out of 566. Accounting for the elapsed time improved mean delayed Brier from .117972 to .105543 compared with projecting the same scans at nominal age. Only 39 cases shared a target with an earlier forecast, which did better. Actual displayed values were unavailable. The full weather correction lost. Surface observations improved F1 at every lead but worsened mean Brier.
- For a release evaluation, preserve Now, the matched Coast expert and current intensity shares. Check the combined five-class output and verify the deployed reader and threshold contracts separately. Keep the +60 neural discovery separate from the primary model selection. No evidence supports extrapolating a measured Coast gain to every phone location.

## Reproduce

Use the verified [Phase 63 inputs](../63-learned-radar/RAIN.md#reproduce), including BASE, DATA, EVIDENCE and out, [Phase 66 fit](../66-evolution/README.md#reproduce), [Phase 67 forecasts](../67-latency/README.md#data-and-reproduction) in LATENCY, and GAUGES from [Phase 64](../64-regional/README.md#reproduce). Keep the private panel and radar archives outside Git. Use a clean worktree for a new fit because the commands regenerate aggregate results.

```sh
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
P=research/65-transitions
R=research/68-transfer
D=.radar-week/65
mkdir -p "$D/inputs"
ln -s "$(realpath "$out/panel.npz")" "$D/inputs/panel.npz"
ln -s "$(realpath "$out/patches.npz")" "$D/inputs/patches.npz"
uv run --locked python "$P/panel.py" --data "$DATA" --input "$BASE" --evidence "$EVIDENCE" --output "$D/inputs" --destination "$D"
uv run --locked --with scikit-learn==1.7.2 python "$P/transitions.py" "$D"
uv run --locked python "$P/neural.py" "$D" "$D/inputs/patches.npz"
uv run --locked python "$R/transfer_rain.py" "$D"
uv run --locked python "$R/compare_rain.py" "$D"
uv run --locked python "$R/score_rain.py" "$D"
uv run --locked python "$R/site_inputs.py" "$DATA/v2-centered" "$GAUGES" "$D/site.npz"
uv run --locked --with scikit-learn==1.7.2 python "$R/site_score.py" "$D"
uv run --locked python "$R/delayed_inputs.py" "$BASE/recent.gz" "$LATENCY/forecasts.npz" "$D/delayed.npz"
uv run --locked --with scikit-learn==1.7.2 python "$R/delayed_score.py" "$D"
uv run --locked --with plotly==6.3.0 python "$R/report.py" "$D/report.html"
for dir in "$P" research/66-evolution research/67-latency "$R"
do
  uv run --locked --with scikit-learn==1.7.2 python -m unittest discover -s "$dir"
done
```
