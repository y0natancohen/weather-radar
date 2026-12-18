# Phase 66 · Echo evolution

## Protocol before scoring

Use the [Phase 63](../63-learned-radar/README.md) archives and the [standalone contract](../62-radar-tracking/TRACKING.md). These are retrospective windows, already inspected in earlier phases. No promotion or registry update. No gauges or weather predictions enter the tracker.

Train an echo area network only on the 2025 development split. Use the same 20-minute sampling, 96 uniform centers per issue and lead, seed 66, two ReLU layers of 24 and 12 units, 16 epochs and Adam at 0.004. Targets are observed coverage in a 9×9 window. Omit all missing verifications. Predict from four scans ending ten minutes before issue, including the transported earlier echo field. Preserve rank LK for intensity.

Compare the frozen Phase 63 dual network, combined, persistence and rank with the following:
- Dual with independent lead cutoffs.
- Transported growth or decay correction from the latest minus earlier smoothed echo coverage.
- Fixed dual and rank blend and a blend varying with local storm extent.
- Learned area alone, then combined with fine detail from the rank projection and the dual network separately. Try a local adaptive mixture of all three.

Use the Phase 63 cutoff grid independently per lead. Select by mean FSS on January–February. The primary candidate uses the highest-scoring score and cutoff pair per horizon among the new variants including retuned dual. Keep its choices fixed before replaying March and the December receipt ledger. Break ties by list order then lower cutoff. Use 5,000 paired group draws on March with the original support safeguards. Report all losses.

## Retrospective results

**Keep the existing tracker.** The lead-specific model beat the combined reference at +15 and +30 in March but lost .15758 FSS at +60. Mean FSS was .35823 versus .36055 for combined and .42994 for rank LK. [All scores, uncertainty and central-region counts](results.json) · [Frozen parameters and selected cutoffs](fit.json).

| Method | Selection mean | March +15 | March +30 | March +60 | March mean |
|---|---:|---:|---:|---:|---:|
| Combined | .62313 | .49262 | .31418 | .27487 | .36055 |
| Rank LK | .62833 | .56196 | .40548 | .32239 | **.42994** |
| Persistence | .31140 | .27035 | .16371 | .10153 | .17853 |
| Phase 63 dual | .67442 | **.57621** | .35310 | .13371 | .35434 |
| Retuned dual | .68016 | .54719 | .31800 | .19355 | .35291 |
| Growth correction | .67591 | .52912 | .31499 | .20334 | .34915 |
| Fixed blend | .66774 | .56260 | .38546 | .32173 | .42326 |
| Adaptive blend | .67409 | .54584 | .36560 | .23222 | .38122 |
| Learned area | .68358 | .52260 | .31541 | .14566 | .32789 |
| Area + rank detail | .68198 | .57569 | .38171 | **.32568** | .42769 |
| Area + dual detail | .68545 | .54644 | .29904 | .11729 | .32092 |
| Adaptive mixture | .67499 | .56949 | .35380 | .21539 | .37956 |
| **Selected by lead** | **.68811** | .57569 | .38171 | .11729 | .35823 |

The new network learned local echo fractions from 1,580,640 center samples at 5,613 issue times. Each sample uses the Phase 63 dual inputs. To recover fine detail, subtract the smoothed rank LK echo field (Gaussian σ=5 cells) from the rank LK or dual echo score, then add 35% or 50% of that difference respectively to the learned fraction and clip to [0, 1]. These scores depend only on issue-time radar. They do not represent calibrated surface rain probabilities.

On 9,307 / 9,262 / 9,186 selection targets at +15 / +30 / +60, rank detail won the first two leads at cutoff .38. Dual detail won +60 at .30. The frozen combination scored .80804 / .70193 / .55435. The original dual control uses .34 throughout. All control FSS values matched Phase 63 to 12 decimal places.

March had 2,480 / 2,446 / 2,375 targets. Only two storms had full support and 90.08% of paired bootstrap draws had defined differences. The standalone benchmark requires ten storms and 95% support. The selected mean gain over combined was −.00233 (conditional 95% interval −.00942 to +.05597), versus rank −.07172 (−.07608 to −.04155), and versus dual +.00389 (+.00198 to +.01870). The intervals describe this sparse archive only.

### Where the long lead failed

In the March central 16×16 region at +60, the selected mask forecast 2,562 wet pixel-times against 7,417 observed, with 312 hits. Its area ratio fell from .869 on selection to .345. The original dual forecast only 1,645 yet hit 372. More predicted area alone did not solve the placement problem.

Using rank detail at every horizon is a secondary diagnostic. At +60 it gave 7,838 wet pixel-times with 1,475 hits, versus rank's 6,488 and 1,336. Recall rose from 18.0% to 19.9% and precision fell from 20.6% to 18.8%. That choice lost to dual detail on selection (.53598 versus .55435). Switching after seeing March would invalidate the comparison. A future evaluation could preregister this variant against rank on new storms.

## December 10–17 receipt replay

Of 1,825 scans, 801 issue times had four inputs available by the deadline. At +15 / +30 / +60, 777 / 762 / 769 of those issues had verifying radar. None of the thresholds changed.

| Method | +15 | +30 | +60 | Mean FSS |
|---|---:|---:|---:|---:|
| Combined | .85045 | .74783 | .56058 | .71962 |
| Rank LK | .85326 | .75112 | .58130 | .72856 |
| Persistence | .62533 | .47135 | .33925 | .47865 |
| Phase 63 dual | .83146 | .75742 | .62251 | .73713 |
| Retuned dual | .85115 | .76717 | .62651 | .74827 |
| Growth correction | .85990 | .77262 | **.63462** | **.75571** |
| Fixed blend | .86248 | .76984 | .62257 | .75163 |
| Adaptive blend | **.86471** | .77318 | .62324 | .75371 |
| Learned area | .85187 | .74778 | .61733 | .73899 |
| Area + rank detail | .85975 | **.77354** | .61094 | .74807 |
| Area + dual detail | .84395 | .74341 | .60295 | .73010 |
| Adaptive mixture | .85535 | .77235 | .62291 | .75020 |
| **Selected by lead** | .85975 | **.77354** | .60295 | .74541 |

The selected method beat combined and rank at each lead. It beat the Phase 63 dual network at +15 and +30 but lost .01956 at +60. The +60 central area ratio swung to 1.651. Growth correction led on this short ledger yet scored below combined in March. Pooling the two windows would hide those differences. The ledger has no independent promotion verdict.

## Reproduce

Set `root` to the archived private Phase 62 directory containing the index, splits, forecast shards and receipt ledger. Set `archive` to the Phase 63 patch archive with development, selection and confirmation directories. Use the archived inputs with their original signatures. To replay the published model on those inputs, run the following from the project root.

```sh
s=research/66-evolution
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for action in selection confirmation cache receipts report
do
  uv run --locked python "$s/run.py" "$root" "$archive" "$action" || break
done
uv run --locked python -m unittest discover -s "$s"
```

For a new fit, run these steps **before** the replay in a separate worktree. The first command requires MLX. The second replaces `fit.json` from development and selection only. The replay writes private intermediate files to `.radar-week/66` and replaces `results.json` after checking the fit hash, original controls and target counts.

```sh
uv run --locked --with mlx==0.32.2 python "$s/run.py" "$root" "$archive" train
uv run --locked python "$s/run.py" "$root" "$archive" select
```

For rain transfer, `evolution.predict(x)` expects Phase 63 byte features in issue × lead × row × column × channel order. It returns continuous scores and a separate three-element vector of radar cutoffs. Use the scores directly for downstream experiments. The tests check crop parity, paired missing targets and the stored horizon choices.
