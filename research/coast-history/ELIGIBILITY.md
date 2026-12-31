# Which Coast observations can we add?

**Keep the 561 benchmark issues, 1,333 historical Coast training issues and 656 cutoff fit issues unchanged.** The [December 30 archive](README.md) already holds all 8,645 additions under unique UTC issue keys. The [original split](SPLITS.md) admits no additional benchmark issue with the available evidence. A revised source inventory could support up to 12 additional dry training issues. Another 1,501 issues support retrospective analysis of the cutoff fit. All 35 Heavy+ forecast pairs in that group come from one storm already used in an experimental fit.

No audit flag assigns an issue to a role. The archive, official comparison, fitted parameters and deployed decisions are unchanged. This audit checks eligibility without selecting models, optimizing cutoffs or evaluating an intervention.

## The 589 issues after the last benchmark forecast

The final benchmark issue was December 6 at 21:05 UTC. All 589 five-minute slots from 21:10 through December 8 at 22:50 have four supported radar images, a full gauge history and complete outcomes. The next slot fails the strict December 9 boundary because issue +65 minutes reaches midnight. The historical benchmark accepts simulated source delays. None of these 589 has confirmed radar arrival times.

| Original collection check | Issues | All auxiliary inputs | Wet future pairs | Heavy+ pairs | Brief bursts |
|---|---:|---:|---:|---:|---:|
| Five-minute record through December 7 at 10:25 | 160 | 0 | 0 | 0 | 0 |
| No qualifying record from December 7 at 10:30 | 429 | 0 | 63 | 12 | 15 |

The 12 Heavy+ forecasts verify at four distinct times. The 15 burst forecasts verify at five. These categories can overlap. Reconstructing four images does not establish that the original collector selected an issue independently of rain. The hourly calendar and seasonal probes supplied no additional qualifying evidence here.

For the 160 recorded slots, **156 lack infrared, 150 lack low cloud, 148 lack the airport indicator and five lack a sounding**. These deficits overlap. Four consecutive issues starting at 21:10 lack only the indicator from one 20:50 airport report. Its decoded field is missing. Check the original observation for an explicit clear-weather code. Do not reuse an older report or infer dry weather. Admitting all 160 on timing alone would dilute the wet fraction from 436/1,683 (25.9%) to 436/2,163 (20.2%) without adding one wet example.

Three issues share a radar scan with the benchmark, 12 share verification minutes and 51 share a positive gauge storm group. These overlaps occur within the evaluation period. They limit the independent information in the extension. None shares a scan, verification window or positive issue storm with the cutoff fit. After reserving the label tail and 30-hour lookback, the longest observed dry interval between the extension and cutoff fit is 1,875 minutes.

## All additions

The rows below are mutually exclusive. Four outcomes means Now and all three future leads. The full-input inventory historically required ten gauge minutes per future lead before the centered five-minute labels were applied. This check preserves the rain target.

| Calendar position | Issues | Four outcomes | Treatment |
|---|---:|---:|---|
| Training before April 1 | 834 | 821 | 823 have all future labels. Twelve could pass a rebuilt inventory. |
| April separation interval | 8 | 8 | Exclude from both roles. |
| Evaluation through the last benchmark issue | 2,800 | 2,800 | 1,093 have a regular schedule. The 397 with full inputs lack that schedule. |
| Evaluation after the last benchmark issue | 589 | 589 | No full inputs. |
| Outside the December boundary before cutoff fitting | 795 | 779 | No confirmed on-time quartets. |
| During the cutoff fit | 840 | 840 | 782 late and 58 unconfirmed. 812 share a target with the fit. |
| After the last cutoff issue | 2,779 | 2,761 | 1,501 support a stored-forecast replay. |
| **Total** | **8,645** | **8,598** | **No new official assignments.** |

* **Training.** The [snapshot replay](AUXILIARY.md) reconstructed 13 unindexed issues using seven recovered radar images. All 39 future labels were dry. One issue lacks a minute required by the original ten-minute filter. The other 12 would raise the training count to 1,345 only if a rebuilt source inventory and sampling review admitted them. Eleven of the 13 share a scan with existing Coast training. None shares a scan, target or storm with the benchmark. Extra adjacent rows can overweight the same weather.
* **Evaluation.** The [calendar audit](eligibility.py) checked all 2,303 inventory rows and reproduced every original coverage label, the 1,333 training keys and the 527 five-minute plus 34 hourly evaluation keys. All 561 benchmark snapshots passed the auxiliary control. The 409 indexed evaluation issues lacking a schedule include 12 already present in the regional archive and 397 additions. Of 11 fixed probes, seven failed the initial check and four failed on soundings. Two coincide with additions. Neither qualifies. Among the 3,389 additions, the 1,253 with a regular schedule contain only two Heavy+ pairs at one target. The 397 indexed issues are all dry at future leads.
* **Regional sampling.** The [regional audit](REGIONAL.md) recovered all original lead masks and weights. No addition carries an original historical sampling assignment. Of the 75 station evaluation candidates before the regional July boundary, 35 have a regional training or validation scan or target center in their 30-hour lookback, 19 share a target, eight share a target storm and three share a scan. Counts overlap. The other 3,314 clear those checks. Keep the existing component boundaries and sampling weights.
* **Joint expansion.** Taking every training and evaluation date would leave only **241 consecutive observed dry minutes** between the latest training tail and earliest evaluation history. The builder requires 1,440. Keeping the actual training dates leaves 28,709 dry minutes before the first calendar addition. Recheck separation on the final eligible keys. Never truncate a storm or move the date boundary to rescue selected examples.

## How to use the receipt evidence

The [receipt audit](RECEIPTS.md) found 1,501 complete issues with timely radar, a matching archived station expert and verified listed weather revisions. This is the input standard used for the matched cutoff replay. It cannot prove exact receipt times for every direct station observation. Keep the stricter independent collector reconstruction as a sensitivity check. Compare probabilities on identical issues. Separate low wet probabilities from failures to clear the released inclusive decision cutoff.

**Use the actual publication route for operational questions.** The archive shows 1,450 station matches and 51 grid-only publications among these issues. The station forecast arrived after the grid-only publication in all 51 cases. They include five Heavy+ pairs. The matched replay can assess a model on those inputs but cannot show that a station-based warning reached a user.

Only **349 of 1,501** match both the station requests and the gauge reference when rebuilt independently from revisions received by issue time. These 349 contain one wet future pair and zero Heavy+ pairs. Of 35 Heavy+ pairs in the stored replay, six pass only the station check, four pass only the reference check and 25 pass neither. A mismatch does not establish that an input arrived late. The direct client and the collector have different acquisition paths. Restricting the analysis to exact matches would remove all Heavy+ evidence. Keep that limitation visible alongside any offline results.

| Cumulative check within these 1,501 | Issues | Heavy+ pairs |
|---|---:|---:|
| Stored-forecast criterion | 1,501 | 35 |
| Exclude prior regional release issues at any future lead | 1,499 | 35 |
| Require the first scan after the last regional label tail | 1,494 | 35 |
| Require the full 30-hour history after the last regional issue +65 minutes | 1,370 | 35 |
| Also reserve a fully observed dry day | 1,272 | 35 |

The regional release included December 18 at 07:00 and 07:20 UTC for +15 and +30. The first time gap above is more than 87 minutes between issues, using −25 for the first scan and +62 for the last label. The dry day starts at 08:26 UTC on December 18. The earliest permissible issue under this stricter check is December 20 at 14:26 UTC. The first observed match is 14:30. These sensitivity checks leave the original cutoff fitting rules intact.

**Past use survives a time gap.** The [Phase 72 issued analysis](../72-five-minute/issued72.py) already included 1,197 of these issue times. Its known target centers coincide with 3,649 future pairs. The [station expiry study](../station-expiry/README.md) also examined overlapping dates. A separate December 29 experimental cutoff proposal used 126 of these keys. Its future target centers overlap 412 pairs on 145 issues. That fit was exploratory. The registered cutoff fit still contains 656 issues.

Using the storm group at issue time, the proposal's storm accounts for 235 of the 1,501 issues, 157 of 158 wet future pairs and **all 35 Heavy+ pairs at 21 distinct times**. Removing those issue times leaves 1,266 issues. The [ledger](eligibility_ledger.py) also checks storm membership at Now, +15, +30 and +60 for both the proposal and the eligible forecasts. Four additional issues have a target in the same storm. Excluding all 239 overlapping issues leaves 1,262 issues with one wet pair and no Heavy+ cases. Removing just the 126 exact keys would leave other forecasts of the same event. No time guard or random subdivision makes this an independent Heavy+ test.

## Recommended order

1. Keep the existing score and roles. For a retrospective cutoff sensitivity calculation, apply the unchanged replay rule to all qualifying issues regardless of weather. The combined fit would have 2,157 issues, including the 656 already used. Report fixed-policy performance before refitting, plus each storm's influence. Treat refit scores as in-sample and leave the serving cutoffs unchanged.
2. Recover independently scheduled observations across the whole calendar. Start with the [single missing sources](AUXILIARY.md). Check 81 missing December airport reports covering 390 issues, four nominal sounding launches covering 28 and three infrared tiles covering eight. A recovered file still needs the original timestamp, provenance and content checks. The 429 issues without a qualifying collection record need independent schedule evidence as well.
3. Rebuild the source inventory from all eligible slots using the same prefilter, including missing and dry slots. Require a documented sampling basis for training and a verifiable collection schedule for evaluation. Deduplicate by UTC issue, preserve revision times and keep all leads together. Use only issue-time inputs under each role's original delay convention. Retain missing outcomes as unknown. Record exact role changes and obtain approval before updating a benchmark. Rerun every comparator on identical keys.
4. Keep these storms available for diagnosis. An independent Heavy+ claim requires storm groups unused in training, selection, cutoff fitting or related experiments. Track overlap at issue, input, target and storm level across studies. Do not use observed Heavy+ labels to choose which rows to include.

## Reproduce offline

Use the [private archive](README.md), the original raw collection root, full-input coverage folder and verified v2 schedule. The source index hash comes from the verified benchmark manifest. The audit checks radar timestamps and digests on every accepted collection path and hashes the archived images for all 589 issues. It recomputes labels from the minute bank. The [aggregate results](eligibility.json) contain no raw station records.

```sh
umask 077
D=research/coast-history
mkdir -p "$OUT/aux" "$OUT/regional" "$OUT/receipts"
uv run --offline --locked python "$D/eligibility.py" \
  "$HISTORY" "$RAW_ROOT" "$FULL_INPUT_COVERAGE" "$V2" "$OUT"
cmp "$OUT/eligibility.json" "$D/eligibility.json"
uv run --offline --locked python "$D/regional_audit.py" \
  "$HISTORY" "$OUT/regional/issues.csv" --check-features
```

Run the [auxiliary audit](AUXILIARY.md) for evaluation and training, writing `aux/keys.csv` and `aux/train.csv` under OUT. Run the [receipt checks](RECEIPTS.md) in `receipts` under OUT, including the independent collector replay and publication verification. Use the Phase 72 folder containing the [issued history](../72-five-minute/REPRODUCE.md) and the archived December 29 proposal file `coast-dec29.npz`. The [join](eligibility_ledger.py) checks both digests, rejects duplicate or missing keys and never reads unverified predictions as labels.

```sh
uv run --offline --locked --with scikit-learn==1.9.1 --with pydantic==2.13.5 \
  python "$D/eligibility_ledger.py" "$HISTORY" "$PHASE72" "$PROPOSAL" "$OUT"
uv run --offline --locked python -m unittest discover -s "$D"
uv run --offline --locked python -m unittest discover -s research/coast-benchmark
```

Keep the private `eligibility.csv` ledger and its 589-row `focus.csv` extract outside Git. The calendar column records date position only. The evidence column lists missing inputs or the result of the applicable check. The auxiliary, regional, receipt, collector and publication columns describe independent evidence. A blank source block means that check did not apply. An empty auxiliary missing list means all tested inputs passed when an auxiliary group is present. Prior-use columns cover the named studies only. The dec29_proposal_storm flag uses the issue time. The script reports the stricter issue-or-target exclusion separately. The history and dry-day flags measure distance from the last regional release issue. They confer no evaluation status.
