# Regional eligibility in the December 30 Coast archive

**The historical regional sample gains no training or validation rows under its existing selection rules.** The radar receipt rule can extend retrospective regional testing. It leaves 1,499 complete issues after excluding forecasts already used in the regional release. A stricter time gap leaves 1,494. Both counts cover only two additional storm groups. This audit assigns no roles and changes no scores.

## Historical sampling

The [Phase 57 sample](../57-now/README.md) used the [Phase 07 forecasts](../07-point/predictors.py) at scan age ten minutes. Deduplicate the regular cadence, uniform and manifest scans. Exclude scans supported only by enriched sampling. This yields 10,865 candidate scans. Exactly 10,857 intersect the 21,515-key archive, reproducing every historical regional issue. None of the 8,645 new keys occurs in the candidate set or even in the full set of [stratified design assignments](../07-point/panels.py).

Regular scans take weight 1, even if they also appear in a manifest. The manifest design includes every positive stratum and a deterministic one-in-thirty sample from the rest. It uses selected single-minute readings across several lead times. A dry five-minute outcome alone cannot determine the design weight. The [original 801 receipt issues](../62-radar-tracking/transfer.py) exhaust the on-time quartets within their observed range and carry unit weight. Across the 11,658 source rows, 10,621 have weight 1 and 1,037 have weight 30. The audit reproduces every stored weight and lead mask.

The [calendar](../58-future/replay.py) uses local midnight in Asia/Jerusalem on January 1 and July 1, 2026. Each lead requires the interval from issue −25 through target +2 minutes to stay inside its partition. The [model panel](../65-transitions/panel.py) also requires five centered gauge observations. The table gives +15 / +30 / +60 counts. Calendar counts ignore sampling and receipt restrictions.

| Role | Original eligible | Additions with dates and labels only | Wet among those additions | All three leads on one issue |
|---|---:|---:|---:|---:|
| Training | 5,460 / 5,456 / 5,456 | 643 / 644 / 640 | 11 / 11 / 10 | 635 |
| Validation | 2,721 / 2,721 / 2,721 | 271 / 271 / 271 | 0 / 0 / 1 | 271 |
| Test | 3,465 / 3,465 / 3,465 | 7,714 / 7,711 / 7,705 | 280 / 287 / 307 | 7,697 |

Recovering scans around storms can create more adjacent quartets than the original sampling design requested. To expand training, specify a new calendar and inclusion probabilities before scoring. Recover the complete sampling frame, including dry and unavailable slots. Apply the same rule to old and new keys. A refit on that design would need its own validation and comparisons.

## Receipt extension

Of the additions, 4,820 lack confirmed radar timing, 2,318 include late scans and 1,507 have all four scans by issue. Check past use per lead against the [short-lead release](../69-regional-release/README.md) and [hour release](../70-dual-hour/README.md). Their extensions already added 90 / 90 / 91 pairs, including 2 / 2 / 5 newly verified labels on original regional issues. **December 18 at 07:00 and 07:20 UTC** are new archive keys whose +15 and +30 outcomes already contributed to those release decisions.

| Regional check | +15 | +30 | +60 |
|---|---:|---:|---:|
| Final release issue, December 18 UTC | 07:20 | 07:20 | 05:20 |
| Complete target, on time, outside that lead's release evidence | 1,503 | 1,501 | 1,501 |
| Wet | 47 | 52 | 59 |
| Heavy or violent by peak three-minute rate | 14 | 11 | 10 |
| Also require first scan after 07:20 + 62 minutes | 1,498 | 1,496 | 1,494 |

The union covers 1,505 issues. The intersection with Now complete covers 1,499. As a sensitivity check, requiring the first scan to follow the final regional issue by more than 62 minutes puts more than 87 minutes between issues. This leaves 1,494 complete issues and all 35 Heavy+ pairs. This stricter check differs from the [original receipt extension](../69-regional-release/receipts.py), which excluded previously verified forecasts per lead. Radar timing alone cannot establish publication, complete station inputs or independence from other research.

## Leakage and feature checks

* Recompute [Phase 62 groups](../62-radar-tracking/transfer.py) at the verification time on one combined minute series. Assign the nearest tip within six hours without crossing a missing minute. Positive groups do not cross the original regional training and validation masks. None crosses from those masks into the test calendar. The two receipt candidate groups share no positive target group with the original regional masks or release extensions. This is a gauge-based check. Radar coverage may span multiple groups.
* Of 3,389 complete additions on the [station evaluation calendar](SPLITS.md), all measured overlaps with regional future training or validation come from the 75 before July. Three share a scan, 19 share a verification window, 35 include a training or validation scan or target center in the 30 hours through issue, and eight share a positive target group. These counts overlap. Target centers are five minutes apart or identical, so overlapping five-minute windows have equal centers. These checks cover regional future masks only. The [Now model](../59-local/README.md) reused validation outcomes in fitting. Other component inputs and fits need their own checks.
* The archive stores 23 point and neighborhood fields and 24 rank and combined flow summaries after square-root transformation. [Neural occurrence](../65-transitions/neural.py) also needs dual-flow coverage. Rebuild the [15-channel patches](../63-learned-radar/rain_study.py) from the four recorded images. Preserve the April 2, 2025 UTC safeguard against training on future radar information and the common training mask with complete joint labels. The [intensity fit](../81-wet-center/models81.py) needs patch summaries and wet training labels. Retain the original weights before applying its center-minute adjustment.
* The optional feature check reconstructs dual-flow summaries on the final 24 regional controls and the first, middle and last complete future candidates. It checks controls to absolute tolerance 1e−7. This spot check does not replace replaying the full candidate schedule.

## Reproduce offline

Set DATA to the [private archive](README.md) and CSV to a fresh private output path. Omit the feature flag to run the eligibility checks alone.

```sh
uv run --offline --locked python research/coast-history/regional_audit.py "$DATA" "$CSV" --check-features
```

The CSV has one row per UTC issue in seconds. A zero `design_weight` means no original regional weight. `calendar_H` includes the lead's date and label checks. `release_H` records regional validation and test evidence from Phases 69–70. `candidate_H` requires an on-time quartet and a complete test target absent from that evidence. `after_guard` is the additional time check. The shared scan, history, target and storm flags compare against original regional future training and validation.
