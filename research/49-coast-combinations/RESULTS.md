# Combining ten experiments with the Coast rain champion

**Initial decision on December 9.** Forecasts from the earlier experiments contain information beyond the champion. A learned correction using eight experiment groups improved on the champion at all three leads in both longer evaluation periods. It lost on the last two days. The fixed 25% blend improved on all three evaluation periods, but essentially tied the champion in March and lost in February selection. Their relative scores varied with the share of wet outcomes.

## December 10 promotion

The owner chose lower overall forecast error across the three evaluation periods. Pool the squared errors of all 8,760 active forecasts within each lead and average the three lead scores. The learned eight-group blend scored 0.111497, the fixed blend scored 0.113180 and the phase 47 champion scored 0.114606. The learned blend had the lowest pooled error of all seven candidates with coverage on all three periods. Promote the frozen February fit as the official Coast binary champion. This retrospective decision uses an aggregation chosen after the period results were known. The 11.7% two-day municipal/personal result belongs to a separate candidate.

## Frozen comparisons

The outcome is measurable rain in the ten-minute gauge window at Tel Aviv Coast. The table shows active-weather Brier error, averaged equally over 15, 30 and 60 minutes. Lower is better. February uses held-out weeks, with a one-day exclusion on both sides. Each later column uses the same parameters fitted on all eligible February cases. Quiet forecasts match the serving champion exactly.

| Active Brier | February selection | Mar 7–31 | Nov 23–Dec 6 | Dec 7–8 |
|---|---:|---:|---:|---:|
| Serving champion | 0.046253 | 0.109283 | 0.128414 | 0.067215 |
| Fixed 75% champion + 25% expert average | 0.047065 | 0.109263 | 0.127564 | **0.059623** |
| Best single expert or group blended into champion | 0.050925 | 0.108841 | 0.127744 | 0.063435 |
| Learned nonnegative blend | 0.048674 | 0.108880 | 0.127861 | 0.064384 |
| Nonnegative blend fitted per lead | 0.048457 | 0.108117 | 0.127827 | 0.064442 |
| Champion probability recalibrated by lead | **0.045707** | 0.108763 | 0.126281 | 0.072281 |
| Learned correction using eight groups | 0.045754 | **0.107138** | **0.123868** | 0.067932 |
| Active forecasts / wet outcomes | 2,857 / 259 | 2,897 / 745 | 4,790 / 1,223 | 1,073 / 84 |

The predeclared selection rule picked **recalibration only** by 0.000047 Brier over the learned eight-group correction. Two of four held-out February weeks had zero wet active outcomes. The selected recalibration improved on the champion by 0.48% in March and 1.66% in November–December. It worsened by 7.54% on December 7–8. All three later periods were scored without further fitting. They were previously used for research and provide retrospective evidence.

The learned eight-group correction uses each group's disagreement with the serving probability. It beat recalibration alone in all three evaluation periods. Compared directly with the serving champion, its changes were 1.96% better, 3.54% better and 1.07% worse. Its wet-case error fell and its dry-case error rose on each period. The fixed blend showed the reverse pattern. On December 7–8, only 7.8% of active outcomes were wet, compared with about 25.7% and 25.5% on the longer periods. On those last two days, the fixed blend reduced equal-lead dry-case Brier from 0.03610 to 0.02729 while wet-case Brier rose from 0.43682 to 0.44358. [Conditional scores](diagnostics.json)

| Full-schedule Brier on matched forecasts | Mar 7–31 | Nov 23–Dec 6 | Dec 7–8 |
|---|---:|---:|---:|
| Serving champion | 0.035048 | 0.059337 | 0.046802 |
| Fixed 25% blend | 0.035041 | 0.058949 | 0.041515 |
| Calibration only | 0.034891 | 0.058374 | 0.050346 |
| Learned eight-group correction | 0.034390 | 0.057281 | 0.047338 |
| Matched / gauge-labeled forecasts | 9,412 / 21,444 | 10,590 / 11,946 | 1,566 / 1,578 |

March had a complete, supported four-scan radar sequence for only 43.9% of gauge-labeled forecasts. All comparisons use identical cases within a period. Consecutive five-minute issues have overlapping verification windows. Several forecasts can verify against the same rain event. No citywide or station-outage score follows from these Coast results. The strict-holdout and outage experts supplied predictions to a champion that still used eligible Coast history.

## What each experiment added

The first eight experiments contributed 23 forecasts covering radar from gauge labels, local and network gauge inputs, strict station holdouts, training-location transfer, a named donor, full and masked inputs, distillation, and an auxiliary radar target available at training. Each family gets one vote in the fixed mean. The learned correction can use either sign. As a secondary diagnostic, we refit the same learned correction eight times on February, omitting one family at a time. Dropping the auxiliary-target family worsened both longer-period Brier scores by about 0.00013. Dropping the teacher/student family modestly improved the score on all three periods (0.00022, 0.00024, 0.00041). These are incremental effects among correlated groups. The primary comparison uses every group. [Role definitions](blends.py) · [Refit results](diagnostics.json)

Municipal and personal gauge networks had common coverage on December 7–8. We compared their direct issue-time contribution to the frozen champion, then tested specialist adjustments. The personal specialist used 15-minute training outcomes. We transferred a quarter of the change in its probability to the ten-minute Coast forecast and evaluated against the measured Coast outcome. Personal observations were available on 1,064 active forecasts and municipal observations on 563 of 1,073.

| December 7–8, identical active forecasts | Coast Brier |
|---|---:|
| Champion with both donor networks withheld | 0.067464 |
| Champion with municipal network only, alongside official stations | 0.067388 |
| Champion with personal network only, alongside official stations | 0.067284 |
| Champion with both networks available | 0.067215 |
| Champion + municipal inference adjustment | 0.067159 |
| Champion + personal inference adjustment, same fitted specialist | 0.067032 |
| Champion + personal training-label adjustment | 0.066672 |
| Champion + joint municipal and personal specialist | 0.066922 |
| Learned eight-group correction + joint specialist | 0.067726 |
| Fixed 25% blend + joint specialist (all ten experiments) | 0.059356 |

On the two-day panel the fixed blend already reached 0.059623. Adding the joint specialist took it to 0.059356, or **11.7% below the serving champion**. The incremental gain from that specialist was 0.45% relative to the fixed blend. Adding only the personal-label adjustment to the fixed blend reached 0.059127. The complete source comparison was only possible on these two days. A prospective comparison of the serving champion, the fixed blend and the learned eight-group correction across both wet and dry-active periods would distinguish their trade-offs.

## Verification and reproduction

A second run reproduced the February fits, all evaluation scores and the secondary diagnostics byte for byte. The 22 expert arms with published Coast scores reproduced all 88 applicable phase 48 scores on both archived evaluation periods and both schedules within 1e-12. The 23rd arm has no corresponding published Coast-only score. Rebuilding the frozen phase 43 reference from archived scans reproduced 240 sampled earlier forecasts with identical active flags and labels. The maximum class-probability difference was 1.43e-8. The serving code generated the reference champion in every comparison, including the all-source December check.

[Replay commands](README.md) · [Frozen February fits and scores](selection.json) · [All evaluation scores by lead](scores.json) · [Registered selection protocol](PROTOCOL.md)
