# Airport reports and balloon soundings for Tel Aviv

**Decision: HOLD.** The frozen candidate damped fading radar echoes after rainy airport reports and applied a modest adjustment for 850-hPa humidity. All numbers compare adding measured weather to the prior combined growth radar model. A separate holdout assessed in an earlier radar study supplies diagnostic rankings here; a fresh multi-source season is required for independent confirmation.

Radar matched cases: 543 development, 580 selection, 191 held-out cases. 56 single-family configurations on development; four fixed source/combination competitors on selection. METAR coverage: 543/543, 580/580, 191/191. Balloon coverage: 385/543, 392/580, 154/191. Missing sources retain the paired radar prediction.

| Fixed source version | Selection ΔCSI at 15 min | Held-out ΔCSI at 15 min | Held-out 30 min | Held-out 60 min |
|---|---:|---:|---:|---:|
| airport | +0.00059 | +0.00006 | +0.00047 | -0.00001 |
| balloon | +0.00129 | -0.00095 | -0.00187 | +0.00286 |
| cross_source | +0.00147 | +0.00095 | -0.00017 | +0.00031 |
| joint | +0.00194 | -0.00054 | -0.00072 | +0.00292 |

Primary 15-minute result: 0.57936 → 0.57883, uncertainty interval -0.00308 to +0.00133. At the home pixel: 0.375 → 0.375.

## What changed at wrong pixels

| Source | New FP | Fixed FP | New FN | Fixed FN |
|---|---:|---:|---:|---:|
| airport | 0 | 0 | 0 | 0 |
| balloon | 12 | 5 | 0 | 6 |
| cross_source | 10 | 0 | 0 | 10 |
| joint | 10 | 5 | 0 | 6 |

For the selected model, these are the largest central error changes per six-hour origin. Histories are binary echoes at a fixed pixel, ordered −15, −10, −5, 0 minutes and then +5, +10, +15, +30, +60.
- 202411260600 local, 4 new false alarm central pixels. Example grid (26,39) moved 0.347 → 0.375. History [0, 0, 0, 0], verification sequence [0, 1, 0, 0, 0].

## Added-source timing and development lessons

Airport wind steering was detrimental on development even at the smallest tested nudge. The airport rain flag, humidity and pressure tendency also failed as uniform, positive score boosts. Spatially transporting an older airport report provided little coverage of the central rain band. Source-by-source selection was learned on development; the score above covers every origin including when features were missing.

Realistic lag stress changed the frozen 15-minute gain to +0.00050; intentionally stale (48h) reports gave -0.00303. Neither stress case influenced selection.

[Source details](sources.md) · [Registered choices](registration.md) · [Paired scores](blind.json) · [Per-origin flips, meteorology and pixel sequences](blind-errors.json) · [Coverage and wet days](support.json) · [Machine-readable weather features](signals.csv)


## Independent ground-target check

At LLBG's own radar pixel, 182 exact +20-minute forecast targets had matching airport reports. Six reported wet weather. Both radar forecasts caught four, missed two and false-alarmed once. The simultaneous observed radar pixel itself caught two and missed four. The sample is too small to rank forecast models on airport rain, but it illustrates how radar and ground labels differ. [Paired forecast and airport outcomes](airport-target.json)

A separate registered diagnostic aligned routine airport reports at exactly ten minutes before radar issuance on all three periods. Trying 12 spatial/temporal matching rules on development selected a three-scan window at the original airport pixel. It counted radar echo on any of the scans five minutes before, at, or five minutes after the airport report. Compared with the single simultaneous scan, airport wet-code CSI rose from 0.519 to 0.741 on development (46 wet reports), 0.529 to 0.578 on selection (58 wet reports) and 0.444 to 0.500 in the diagnostic winter (eight wet reports). On selection this detected 12 additional wet reports while adding 15 false alarms. This is retrospective labeling tolerance, not a forecast available at the centre time. [All 12 rules and error traces](airport-match.json) · [Locked matching rule](airport-match-lock.json)


## Ground-oriented forecast model

We also tested a different target: rain or other reported wet weather at LLBG 20 minutes after forecast issue. The development winner used the maximum of the +15, +20 and +25 forecast scores at LLBG, with an 8% blend of the most recently available airport wet-weather flag and a 0.20 alert cutoff. All three radar forecasts use the same four pre-issue scans. The label is the exact +20 weather report. The live airport reports are not local-house labels.

| Window | Origins / wet reports | Standard +20 radar CSI | Frozen ground-trained rule | Same rule without past METAR |
|---|---:|---:|---:|---:|
| Development | 543 / 54 | .596 | .723 | .712 |
| Selection | 577 / 59 | .446 | .620 | .641 |
| Diagnostic winter | 191 / 7 | .500 | .600 | .600 |

The gain was attributable to temporal pooling and cutoff choice in the matched ablation. The prior METAR caused one extra miss and one extra false alert relative to the pooled radar-only version in selection. Absence of a radar echo at a single time is a different target than absence of observed rain. All these ground scores apply to the airport. [Ground-forecast comparison](ground-forecast.json) · [Frozen ground specification](ground-forecast-lock.json)

Paired two-day resampling put the ground-model selection gain at +0.0065 to +0.2614 (95%) and the winter gain at −0.1714 to +0.6667. Only seven diagnostic winter reports were wet. Removing the prior METAR while holding the cutoff and temporal pooling fixed improved selection by 0.0208, and made no difference in the winter. [Daily counts and changed predictions](ground-forecast-errors.json)
