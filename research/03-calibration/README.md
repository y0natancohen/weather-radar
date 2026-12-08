# Tel Aviv radar probability calibration

**Decision: retain the current forecast.** The two-zone mapping improved probability scores on selection. Its 15-minute advantage disappeared on two independent winter archives. The shared and spatial mappings were indistinguishable on selection at 15 minutes (paired Brier improvement from spatial adjustment, −0.000027 to +0.000027 at 95%). Keep the home alert unchanged.

| Window and accepted starts | Raw → two-zone Brier, 15 min | Paired 95% interval for improvement | Raw → two-zone reliability gap | Raw → two-zone CSI |
|---|---:|---:|---:|---:|
| Selection, 580/670 | .021918 → .021479 | +.000146 to +.000744 | .01092 → .00298 | .53966 → .54073 |
| Feb–Mar 2026, 145/223 | .008053 → .008011 | −.000284 to +.000393 | .00424 → .00679 | .36826 → .37432 |
| Jan–Feb 2025, 92/111 | .005101 → .005113 | −.000271 to +.000304 | .00300 → .00524 | .37164 → .35901 |

All comparisons use the frozen development fit from 543/670 common starts. Smaller Brier and reliability gaps are better. All metrics weight the central 10-km square at 60%, the outer ring at 40%. Bootstrap intervals use paired, contiguous two-day weather blocks. Each target is a later observed radar echo. Fixed cutoffs check whether converting the raw score to a probability also improves alerts.

At 15 minutes in central Tel Aviv on selection, calibration changed the alert tradeoff from 2,527 false alarms and 1,968 misses to 3,258 false alarms and 1,561 misses. On the February blind period these counts changed from 297 and 154 to 417 and 104. One dry grid pixel and one missed wet grid pixel each count once. Nearby pixels and consecutive scans share weather and must not be treated as independent trials.

At one hour, Brier improved on all three windows. Selection, February, and January reductions were .006696, .003300, and .000290. January's interval (−.000365 to +.001400) includes zero. Reliability at one hour worsened on both confirmation windows. These numbers support a lead-specific follow-up with more independent wet episodes. They do not support publishing a calibrated rain percentage today.

## Reproduction

Run these commands from the repository root in the existing radar evaluation environment.

```sh
python research/calibration_study.py
python research/calibration_study.py --blind
python research/03-calibration/confirm.py
```

[Study design](registration.md) · [Development fit](development-fit.json) · [Selection and spatial comparison](selection.json) · [Frozen finalist](freeze.json) · [February archive](blind.json) · [January archive](confirm.json)

The January and February evaluations used identical lookup tables. Neither fitted a new parameter. Five scan-time leads were evaluated (5, 10, 15, 30, 60 minutes). Intermediate leads and actual street-level rainfall require separate validation.
