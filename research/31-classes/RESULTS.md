# Five rain probabilities at the Tel Aviv Coast gauge

The first radar model predicts Dry, Few drops, Light rain, Moderate rain and Heavy rain at issue +5, +10, +15, +30 and +60 minutes. Each vector sums to one. The issue is ten minutes after the latest archived radar timestamp. Radar availability at that time is assumed in replay.

## Target and verification

The intended wet-class upper boundaries are 0.5, 2.5 and 7.5 mm/h. The operational label checks the exact target gauge minute first. Zero takes the Dry proxy label. A positive reading takes its intensity from the five minutes centered on the target. Totals of 0.1–0.2 mm give Light, 0.3–0.6 mm Moderate, and at least 0.7 mm Heavy. One exception assigns Few drops when the exact target records 0.1 mm and every other minute in the centered 15-minute interval records zero. This corresponds to a 0.4 mm/h average across those 15 minutes. An isolated burst can give the same reading. A trace between gauge increments can also appear dry. These are proxy labels at a specific timestamp. A missing minute excludes the case. Future gauge readings serve only to verify the forecast.

The primary numerical score is the ranked probability score (RPS), the mean of the four squared errors for cumulative class probabilities. A wrong forecast several classes away costs more than one just across a boundary. Lower is better. On reports with independently observed classes the same score can use the observed class directly. For the gauge panel also report (1) separate class Brier scores, (2) the average Brier error for moderate-or-heavier and heavy, invariant to reassignment among the bottom three, and (3) worst/best paired RPS gain if every zero could be Dry or Few drops and every wet five-minute total of 0.1 mm could be Few drops or Light. These are sensitivity bounds for those two labeling assumptions. Other thresholds and coastal-to-home differences remain untested.

## Model and data

Weighted class frequencies in six fixed strata of projected radar coverage are estimated separately for each lead. Inputs are projected growth, the current motion extrapolation, and strongest nearby projected coverage. Sparse strata shrink toward that lead’s training frequencies. The constant baseline uses the same training frequencies. The stronger baseline uses the archived calibrated growth probability for a measurable wet minute and splits it among wet classes using training frequencies conditional on wet.

Training used 10 Nov 2024–4 Jan 2025 and 24 Nov–21 Dec 2025; 8,351 lead-specific training cases had full observations. Evaluation used 1–28 Feb and 23 Nov–6 Dec 2026. These calendars were held out of this fit and used in prior binary studies. Of 1,037 sampled test origins, 963 had usable radar. Every retained origin had all five verifying windows. Totals across leads repeat origins and sometimes target minutes. Original inverse sampling weights correct wet enrichment. The pooled scores weight the represented query minutes. Intervals resample paired two-day blocks independently in each calendar.

| Lead | Model RPS | Training-frequency RPS | Relative error reduction | Reduction vs growth with fixed wet mix |
|---|---:|---:|---:|---:|
| +5 | .009900 | .013101 | 24.44% | −1.58% |
| +10 | .009711 | .013125 | 26.01% | +2.08% |
| +15 | .009821 | .013125 | 25.17% | −0.04% |
| +30 | .010808 | .013221 | 18.25% | +1.47% |
| +60 | .012267 | .013220 | 7.21% | +5.99% |

At +15 the bootstrap interval on skill vs training frequencies was +23.31% to +34.21%; vs the growth mixture it was −5.79% to +3.38%. At +60 the interval vs frequencies included zero. The +15 moderate/heavy threshold score improved 18.45% over frequencies. The +15 sample included 787 Dry, 4 Few drops, 45 Light, 58 Moderate and 69 Heavy proxy labels. Its 813 ambiguous low-end labels allow the absolute RPS gain vs frequencies to range from −0.003405 to +0.006845. Thus the favorable headline score on proxy labels cannot establish physical five-class skill. Observations at home or a collocated sensor sensitive to trace precipitation would supply independent labels.

Keep the growth mixture as the first strong benchmark. More source validation is needed for Few drops. Neither model is promoted to live inference.

## Reproduction

Run from the project root with Python 3.11+ and NumPy in the evaluation environment:

```sh
python research/31-classes/evaluate_classes.py
python -m unittest discover -s research/31-classes
```

[scores](scores.json) · [timestamped predictions and labels](predictions.csv.gz) · [fitted model](model.json)
