# Five-minute centered rain trials

The nonlinear growth model won on selection. Its confirmation gain was 12.7% relative to the serving model on the centered target. The active-only radar and gauge fit had the lowest retrospective confirmation score. Keep the nonlinear growth model as the research finalist and the active-only model as a separate challenger. The 95% paired date-bootstrap interval for finalist minus baseline RPS was −0.01693 to −0.00469. Dates within one storm can be correlated. Five confirmation storms give limited independent evidence.

| Configuration | February selection RPS | Later confirmation RPS |
|---|---:|---:|
| baseline | 0.02238 | 0.09461 |
| growth | 0.02029 | 0.08447 |
| nonlinear | 0.02013 | 0.08263 |
| radar | 0.02024 | 0.08294 |
| gauge | 0.02958 | 0.09785 |
| combined | 0.02031 | 0.08027 |
| interaction | 0.02032 | 0.08025 |
| pooled | 0.02043 | 0.08109 |
| active_fit | 0.02084 | 0.07900 |
| baseline_blend | 0.02084 | 0.08571 |
| specialist_blend | 0.02017 | 0.08106 |

## Confirmation details

| Lead | Model | Active RPS | Exact-minute RPS | Rain Brier | Forecast wet | Observed wet | Onset RPS | Stop RPS | Dec 6 active RPS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| +15 | baseline | 0.08658 | 0.05578 | 0.14774 | 5.3% | 20.9% | 0.35164 | 0.00788 | 0.12813 |
| +15 | nonlinear | 0.07127 | 0.05524 | 0.10433 | 13.9% | 20.9% | 0.27668 | 0.02226 | 0.10649 |
| +30 | baseline | 0.09469 | 0.06047 | 0.16042 | 4.6% | 20.6% | 0.38239 | 0.01259 | 0.13873 |
| +30 | nonlinear | 0.08108 | 0.05896 | 0.12238 | 13.4% | 20.6% | 0.31153 | 0.03080 | 0.12090 |
| +60 | baseline | 0.10257 | 0.06489 | 0.17491 | 3.8% | 20.0% | 0.41346 | 0.00906 | 0.16088 |
| +60 | nonlinear | 0.09554 | 0.06340 | 0.15410 | 10.0% | 20.0% | 0.36849 | 0.01591 | 0.14861 |

## December 6 at 13:00 local

The complete centered total was 0.1 mm (very light). Probabilities below use class order dry, very light, light, moderate, heavy.
- +15 baseline: 53.3%, 7.3%, 5.4%, 17.8%, 16.1%
- +15 nonlinear: 23.0%, 26.6%, 13.2%, 25.8%, 11.3%
- +30 baseline: 71.9%, 4.4%, 3.3%, 10.6%, 9.8%
- +30 nonlinear: 41.4%, 23.0%, 10.3%, 18.0%, 7.4%
- +60 baseline: 98.7%, 0.2%, 0.1%, 0.5%, 0.4%
- +60 nonlinear: 92.4%, 3.1%, 1.2%, 2.5%, 0.7%

At +15, 31 of 35 active confirmation cases in the finalist’s 80–100% rain bin verified wet; the average forecast was 81.6%. These cases are clustered within storms. No +30 or +60 forecasts from this model reached that bin. The finalist improved onset RPS at every lead and worsened stop RPS at every lead.

Training, selection and confirmation contained 76, 6 and 5 distinct gauge storm groups, respectively, with no shared groups. Calendar coverage in confirmation was 3,556 / 3,553 / 3,547 paired forecasts at +15 / +30 / +60. All table metrics use active cases unless stated. See PROTOCOL.md for target definitions and sampling limitations. The preceding experiments already examined these dates. The held-out confirmation is chronological and retrospective.

Run `uv run --locked python research/42-centered/trials.py` and `uv run --locked python -m unittest discover -s research/42-centered`. The study uses the tracked gauge and matched-pair archives.
