# Rain-onset rescue and probability calibration

The initial wet-enriched panel contained 45 observable episode starts. The spatial/temporal model detected 23, versus 30 for the original radar point rule. Keeping every pooled alert and restoring a point alert when the coast had been dry or the radar estimate rose improved first-bin recall. The 27 candidate variants did not meet the prespecified simultaneous guardrails for wet hits, onset hits and dry false alarms. The operational decision stayed with the point rule. The most promising diagnostic rescue lowered the point cutoff to .30 only on rising radar with neighboring support at or above .50, preserving both original and pooled alerts. It detected 33/45 episode starts in development and 235/279 wet bins, at a cost of 13 sampled dry false alarms versus 11 for point. The diagnostic rule was locked after determining the new gauge population, before seeing predictions or scores for the enriched new period, and was ineligible for promotion.

## Independent October–November 2026 enriched results

From 42 days, the valid candidate population comprised 73 wet and 11,986 dry gauge intervals. There were 16 incomplete gauge intervals and 27 excluded local-clock starts whose input scans could not be disambiguated across the DST change. All 73 wet cases and 327 of 380 randomly selected dry cases had usable radar. Every observed wet interval and every one of 15 episode starts had four supported input frames. Dry cases carried weight 30; all false alarm counts are raw counts among the 327 sampled dry cases. First-bin means the first observed positive gauge interval after more than 30 minutes without a recorded positive.

| Policy | Wet bins detected / 73 | False alerts / 327 sampled dry | First-bin hits / 15 | Ongoing wet recall | Weighted precision | Weighted CSI |
|---|---:|---:|---:|---:|---:|---:|
| Point cutoff .35 | 56 | 2 | 11 | .776 | .483 | .421 |
| Previous pooled rule | 61 | 1 | 12 | .845 | .670 | .592 |
| Union of pooled and point alerts | 62 | 2 | 12 | .862 | .508 | .466 |
| Diagnostic rising-edge rescue | 62 | 3 | 12 | .862 | .408 | .380 |

Only three days supplied rain to most probability bins above 5%. A single extra sampled dry alert carries weight 30. Pooled CSI's paired two-day interval for improvement over point was [0, +.50], and the rising-edge rescue interval was [−.049, +.50]. Excluding the already studied three-hourly subset left 387 cases and 71 wet bins; the qualitative ordering persisted. Keep the existing alert. The original first enriched panel favored point for onset recall, while autumn favored pooling. [Rule and gate registration](../onset-registration.md) · [Development policies](development.json) · [Locked decision](lock.json) · [Diagnostic rescue lock](diagnostic-lock.json) · [All confirmation counts, CIs and changed alert cases](confirmation.json)

## Frozen probability-only calibration

Using the earlier enriched panel, calendar-block cross-fitting compared unadjusted pooled probabilities, a global log-odds intercept and a shrunk log-odds slope plus intercept. Out-of-fold Brier scores were .01486, .01429 and .01503 respectively. The fitted intercept of −.515 lowers odds by about 40%. It does not alter any alert decision in this test.

On the independent enriched autumn panel, Brier was .00565 (raw point), .00369 (pooled) and .00345 (recalibrated pooled). The recalibration's paired Brier improvement versus pooled had a 95% interval of −.000022 to +.000682. Mean absolute binned probability error fell from .01089 to .00751 versus pooled, with a positive paired error-reduction interval of .00294–.00513. Raw point had binned error .00538, heavily influenced by the many dry cases at the low-score end. The calibrated .30–.50 bin contained 15 wet-only sample observations on three dates; the top bin contained 16 wet-only observations on a single date. Sparse sampled dry cases make mid-to-high bin frequencies volatile. These results justify continued prospective tracking of the probability candidate. Public display of a precise calibrated percentage would require more independent rainy dates and denser dry sampling. [Probability lock with out-of-fold results](calibration-lock.json) · [Calibration bins with dates, counts and intervals](calibration-confirmation.json)
