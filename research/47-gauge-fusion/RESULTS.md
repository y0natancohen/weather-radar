# Can a second gauge improve a rain forecast?

Recent gauge readings improved the radar forecast on three geographic and seasonal comparisons. Feeding every available source into a new model lost to radar alone. The strongest Coast result came from using those sources to adjust the existing forecast. The gain remains uncertain on new storms.

## Twenty verifying stations

The target is the probability of any measurable rain at the verifying instrument. The three leads are 15, 30 and 60 minutes. The primary target spans ten minutes ending five minutes after nominal target time. Coast requires ten observed one-minute readings. Hakfar Hayarok requires two five-minute readings. A ten-minute gauge supplies its native observation. The three personal stations require a separate 15-minute target. A missing measurement never supplies a dry label.

The five established stations are Tel Aviv Coast, Hakfar Hayarok, Bet Dagan, Ashdod Port and Hadera Port. The external ten-minute panel adds 12 locations, including Herzliya Airport, Gelil Yam, Beit Haezrakh, Blich High School, Ramat Efal and seven Tel Aviv municipal gauges. The 15-minute panel adds Givatayim, Herzliya and Tel Aviv personal stations. Each station verifies its own coordinates. Radar, surface weather, satellite, airport reports, soundings and previous-day forecasts are eligible predictors. The [source inventory and repeat instructions](README.md) document their clocks and coverage.

## Pooled models and geographic transfer

The table shows Brier scores on issue-time active radar. Lower is better. Every station and lead has equal weight. The full-input model was the February winner among 23 candidates. The radar-and-gauges model was in the original comparison, but its consistency across the three columns was identified after scoring. All rows within a column use identical issue, location and verifying window.

| Model | Five sites · Nov 23–Dec 6 | Five sites · Mar 7–31 | 12 external gauges · Dec 7–9 |
|---|---:|---:|---:|
| Constant training wet frequency | 0.25512 | 0.20161 | 0.15579 |
| Gauge history alone | 0.18797 | 0.16134 | 0.14295 |
| Radar alone | 0.16109 | 0.11471 | 0.11717 |
| Radar + local gauge | 0.15518 | 0.11265 | 0.11703 |
| Radar + neighboring gauges | 0.15597 | 0.11313 | 0.11458 |
| Radar + local and neighboring gauges | **0.15432** | **0.11275** | **0.11438** |
| All sources, standard tree size, no training masks | 0.16015 | 0.11563 | 0.12133 |
| All sources, standard tree size, training masks | 0.16222 | 0.11717 | 0.11743 |
| All sources, February-selected deeper tree | 0.16307 | 0.11831 | 0.11860 |
| Active forecasts / wet forecasts | 15,517 / 4,222 | 10,310 / 2,210 | 4,938 / 814 |
| All forecasts with complete target measurements | 41,808 | 71,062 | 9,477 |

The radar-and-gauges gain over radar was 4.2%, 1.7% and 2.4%, respectively. The paired 95% gain interval was −0.00146 to +0.00739 in November–December and −0.00076 to +0.00800 in March. The short municipal panel supplied one contiguous network storm block. Its 4,938 active forecasts cannot establish an independent uncertainty interval. Across all scheduled and verified forecasts, the February-selected model also lost to radar on all three panels. Adding ten minutes to observed-input delays increased its Brier loss by 0.01505, 0.00902 and 0.00885 on the original active cases.

**Permanently unseen locations.** In each of five fits, the target station supplied neither training labels nor features, including surface observations and gauge-derived neighbor statistics. Model selection used the four remaining sites. February selected radar alone in three folds, all sources at Hadera and the model without rain meters at Kfar Yarok. Combined, those choices scored 0.15969 against the corresponding fold-specific radar baseline of 0.15959 in November–December. In March they scored 0.11268 against 0.11339. Both paired intervals include zero. For a previously seen station with its current observation hidden, pooled selection scored 0.15973 against 0.16109 in November–December and 0.11839 against 0.11471 in March. The two questions yield different results. [Scores by site, lead, data availability and delay](scores.json)

**Personal stations.** The separate 15-minute model trained on compatible Coast and Kfar observations. February selected radar alone. On 815 active forecasts, including 79 wet forecasts at three new personal stations, radar scored 0.07972 and the standard all-source masked model scored 0.08679. The personal stations' samples end one minute before the model's nominal verifying boundary. Their short records and differing gauge resolution limit the comparison.

## Does Kfar Yarok help Tel Aviv Coast, and vice versa?

For each direction, freeze the radar-and-gauges model trained with the verifying station permanently excluded. At prediction, expose only the named donor's delayed gauge history, then hide it and repeat. Radar, model parameters and target timestamps are identical. Positive values mean that giving the model this one additional gauge reduced Brier loss.

| Available donor → verifying target | Nov–Dec gain [paired 95% interval] | March gain [paired 95% interval] |
|---|---:|---:|
| Kfar Yarok → Tel Aviv Coast | +0.00558 [+0.00069, +0.00754] | −0.00041 [−0.00530, +0.00551] |
| Tel Aviv Coast → Kfar Yarok | +0.00856 [+0.00028, +0.00949] | +0.00524 [−0.00146, +0.01034] |

A second gauge helped in both directions in the late-autumn replay. Only the Coast-to-Kfar direction retained a positive point estimate in March. This comparison isolates the change in model predictions when the input is available. Future storms are needed to establish its typical benefit. [Four paired experiments](paired-gauges.json)

## Can all sources improve the existing Coast forecast?

The established reference combines radar motion with Coast gauge history. Collapse its five probabilities to a wet probability and require identical target labels. A direct blend with the separately fitted multi-station model selected zero weight on that model in February. On 4,790 active November–December forecasts, the incumbent scored 0.13783 and the standalone fusion model scored 0.15398. This comparison uses the reference's own active gate. [Matched incumbent comparison](coast-comparison.json)

In a follow-up after the initial replay, we held the incumbent forecast fixed and learned a regularized adjustment to its log odds. Training used 24,057 active rows with incumbent predictions generated from earlier data. February selected the shrinkage and blending weight. A calibration-only control used the incumbent probability and lead. The all-source adjustment beat that control and improved the historical point estimate at each lead.

| Coast model | +15 | +30 | +60 | Equal-lead mean |
|---|---:|---:|---:|---:|
| Existing phase 43 reference | 0.11463 | 0.13112 | 0.16774 | 0.13783 |
| All-source adjustment | 0.10556 | 0.12347 | 0.15622 | **0.12841** |

February Brier fell from 0.04685 to 0.04625. On the later period the gain was 0.00942, or 6.8%. The 95% block interval for the gain was **−0.00074 to +0.01060**. The later mean scores for calibration alone, a gauge adjustment and a gauge-plus-radar-sector adjustment were 0.13803, 0.13566 and 0.12910. Most of the observed gain was available with gauge history and radar sectors.

On wet observations, the average predicted rain probability rose from 37.6% to 43.6%. On dry observations it also rose, from 10.25% to 12.08%. At the 211 transitions from a wet window to a dry one, mean predicted rain rose from 17.96% to 23.58%. On 210 onsets it rose from 26.98% to 31.54%. Classifying a transition compares the verifying window to the same ten-minute window shifted five minutes earlier. That 1.83-percentage-point overall dry-case increase exceeds the project's proposed one-point dry-risk tolerance. Keep the existing forecast and prospective trial. The executable all-source correction is frozen for independent testing. This binary experiment supplies no evidence of an improvement in five-class intensity RPS. [Correction results and controls](corrections.json) · [Frozen coefficients](coast-correction-fit.json)

A second February-only selection tested 20 rules for damping upward adjustments, subject to the one-point dry-risk limit on February. The selected rule used 75% of an upward adjustment unless the local gauge was wet or radar coverage was increasing. It scored 0.12869 on the later period. Dry-case probability still rose by 1.70 percentage points. A constraint satisfied on February did not carry over to the wetter period. [Dry-risk sensitivity](dry-risk.json)

## How to interpret the evidence

Training used January–March and November–December 2025. Selection used February 2026. The primary November–December 2026 calendar has appeared in earlier project studies. The March 2026 sensitivity replay was added after February selection, before examining confirmation scores. The municipal panel covers a later event with short records. The direct gauge swaps and correction study are exploratory.

The primary full-input fit had 424,806 eligible training rows and sampled 120,000 at their natural wet/dry frequency for each nonconstant fit. There were 23 candidates across seven study configurations, including five strict station folds and two pooled target widths. This yields 161 fitted baselines and candidate configurations, including seven constant baselines. The Coast follow-up separately tested three source sets, three regularization strengths and three blending weights, plus nine calibration-only settings.

The paired bootstrap resamples entire network weather blocks 1,500 times. Wet windows within twelve hours form one storm. Cases within six hours of that storm travel together across sites and leads. Remaining dry cases travel by roughly daily blocks anchored to the panel clock. The primary five-site comparison has nine represented blocks, four associated with wet spells. March has twenty, eight associated with wet spells. Small-block intervals are approximate. Counts of site–lead forecasts exceed the number of independent weather events.

Radar was available on 95.6% of the verified November–December schedule and 53.4% of March. Satellite availability was 92.8% and 0%, respectively. Soundings covered 2.6% and 0%. The city panel also lacked satellite and soundings. March therefore tests transfer with missing sources as well as different weather. Archives record observation time. Real delivery timestamps for these historical feeds were unavailable. The five station exclusions remove direct and derived station data inside our pipeline. Upstream numerical forecast assimilation is outside that control.

The next discriminating result would come from freezing the radar-plus-gauges model and Coast correction before fresh storms, recording source receipt times on each issue, and checking both binary Brier and dry-case risk.
