# Does the coastal model transfer to Bet Dagan?

At a 15-minute horizon with a ten-minute-old radar scan, the frozen Tel Aviv Coast growth model produced **3.87% lower Brier error** than the frozen coastal calibrated-live reference at Bet Dagan. Both coastal probability mappings were used as fitted. Radar was sampled at the inland gauge coordinate (32.0073° N, 34.8138° E), corresponding to grid column 38, row 47. The coastal gauge is column 30, row 37. [IMS station metadata](https://ims.gov.il/he/node/184)

| Verification period | Available origins / sampled origins | Wet minutes / wet dates | Reference Brier | Growth Brier | Relative reduction |
|---|---:|---:|---:|---:|---:|
| 1–28 February 2026 | 334 / 395 | 16 / 3 | .001994 | .001859 | 6.77% |
| 23 November–6 December 2026 | 629 / 642 | 153 / 5 | .033439 | .032258 | 3.53% |
| Both | 963 / 1,037 | 169 / 8 | .012590 | .012103 | 3.87% |

The pooled paired 95% interval for absolute Brier reduction was +.000113 to +.000948. Log loss improved from .04798 to .04524. The analysis uses the same 42 calendar dates as the coastal verification, so this supplies a second instrument and location within some of the same storms. We used every supported coastal-sampled origin and its original coastal inclusion weight. Both Brier and log loss describe origins with usable radar. Uncertainty resamples two-day blocks within each calendar panel and conditions on the existing sampled origins.

| Query horizon | Brier reduction with a ten-minute-old scan |
|---|---:|
| +5 min | 1.35% |
| +10 min | 2.70% |
| +15 min | 3.87% |
| +30 min | 0.31% |
| +60 min | −0.85% |

Only the +15-minute interval excluded zero for ten-minute-old scans. The +60-minute result did not establish an inland benefit. All five horizons and both scan ages were specified before scoring. [All scores, paired intervals and source checks](second-station.json)

## How the exact-minute ground outcomes were verified

IMS one-minute archive station 212 reports positive rain increments with sparse records. The confirmation archives contained zero explicitly reported dry minutes. For each station-54 ten-minute observation, we compare the observed accumulation to the sum of recorded station-212 increments in the ten individual minutes ending at that time. When the nonnegative increments account for the entire recorded rainfall, each other minute in the block has zero recorded rain. A missing aggregate or unmatched total leaves those other minutes unknown. The gauges report measurable increments, so drizzle below instrument resolution can be missed. [Example minute export](https://ims.gov.il/en/envista_station_data_time_range/212/Rain_1_min/202602010000/202602080000/1/W/C/M/W)

All 6,048 confirmation blocks reconciled. This included 40 wet ten-minute blocks and 120 positive minutes in February, and 285 wet blocks and 1,056 positive minutes from November 23 through December 6. The same check for training and selection accepted 161,250 minutes, with three missing ten-minute totals across the three periods. Round-tripping between local radar time and UTC used fixed winter time for all five periods. The transfer uses the same dates, exact-minute target, ten-minute primary radar age, and five-minute age sensitivity as the coastal study.
