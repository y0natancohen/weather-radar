# One Coast dataset and the roles of its rows

The table describes the original history. The [Coast motion release](../84-dec29/RELEASE.md) retains those assignments and adds 126 on-time issues from December 29 for decision fitting only. It uses 782 issues for the future anchors and 1,343 for the nine intermediate leads.

The [December 30 archive](README.md) contains **21,515 distinct UTC issue times**. Each issue has one identity and can have several uses. Of those issues, 21,443 have all four outcomes, and 1,217 have the matched Coast replay needed for the published comparison. The remaining issues lack that replay. Completeness of radar and gauge observations alone does not establish forecast eligibility.

The official model comparison and the release of rain decisions do different jobs. Only the **benchmark** rows rank forecasts. The **cutoff fit** rows determine the binary rain decisions after selection. Their scores document sensitivity and in-sample decision quality. Do not give the two roles equal votes, pool them into an official score or treat either as an untouched test.

## How the split was made

The split follows time, with whole issues and no random percentage allocation. There are two historical training procedures to distinguish.

| Use | Observed coverage | What the rows did |
|---|---|---|
| Full-input Coast training | 1,333 issues, Oct 14, 2024 – Feb 1, 2026 | Historical binary refits had 3,999 future targets, 144 wet. This is the training schedule for those refits. Component models also have their own training records. |
| Matched forecast benchmark | 561 issues, Nov 26 – Dec 6, 2026 | The original comparison had 1,683 future targets, 436 wet. The unified comparison scores 2,244 targets including Now. Only this role determines the official RPS. |
| Matched rain cutoff fit | 656 issues, Dec 12–18, 2026 | The release fitted one inclusive F1 cutoff per future anchor. There were 1,968 future targets, 168 wet. The probability forecast is unchanged by this operation. |
| Regional model training | 5,460 / 5,456 / 5,456 eligible issue–lead pairs | The regional fits train on periods ending before Jan 1, 2026 local time. Counts are for +15 / +30 / +60. |
| Regional validation | 2,721 per lead | January–June 2026 local time. The actual observations have gaps. This period supported development and some final refits. |
| Regional test | 3,465 per lead | From July 1, 2026 local time. This measures the regional components. Some of the same issues also have matched forecasts. |

The [archive inventory](counts.md) counts unique issues with any eligible lead. The training and test totals by lead above count individual eligible targets. The regional source archive shares 814 keys with the matched replay. Adding the source counts would double count observations.

### Coast schedule

The [builder](../coast-benchmark/build.py) uses UTC minutes. For training, issue +65 min must precede April 1, 2026. For evaluation, the issue must fall on or after April 2, its 30-hour lookback must start on or after April 1, and issue +65 min must precede December 9. This makes April 2 at 06:00 the first possible evaluation issue. Availability reduces the actual coverage to nine dates. The manifest records a complete dry day from February 1 at 23:06 through February 2 at 23:05 UTC separating the selected weather.

Evaluation requires a recorded five-minute schedule, an hourly calendar or a fixed seasonal probe. Rain-triggered collection alone cannot qualify a row. Keep the issue, its input snapshot and every required lead together. Historical gauge lags and weather cutoffs follow the [input contract](../coast-benchmark/README.md#input-contract). The original binary training rows only required complete future targets. Three lack a complete four-anchor outcome in the current archive.

The [v3 builder](../coast-benchmark/freeze_rate.py) preserves the original evaluation keys. It uses the strongest three-minute mean inside five complete centered minutes. The [judge](../coast-benchmark/DECISIONS.md) weights Now, +15, +30 and +60 equally. The champion scores 0.06421029. Previous v7 scored 0.06534854 on those keys. Past work already used these targets to select models and fit [station and regional weights](../70-dual-hour/README.md). This is a reproducible benchmark with selection bias.

The [release refit](../82-quarter/release82.py) uses a disjoint time interval for fitting the matched future cutoffs. The first fit issue must be more than 64 minutes after the final benchmark issue to prevent overlapping verification minutes. The [receipt replay](../72-five-minute/COAST.md) grew from 569 to 656 matched issues. Its role is specific to the three future anchors. The grid, Now and intermediate leads have their own fitting eligibility. In the archive, positive provenance codes in `matched_split` identify the matched rows. Code 1 denotes benchmark membership and code 2 denotes cutoff fitting.

### Regional and station models

The [regional split](../58-future/replay.py) uses midnight in Asia/Jerusalem for January 1 and July 1. At each lead, the first input is issue −25 minutes and the final gauge reading is issue + lead +2 minutes. Rows straddling a boundary are excluded for that lead. The [regional replay](../65-transitions/panel.py) also requires valid labels and keeps sampling weights. These calendar rules are distinct from the April cutoff for the full-input station archive.

* The [quarter-weight intensity fit](../81-wet-center/models81.py) used 1,828 wet regional training pairs across the three leads, with 641, 612 and 575 by lead. If the center minute was dry it retained 25% of the design weight. Development included 638 wet pairs. The released model applies these conditional intensities only at matched +15 and +30.
* The [+60 neural occurrence component](../65-transitions/neural.py) required all lead masks, complete joint labels and the dual-flow input period beginning April 2, 2025 UTC. It used 4,502 issues. The [component audit](../83-occurrence/ARCHITECTURE.md#fitted-components-and-their-training-populations) documents the separate station models, the February combination fit, March weather correction and the Now refit.

## Audit of additions

The [issue audit](ELIGIBILITY.md) reproduced the original roles and checked the full calendar. None of the 3,389 complete additions within the evaluation window passes both collection and weather input checks. That includes all 589 after the final benchmark issue. The [input reconstruction](AUXILIARY.md) also identified 12 possible training additions under the historical coverage filter. They require a revised source inventory.

The [receipt audit](RECEIPTS.md) identifies 1,501 issues for retrospective cutoff replay. Prior [regional evaluations](REGIONAL.md) and other research already used some of these forecasts and outcomes. All additional Heavy+ forecasts in that replay share a storm used in an experimental fit. Retain the existing roles and keep all audit flags outside the decision pipeline.
