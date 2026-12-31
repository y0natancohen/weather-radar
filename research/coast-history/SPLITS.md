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

## Recommended extension, pending approval

1. Keep the existing time boundaries, target, sampling rules and use of each row. Reconstruct all required inputs for each new key from the archive. Record eligibility or an exclusion reason. Keep delayed and simulated inputs distinguishable. Apply the same criteria to the incumbent and every challenger.
2. First inspect the **589** new complete issue times from December 6 at 21:10 up to the December 9 boundary, including the original +65 minute guard. These follow the last modeled issue and precede the cutoff fit. They include 12 Heavy+ future forecasts at four distinct targets in one additional storm. Applying only these checks gives an upper bound of 1,150 benchmark issues. The 589 have historical radar without confirmed receipt times. The calendar, station history, weather fields, as-of revisions, replay parity and storm separation still need checking. Apply the eligibility rule to every qualifying time regardless of rain.
3. Audit the full historical backfill with the same rules. In the original evaluation calendar, **3,389** new issues have all four outcomes, including the 589 above. They add only six distinct Heavy+ targets. One of their three Heavy+ storm groups already contributes to the benchmark. Applying the July regional test boundary as an additional safeguard leaves 3,314 candidates. Inspect the other 75 for component training or validation overlap before deciding on eligibility. A date and a complete label alone cannot grant test status.
4. After the final match at 05:20 UTC on December 18, 2,761 new issues have all four labels, 1,501 with confirmed on-time radar. These are candidates for extending the cutoff fit after checking all forecast inputs. Including them in selection would require a reviewed change to the original calendar and a subsequent nonoverlapping cutoff fit. Do not count a storm used to fit a decision as independent evidence about that decision.
5. Before admitting rows, check issue and input hashes, overlap of training and evaluation histories, verification windows, common storms and the dry-day guard. Keep the roles of existing issues. Reproduce the incumbent on the original keys, report a coverage diff, and request approval for a versioned schedule before rebuilding. Rerun every comparator on the identical expanded keys. Preserve the previous digest for reproduction. No score from a changed schedule is directly comparable to an old score.

### Reproduce the candidate counts

Run with DATA pointing at the verified [private archive](README.md#use-the-private-npz). This diagnostic never assigns a row to a role.

```sh
uv run --offline --locked python - "$DATA" <<'PY'
import sys
import numpy as np

with np.load(sys.argv[1], allow_pickle=False) as d:
    t, y = d["issue"], d["y"]
    used = d["matched_split"] > 0
    used[d["regional_index"]] = True
    used[d["coast_index"]] = True
    eligible = ~used & (y >= 0).all(axis=1)
    end = np.datetime64("2026-12-09T00:00", "s").astype(int)
    target = t[:, None] + np.array([15, 30, 60]) * 60
    for start in ("2026-04-02T06:00", "2026-12-06T21:10"):
        mask = eligible & (t >= np.datetime64(start, "s").astype(int)) & (t + 65*60 < end)
        heavy = mask[:, None] & (y[:, 1:] >= 3)
        print(start, mask.sum(), heavy.sum(), np.unique(target[heavy]).size)
PY
```
