# Prospective municipal gauge evaluation

Version 1 freezes the following rules before prospective predictions. The test asks whether additional gauges help as training labels, as inference inputs, or in both roles. This gauge-only specialist runs alongside the deployed Coast champion. The champion's operational predictions provide a separate benchmark at its own station. A positive result motivates testing a blend on new issues.

## Time and eligibility

Each issue lies on a five-minute UTC boundary. Inputs use the latest revision the collector actually stored by that issue. For each station, take a complete ten-minute rain interval ending at or immediately before issue minus 30 minutes on its native schedule. These are binary wet/dry signals. Any positive increment is wet. A missing increment makes that signal unknown.

Coast uses station 299 minute increments, Kfar uses station 275 five-minute increments, and Bet Dagan, Ashdod and Hadera use their native ten-minute increments. Read the 12 independent municipal gauges from the Phase 47 station inventory. Exclude municipal aliases 83 and 82 as well as the coarser official Coast gauge. Keep IDs scoped by provider. The model derives five categorical features from the permitted gauges: the local gauge, and nearest and any-wet readings from each of the official and municipal peer networks. Each takes wet, dry or unknown. Distance order uses the inventory coordinates. An entirely unknown feature vector abstains.

Verify the centered interval for the 15-, 30- and 60-minute targets. Its endpoints are target minus five minutes, exclusive, and target plus five minutes, inclusive. A ten-minute gauge can verify only targets aligned with its native interval. Use the latest revision available by the start of the second UTC day after the interval ends. This gives each outcome between 24 and 48 hours to arrive. Training includes only outcomes already finalized by the training-end timestamp. For scoring, show pending or missing labels in the scheduled and label-available counts. Late revisions beyond the fixed label clock cannot change these results.

## Frozen estimation and station masks

For each lead, pool training examples from the five official stations, or from all 17 stations for the label-enabled arm. Fit a conditional probability table over the five inputs. Train on four equally weighted masks: municipal inputs enabled or hidden, crossed with local gauge present or hidden. Each mask has weight one quarter. Skip all-unknown examples. Estimate the wet fraction in each observed feature group with 24 pseudo-observations at the training wet fraction. The training fraction uses add-one smoothing in each class. Use the same fraction for unseen feature combinations. There is no hyperparameter search or selection on the scoring period.

Require 20 distinct wet issue timestamps, 20 distinct dry issue timestamps and wet cases on at least three UTC issue days for each model. Report insufficient data for smaller groups. These are fitting minima. They do not establish statistical significance.

At each site and lead, score the same frozen models with municipal inference inputs enabled and hidden. This yields all four combinations of municipal training labels and inference inputs. The three station protocols are:

- **All available.** Use eligible history from the target and its peers.
- **Known-station outage.** Use the network fit and hide the verification station's measurements before constructing local and peer inputs.
- **Unseen station.** Fit a separate network after excluding that station's labels and removing all its measurements before feature construction at *every* training site. Apply the same exclusion at inference. Its future observation is used only to verify its own prediction.

## Issuance, reports and operational use

Use the same cache directory as the collector. It must contain `sources.sqlite3`. Use ISO-8601 bounds with explicit offsets on five-minute boundaries. For a fit, training end must be at or before the command time. Record chosen training dates and the model digest before starting confirmation. For manual fits, register training dates and confirmation dates before viewing outcomes. For the standing study use its fixed confirmation calendar. Keep model and receipt files on persistent storage. The commands below illustrate a fixed January confirmation; substitute dates for the actual deployment and fit.

```sh
r=research/50-live-inputs/prospective.py
cache=/data/sources
model=/data/municipal-2027-01.json
python "$r" --root "$cache" status
python "$r" --root "$cache" fit --model "$model" --start 2026-12-11T00:00Z --end 2027-01-01T00:00Z
python "$r" --root "$cache" shadow --model "$model"
python "$r" --root "$cache" score --model "$model" --start 2027-01-01T00:05Z --end 2027-02-01T00:00Z
```

For the standing study, record enrollment once before viewing scores. The entire model family has **one fixed 14-day training window** beginning at enrollment. Schedule the command daily at 02:00 UTC under a non-overlapping lock. Its first execution after the calendar cutoff freezes all groups using that interval, even when every group is immature. Individual groups use their own support criteria and abstain when immature. The first scheduled confirmation slot is the first UTC midnight at least 24 hours after the training cutoff. All groups share this calendar regardless of which stations report rain. A delayed fitting job retains the original training and confirmation dates. The scoring denominator includes any scheduled slots missed while the job was down. This study has one model artifact and no refit. Each later daily call returns the same digest.

```sh
python "$r" --root "$cache" daily-fit --model "$model" --start 2026-12-11T00:00Z
```

Fitting publishes the model file atomically and refuses to overwrite it. A frozen artifact with zero ready groups represents an all-abstention result. Schedule `shadow` once per minute after a successful fit. The command forecasts only the current issue and refuses a fit from the same unfinished training interval. It writes one immutable prediction packet per model digest and issue into the receipt store. Retrying an issue returns the original packet. Issue jobs never query future outcomes. Late jobs cannot write predictions for elapsed issues.

The score report includes scheduled slots, archived issues, candidate coverage, label coverage, wet/dry Brier error, calibration, and all four arms' common-case counts and errors. Its pooled role comparisons share the same station, issue and lead across all four arms. They are weighted by observed cases, so inspect the station/lead rows as well. The actual production Coast snapshot is read from the `production_coast` archive and compared only at Coast in the all-available protocol. Its capture timestamp must precede the start of each verifying outcome window. An uncaptured issue remains unavailable, even if the shadow publisher reconstructed it. The policy score uses the candidate when available and the published champion when the candidate abstains there. Other stations and holdouts report abstentions independently to preserve their station mask. The fallback score is a simulation, not a claim that the candidate was served.

Positive paired improvement means lower candidate Brier error. Resample paired UTC issue days with replacement (1,000 draws, seed 50). Report the 2.5th and 97.5th percentiles after at least seven paired days with wet labels on at least three. Nearby days and gauges can share a storm; this interval measures day-block variability. Inspect event diversity before drawing a promotion conclusion. No command automatically changes the serving model.
