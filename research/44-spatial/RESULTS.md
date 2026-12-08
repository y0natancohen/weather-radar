# Spatial verification of peak rain and radar motion

The locked February Coast choice was **persistence**. Compare active five-class ranked probability score on the same peak-rain labels. Each lead has equal weight. Earlier Coast training used 2,017 / 2,021 / 2,015 matched examples for +15 / +30 / +60. Candidates and dates were selected before confirmation. These historical storms have appeared in past experiments. Production serving has not changed.

| Calendar / Coast | Frozen blend | Strength | Persistence | Both |
|---|---:|---:|---:|---:|
| selection | 0.01640036 | 0.01650198 | 0.01639962 | 0.01649695 |
| confirmation | 0.07357 | 0.07272 | 0.07363 | 0.07275 |

## Later-calendar station verification

Direct scores below use explicit complete ten-minute windows. Each row shows active examples per lead, active RPS averaged over the three leads, and a paired 95% date-bootstrap interval for the selected-minus-frozen RPS difference where the calendar has dense gauges. Negative differences favor the selected model. Missing and unsupported observations are excluded. The sparse gauges preferentially report wet minutes, making their direct scores unsuitable for all-weather comparisons.

| Station | Active cases +15/+30/+60 | Frozen | Locked | Interval |
|---|---:|---:|---:|---|
| coast | 529/536/541 | 0.07357 | 0.07363 | -0.00001 / +0.00014 |
| bet_dagan | 8/8/8 | 0.59121 | 0.59286 | — |
| ashdod_port | 5/5/5 | 0.52688 | 0.52781 | — |
| nahshon | 509/515/515 | 0.09171 | 0.09195 | +0.00004 / +0.00040 |
| ariel | 528/533/529 | 0.06519 | 0.06539 | +0.00003 / +0.00035 |
| qarne_shomeron | 10/10/10 | 0.52012 | 0.52221 | — |

The selection gain for persistence was below 0.000001. On the later calendar it failed to improve mean active RPS at any of the three densely observed stations. Intensity alone lowered that score by 1.15% at Coast, 1.66% at Nahshon and 1.47% at Ariel. This independently applied candidate had lost the Coast selection comparison. It is a prospective challenger, with no promotion from these results.

The [per-storm scores](storm-scores.csv) give date ranges, counts, and paired model RPS for each dense station and lead. At +15, persistence improved on four of five scored Coast episodes and tied on one, yet lost overall when active dry breaks and other active rows were included. The sparse channels fragment apparent episodes at every missing minute. Their wet-only cases cannot establish superiority across storms.

### Reconciled sensitivity and ungauged-site simulation

The next table uses reconciled zeros only where same-station aggregate rainfall exactly accounts for all known increments. For the input-withholding columns, local gauge observations are hidden from prediction but available for scoring. A nearest-station model borrows valid gauge history. A motion-weighted model discounts the donor adjustment by how far the estimated rain trajectory misses the target. Both revert to the radar-only model without usable donor data. These columns use calendar RPS to avoid conditioning the evaluation on access to a hidden target gauge. Values are specific to this archive coverage.

| Station | Frozen active | Locked active | Radar-only calendar | Nearest gauge calendar | Motion-weighted calendar |
|---|---:|---:|---:|---:|---:|
| coast | 0.07357 | 0.07363 | 0.03450 | 0.03369 | 0.03450 |
| bet_dagan | 0.09258 | 0.09279 | 0.04371 | 0.04276 | 0.04371 |
| ashdod_port | 0.08041 | 0.08054 | 0.03538 | 0.03518 | 0.03538 |
| nahshon | 0.09171 | 0.09195 | 0.04170 | 0.04120 | 0.04169 |
| ariel | 0.06519 | 0.06539 | 0.03058 | 0.02876 | 0.03046 |
| qarne_shomeron | 0.09062 | 0.09078 | 0.04080 | 0.03999 | 0.04082 |

## Radar-only spatial benchmark

Nine fixed locations cover a 4 × 4 km square in central Tel Aviv, spaced 2 km apart. CSI counts hits divided by hits plus misses plus false alarms. Higher is better. The verifying label comes from a future observed radar frame. Forecast inputs use only four preceding frames. The raw last scan is ten minutes older than forecast issue. Adjacent pixels share storms and cannot be counted as independent replications.

| Calendar | Lead | Matched location-times | Repeat last echo CSI | Advected echo CSI | Cells favoring advection |
|---|---:|---:|---:|---:|---:|
| selection | +15 | 18603 | 0.223 | 0.507 | 9/9 |
| selection | +30 | 18486 | 0.122 | 0.397 | 9/9 |
| selection | +60 | 18279 | 0.084 | 0.269 | 9/9 |
| confirmation | +15 | 10431 | 0.199 | 0.438 | 9/9 |
| confirmation | +30 | 10395 | 0.171 | 0.354 | 9/9 |
| confirmation | +60 | 10377 | 0.196 | 0.176 | 3/9 |

See [wind reconstruction](WIND.md) for held-out sensor validation, [independent home observations](HOME.md) for home-specific evidence and [protocol](PROTOCOL.md) for sampling, comparators and temporal safeguards. Run the two scripts `compare.py` and `wind_proxy.py` in the locked research environment. Radar replay requires the existing IMS image archive; public station packet URLs and channel identities are in sites.py.
