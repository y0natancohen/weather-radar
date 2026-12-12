# Does recent rain identify when to change the Coast blend?

Registered December 12, 2026 before scoring the candidate. The champion is the frozen full-strength Phase 51 model. Both historical November–December blocks have been examined in earlier work.

## Forecasts

Use the existing Phase 51 replay at +15, +30 and +60 minutes. Reconstruct Phase 49's fixed 75/25 recipe from the same five official stations and radar used by the production baseline. The fixed recipe assigns 75% to the Phase 47 reference correction and 25% to the equally weighted mean of eight expert groups. As a control for merely mixing two forecasts, take the arithmetic mean of Phase 51 and the fixed recipe.

The candidate selects Phase 51 when at least two of three independent measurements favor continuing or approaching rain, and selects the fixed recipe otherwise. The measurements are increasing western-sector radar coverage over the ten minutes ending ten minutes before issue, any positive Coast minute in the fifteen minutes ending twenty minutes before issue, and at least two of the four other official gauges reporting positive rates for the thirty minutes ending thirty minutes before issue. Require both radar samples, all fifteen Coast minutes, and rates from at least two peer gauges. When the gate lacks any required input, use Phase 51. Quiet forecasts retain Phase 51. All source timestamps use the Phase 51 historical delay assumptions. This deterministic experiment fits zero parameters.

## Evaluation and decision

Score every matched Phase 51 forecast in the November 23–December 6 and December 7–8 panels. Count the wet outcomes and correct rain calls, false positives, false negatives and correct dry calls at 30%. Score both historical panels separately and together. Use mean Brier error with equal weight for the three leads, pairing on issue and lead. Report changes against the champion with 95% paired intervals from 3,000 resamples of whole UTC issue dates, seed 5201. Cross-midnight storms can span adjacent resampling units. Report onset, continuing rain, cessation and continuing dry classifications by comparing complete gauge windows five minutes apart.

Also assess +60 detection at the champion's 30% false-positive count. For each arm, lower its threshold as far as possible without exceeding that many dry-outcome alerts; ties move together. This diagnostic uses verification labels to compare rankings and does not set an operational threshold.

Stop after one untuned candidate and the three frozen controls. A candidate advances to a fresh-storm comparison if it improves overall Brier against both individual forecasts and the unconditional mixture, and catches more +60 wet windows at the fixed false-positive budget than the champion. An improvement needs prospective corroboration with actual source receipts to change production. If the historical gates fail, retain Phase 51 and record the failed conditions.
