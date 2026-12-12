# Sampling dry minutes for coastal +15-minute verification

Every design kept all wet targets and used the same number of dry targets per date. Each sampled dry target represented its stratum in proportion to its inverse inclusion probability. For each complete matched calendar, we compared 2,000 simulated sample rankings with the known full-calendar ranking. The third design learned its near-to-far allocation on winter 2025 and froze it before transfer. Proximity to a gauge tip is retrospective information used only to select evaluation examples.

| Calendar | Matched | Wet | Dry sampled | Wrong ranking, uniform | Wrong ranking, half near showers | Wrong ranking, learned | Change in standard error, learned vs uniform |
|---|---:|---:|---:|---:|---:|---:|---:|
| winter | 14,622 | 146 | 513 | 3.85% | 2.25% | 1.60% | -15.7% |
| january | 3,446 | 9 | 122 | 3.20% | 0.00% | 0.00% | -47.8% |
| march | 2,817 | 1 | 102 | 17.60% | 28.35% | 30.30% | -20.6% |
| february | 6,374 | 26 | 227 | 29.10% | 30.50% | 29.20% | -36.6% |

Keep the full matched census as the reference whenever feasible. A stratified sample can reduce sampling variance while still frequently choosing the wrong model when the true difference is small. These simulations quantify sampling uncertainty conditional on the observed dates and available radar. They do not estimate uncertainty across future storms.

## Doubling the dry sample

A second uniform design doubled each date’s dry budget, capped at the available dry targets. All wet targets were still retained.

| Calendar | Dry targets | Wrong ranking | Reduction in standard error versus original uniform sample |
|---|---:|---:|---:|
| winter | 1026 | 0.40% | 30.6% |
| january | 244 | 4.55% | 30.6% |
| march | 204 | 29.05% | 30.6% |
| february | 454 | 30.35% | 30.6% |

## Sensitivity to individual dates

For each full matched calendar, remove all targets on one local date and recompute weather-block Brier skill relative to growth. Adjacent days can belong to the same storm.

| Calendar | Full-calendar skill | Dates whose omission reverses the ranking | Most influential omitted date | Skill without that date |
|---|---:|---:|---|---:|
| winter | +2.67% | 0/56 | 2025-01-24 | +3.07% |
| january | +5.22% | 0/13 | 2026-01-29 | +3.06% |
| march | -1.83% | 1/15 | 2026-03-15 | +4.14% |
| february | +1.11% | 0/28 | 2026-02-24 | +2.29% |
