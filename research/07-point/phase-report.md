# Minute timing sensitivity for point-time probabilities

The forecast and its scan-age correction stay fixed. Each row verifies the same forecast against one minute of measured rain, displaced by the stated number of minutes from its intended target. This measures sensitivity to minute alignment. It cannot establish skill for forecasts issued off the original grid. The zero shift reproduces the registered endpoint at every horizon.

All positive on-grid strata were sampled together with one in thirty other origins. A positive off-grid gauge minute may fall in the less frequently sampled stratum. The weighted rates before and after radar filtering show how much the estimate differs from the full eligible gauge census. Two-day intervals condition on the realized sample. The primary comparison uses +15 minutes and a 10-minute-old scan.

| Panel | Shift | Wet / supported cases | Wet dates | Full wet rate | Weighted sampled rate before radar | Weighted usable rate | Reference Brier | Finalist Brier | Finalist Brier skill | 95% paired interval for Brier gain |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| february | -2 | 23 / 334 | 3 | 0.31% | 0.28% | 0.34% | 0.002233 | 0.002107 | +5.6% | +0.000001 to +0.000303 |
| february | -1 | 17 / 334 | 3 | 0.32% | 0.22% | 0.25% | 0.001744 | 0.001643 | +5.8% | +0.000001 to +0.000262 |
| february | +0 | 26 / 334 | 3 | 0.34% | 0.32% | 0.38% | 0.002584 | 0.002402 | +7.1% | +0.000001 to +0.000469 |
| february | +1 | 20 / 334 | 3 | 0.31% | 0.25% | 0.30% | 0.001951 | 0.001793 | +8.1% | +0.000001 to +0.000394 |
| february | +2 | 19 / 334 | 3 | 0.32% | 0.24% | 0.28% | 0.001505 | 0.001391 | +7.6% | +0.000001 to +0.000293 |
| november | -2 | 149 / 629 | 5 | 3.96% | 3.95% | 4.33% | 0.031788 | 0.030714 | +3.4% | +0.000108 to +0.002421 |
| november | -1 | 156 / 629 | 5 | 4.33% | 4.90% | 5.37% | 0.036776 | 0.036402 | +1.0% | +0.000066 to +0.000795 |
| november | +0 | 150 / 629 | 5 | 3.74% | 3.97% | 4.36% | 0.031857 | 0.031039 | +2.6% | +0.000203 to +0.001472 |
| november | +1 | 149 / 629 | 5 | 4.11% | 5.48% | 6.01% | 0.042956 | 0.042472 | +1.1% | -0.000348 to +0.001240 |
| november | +2 | 134 / 629 | 5 | 3.91% | 3.55% | 3.89% | 0.028707 | 0.028411 | +1.0% | -0.000079 to +0.000731 |

Each column of [phase-results.json](phase-results.json) includes all five forecast horizons, with stratified paired intervals pooled across periods. Off-grid results are exploratory.
