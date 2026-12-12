# What happened at the coastal station?

Radar intensity is the ordinal IMS legend rank (zero means no echo). The circular neighborhood has a 3 km radius. The verification scans and future gauge readings below enter only the diagnosis. Both replayed forecasts used a ten-minute-old scan and a twenty-minute gauge delay.

| Local target | +15 probability, challenger / growth | Echo coverage within 3 km at the target | Station rank at target | Measured minute |
|---|---:|---:|---:|---:|
| Mar 14, 15:35 | 53.6% / 56.1% | 0% | 0 | 0.0 mm |
| Jan 28, 13:40 | 2.1% / 2.4% | 70% | 12 | 0.3 mm |

**March false alarm.** At the last usable scan (15:10), the nearest echo was 6.8 km from the station. The model projected nearly complete coverage at the station for 15:35. It estimated a motion component of +10 pixels east and 10 pixels north per five minutes on the backtracked path. Both reached the algorithm's cap. At 15:30 the radar showed weak echo rank 2 over the station. By 15:35 the nearest echo was 3.0 km northwest; the nearest echo at rank ≥5 was 23.2 km away. The station registered zero on all 121 minutes within an hour either side of the target.

**January miss.** The last usable radar at 13:15 showed weak echo over the station. It projected a mean radar rank of 1.18 at the target. In reality the station pixel changed from empty at 13:30 to rank 3 at 13:35 and rank 12 at 13:40. The gauge received 1.1 mm in six consecutive minutes beginning at 13:39. An earlier burst had produced 0.4 mm during 13:15–13:17, after the 13:05 gauge cutoff. Those recent readings could not enter the replayed forecast.

**Motion intervention.** Re-running each forecast with identical inputs and a scaled latest flow field produced the following raw growth scores. These values precede conversion to rainfall probabilities. The prior-frame growth residual remained fixed.

| Motion multiplier | 0 | 0.5 | 0.75 | 1 (existing) | 1.25 |
|---|---:|---:|---:|---:|---:|
| March | 0.000 | 0.079 | 0.569 | 1.000 | 0.668 |
| January | 0.589 | 0.075 | 0.265 | 0.331 | 0.116 |

Halving the flow reduced the March false alarm's raw score and also reduced the January miss's score. These opposing effects motivate estimating motion uncertainty conditional on speed saturation. They do not identify the true storm motion or establish a general adjustment.

**Comparison across errors.** For the 20 highest-probability dry and all 10 wet paired minutes, the respective median forecast-time projected ranks were 1.89 and 1.89. At verification the median 3 km coverage was 13% and 79%. The radar actually showed station echo in 5/20 dry and 7/10 wet cases. At least one projected flow component reached the cap in 4/20 high-probability dry and 0/10 wet cases. These deliberately selected cases span only three wet dates and provide a hypothesis for evaluation on different storms.

[Case sequences, neighborhood distances and per-minute gauge traces](cases.json)
