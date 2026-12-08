# Pixel histories around missed rain and false alerts

The previous best challenger made 2,714 false-positive and 1,318 false-negative 15-minute pixel forecasts in central Tel Aviv on 543 accepted development starts from 24 November through 21 December 2025. The center contains 256 pixels per start. All labels below are graphic radar echoes. Neighboring pixels in one storm share weather.

![Eight forecast errors and their observed radar sequences](error-atlas.png)

Each patch is 15 × 15 radar pixels. The orange square marks the same geographic pixel from 15 minutes before issuance until 30 minutes after. The outlined forecast column is what the model predicted for the +15 observation immediately to its right. Times in the row labels are the original issue times in Tel Aviv.

| Observed at +10, +30 | False alarms (dry at +15) | Misses (wet at +15) |
|---|---:|---:|
| Dry, dry | 958 | 501 |
| Dry, wet | 447 | 344 |
| Wet, dry | 847 | 209 |
| Wet, wet | 462 | 264 |

On 30 November at 10:00, the predicted front stayed north of the marked pixel. The observed echo reached it at +15 and had moved away by +30. On 15 December at 13:00, an echo advanced from the lower left and reached the pixel by +15, earlier than the predicted boundary. A forecast-time test could allow a larger motion uncertainty band along the leading edge and check how many extra false alarms that introduces.

On 14 December at 07:00, the pixel lay within rain at +10, but a break crossed it by +15. On 10 December at 07:00, a dry gap at +15 appeared between wet scans. In both cases, the smoothed projection filled the marked pixel. A candidate can preserve narrow gaps when recent upstream scans repeatedly show them. Testing that hypothesis requires scoring both missed and spurious gaps.

Across all central misses, 743 of 1,318 (56.4%) had an entirely dry 5 × 5 neighborhood at issuance. Among false alarms, 669 of 2,714 (24.6%) had the same flag. These conditional error counts motivate examining incoming motion and the upstream echo history. They do not establish that a simple dry-neighborhood veto improves the forecasts. The maps also cannot separate tracking error, growth, dissipation, and radar measurement variation on their own.

Each example represents one of the eight observed classes. Within a class, the selection procedure minimizes squared distance to its component-wise median across forecast score, current local wet fraction, and observed pixel states from −15 through +5 minutes. It selects rare classes first and uses unique calendar dates. The +5, +10, +15, and +30 observations are strictly retrospective; the forecast itself sees only four scans up to issuance. The eight examples illustrate the full counts in the table. The 15-minute gap between the +15 and +30 observations leaves changes within that interval unresolved.

[Pixel coordinates, eight observed states, and forecast score](cases.json) · [Reproduce the atlas](../atlas.py)
