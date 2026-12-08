# +15-minute rain intensity on held-out Tel Aviv storms

Keep calibrated growth with fixed wet-class shares. The selected challenger slightly improved overall ranked probability error but worsened the distinction between Very light and Light. The rule was recorded before model selection.

The six challengers all used the expanded archive’s five-minute issue grid. Training used 1,996 supported targets, including 103 Very light and 59 Light. Evaluation included every supported wet target and deterministic dry controls with inverse inclusion weights. Selection used 495 targets. The fitted coefficients were held fixed for confirmation. The three splits shared no measured storm episodes. Archived scan and gauge delivery times are simulated.

| Change | Selection RPS reduction vs champion |
|---|---:|
| Adjust wet-class shares using recent gauge history | +0.302% |
| Adjust only Very light versus Light using the gauge | +0.105% |
| Adjust only Very light versus Light using radar structure | −0.052% |
| Adjust wet-class shares using radar structure | −0.188% |
| Adjust the chance of rain using recent gauge history | −3.907% |
| Adjust both the chance of rain and intensity using the gauge | −3.619% |

The selected model retained the champion's chance of rain. It blended 35% of a gauge-based intensity adjustment into the original wet-class probabilities. It used rainfall over the previous 15 and 60 minutes and time since the last gauge increment, with a simulated 20-minute reporting delay. When the gauge history was incomplete it used the original intensity split.

| Confirmation measure | Champion | Challenger |
|---|---:|---:|
| Weighted ranked probability score, 657 targets | 0.0046613 | 0.0046541 |
| Ranked probability score on all 7,860 radar-supported targets, unweighted | 0.0162417 | 0.0162361 |
| Conditional Brier error among 40 Very light and 27 Light targets | 0.24120 | 0.24515 |

The primary improvement was 0.153% (paired seven-calendar-day 95% interval +0.040% to +0.491%). The Very light versus Light error increased 1.64%. These 67 targets came from 11 storms. Across all 13 storms, six favored the challenger on wet minutes and seven favored the champion. The overall weighted score includes dry targets. Treat the intervals as retrospective, with few wet weeks. The storm beginning on December 2 at 20:05 local had 60 matched wet targets and the largest total wet-target error reduction.

[Controlled diagnosis](DIAGNOSIS.md) · [Protocol](PROTOCOL.md) · [Selection lock](selection.json) · [Storm and class scores](confirmation.json) · [Timestamped probabilities](heldout.csv.gz) · [Fitted candidate](candidate-fit.json)
