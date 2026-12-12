# Does radar trend agreement identify excessive rain probabilities?

No. At the exact +15-minute coastal-gauge target, the unmodified weather-block correction won on the original development validation period (weighted Brier 0.026714). Half suppression of increases when the projected radar signal failed to rise twice in succession scored 0.026881; full suppression scored 0.027114. Halving or removing every increase scored 0.026838 and 0.027037 respectively. Lower is better.

The half-strength trend gate changed 283 validation probabilities, including 79 wet targets. On December 10 at 01:20 local it helped on a dry minute by lowering 61.10% to 58.60%, although nearby minutes registered rain. At 04:15 it hurt on a wet minute by lowering 6.34% to 3.84%; every gauge minute from 04:10 through 04:20 was wet. These are the two largest changes in individual squared error, before sampling weights.

The selected configuration matched the weather-block probabilities exactly. Against the frozen growth forecast, its relative Brier improvements were 1.70% (95% paired two-day interval −0.35% to +2.69%) on the fixed panel of 788 targets, and 3.14% (+1.21% to +5.23%) on the separate spring panel of 320. The gain versus weather-block itself was exactly zero on both. Both panels had been inspected during prior studies. Retain existing inference.
