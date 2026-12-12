# Four-member radar ensembles for Tel Aviv Coast

**Retain Phase 51. The registered STEPS blend could not be fitted.** Only 51 March issues supplied finite values across every member, step and grid cell. All 51 Coast windows at each lead were dry. The registered calibration requires both wet and dry labels. The later data supplied finite ensemble fields on 61 of 162 issues, all of which also verified dry at each lead. The registered arm therefore has no candidate Brier score, confusion counts or paired interval. Phase 51 scored 0.055335 across the 486 later issue–lead pairs.

| Lead | All wet / verified | Fully finite later windows | Wet among fully finite | Phase 51 Brier, all | Phase 51 Brier, fully finite |
|---|---:|---:|---:|---:|---:|
| +15 | 22 / 162 | 61 | 0 | 0.048621 | 0.000734 |
| +30 | 21 / 162 | 61 | 0 | 0.046538 | 0.000820 |
| +60 | 15 / 162 | 61 | 0 | 0.070845 | 0.001213 |

The registration requires finite input and output arrays. The first implementation inspected ensemble output at Coast only. Independent review identified a forecast with finite Coast values and nonfinite values elsewhere. The corrected run checks the input rates, transformed rates, velocity and entire forecast array. Of 289 issues, 54 yielded finite computed ensembles, 58 supplied blank input and a zero rain signal, 42 had nonfinite forecast values only away from Coast, 121 had a nonfinite forecast value at Coast, and 14 failed the internal temporal autocorrelation calculation. The physical radar input was available at every sampled issue.

## Sensitivity allowing nonfinite values away from Coast

This reproduces the original score under its actual eligibility rule. Adding the calibrated STEPS probability raised mean Brier loss from 0.055335 to 0.056584 on 486 matched forecasts. It missed one more wet window at +60 with the same 14 false alarms. This sensitivity also missed the registered direction of improvement. The paired 95% interval for candidate minus incumbent Brier was −0.001086 to +0.004400, resampling the 16 UTC issue dates. These previously studied dates provide retrospective evidence.

| Lead | Wet / verified | Usable ensemble forecasts | Phase 51 Brier | Blend Brier | Phase 51 misses / false alarms | Blend misses / false alarms |
|---|---:|---:|---:|---:|---:|---:|
| +15 | 22 / 162 | 84 | 0.048621 | 0.049327 | 7 / 5 | 7 / 5 |
| +30 | 21 / 162 | 84 | 0.046538 | 0.049433 | 4 / 7 | 4 / 7 |
| +60 | 15 / 162 | 84 | 0.070845 | 0.070992 | 8 / 14 | 9 / 14 |

The 30% alert threshold matches the registration. The November 23–December 6 score worsened from 0.058203 to 0.059651. December 7–8 improved from 0.037080 to 0.037068. Both calendar scores include the Phase 51 fallback on unusable issues.

**Coast-pixel availability and calibration.** The archive supplied 1,156 scans for all 289 sampled train and test issue times. STEPS yielded 96 usable forecasts on nonblank fields. Another 58 blank fields yielded zero ensemble rain frequency. For 121 issues at least one Coast member value was nonfinite within the fifteen forecast steps. STEPS reported nonfinite input to its temporal autocorrelation calculation on 14 further issues. We abstained on the entire ensemble for these 135 issues. Missing numerical forecasts were never scored as dry.

March provided 70 usable calibration forecasts at each lead, with just two wet cases each. At +60, only 3 of the 15 wet test windows had a usable ensemble. Across the 84 usable +60 forecasts, Phase 51 scored 0.024527 and the standalone calibrated ensemble scored 0.033232. This sample does not resolve whether a different field size, availability policy or a longer calibration archive could improve skill.

**Radar input.** The IMS radar colorbar pairs all 16 RGB colors used by the archive decoder with numerical marks in mm/h. We used those discrete marks and spatially averaged a crop onto a 96 × 96 approximately one-kilometer grid. The graphic has quantized intensities. The input is an estimate of rain aloft at five-minute intervals. The Coast gauge measures the target at ground level. [IMS color table](https://ims.gov.il/en/color_bars/0)

## Pretrained LDCast status

**No paired LDCast score is available.** The published checkpoint archive is 4,939,636,073 bytes and contains two entries. The 1,617,490-byte autoencoder was extracted from the official archive and verified against its ZIP CRC. The denoiser checkpoint is 5,345,469,521 bytes uncompressed. The official ZIP and a mirror of the uncompressed weights were both probed. The complete forecasting checkpoint was unavailable at this checkpoint of the experiment. [Published model files](https://zenodo.org/records/7780914) · [Model revision](https://github.com/MeteoSwiss/ldcast/tree/267ef65619a7b19c9bfaa60cff7739f7a0415674)

A resource check exercised the upstream forecast architecture with the official autoencoder and initialized denoiser on a four-frame blank 96 × 96 input. On Apple M5 Pro, one ten-iteration member took 27.28 seconds with four CPU threads and 14.65 seconds on Metal. One member at the published fifty-iteration default took 46.14 seconds on Metal. Each generated 20 five-minute frames. At that measured rate, evaluating four members at 289 origins would take about 14.8 hours of sequential inference, excluding download and model setup. The timings describe this device and input shape. They provide no evidence about forecast quality. The STEPS evidence concerns its own numerical availability and Coast calibration.

## Reproduction

Use the locked project environment and supply the phase 49 cache containing the frozen phase 47/48 inputs. Pass the parent directory of the original archived IMS radar imagery and the phase 47 supplemental scan directory. The script inventories timestamped PNG files recursively and rejects conflicting copies. The [scores](scores.json) include the registered coverage and class-support checks, matched Phase 51 scores, the separately identified Coast-pixel sensitivity and SHA-256 digests of the scans and reference rows.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  uv run --locked python research/56-radar-ensembles/run.py \
  "$COAST_CACHE" "$ORIGINAL_RADAR_ROOT" "$SUPPLEMENTAL_SCANS" --output /tmp/steps-coast.json
```

[Reproduction script](REPLAY.md) · [Standalone evidence report](report.html)
