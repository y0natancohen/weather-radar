"""Render the final date coverage and paired replay metrics from persisted scores."""
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent

def read(name):
    return json.loads((HERE/(name+".json")).read_bytes())

def main():
    coverage, scores, dense = map(read, ("coverage","scores","dense"))
    gauge, radar = map(read, ("gauge-inventory", "radar-inventory"))
    v=coverage["15"]["final"]
    lines = ["# Expanded Tel Aviv rain archive",
             "",
             f"The gauge export contains {gauge['observations']:,} direct minute observations, spanning {gauge['first_utc']} through {gauge['last_utc']} with gaps. The deduplicated radar export contains {radar['counts']['usable_forecast_origins']:,} usable origins, across the requested forecast leads.",
             "",
             f"The final +15 fit uses {v['targets']:,} distinct forecast target minutes on {v['dates']} local dates from {v['first']} through {v['last']}. February 1–28 and November 23–December 6, 2026 remain reserved. Windows crossing a holdout boundary are excluded. Historical scores simulate a forecast fit separately before each test calendar, excluding later observations. The final saved research fit uses all eligible dates outside those calendars.",
             "",
             "| Measured class | Previous training at +15 | Expanded on the original five-minute clock | Expanded on every minute | Dates contributing to the expanded fit |",
             "|---|---:|---:|---:|---:|"]
    for i,(name,prev) in enumerate(zip(["Dry","Very light rain","Light rain","Moderate rain","Heavy rain"],[1392,43,32,106,96],strict=True)):
        lines.append(f"| {name} | {prev:,} | {v['grid_counts'][i]:,} | {v['counts'][i]:,} | {v['days_per_class'][i]} |")
    have=v["matched_radar_era"]
    possible=v["gauge_eligible_radar_era"]
    lines += ["", f"Among measurable +15 training windows since December 2023, valid radar covers {have[1]:,} of {possible[1]:,} Very light cases ({have[1]/possible[1]:.1%}) and {have[2]:,} of {possible[2]:,} Light cases ({have[2]/possible[2]:.1%}). Denominators exclude the two reserved calendars and their crossing windows."]
    lines += ["","Each forecast uses the most recent four-frame radar sequence, simulated available ten minutes after its final scan. Between scans we retain the last radar projection for up to four additional minutes and verify the exact target gauge minute. Five forecasts from the same radar sequence share inputs. Different leads often verify on the same observed minute. Counts above refer to one lead only.",
              "",
              "For each positive target minute, verification uses the measured sum across five centered minutes. The wet classes correspond to 0.1, 0.2, 0.3–0.6 and at least 0.7 mm. A zero increment in the target minute receives Dry. Five directly observed minutes are required. This evaluates measurable amounts at Tel Aviv Coast. Below-resolution precipitation at home remains unverified.",
              "",
              "Expanded training uses six bins of projected radar coverage and anchors class prevalence to all fully observed training gauge windows. Each bin shrinks toward the training class frequencies. This correction addresses differences in class prevalence between the archive and the gauge clock. The choice of which radar frames survive within each class may still introduce bias.",
              "",
              "## Same 963 historical +15 forecast origins",
              "",
              "Scores are weighted ranked probability errors on five ordered classes. Smaller is better. The smaller model uses the same revised labels and the previous training dates and inverse sampling weights. Growth uses the existing calibrated probability with a training-only wet intensity mix. The original 963 test origins and their weights are preserved for each horizon.",
              "",
              "| Lead | Expanded error | Smaller model error | Gain vs smaller model (paired 95% interval) | Gain vs growth mixture | Gain vs constant | Gain vs same method, original dates |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for lead, group in scores.items():
        r=group["pooled"];lo,hi=r["ci_vs_original"]
        lines.append(f"| +{lead} | {r['expanded']:.6f} | {r['original']:.6f} | {r['gain_vs_original']:+.2%} ({lo:+.2%} to {hi:+.2%}) | {r['gain_vs_growth_mix']:+.2%} | {r['gain_vs_constant']:+.2%} | {r['gain_vs_same_method_short']:+.2%} |")
    v=scores["15"]["pooled"]
    lo,hi=v["wet_mix_ci_vs_growth_mix"]
    lines += ["", f"An exploratory variant kept the original calibrated growth wet probability and estimated the four wet intensity shares from the larger archive. At +15 its RPS was {v['expanded_wet_mix']:.6f}, versus {v['growth_mix']:.6f} with fixed training shares. Relative gain {v['wet_mix_gain_vs_growth_mix']:+.2%}, paired interval {lo:+.2%} to {hi:+.2%}. This variant was introduced after an intermediate replay on these calendars."]
    lines += ["","## Every supported minute in the reserved calendars",
              "","These unweighted replays include minutes between scan times. Scores are conditional on complete archived radar inputs and observed gauge windows. Historical frame publication times are unavailable.",
              "","| Calendar (+15) | Usable target minutes | Dry | Very light | Light | Moderate | Heavy | Gain vs smaller model |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for panel,a in dense["15"].items():
        c=" | ".join(f"{x:,}" for x in a["class_counts"])
        lines.append(f"| {panel} | {a['targets']:,} | {c} | {a['vs_original']:+.2%} |")
    rolling=read("rolling")
    mix=rolling["wet_mix"]
    main_score=rolling["pooled"]
    lines += ["","## Model decision","",f"The monthly replay trained only on earlier weather and scored {main_score['n']:,} targets on {main_score['wet_dates']} wet dates. The expanded radar model gained {main_score['skill']:.2%} over earlier class frequencies. The separate intensity-only comparison held the probability of rain fixed. The expanded wet mix scored {mix['skill']:+.2%} relative to fixed shares across {mix['n']} targets on {mix['wet_dates']} wet dates. Keep calibrated growth with fixed wet shares as the reference for new trials. The larger archive remains the dataset for future training and evaluation."]
    historic=gauge["historical_bulk"]
    lines += ["","## Earlier observations","",
              f"The [historical Israeli government rain archive](https://data.gov.il/he/datasets/meteorological_service/1minrain/4d3d86b7-e3a8-4e67-844f-ca5d4bb56052) contributed {historic['records']:,} separate records on {historic['dates']} dates from 2009–2021, with {historic['written_zeros']} explicitly written zeros. Its omitted minutes have unknown rainfall. One April 2021 storm disagreed with ten-minute totals. The five-class training set uses the modern direct observations."]
    lines+=["","## Reproduction and provenance","","Run gauge.py, external.py, backfill.py, retry_radar.py, radar.py, run.py, rolling.py, gauge_backup.py, export_pairs.py and report.py in that order in the project's evaluation Python environment. Archive collectors cache observations and receipts. The two official data sources are the [IMS minute observations](https://ims.gov.il/en/ObservationDataAPI) and [radar products](https://ims.gov.il/en/node/179). The radar product under test is the public timestamped GIS image. The official historical bulk service requires an access request. The gauge and radar inventories give the available ranges and gaps. The backfill prioritizes all measured wet training targets, sampled dry controls and full holdout calendars.","","[Paired dataset with UTC timestamps, radar features, measured amounts, labels and splits](pairs.csv.gz) · [Gauge inventory](gauge-inventory.json) · [Radar inventory](radar-inventory.json) · [Class counts and dates](coverage.json) · [Scores](scores.json) · [Full-minute results](dense.json) · [Gauge-only fallback](GAUGE_BACKUP.md) · [Rolling monthly verification](ROLLING.md) · [Five-class model](model.json)"]
    (HERE/"RESULTS.md").write_text("\n".join(lines)+"\n")
if __name__=="__main__":
    main()
