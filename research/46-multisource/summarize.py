"""Build the descriptive tables from both scored calendars and the frozen selection."""
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
LEADS=("15","30","60")


def load(name):
    return json.loads((HERE/f"{name}.json").read_text())


def generate():
    sel,con = (load("results-"+s) for s in ("selection","confirmation"))
    rows=con["results"]
    kind=sel["kind"]
    display={"1. Local gauge transitions":"1_transition","2a. Wind and donors":"2_wind",
        "2b. Radar motion and donors":"2_radar","3a. Incoming radar path":"3_path",
        "3b. Incoming radar and wind disagreement":"3_wind_path",
        "4a. Stationary IR":"4_static","4b. Moving-path IR":"4_moving",
        "5. Humidity and pressure":"5_surface","6a. All inputs, linear":"6_all_linear",
        "6b. All inputs, boosted trees":"6_all_tree","Frozen echo strength":"strength"}
    text=["# Multisource experiment results","",
          "Normalized five-class RPS on active-weather Coast gauge cases. Lower is better. "
          "Scores include the phase 43 fallback on eligible archive issues where a required source was unavailable. "
          "The columns for the two calendars weight the three leads equally.","",
          "| Configuration | February mean | Later mean | Later +15 | Later +30 | Later +60 |",
          "|---|---:|---:|---:|---:|---:|"]
    def table_row(label, s, c, key):
        v=[c[h][key] for h in LEADS]
        return "| "+label+" | "+" | ".join(f"{n:.6f}" for n in
               (sum(s[h][key] for h in LEADS)/3,sum(v)/3,*v))+" |"
    text.append(table_row("Frozen specialist blend",sel["results"]["1_core"]["leads"],rows["1_core"]["leads"],"ref_rps"))
    for label,n in display.items():
        text.append(table_row(label,sel["results"][n]["leads"],rows[n]["leads"],"active_rps"))
    text+=["","## Frozen selection and later verification","",
        f"The earlier development block chose the {kind} learner for the all-input comparison. "
        "The table shows the best eligible challenger per lead on February data, frozen before confirmation. The +30 challenger already lost to the finalist in February; that lead retained the reference.","",
        "| Lead | Selected | Later Δ RPS vs finalist (95% paired interval) | Later wet RPS, finalist → selected | Dry-case wet probability change, active / quiet | Storm blocks improved |",
        "|---|---|---:|---:|---:|---:|"]
    for h in LEADS:
        n=sel["winners"][h]
        r=rows[n]["leads"][h]
        deltas=list(r["storm_rps_deltas"].values())
        lo,hi=r["delta95"]
        text.append(f'| +{h} | {n} | {r["active_rps"]-r["ref_rps"]:+.6f} ({lo:+.6f}, {hi:+.6f}) | '
                    f'{r["wet_rps_ref"]:.5f} → {r["wet_rps"]:.5f} | '
                    f'{100*r["active_dry_risk_delta"]:+.2f} / {100*r["quiet_dry_risk_delta"]:+.2f} pp | '
                    f'{sum(x<0 for x in deltas)}/{len(deltas)} |')
    text+=["","## What each source added","",
        "The differences below compare equally equipped learners at +15/+30/+60 on active timestamps with the required inputs. Negative favors the first model. "
        "The tree and linear learners both correct the same historical finalist. Source removal comparisons refer to the extra features above that finalist.","",
        "| Model compared with its control | February matched Δ RPS by lead | Later matched Δ RPS by lead | Later matched wet rows by lead |",
        "|---|---:|---:|---:|"]
    controls=[("1_transition","1_core"),("2_wind","2_donor"),("2_radar","2_radar_control"),
        ("3_wind_path","3_path_control"),("4_static","4_control"),("4_moving","4_static_matched"),
        ("5_surface","5_humidity"),("5_surface","5_pressure"),("6_all_"+kind,"6_core_"+kind)]
    for n,ctl in controls:
        diff=[]
        for batch in (sel["results"],rows):
            a,b=(batch[k]["leads"] for k in (n,ctl))
            diff.append(" / ".join(f'{a[h]["matched_rps"]-b[h]["matched_rps"]:+.6f}' if
                        a[h]["matched_rps"] is not None and b[h]["matched_rps"] is not None else "—" for h in LEADS))
        text.append(f'| {n} vs {ctl} | {diff[0]} | {diff[1]} | '+
                    " / ".join(str(a[h]["matched_wet"]) for h in LEADS)+" |")
    text+=["","The JSON outputs include onset, cessation, wet and dry errors, reliability bins, whole-storm/dry-day paired intervals, source coverage and the other source-removal controls. "
        "The archive has six wet storms in February and five later. February contains zero heavy-rain targets. "
        "Counts across leads and nearby timestamps share outcomes. Quiet-day rates refer to dates with no verified wet target in the sampled archive.",""]
    later = load("delayed-confirmation") if (HERE/"delayed-confirmation.json").exists() else None
    if later:
        r = later["results"]["6_all_linear"]["leads"]["60"]
        text += ["## Decision", "",
                 "Retain the official phone model and the existing peak-target finalist. The +60 linear model improved RPS on both historical calendars and four of the five later storms. "
                 "It improved onset and ongoing rain but worsened cessation. At dry timestamps during active weather it raised the average wet probability by 1.52 percentage points, above the proposed one-point tolerance. Its paired RPS interval included zero. "
                 "At +15 humidity and pressure lost on confirmation. At +30 the best eligible challenger already lost on selection.", "",
                 f"Under the extra ten-minute delay on surface and infrared inputs, the same +60 fit scored {r['active_rps']:.6f} RPS. "
                 f"The dry-active risk increase was {100*r['active_dry_risk_delta']:.2f} percentage points. "
                 "Confidence intervals and the feature-removal analyses are exploratory across many comparisons.", ""]
    (HERE/"RESULTS.md").write_text("\n".join(text))


if __name__=="__main__":
    generate()
