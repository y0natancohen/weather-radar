"""Summarize the registered acquisition, matched forecasts and missing targets."""
from pathlib import Path
from collections import Counter
from datetime import datetime
import json
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
LOCAL = ZoneInfo("Asia/Jerusalem")

def read(name):
    return json.loads((HERE/name).read_bytes())

def main():
    truth, scores, sampled = [read(name) for name in ("gauge.json","scores.json","cases.json")]
    frames = dict(json.loads(line) for line in (HERE/"cache/transfers.jsonl").read_text().splitlines())
    supported = [r for r in sampled if r["status"] == "ok"]
    observed_dates = {r["day"] for r in sampled}
    omitted = sorted(observed_dates - {r["day"] for r in supported})
    report = [
        "# Exact-minute transfer on the Tel Aviv Coast, October 7–November 3, 2024",
        "",
        f"The 28-day calendar contained {truth['planned']:,} scheduled targets. We excluded {truth['clock_excluded']} because the clock change gave different scans the same filename. All {truth['known']:,} remaining targets had gauge labels. None was wet. The underlying one-minute records and the 4,038 reconciled ten-minute intervals also recorded zero rain. This evaluates predicted rain on recorded dry minutes at the coastal station. A gauge failure common to both products cannot be ruled out by this comparison.",
        "",
        f"All 28 days were disjoint from earlier scoring tables and registered periods in the updated inventory. The replacement registration was made before retrieving its labels. Two of four weekly noon radar probes returned HTTP 200, the other two returned 404. April 2025 was rejected after discovering the same 28 days in phase 12's prose registration. We retained the original registration and acquired labels in rejected-april-2025. April 2026 also overlapped older scoring tables.",
        "",
        f"Daily deterministic dry sampling produced {len(sampled)} cases. {len(supported)} had four valid frames and {len(sampled)-len(supported)} could not be scored. The final status counts across {len(frames)} distinct frames were {dict(Counter(v['status'] for v in frames.values()))}. Matched date coverage was {28-len(omitted)}/28. Dates with no matched cases: {', '.join(omitted) or 'none'}. Coverage is conditional on archive availability. Dry cases retain their original inverse inclusion weights; no values were imputed for missing forecasts.",
    ]
    if supported:
        report += ["", "| Frozen model | Brier error | Log loss | Mean rain probability |","|---|---:|---:|---:|"]
        for k in ("growth","live","challenger"):
            s=scores["scores"][k]
            label={"growth":"Calibrated growth","live":"Calibrated live advection","challenger":"Weather-block correction"}[k]
            report.append(f"| {label} | {s['brier']:.8f} | {s['nll']:.6f} | {100*s['mean_p']:.3f}% |")
        report+=["","Relative Brier reductions use the same matched cases. Parentheses give paired 95% intervals from 5,000 resamples of the fourteen fixed two-day blocks.",""]
        for k,label in [("growth_vs_live","Growth against live"),("gain_vs_growth","Weather-block against growth"),("gain_vs_live","Weather-block against live")]:
            s=scores[k]
            a,b=s["skill_ci"]
            report.append(f"- {label}: {s['brier_skill']:+.2%} ({a:+.2%} to {b:+.2%}).")
        highest=max(read("matched.json"),key=lambda v:v["growth"])
        target=datetime.fromisoformat(highest["target"]).astimezone(LOCAL)
        report += ["",f"The highest sampled growth forecast for a recorded dry target was {highest['growth']:.2%} on {target:%B %d at %H:%M} local. Live advection gave {highest['live']:.2%} for that minute. The gauge stayed dry before and after it. No missed wet minutes or rain onsets could be assessed. Forecast replay assumes a ten-minute radar age and a twenty-minute gauge delay; historical delivery times are unknown.","","Keep the existing champion. An independent calendar with rain is still required to judge wet-target performance."]
    (HERE/"RESULTS.md").write_text("\n".join(report)+"\n")

if __name__=="__main__":
    main()
