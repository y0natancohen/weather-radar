"""Render the home forecasts and later gauge labels without altering their issue records."""
from datetime import datetime
import json
from zoneinfo import ZoneInfo

LOCAL = ZoneInfo("Asia/Jerusalem")
CLASSES = ("dry","very light","light","moderate","heavy")


def render(db, path, now):
    rows = db.execute("""SELECT f.issued,f.target,f.active,f.champion,f.challenger,o.label,f.receipts
        FROM forecasts f LEFT JOIN outcomes o USING(target)
        WHERE f.site='home' AND f.slot>=? ORDER BY f.slot DESC""",(now-1440,))
    lines = ["Tel Aviv home • +15-minute forecasts • Israel local time • latest 24 hours",
             "Percentages in order: dry / very light / light / moderate / heavy. Gauge = Tel Aviv Coast.",
             "Issued               | Target | Scan  | Active | Champion (%)                       | Challenger (%)                     | Gauge"]
    def local(seconds,fmt):
        return datetime.fromtimestamp(seconds,LOCAL).strftime(fmt)
    def vector(raw):
        return " / ".join(f"{100*v:.2f}" for v in json.loads(raw))
    for issue,target,active,champion,challenger,label,raw in rows:
        scan = datetime.fromisoformat(json.loads(raw)["radar"][-1]["scan_utc"]).astimezone(LOCAL)
        lines.append(f"{local(issue,'%Y-%m-%d %H:%M:%S')}  | {local(target*60,'%H:%M')}  | {scan:%H:%M} | "
                     f"{'yes' if active else 'no':6} | {vector(champion):34} | {vector(challenger):34} | "
                     f"{'awaiting gauge' if label is None else CLASSES[label]}")
    body = "\n".join(lines)+"\n"
    if path.exists() and path.read_text()==body:
        return
    tmp = path.with_suffix(".tmp")
    tmp.write_text(body)
    tmp.replace(path)
