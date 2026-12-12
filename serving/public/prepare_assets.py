"""Stage the shared forecast page and its browser assets for the Worker."""
from pathlib import Path
import shutil

root = Path(__file__).resolve().parent
assets = root / ".assets"
if assets.exists():
    shutil.rmtree(assets)
assets.mkdir()
for name in (
    "index.html", "bars.js", "app.js", "style.css", "observations.js",
    "replay.html", "replay.js", "replay.css", "manifest.webmanifest",
    "sw.js", "icon-192.png", "icon-512.png",
):
    shutil.copyfile(root.parent / name, assets / name)
