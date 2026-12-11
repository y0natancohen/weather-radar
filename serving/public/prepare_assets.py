"""Stage only the public forecast page and its shared browser assets."""
from pathlib import Path
import shutil

root = Path(__file__).resolve().parent
assets = root / ".assets"
assets.mkdir(exist_ok=True)
shutil.copyfile(root / "index.html", assets / "index.html")
for name in ("bars.js", "app.js", "style.css"):
    shutil.copyfile(root.parent / name, assets / name)
