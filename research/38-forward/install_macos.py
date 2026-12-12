"""Install a frozen local collector with a per-user launchd timer."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import plistlib
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
APP = Path.home()/"Library/Application Support/WeatherRadar"
LABEL = "local.weatherradar.forward"
PLIST = Path.home()/f"Library/LaunchAgents/{LABEL}.plist"


def main():
    os.umask(0o077)
    APP.mkdir(parents=True,exist_ok=True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replace",action="store_true",help="restart the existing collector with an updated snapshot")
    args = parser.parse_args()
    python = APP/"venv/bin/python"
    if args.replace or not PLIST.exists() or not python.exists():
        subprocess.run(
            ["uv", "sync", "--locked", "--no-dev", "--project", str(ROOT)],
            env={**os.environ, "UV_PROJECT_ENVIRONMENT": str(APP/"venv")},
            check=True,
        )
    discover = """import collector, live_inputs, score, sys, json
from pathlib import Path
root = Path.cwd().parents[1]
files = {Path(m.__file__).resolve() for m in sys.modules.values() if getattr(m,'__file__',None)}
print(json.dumps(sorted(str(p.relative_to(root)) for p in files if p.is_relative_to(root) and p.is_file())))"""
    found = subprocess.check_output([str(python),"-c",discover],cwd=Path(__file__).parent,text=True)
    files = json.loads(found.splitlines()[-1])
    files += ["pyproject.toml","uv.lock",".location.json","research/04-combination/freeze.json","research/37-transitions/lock.json"]
    hashes = {f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in files}
    digest = hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()
    dest = APP/"snapshots"/digest
    for name in files:
        output = dest/name
        output.parent.mkdir(parents=True,exist_ok=True)
        if not output.exists():
            shutil.copyfile(ROOT/name,output)
        if hashlib.sha256(output.read_bytes()).hexdigest()!=hashes[name]:
            raise ValueError(f"Snapshot checksum mismatch: {name}")
    (dest/"manifest.json").write_text(json.dumps(hashes,indent=2))
    python = APP/"venv/bin/python"
    if not python.is_file():
        raise FileNotFoundError(python)
    collector = dest/"research/38-forward/collector.py"
    subprocess.run([str(python),"-c","import live_inputs,live_gauge"],cwd=collector.parent,check=True)
    config = dict(Label=LABEL,ProgramArguments=[str(python),str(collector)],RunAtLoad=True,StartInterval=20,
                  WorkingDirectory=str(dest),StandardErrorPath=str(APP/"service-errors.log"),
                  StandardOutPath=str(APP/"service.log"), EnvironmentVariables={"PATH":"/usr/bin:/bin:/opt/homebrew/bin",
                  "MPLCONFIGDIR":str(APP/"mpl"),"PYTHONUNBUFFERED":"1"})
    PLIST.parent.mkdir(parents=True,exist_ok=True)
    if PLIST.exists() and plistlib.loads(PLIST.read_bytes()) != config and not args.replace:
        raise RuntimeError("A different forward collector is already registered")
    PLIST.write_bytes(plistlib.dumps(config))
    domain = f"gui/{os.getuid()}"
    existing = subprocess.run(["launchctl","print",domain+"/"+LABEL],capture_output=True)
    if args.replace and existing.returncode==0:
        subprocess.run(["launchctl","bootout",domain+"/"+LABEL],check=True)
    if args.replace or existing.returncode:
        subprocess.run(["launchctl","bootstrap",domain,str(PLIST)],check=True)
    print("Installed forecast snapshot",digest)


if __name__=="__main__":
    main()
