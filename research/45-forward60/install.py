"""Install the independent peak-rain comparison on the Mac with a frozen runtime snapshot."""
import hashlib
import json
import os
from pathlib import Path
import plistlib
import shutil
import subprocess
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
APP=Path.home()/"Library/Application Support/WeatherRadarPeak"


def install():
    os.umask(0o077)
    APP.mkdir(parents=True,exist_ok=True)
    env=APP/"venv"
    subprocess.run(["uv","sync","--locked","--no-dev","--project",str(ROOT)],
                   env={**os.environ,"UV_PROJECT_ENVIRONMENT":str(env)},check=True)
    python=env/"bin/python"
    discover="""import sys, json
from pathlib import Path
root=Path.cwd().parents[1]
reads=set()
def observe(event,args):
    if event=='open' and isinstance(args[0],str) and args[0].endswith('.json'):
        path=Path(args[0]).resolve()
        if path.is_relative_to(root) and path.is_file(): reads.add(path)
sys.addaudithook(observe)
import acquire,ledger,service
reads.update(Path(m.__file__).resolve() for m in sys.modules.values() if getattr(m,'__file__',None))
print(json.dumps(sorted(str(p.relative_to(root)) for p in reads if p.is_relative_to(root) and p.is_file() and p.suffix in ('.py','.json'))))
"""
    files=set(json.loads(subprocess.check_output([str(python),"-c",discover],cwd=HERE,text=True).splitlines()[-1]))
    files.update(("uv.lock","pyproject.toml","research/43-peak/selection.json","research/44-spatial/lock.json",
                  "research/04-combination/freeze.json","research/37-transitions/lock.json","research/32-maximum/model.json"))
    hashes={n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in sorted(files)}
    manifest=json.dumps(hashes,sort_keys=True)
    dest=APP/"snapshots"/hashlib.sha256(manifest.encode()).hexdigest()
    for n,digest in hashes.items():
        out=dest/n
        if not out.exists():
            out.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(ROOT/n,out)
        if hashlib.sha256(out.read_bytes()).hexdigest()!=digest:
            raise ValueError(f"Frozen snapshot mismatch: {n}")
    (dest/"manifest.json").write_text(manifest)
    script=dest/HERE.relative_to(ROOT)/"service.py"
    subprocess.run([str(python),"-c","import acquire,ledger,service"],cwd=script.parent,check=True)
    domain=f"gui/{os.getuid()}"
    for action,interval in (("issue",15),("verify",75)):
        label=f"local.weatherradar.peak.{action}"
        path=Path.home()/f"Library/LaunchAgents/{label}.plist"
        cfg=dict(Label=label,ProgramArguments=[str(python),str(script),action],StartInterval=interval,RunAtLoad=True,
                 WorkingDirectory=str(dest),StandardOutPath=str(APP/f"{action}.log"),
                 StandardErrorPath=str(APP/f"{action}-errors.log"),EnvironmentVariables={
                     "PATH":"/usr/bin:/bin:/opt/homebrew/bin","MPLCONFIGDIR":str(APP/"mpl"),
                     "OPENBLAS_NUM_THREADS":"1","PYTHONUNBUFFERED":"1"})
        changed=not path.exists() or plistlib.loads(path.read_bytes())!=cfg
        active=subprocess.run(["launchctl","print",domain+"/"+label],capture_output=True).returncode==0
        if changed and active:
            subprocess.run(["launchctl","bootout",domain+"/"+label],check=True)
        if changed:
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes(plistlib.dumps(cfg))
        if changed or not active:
            subprocess.run(["launchctl","bootstrap",domain,str(path)],check=True)
    print("Installed",dest.name,flush=True)


if __name__=="__main__":
    install()
