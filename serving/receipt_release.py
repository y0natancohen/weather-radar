"""Switch one existing Jetson weather crontab entry. Supports host Python 3.6+."""

import argparse
import fcntl
import json
import os
import subprocess
import tempfile
from pathlib import Path


ROOT = '$HOME/.local/share/weather-radar/receipt-v1'
LOCK_DIR = '$HOME/.local/share/weather-radar-mobile'
PRODUCTS = {
    "web": ("web", "weather-radar-mobile", [
        ('"$HOME/weather-radar-mobile/serving/mobile.py"', '"' + ROOT + '/mobile/serving/mobile.py"'),
    ]),
    "grid": ("job", "weather-radar-grid", [
        ('"$HOME/weather-radar-mobile:/app:ro"', '"' + ROOT + '/mobile:/app:ro"'),
        ("--output /data/grid.json", "--output /data/grid.json --source-cache /data/sources"),
    ]),
    "coast": ("coast-client", "weather-radar-coast-client", [
        ('"$HOME/.local/share/weather-radar/coast-client-v1:/app:ro"', '"' + ROOT + '/forecast:/app:ro"'),
        ("--output /data/coast.json", "--output /data/coast.json --source-cache /data/sources"),
    ]),
}


def current_crontab():
    raw = subprocess.check_output(["/usr/bin/crontab", "-l"], stderr=subprocess.PIPE)
    return raw.decode("utf-8", "surrogateescape")


def install_crontab(table):
    data = table.encode("utf-8", "surrogateescape")
    subprocess.run(["/usr/bin/crontab", "-"], input=data, check=True, stderr=subprocess.PIPE)


def target(table, product):
    lock, tag, _ = PRODUCTS[product]
    head = '* * * * * /usr/bin/flock -n "' + LOCK_DIR + '/' + lock + '.lock" '
    tail = ' 2>&1 | /usr/bin/logger -t ' + tag
    lines = table.splitlines(True)
    indexes = [i for i, row in enumerate(lines) if row.startswith(head) and row.rstrip("\r\n").endswith(tail)]
    if len(indexes) != 1:
        raise ValueError("Expected exactly one incumbent " + product + " job with its original lock and logger")
    index = indexes[0]
    row = lines[index].rstrip("\r\n")
    if product in ("coast", "grid"):
        direct_output = "--output /data/" + product + ".json "
        live_writers = [entry for entry in lines if not entry.lstrip().startswith("#") and direct_output in entry]
        if len(live_writers) != 1 or direct_output not in row:
            raise ValueError("Missing or duplicate live weather snapshot writer")
    return lines, index, row


def switched(original, product):
    result = original
    for old, new in PRODUCTS[product][2]:
        if result.count(old) != 1 or new in result:
            raise ValueError("Unrecognized incumbent " + product + " command")
        result = result.replace(old, new, 1)
    if product != "web" and result.count("--source-cache") != 1:
        raise ValueError("Ambiguous cache arguments in live weather job")
    return result


def save_original(path, row):
    # Keep the undo record durable before touching the active schedule.
    with tempfile.NamedTemporaryFile(mode="w", dir=str(path.parent), delete=False) as stream:
        temp = Path(stream.name)
        try:
            json.dump({"original_line": row}, stream, ensure_ascii=True)
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(str(temp), str(path))
        finally:
            if temp.exists():
                temp.unlink()
    directory = os.open(str(path.parent), os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def operate(action, product, state_dir, read=current_crontab, write=install_crontab):
    state_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (state_dir / "crontab.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        undo = state_dir / (product + ".json")
        original = json.loads(undo.read_text())["original_line"] if undo.exists() else None
        for attempt in range(3):
            before = read()
            lines, index, row = target(before, product)
            if original is None:
                original = row
            candidate = switched(original, product)
            if row not in (original, candidate):
                raise ValueError("Managed weather job changed independently; its current command was preserved")
            state = "receipt" if row == candidate else "incumbent"
            if action == "status" or (action == "switch" and state == "receipt") or (action == "rollback" and state == "incumbent"):
                return dict(product=product, state=state, changed=False)
            desired = candidate if action == "switch" else original
            lines[index] = lines[index].replace(row, desired, 1)
            if not undo.exists():
                save_original(undo, original)
            # crontab has no compare-and-swap primitive. Rebase unrelated edits before installation.
            if read() != before:
                continue
            write("".join(lines))
            _, _, installed = target(read(), product)
            if installed != desired:
                raise RuntimeError("The crontab changed during installation; inspect the weather job before retrying")
            return dict(product=product, state="receipt" if action == "switch" else "incumbent", changed=True)
        raise RuntimeError("Concurrent crontab edits did not settle; no installation was attempted")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("status", "switch", "rollback"))
    parser.add_argument("product", choices=("web", "grid", "coast"))
    parser.add_argument("--state-dir", type=Path, default=Path.home() / ".local/share/weather-radar/receipt-v1/release")
    args = parser.parse_args()
    print(json.dumps(operate(args.action, args.product, args.state_dir)))


if __name__ == "__main__":
    main()
