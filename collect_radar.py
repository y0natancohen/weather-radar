"""Download valid IMS radar snapshots for an inclusive range of five-minute local timestamps."""

import argparse
import subprocess
from datetime import datetime, timedelta
from pathlib import Path

URL = "https://ims.gov.il/sites/default/files/ims_data/map_images/IMSRadar4GIS/IMSRadar4GIS_"
PNG_END = bytes.fromhex("0000000049454e44ae426082")
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def collect(folder, start, end):
    folder.mkdir(parents=True, exist_ok=True)
    stamps = []
    for i in range((end - start) // timedelta(minutes=5) + 1):
        stamp = (start + i * timedelta(minutes=5)).strftime("%Y%m%d%H%M")
        if not (folder / (stamp + ".png")).exists():
            stamps.append(stamp)
    for offset in range(0, len(stamps), 60):
        batch = stamps[offset : offset + 60]
        cmd = [
            "curl",
            "--parallel",
            "--parallel-max",
            "4",
            "--silent",
            "--max-time",
            "8",
            "--write-out",
            "%{filename_effective} %{http_code}\n",
        ]
        for stamp in batch:
            cmd.extend(["-o", stamp + ".part", URL + stamp + "_0.png"])
        run = subprocess.run(
            cmd, check=False, cwd=folder, capture_output=True, text=True
        )
        statuses = {}
        for line in run.stdout.splitlines():
            name, code = line.rsplit(" ", 1)
            statuses[Path(name).stem] = code
        for stamp in batch:
            part = folder / (stamp + ".part")
            code = statuses.get(stamp, "000")
            data = part.read_bytes() if part.is_file() else b""
            if (
                code == "200"
                and data.startswith(PNG_SIGNATURE)
                and data.endswith(PNG_END)
            ):
                part.replace(folder / (stamp + ".png"))
            else:
                part.unlink(missing_ok=True)
                with (folder / "fetch-errors.tsv").open("a") as errors:
                    print(stamp, code, sep="\t", file=errors)
        if "429" in statuses.values() or "403" in statuses.values():
            raise SystemExit("IMS declined requests. Stopping the collection.")
        if not statuses:
            raise RuntimeError(f"curl did not report any results: {run.stderr}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("start", type=datetime.fromisoformat)
    parser.add_argument("end", type=datetime.fromisoformat)
    args = parser.parse_args()
    collect(args.folder, args.start, args.end)
