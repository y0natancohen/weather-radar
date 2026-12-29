"""Prepare a unified champion review without modifying serving state."""
import gzip
from hashlib import sha256
import json
from pathlib import Path

from decisions import evaluate
from rps_score import LEADS, RATE_TARGET, VERSION, benchmark_parser, compare, unique_fields
from run_output import run_output


def read_archive(path):
    raw = path.read_bytes()
    return json.loads(gzip.decompress(raw), object_pairs_hook=unique_fields), sha256(raw).hexdigest()


def prepare(directory, archive_path, candidate=None):
    result = compare(directory, candidate)
    if candidate is not None and result["verdict"] == "HOLD":
        return dict(result, status="rejected")

    selected = "incumbent" if candidate is None else "candidate"
    expected = result["benchmark_sha256" if candidate is None else "candidate_sha256"]
    archive, digest = read_archive(archive_path)
    if archive["benchmark_sha256"] != expected or archive["model"] != result[selected]["model"]:
        raise ValueError("Threshold archive does not match the selected submission")
    # Now starts two minutes before issue. No verification minute may enter both sets.
    earliest = result["last_issue"] + (max(LEADS) + 4) * 60 + 1
    decisions = evaluate(archive, LEADS, earliest, target=RATE_TARGET)
    return dict(result, status="pending_approval", archive_sha256=digest,
                decisions=decisions)


def main():
    parser = benchmark_parser(__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--incumbent", action="store_true")
    mode.add_argument("--candidate", type=Path)
    mode.add_argument("--grid-replay", action="store_true")
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.grid_replay:
        archive, digest = read_archive(args.archive)
        result = dict(status="diagnostic", archive_sha256=digest,
                      decisions=evaluate(archive, LEADS, 0, target=RATE_TARGET))
    else:
        result = prepare(args.data / VERSION, args.archive, args.candidate)
    payload = json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n"
    with run_output(args.output) as staging:
        (staging / "decision.json").write_text(payload)
    print(payload, end="")


if __name__ == "__main__":
    main()
