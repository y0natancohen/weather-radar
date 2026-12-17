#!/usr/bin/env bash
set -euo pipefail

# A tracked pyproject.toml change requires a coordinated production migration.
# Forking OpenCV from mutmut has crashed native macOS workers.
if [ "$(uname -s)" != Linux ]; then
    printf '%s\n' 'Run this check in Linux.' >&2
    exit 1
fi
gate=$(realpath "${1:?Pass the path to the code-review mutate-changed script}")
root=$(git rev-parse --show-toplevel)
base=$(git merge-base "${2:-origin/main}" HEAD)
cd "$root"
scratch=$(mktemp -d)
git worktree add --quiet --detach "$scratch" "$base"
trap 'git -C "$root" worktree remove --force "$scratch"' EXIT
git diff --binary --no-ext-diff "$base" -- | git -C "$scratch" apply --index
cd "$scratch"

uv run --locked python - <<'PY'
import json
import tomllib
from pathlib import Path

path = Path("pyproject.toml")
text = path.read_text()
settings = tomllib.loads(text)["tool"]["mutmut"]
study = "research/62-radar-tracking"
settings["do_not_mutate"] = [f"{study}/test_*.py", f"{study}/conftest.py"]
for key in ("source_paths", "pytest_add_cli_args_test_selection"):
    original = f"{key} = {json.dumps(settings[key])}"
    settings[key].append(study)
    replacement = f"{key} = {json.dumps(settings[key])}"
    if key == "source_paths":
        replacement += "\ndo_not_mutate = " + json.dumps(settings["do_not_mutate"])
    text = text.replace(original, replacement)
if tomllib.loads(text)["tool"]["mutmut"] != settings:
    raise ValueError("Unexpected radar mutation settings")
path.write_text(text)
PY
if "$gate" --cold "$base"; then
    exit 0
else
    result=$?
    trap - EXIT
    printf 'Review mutation evidence in %s\n' "$scratch" >&2
    printf 'After review run git worktree remove --force %q\n' "$scratch" >&2
    exit "$result"
fi
