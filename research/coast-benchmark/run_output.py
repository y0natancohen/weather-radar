"""Publish a complete research run and preserve any previously published artifacts."""

import errno
import tempfile
from contextlib import contextmanager
from pathlib import Path

from score import checksum


@contextmanager
def run_output(destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        staging = Path(temp) / "run"
        staging.mkdir()
        yield staging
        try:
            staging.rename(destination)
        except OSError as exc:
            if (
                exc.errno not in (errno.EEXIST, errno.ENOTEMPTY)
                or not destination.is_dir()
            ):
                raise

            def hashes(directory):
                return {
                    p.relative_to(directory): checksum(p)
                    for p in directory.rglob("*")
                    if p.is_file()
                }

            if hashes(staging) != hashes(destination):
                raise ValueError(
                    f"Existing run differs at {destination}. Choose a new output directory."
                ) from exc
