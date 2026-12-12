"""Issue a private, single-use enrollment link for the public forecast."""

import argparse
import base64
import hashlib
import hmac
import os
import re
import secrets
import stat
import time
from pathlib import Path
from urllib.parse import urlsplit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--origin-file", required=True, type=Path)
    parser.add_argument("--key-file", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    with args.key_file.open("rb") as file:
        info = os.fstat(file.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_mode & 0o077:
            parser.error("The key must be a private file readable only by its owner.")
        key = file.read(259).rstrip(b"\r\n")
    if not re.fullmatch(rb"[!-~]{32,256}", key):
        parser.error("Invalid session signing key.")
    origin = args.origin_file.read_text().strip().rstrip("/")
    parsed = urlsplit(origin)
    if (parsed.scheme != "https" or not parsed.hostname or parsed.netloc != parsed.hostname
            or not re.fullmatch(r"[a-z0-9.-]+", parsed.netloc)
            or parsed.path or parsed.query or parsed.fragment):
        parser.error("The origin file must contain the public HTTPS origin.")
    fields = f"p1.{int(time.time()) + 900}.{secrets.token_urlsafe(16)}"
    signature = hmac.new(key, f"{origin}\n{fields}".encode(), hashlib.sha256).digest()
    mac = base64.urlsafe_b64encode(signature).decode("ascii").rstrip("=")
    with os.fdopen(os.open(args.output, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w") as file:
        file.write(f"{origin}/owner#{fields}.{mac}\n")


if __name__ == "__main__":
    main()
