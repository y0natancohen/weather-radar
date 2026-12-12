"""Check complete PNG framing before treating an archive path as present."""
from pathlib import Path

MAGIC = b'\x89PNG\r\n\x1a\n'
END = bytes.fromhex('0000000049454e44ae426082')


def complete(path: Path):
    if not path.is_file() or path.stat().st_size < len(MAGIC)+len(END):
        return False
    with path.open('rb') as f:
        if f.read(len(MAGIC)) != MAGIC:
            return False
        f.seek(-len(END),2)
        return f.read() == END
