"""Verify the frozen external files before running a new GPU experiment."""

import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent


def main():
    hashes = json.loads((HERE / "external-sha256.json").read_text())
    root = HERE.parent / "external"
    failures = 0
    for name, expected in hashes.items():
        path = root / name
        if not path.is_file():
            print(f"Missing {name}", file=sys.stderr)
            failures += 1
            continue
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != expected:
            print(f"SHA-256 mismatch for {name}", file=sys.stderr)
            failures += 1
    if failures:
        raise SystemExit(
            f"{failures} missing or changed external file(s). See docs/experiment.md."
        )
    print(f"Verified {len(hashes)} external files.")


if __name__ == "__main__":
    main()
