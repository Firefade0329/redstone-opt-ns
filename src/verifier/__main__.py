"""``python -m src.verifier FILE.z3.cert.json ...``: let a fresh solver decide every formula of a certificate again."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .certificate import recheck_certificate


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m src.verifier", description="Check proof certificates again.")
    ap.add_argument("files", nargs="+", type=Path, help="*.z3.cert.json, with their *.smt2.gz files next to them")
    failed = 0
    for path in ap.parse_args(argv).files:
        r = recheck_certificate(path)
        failed += not r.ok
        print(f"{'ok    ' if r.ok else 'FAILED'} {path.name}: {r.checked} formulas, {r.wall_time_s:.1f} s"
              + "".join(f"\n       {p}" for p in r.problems))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
