"""``python -m src.export show FILE`` and ``python -m src.export convert IN OUT``."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ..core.circuit import Circuit
from ..core.types import Coord
from .litematic_io import (DEFAULT_MC_VERSION, MC_VERSIONS, LitematicContents, export_litematic, read_litematic,
                           render_ascii_slices, settled_levels)


def _load(path: Path) -> LitematicContents:
    if path.suffix == ".litematic":
        return read_litematic(path)
    if path.suffix == ".json":
        return LitematicContents(Circuit.from_json(path.read_text(encoding="utf-8")))
    raise ValueError(f"{path}: expected a .litematic or .json file")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m src.export", description="Look at and convert circuit files.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    show = sub.add_parser("show", help="print the layout layer by layer")
    show.add_argument("file", type=Path)
    show.add_argument("--levels", action="store_true", help="also print signal levels")
    conv = sub.add_parser("convert", help="convert between .json and .litematic")
    conv.add_argument("src", type=Path)
    conv.add_argument("dst", type=Path)
    conv.add_argument("--mc", choices=sorted(MC_VERSIONS), default=DEFAULT_MC_VERSION, help="game version to write")
    a = ap.parse_args(argv)
    try:
        got = _load(a.file if a.cmd == "show" else a.src)
        if a.cmd == "show":
            levels: dict[Coord, int] | None = None
            if a.levels:
                levels = got.levels or settled_levels(got.circuit)
            print(render_ascii_slices(got.circuit, levels, foreign=got.foreign))
            return 0
        if got.foreign:
            print(f"note: {len(got.foreign)} lever/lamp/other block(s) left out", file=sys.stderr)
        if a.dst.suffix == ".json":
            a.dst.write_text(got.circuit.to_json(), encoding="utf-8")
        elif a.dst.suffix == ".litematic":
            export_litematic(got.circuit, a.dst, levels=got.levels or None, mc_version=a.mc)
        else:
            raise ValueError(f"{a.dst}: expected a .litematic or .json file")
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
