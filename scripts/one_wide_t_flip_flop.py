"""Is there a T flip-flop in the box of the specification's example (1 block per slice, 4 high, 6 deep)?

::

    python scripts/one_wide_t_flip_flop.py [--full] [--box 1,4,6] [--seconds 3600] [--out FILE.json]

The question goes to the complete search, with every condition loosened rather than tightened: only pulses of 4 and
10 gt, ports on any cell, two updates in the same game tick may come in whichever order suits the circuit. So
INFEASIBLE means that no such circuit exists for the listed blocks and stackings. ``--full`` adds comparators,
target blocks and redstone blocks, which takes far longer for ``mirror_z``.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.core import BlockType, PortSpec  # noqa: E402
from src.solver.cpsat_fsm import Pulse, fsm_problem  # noqa: E402
from src.solver.cpsat_layout import stacking  # noqa: E402
from src.solver.cpsat_physics import RestState, synthesize  # noqa: E402

BASIC = ("SOLID", "GLASS", "DUST", "TORCH", "REPEATER:1", "REPEATER:2", "REPEATER:3", "REPEATER:4")
FULL = (*BASIC, "COMP_CMP", "COMP_SUB", "TARGET", "RS_BLOCK")
WIDTHS, SETTLE = (4, 10), 16
OUTPUTS = [BlockType.DUST, BlockType.TORCH, BlockType.REPEATER]


def search(box: tuple[int, int, int], kind: str, palette: tuple[str, ...], seconds: float) -> dict[str, Any]:
    clk = PortSpec(name="CLK", coord=(0, 0, 0), allowed_blocks=[BlockType.DUST])
    q = PortSpec(name="Q", coord=(0, 0, 0), allowed_blocks=OUTPUTS)
    problem = fsm_problem([clk], [q], {"S0": RestState({"CLK": 0}, {"Q": 0}), "S1": RestState({"CLK": 0}, {"Q": 15})},
                          [Pulse(a, b, "CLK", WIDTHS, SETTLE) for a, b in (("S0", "S1"), ("S1", "S0"))], False,
                          "t_flip_flop")
    cells = list(product(*map(range, box)))
    t0 = time.monotonic()
    r = synthesize(problem, box, stacking(box, {"kind": kind, "pitch": box[0]}), palette, seconds, None,
                   port_choices={"CLK": [c for c in cells if c[1]], "Q": cells}, race="off", workers=1)
    return {"box": box, "stacking": kind, "blocks_per_slice": box[0], "palette": palette, "pulse_widths_gt": WIDTHS,
            "settle_gt": SETTLE, "status": r.status, "seconds": round(time.monotonic() - t0, 1),
            "circuit": r.best and json.loads(r.best.circuit.to_json())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--box", default="1,4,6")
    ap.add_argument("--kinds", default="shift,mirror_x,mirror_z")
    ap.add_argument("--seconds", type=float, default=3600)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    box, kinds = tuple(map(int, a.box.split(","))), a.kinds.split(",")
    n = len(kinds)
    with ProcessPoolExecutor() as pool:
        rows = list(pool.map(search, [box] * n, kinds, [FULL if a.full else BASIC] * n, [a.seconds] * n))
    for r in rows:
        print(f"{'x'.join(map(str, box))} {r['stacking']}: {r['status']} after {r['seconds']} s")
    if a.out:
        a.out.write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
