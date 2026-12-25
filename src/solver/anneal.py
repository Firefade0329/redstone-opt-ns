"""Front end for the Rust annealer (``rust/redstone_search``).

The annealer works on whole behaviours: input waveforms with the levels expected at the end of each
segment. It starts from random blocks (or a given layout) and returns layouts that behave correctly
under many update orders. Nothing it returns counts as solved until ``src.verifier`` has checked it.
"""
from __future__ import annotations

import json
import os
import random
import shutil
import subprocess
import tempfile
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..core.circuit import Circuit
from ..core.spec import REPO_ROOT, PortSpec
from ..core.types import BlockState, BlockType, Coord, Direction

CRATE = REPO_ROOT / "rust" / "redstone_search"
BINARY = CRATE / "target" / "release" / "redstone_search"

#: relative frequency with which each block is proposed
PALETTE_ALL: dict[str, float] = {"AIR": 5, "SOLID": 5, "GLASS": 1.5, "DUST": 5, "TORCH": 3, "REPEATER1": 2,
                                 "REPEATER2": 0.5, "REPEATER3": 0.2, "REPEATER4": 0.2, "COMP_CMP": 1,
                                 "COMP_SUB": 2, "TARGET": 0.4, "RS_BLOCK": 0.3, "SLAB_TOP": 0.3}
PALETTE_LOGIC = {k: v for k, v in PALETTE_ALL.items() if not k.startswith("COMP") and k != "RS_BLOCK"}


@dataclass
class Segment:
    """Hold ``levels`` for ``gt`` game ticks; ``expect`` is checked at the end (missing = any)."""

    levels: Mapping[str, int]
    gt: int
    expect: Mapping[str, int] = field(default_factory=dict)


@dataclass
class Run:
    init: Mapping[str, int]
    segments: Sequence[Segment]
    settle_gt: int = 60


@dataclass
class InPort:
    name: str
    cells: Sequence[Coord] | None = None
    analog: bool = False


@dataclass
class OutPort:
    name: str
    mode: str = "bool"                 # bool | level | toggle
    cells: Sequence[Coord] | None = None
    dust_only: bool = False
    analog: bool = False


@dataclass
class AnnealJob:
    dims: Coord
    inputs: Sequence[InPort]
    outputs: Sequence[OutPort]
    runs: Sequence[Run]
    tiling: Mapping[str, Any] = field(default_factory=lambda: {"kind": "none"})
    palette: Mapping[str, float] = field(default_factory=lambda: dict(PALETTE_ALL))
    fixed: Mapping[Coord, BlockState] = field(default_factory=dict)
    start: "Found | None" = None
    seconds: float = 60
    threads: int = 4
    seed: int = 0
    options: Mapping[str, Any] = field(default_factory=dict)
    #: (output, input): the output has to drive that input of the next copy in the tiling
    link: tuple[str, str] | None = None

    def to_json(self) -> str:
        ins, outs = [p.name for p in self.inputs], [p.name for p in self.outputs]
        data: dict[str, Any] = {
            "dims": list(self.dims), "tiling": dict(self.tiling), "palette": dict(self.palette),
            "inputs": [{"name": p.name, "cells": _cells(p.cells)} for p in self.inputs],
            "outputs": [{"name": p.name, "cells": _cells(p.cells), "mode": p.mode, "dust_only": p.dust_only}
                        for p in self.outputs],
            "runs": [{"init": [int(r.init[n]) for n in ins], "settle": r.settle_gt,
                      "segs": [{"lv": [int(s.levels[n]) for n in ins], "gt": s.gt,
                                "expect": [s.expect.get(n) for n in outs]} for s in r.segments]} for r in self.runs],
            "fixed": [_raw(c, b) for c, b in self.fixed.items()],
            "seconds": self.seconds, "threads": self.threads, "seed": self.seed, **self.options}
        if self.link:
            data["link"] = [outs.index(self.link[0]), ins.index(self.link[1])]
        if self.start is not None:
            data["start"] = [_raw(c, b) for c, b in self.start.circuit.blocks.items()]
            at = {p.name: p.coord for p in self.start.inputs}
            data["start_ports"] = [list(at[n]) for n in ins]
        return json.dumps(data)


@dataclass
class Found:
    circuit: Circuit
    inputs: list[PortSpec]
    outputs: list[PortSpec]
    cost: float = 0.0
    latency_gt: int = 0
    stats: dict[str, Any] = field(default_factory=dict)

    def save(self, path: str | Path, **meta: Any) -> Path:
        c = self.circuit.model_copy()
        c.metadata = {**c.metadata, **meta, "inputs": [p.model_dump(mode="json") for p in self.inputs],
                      "outputs": [p.model_dump(mode="json") for p in self.outputs]}
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(c.to_json(), encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: str | Path) -> "Found":
        c = Circuit.from_json(Path(path).read_text(encoding="utf-8"))
        return cls(c, [PortSpec(**p) for p in c.metadata["inputs"]], [PortSpec(**p) for p in c.metadata["outputs"]])


def _cells(cells: Iterable[Coord] | None) -> list[list[int]] | None:
    return None if cells is None else [list(c) for c in cells]


def _raw(c: Coord, b: BlockState) -> list[Any]:
    return [*c, b.block_type.name, b.direction.value, b.delay]


def binary() -> Path:
    """Path of the compiled annealer; builds it on first use."""
    override = os.environ.get("REDSTONE_SEARCH_BIN")
    if override:
        return Path(override)
    if not BINARY.exists():
        if shutil.which("cargo") is None:
            raise RuntimeError("the annealer needs a Rust toolchain (cargo) to build rust/redstone_search")
        subprocess.run(["cargo", "build", "--release"], cwd=CRATE, check=True)
    return BINARY


def anneal(job: AnnealJob, name: str = "annealed", log: bool = False) -> list[Found]:
    """Run the search; every improvement found is returned, best last."""
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        f.write(job.to_json())
    try:
        res = subprocess.run([str(binary()), "search", f.name], stdout=subprocess.PIPE,
                             stderr=None if log else subprocess.PIPE, text=True)
        if res.returncode:
            raise RuntimeError(f"annealer failed: {res.stderr}")
    finally:
        os.unlink(f.name)
    return [_parse(json.loads(line), job, name) for line in res.stdout.splitlines()]


def _parse(o: dict[str, Any], job: AnnealJob, name: str) -> Found:
    blocks = {(x, y, z): BlockState(block_type=BlockType[t], direction=Direction(d), delay=n)
              for x, y, z, t, d, n, _ in o["blocks"]}
    analog = {p.name: p.analog for p in (*job.inputs, *job.outputs)}

    def ports(m: Mapping[str, list[int]]) -> list[PortSpec]:
        return [PortSpec(name=k, coord=tuple(v), domain="analog_15" if analog[k] else "binary_15")
                for k, v in m.items()]

    return Found(Circuit(name=name, blocks=blocks), ports(o["inputs"]), ports(o["outputs"]), o["cost"],
                 o["latency_gt"], {k: o[k] for k in ("seconds", "evaluations", "thread", "round")})


SIDES = ("x-", "x+", "y-", "y+", "z-", "z+")


def drop_layer(found: Found, dims: Coord, side: str) -> tuple[Found, Coord] | None:
    """Remove an empty outer layer; ``None`` if something is still in it."""
    axis = "xyz".index(side[0])
    layer = 0 if side[1] == "-" else dims[axis] - 1
    if any(c[axis] == layer for c in found.circuit.blocks):
        return None
    off = tuple(-1 if i == axis and side[1] == "-" else 0 for i in range(3))

    def move(ps: Sequence[PortSpec]) -> list[PortSpec]:
        return [p.model_copy(update={"coord": tuple(a + b for a, b in zip(p.coord, off))}) for p in ps]

    small = tuple(d - (i == axis) for i, d in enumerate(dims))
    return (Found(found.circuit.translate(off), move(found.inputs), move(found.outputs), found.cost,
                  found.latency_gt, found.stats), small)


def shrink(make_job: Callable[[Coord, "Found | None"], AnnealJob], found: Found, dims: Coord,
           sides: Sequence[str] = ("z+", "z-", "y+", "y-"), seconds: float = 60, rounds: int = 1,
           accept: Callable[[Found, Coord], bool] = lambda f, d: True, weight: float = 1.5,
           on_step: Callable[[Found, Coord], None] = lambda f, d: None) -> tuple[Found, Coord]:
    """Squeeze a working layout into smaller and smaller boxes.

    Each try starts from the current layout, charges ``weight`` per block in one outer layer and
    stops as soon as a correct layout leaves that layer empty.
    """
    fails = 0
    while fails < rounds * len(sides):
        side = sides[fails % len(sides)]
        job = make_job(dims, found)
        job.start, job.seconds, job.seed = found, seconds, job.seed + fails + 7 * sum(dims)
        job.options = {**job.options, "stop_when_clear": True, "stop_after": 0,
                       "w_edge": [weight if s == side else 0.0 for s in SIDES]}
        step = None
        for f in reversed(anneal(job, found.circuit.name)):
            step = drop_layer(f, dims, side)
            if step and accept(*step):
                break
            step = None
        if step is None:
            fails += 1
        else:
            found, dims = step
            fails = 0
            on_step(found, dims)
    return found, dims


# ------------------------------------------------------------------------------------------------
# standard behaviours
# ------------------------------------------------------------------------------------------------
def truth_table_runs(inputs: Sequence[str], fn, hold_gt: int = 30, high: int = 15) -> list[Run]:
    """One run that visits every ordered pair of input vectors (an Eulerian walk)."""
    n = len(inputs)
    vec = [{p: high * (v >> i & 1) for i, p in enumerate(inputs)} for v in range(2 ** n)]
    edges = {a: [b for b in range(2 ** n) if b != a] for a in range(2 ** n)}
    stack, walk = [0], []
    while stack:
        a = stack[-1]
        if edges[a]:
            stack.append(edges[a].pop())
        else:
            walk.append(stack.pop())
    walk.reverse()
    segs = [Segment(vec[v], hold_gt, fn(**vec[v])) for v in walk]
    return [Run(vec[0], segs)]


def toggle_runs(clk: str, out: str, widths: Sequence[int] = (4, 6, 10, 20), gap_gt: int = 24, reps: int = 2,
                seed: int = 0, check_high: bool = False) -> list[Run]:
    """Pulses of every width, each used an even and an odd number of times in shuffled order."""
    rng = random.Random(seed)
    order = [w for w in widths for _ in range(reps)]
    rng.shuffle(order)
    order.append(order[0])
    segs, q = [Segment({clk: 0}, 20, {out: 0})], 0
    for w in order:
        q ^= 1
        segs += [Segment({clk: 15}, w, {}), Segment({clk: 0}, gap_gt, {out: q})]
    return [Run({clk: 0}, segs)]
