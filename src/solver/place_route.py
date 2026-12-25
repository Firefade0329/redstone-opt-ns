"""Two-step synthesis: find an abstract netlist, then find blocks that realise it.

``search_netlists`` looks for small networks of torches, repeaters and comparators with the wanted
behaviour, without any geometry. ``place`` puts such a netlist into a box: it moves the parts and
the wires around until the compiled netlist of the layout is exactly the wanted one, and then judges
the layout with its real dust losses, update priorities and random update orders.

Both steps start from nothing. As with the annealer, a result counts only after ``src.verifier``
has checked it.
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from ..core.types import Coord
from .anneal import AnnealJob, Found, InPort, OutPort, Run, _cells, _parse, binary

PALETTE_WIRES: dict[str, float] = {"AIR": 6, "SOLID": 5, "GLASS": 1.5, "DUST": 5, "TARGET": 0.3}
KINDS = ("TORCH", "REPEATER", "COMP_CMP", "COMP_SUB")


@dataclass
class Netlist:
    """``parts``: (kind, delay, rear, rear constant, side, side constant); a read is (source, dust loss).

    Sources below ``len(parts)`` are parts, the following ones are the input ports in order.
    """

    parts: list[Any]
    outs: list[list[tuple[int, int]]]
    weight: float = 0.0
    latency_gt: int = 0
    inputs: tuple[str, ...] = ()
    outputs: tuple[str, ...] = ()
    #: share of random wire lengths and tick priorities under which it still works
    tolerance: float = 1.0
    #: [part, 2 (rear) or 4 (side), source, lowest, highest]: dust losses that may be mixed freely
    slack: list[list[int]] = field(default_factory=list)

    def describe(self) -> str:
        n = len(self.parts)

        def src(e: Sequence[Sequence[int]], const: int = 0) -> str:
            names = [f"{'p%d' % s if s < n else self.inputs[s - n]}{'-%d' % loss if loss else ''}" for s, loss in e]
            return " | ".join(names + ([str(const)] if const else [])) or "0"

        rows = []
        for i, (kind, delay, rear, rc, side, sc) in enumerate(self.parts):
            a, b = src(rear, rc), src(side, sc)
            body = {"TORCH": f"not({a})", "REPEATER": f"repeater{delay}({a})" + (f" locked by {b}" if side else ""),
                    "COMP_CMP": f"({a}) if >= ({b})", "COMP_SUB": f"({a}) - ({b})"}[kind]
            rows.append(f"p{i} = {body}")
        return "\n".join(rows + [f"{q} = {src(e)}" for q, e in zip(self.outputs, self.outs)])


def runs_json(runs: Sequence[Run], ins: Sequence[str], outs: Sequence[str]) -> list[dict[str, Any]]:
    return [{"init": [int(r.init[n]) for n in ins], "settle": r.settle_gt,
             "segs": [{"lv": [int(s.levels[n]) for n in ins], "gt": s.gt, "expect": [s.expect.get(n) for n in outs]}
                      for s in r.segments]} for r in runs]


def _call(command: str, job: Mapping[str, Any], log: list[str] | None = None) -> list[dict[str, Any]]:
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(job, f)
    try:
        res = subprocess.run([str(binary()), command, f.name], capture_output=True, text=True)
        if res.returncode:
            raise RuntimeError(f"{command} failed: {res.stderr[-2000:]}")
        if log is not None:
            log += res.stderr.splitlines()
    finally:
        os.unlink(f.name)
    return [json.loads(line) for line in res.stdout.splitlines()]


def search_netlists(parts: int, inputs: Sequence[str], outputs: Mapping[str, str], runs: Sequence[Run], *,
                    kinds: Mapping[str, float] | None = None, max_delay: int = 2, max_loss: int = 2,
                    consts: bool = False, seconds: float = 20, threads: int = 4, seed: int = 1, want: int = 300,
                    start: Netlist | None = None, **options: Any) -> list[Netlist]:
    """Different netlists of at most ``parts`` timed parts, simplest first.

    ``outputs`` maps names to modes ("toggle", "bool", "level"); ``max_loss`` is the largest dust loss
    tried on a wire (0 is enough where no comparator is used).
    """
    k = {"TORCH": 3.0, "REPEATER": 3.0, "COMP_CMP": 0.7, "COMP_SUB": 2.0} if kinds is None else kinds
    outs = list(outputs)
    job: dict[str, Any] = {
        "parts": parts, "inputs": list(inputs), "outputs": outs, "modes": list(outputs.values()),
        "runs": runs_json(runs, inputs, outs), "kinds": [k.get(x, 0.0) for x in KINDS], "max_delay": max_delay,
        "max_loss": max_loss, "consts": consts, "seconds": seconds, "threads": threads, "seed": seed, "want": want,
        "sweep": 100_000, "t_hi": 8, "t_lo": 1, **options}
    if start is not None:
        job["start"], job["start_out"] = start.parts, start.outs
    found = [Netlist(o["parts"], o["outs"], o["weight"], o["latency_gt"], tuple(inputs), tuple(outs), o["yield"])
             for o in _call("netlist", job)]
    return sorted(found, key=lambda x: x.weight)


@dataclass
class PlaceJob:
    dims: Coord
    netlists: Sequence[Netlist]
    inputs: Sequence[InPort]
    outputs: Sequence[OutPort]
    runs: Sequence[Run]
    tiling: Mapping[str, Any] = field(default_factory=lambda: {"kind": "none"})
    palette: Mapping[str, float] = field(default_factory=lambda: dict(PALETTE_WIRES))
    #: (output, input): the output has to drive that input of the next copy in the tiling
    link: tuple[str, str] | None = None
    seconds: float = 60
    threads: int = 4
    seed: int = 0
    options: Mapping[str, Any] = field(default_factory=dict)


def place(job: PlaceJob, name: str = "placed", log: list[str] | None = None) -> list[Found]:
    """Layouts with the behaviour of one of the netlists, cheapest last. With the option ``verbose`` the lowest
    cost of every round goes to ``log``; a missing connection costs 5."""
    ins, outs = [p.name for p in job.inputs], [p.name for p in job.outputs]
    data: dict[str, Any] = {
        "dims": list(job.dims), "tiling": dict(job.tiling), "palette": dict(job.palette),
        "netlists": [{"parts": n.parts, "outs": n.outs} for n in job.netlists],
        "inputs": [{"name": p.name, "cells": _cells(p.cells)} for p in job.inputs],
        "outputs": [{"name": p.name, "cells": _cells(p.cells), "mode": p.mode, "dust_only": p.dust_only}
                    for p in job.outputs],
        "runs": runs_json(job.runs, ins, outs), "seconds": job.seconds, "threads": job.threads, "seed": job.seed,
        "sweep": 200_000, "t_hi": 8, "t_lo": 0.5, **job.options}
    if job.link:
        data["link"] = [[outs.index(job.link[0]), ins.index(job.link[1])]]
    shape = AnnealJob(job.dims, job.inputs, job.outputs, job.runs)
    res = []
    for o in _call("layout", data, log):
        f = _parse(o, shape, name)
        f.stats["netlist"] = o["netlist"]
        res.append(f)
    return res
