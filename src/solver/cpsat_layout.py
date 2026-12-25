"""Exact place and route: does a netlist fit into a box, and where?

Two engines answer that. The small one is in ``cpsat_route``; the one in this file covers every kind of stack.
The time-dependent model in ``cpsat_physics`` needs one world per instant. Here the behaviour is already
fixed by the netlist, so one static world per *source* is enough: in the world of part ``p`` only ``p`` is
on, and a pin has to be powered exactly if the netlist says that it reads ``p``. That covers everything
that can go wrong in a layout: missing wires, shorts, dust pointing into the wrong block, crosstalk
between neighbouring copies.

This is only right for netlists that work with any wire length (``Netlist.tolerance`` 1), or with
``exact=True``, which also fixes the dust loss at every comparator pin (to a range where the netlist gives
one in ``slack``). ``INFEASIBLE`` is a proof for this
netlist, box and palette, with dust runs of at most ``max_run`` steps.
"""
from __future__ import annotations

import multiprocessing
import random
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from itertools import product
from typing import Any

from ortools.sat.python import cp_model

from ..core.spec import PortSpec
from ..core.types import AIR, BlockState, BlockType, Coord, offset_coord
from .anneal import Found, InPort, OutPort
from .cpsat_lattice import Placement, Tiling, periodic, single
from .cpsat_physics import Builder, Encoder, Level, Structure, World, neg, palette_states
from .cpsat_route import route, supported
from .grow import LayoutGrower
from .place_route import Netlist

T = BlockType
WIRES = ("SOLID", "GLASS", "DUST")
KIND = {"TORCH": T.TORCH, "REPEATER": T.REPEATER, "COMP_CMP": T.COMP_CMP, "COMP_SUB": T.COMP_SUB}


@dataclass
class EmbedResult:
    status: str                                    # FEASIBLE | INFEASIBLE | UNKNOWN
    found: Found | None = None
    cells: dict[int, Coord] = field(default_factory=dict)     # part -> voxel
    stats: dict[str, Any] = field(default_factory=dict)


def stacking(dims: Coord, tiling: Mapping[str, Any], linked: bool = False) -> Tiling:
    """A stacking as the searches write it (``kind``, ``pitch``, ``dy``, ``dz``), for the encoder."""
    kind = tiling.get("kind", "none")
    if kind == "none":
        return single(dims)
    step = (tiling["pitch"], tiling.get("dy", 0), tiling.get("dz", 0))
    if kind == "shift":
        return Tiling(dims, translations=(step,), phases=3) if linked else periodic(dims, step)
    x, _, z = dims
    m = Placement(-1, 1, (x - 1 + step[0], step[1], step[2])) if kind == "mirror_x" else \
        Placement(1, -1, (step[0], step[1], z - 1 + step[2]))
    return Tiling(dims, translations=((2 * step[0], 0, 0),), partner=m)


def _palette(net: Netlist, wires: Iterable[str]) -> list[str]:
    names = {f"REPEATER:{p[1]}" if p[0] == "REPEATER" else p[0] for p in net.parts}
    if any(p[3] or p[5] for p in net.parts):
        names.add("RS_BLOCK")
    return [*wires, *sorted(names)]


def embed(net: Netlist, dims: Coord, inputs: Sequence[InPort], outputs: Sequence[OutPort],
          tiling: Mapping[str, Any] | None = None, *, link: tuple[str, str] | None = None, exact: bool = False,
          wires: Iterable[str] = WIRES, max_run: int = 9,
          domains: Mapping[Coord, Iterable[BlockState]] | None = None,
          near: Sequence[Coord | None] | None = None, radius: int = 1, engine: str = "labels",
          hint: Found | None = None, time_limit: float = 60.0, workers: int = 1, seed: int = 0,
          params: Mapping[str, Any] | None = None, prune: bool = True, name: str = "embedded") -> EmbedResult:
    """Search the box for blocks whose compiled netlist is ``net``.

    ``link=(output, input)``: the output drives that input of the next copy of the stack. ``near`` keeps every part
    within ``radius`` steps per axis of a given cell; ``INFEASIBLE`` then only speaks about that neighbourhood.

    ``engine="labels"`` uses the much smaller model of ``cpsat_route`` wherever it applies, ``"worlds"`` never."""
    if engine == "labels" and tuple(wires) == WIRES and supported(net, dims, tiling, domains):
        status, found, stats = route(net, dims, inputs, outputs, tiling, link=link, exact=exact, max_run=max_run,
                                     domains=domains, near=near, radius=radius, hint=hint, time_limit=time_limit,
                                     workers=workers, seed=seed, params=params, name=name)
        return EmbedResult(status, found, stats.pop("cells", {}), stats)
    t0 = time.monotonic()
    n, tiling = len(net.parts), tiling or {"kind": "none"}
    til = stacking(dims, tiling, link is not None)
    voxels = list(til.voxels())
    b = Builder()
    spec = lambda p: PortSpec(name=p.name, coord=(0, 0, 0), domain="analog_15" if p.analog else "binary_15",  # noqa: E731
                              allowed_blocks=[T.DUST] if isinstance(p, InPort) or p.dust_only else
                              [T.DUST, *KIND.values()])
    choices = {p.name: list(p.cells) if p.cells is not None else
               [v for v in voxels if v[1] > 0 or isinstance(p, OutPort)] for p in (*inputs, *outputs)}
    try:
        s = Structure(b, til, _palette(net, wires), domains, [spec(p) for p in inputs], [spec(p) for p in outputs],
                      choices, prune=prune, isolate=link is None)
    except ValueError as e:
        return EmbedResult("INFEASIBLE", stats={"why": str(e)})
    enc = Encoder(s)
    enc.binary, enc.lowest = not exact, max(1, 15 - max_run)

    # which part sits where
    at: list[dict[Coord, Any]] = []
    for i, (kind, delay, *_) in enumerate(net.parts):
        fits = lambda q, k=KIND[kind], d=delay: q.block_type is k and (k is not T.REPEATER or q.delay == d)  # noqa: E731
        spots = {v: b.bool(f"p{i}@{v}") for v in voxels if s.where(v, fits) is not False
                 and (near is None or near[i] is None or max(abs(x - y) for x, y in zip(v, near[i])) <= radius)}
        if not spots:
            return EmbedResult("INFEASIBLE", stats={"why": f"no room for part {i}"})
        b.model.add_exactly_one(spots.values())
        for v, a in spots.items():
            b.imply([a], s.where(v, fits))
        at.append(spots)
    for v in voxels:
        here = [x[v] for x in at if v in x]
        timed = enc.timed[(0, v)]
        b.imply([timed], *here)
        for k, a in enumerate(here):
            for c in here[:k]:
                b.forbid(a, c)
    # interchangeable parts would only repeat the search
    _outward(b, s, outputs, choices, dims)

    span = {(i, f, src): (lo, hi) for i, f, src, lo, hi in net.slack}
    names = list(net.inputs)
    linked = names.index(link[1]) if link else None
    fed = {j for j, _ in net.outs[list(net.outputs).index(link[0])]} if link else set()
    const = any(p[3] or p[5] for p in net.parts)
    for src in [*range(n), *(n + k for k in range(len(names))), *([-1] if const else [])]:
        state = World(f"only{src}")
        for q in s.sites:
            lit = at[src].get(q[1], False) if 0 <= src < n and (q[0] == 0 or link is None) else False
            state.on[q], state.a[q] = lit, Level([lit] * 15)
        levels = [{p: 15 if n + k == src and (r == 0 or link is None) else 0 for k, p in enumerate(names)}
                  for r in range(len(til.reps))]
        w = enc.world(f"w{src}", levels, state)
        for q in s.sites:
            r, v = q
            for i, (kind, _, rear, rc, side, sc) in enumerate(net.parts):
                a = at[i].get(v, False)
                if a is False:
                    continue
                if src >= n and src - n == linked and r == 2:
                    continue                                    # an outer drive of a linked port also reaches back
                for edges, c, rear_pin in ((rear, rc, True), (side, sc, False)):
                    loss = _loss(edges, src, r, n, linked, fed, net, link)
                    lo, hi = span.get((i, 2 if rear_pin else 4, src if r == 0 or link is None else n + linked),
                                      (loss, loss)) if loss is not None else (15, 15)
                    want, most = max(c, 15 - hi), max(c, 15 - lo)
                    if kind == "TORCH":
                        if rear_pin:
                            for gate, host in s.host_edges(q):
                                x = w.b[host][1]
                                b.forbid(a, gate, neg(x) if want else x)
                    elif q in w.rear:
                        x = w.rear[q] if rear_pin else w.side[q]
                        if exact and kind != "REPEATER" and want:
                            b.imply([a], x[want])
                            b.forbid(a, x[most + 1])
                        else:
                            b.imply([a], x[1] if want else neg(x[1]))
        for o, p in enumerate(outputs):
            loss = dict((j, m) for j, m in net.outs[o]).get(src)
            for v, a in s.outputs[p.name].at.items():
                x = w.b[(0, v)]
                if loss is None:
                    b.forbid(a, x[1])
                else:
                    b.imply([a], x[15 - loss if exact and p.analog else 1])
    if hint is not None:
        s.hint(hint.circuit, {p.name: p.coord for p in (*hint.inputs, *hint.outputs)})
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = max(0.1, time_limit)
    solver.parameters.num_workers = workers
    solver.parameters.random_seed = seed
    solver.parameters.linearization_level = 0
    solver.parameters.cp_model_probing_level = 0
    for k, x in (params or {}).items():
        setattr(solver.parameters, k, x)
    build = time.monotonic() - t0
    status = solver.solve(b.model)
    out = EmbedResult(solver.status_name(status), stats={
        "variables": len(b.model.proto.variables), "constraints": len(b.model.proto.constraints),
        "conflicts": solver.num_conflicts, "build_s": round(build, 2), "wall_s": round(time.monotonic() - t0, 2)})
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return out
    out.status = "FEASIBLE"
    ins, outs = s.ports(solver)
    out.cells = {i: next(v for v, a in x.items() if s.value(a, solver)) for i, x in enumerate(at)}
    out.found = Found(s.circuit(solver, name), ins, outs)
    return out


def _loss(edges: Sequence[Sequence[int]], src: int, rep: int, n: int, linked: int | None, fed: set[int],
          net: Netlist, link: tuple[str, str] | None) -> int | None:
    """Dust loss with which a pin of copy ``rep`` reads source ``src`` of copy 0, ``None`` if it must not."""
    if src < 0:
        return None
    reads = {j: m for j, m in edges}
    if rep == 0 or link is None:
        return reads.get(src)
    if rep == 1 and src in fed and n + linked in reads:
        return reads[n + linked]
    return None


def _outward(b: Builder, s: Structure, outputs: Sequence[OutPort], choices: Mapping[str, Sequence[Coord]],
             dims: Coord) -> None:
    """A diode can only be tapped in front of it: as an output it has to point out of the box."""
    for p in outputs:
        for v, a in s.outputs[p.name].at.items():
            inside = s.where(v, lambda q: q.block_type in (T.REPEATER, T.COMP_CMP, T.COMP_SUB) and all(
                0 <= x < m for x, m in zip(offset_coord(v, q.direction), dims)))
            b.forbid(a, inside)


# ------------------------------------------------------------------------------------------------
# compression
# ------------------------------------------------------------------------------------------------
@dataclass
class LayoutCompressor:
    """Shrink a layout without touching its network: take out one plane of blocks, push the two halves together and
    place everything near the cut anew. Every step is a small exact placement, several of them run at once."""

    net: Netlist
    tiling_for: Callable[[Coord], Mapping[str, Any]]
    ports_for: Callable[[Coord], tuple[Sequence[InPort], Sequence[OutPort]]]
    #: final judge of a smaller layout
    accept: Callable[[Found, Coord], bool]
    link: tuple[str, str] | None = None
    exact: bool = False
    axes: str = "xyz"
    #: planes on either side of the cut that are placed anew; larger ones are tried when the smaller ones fail
    seams: Sequence[int] = (1, 2)
    step_time: float = 15.0
    #: when no plane comes out that way: seconds per plane for pushing the halves together anyway and repairing the
    #: broken connections with ``LayoutGrower``
    repair_time: float = 0.0
    processes: int = 1
    seed: int = 0

    def run(self, start: Found, dims: Coord, seconds: float) -> tuple[Found, Coord]:
        """The smallest layout reached when no plane can be taken out any more or the time is up."""
        end, rng, cur = time.monotonic() + seconds, random.Random(self.seed), start
        while step := self._step(cur, dims, end, rng):
            cur, dims = step
        return cur, dims

    def _step(self, cur: Found, dims: Coord, end: float, rng: random.Random) -> tuple[Found, Coord] | None:
        cuts = [(axis, k) for axis in map("xyz".index, self.axes) for k in range(dims[axis]) if dims[axis] > 1]
        rng.shuffle(cuts)
        jobs = [j for seam in self.seams for axis, k in cuts if (j := self._job(cur, dims, axis, k, seam, end))]
        with multiprocessing.get_context("fork").Pool(self.processes) as pool:
            for found, small in pool.imap_unordered(_place_job, jobs):
                if found is not None and self.accept(found, small):
                    return found, small
            if self.repair_time:
                repairs = [(self._grower(j, rng), j["hint"], {v for v, x in j["domains"].items() if len(x) > 1},
                            self.repair_time, end) for axis, k in cuts
                           if (j := self._job(cur, dims, axis, k, self.seams[0], end))]
                for found, small in pool.imap_unordered(_repair_job, repairs):
                    if found is not None and self.accept(found, small):
                        return found, small
        return None

    def _grower(self, job: Mapping[str, Any], rng: random.Random) -> LayoutGrower:
        small = job["dims"]
        return LayoutGrower(self.net, small, *self.ports_for(small), self.tiling_for(small), self.link, self.exact,
                            rng.randrange(10 ** 6), job["name"])

    def _job(self, cur: Found, dims: Coord, axis: int, k: int, seam: int, end: float) -> dict[str, Any] | None:
        small: Coord = tuple(m - (i == axis) for i, m in enumerate(dims))  # type: ignore[assignment]

        def move(c: Coord) -> Coord:
            x = min(c[axis] - (c[axis] > k), small[axis] - 1)
            return tuple(x if i == axis else m for i, m in enumerate(c))  # type: ignore[return-value]

        def shift(ps: Sequence[PortSpec]) -> list[PortSpec]:
            return [p.model_copy(update={"coord": move(p.coord)}) for p in ps]

        blocks = {move(c): x for c, x in cur.circuit.blocks.items() if c[axis] != k}
        guess = Found(cur.circuit.model_copy(update={"blocks": blocks}), shift(cur.inputs), shift(cur.outputs))
        states = palette_states(_palette(self.net, WIRES))
        free = {v for v in product(*map(range, small)) if k - seam <= v[axis] < k + seam}
        dom = {v: list(dict.fromkeys([AIR, *states, guess.circuit.get(v)])) if v in free else [guess.circuit.get(v)]
               for v in product(*map(range, small))}
        here = {p.name: p.coord for p in (*guess.inputs, *guess.outputs)}
        ins, outs = ([replace(p, cells=[v for v in (p.cells or dom) if v in free or v == here[p.name]]) for p in ps]
                     for ps in self.ports_for(small))
        if any(not p.cells for p in (*ins, *outs)):
            return None
        return dict(net=self.net, dims=small, inputs=ins, outputs=outs, tiling=self.tiling_for(small), link=self.link,
                    exact=self.exact, domains=dom, hint=guess, time_limit=self.step_time, end=end, seed=self.seed,
                    name=cur.circuit.name)


def _repair_job(job: tuple[LayoutGrower, Found, set[Coord], float, float]) -> tuple[Found | None, Coord]:
    grower, guess, free, seconds, end = job
    left = end - time.monotonic()
    return grower.refit(guess, free, min(left, seconds)) if left > 2 else None, grower.dims


def _place_job(job: dict[str, Any]) -> tuple[Found | None, Coord]:
    left = job.pop("end") - time.monotonic()
    if left < 1:
        return None, job["dims"]
    return embed(**{**job, "time_limit": min(left, job["time_limit"])}).found, job["dims"]
