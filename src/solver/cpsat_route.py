"""Exact place and route with one label set per cell: the compact engine behind ``cpsat_layout.embed``.

The other engine there solves one static world per source, with all dust levels, for three copies of the module.
That is simple and close to the simulator, but large. Here every cell of *one* copy carries the set of sources that
can be read from it, and the neighbouring copies are the same variables seen from the other side:

* a dust cell knows a source if one drives it directly or if a feeding dust next to it knows the source
  (exactly: nothing unwanted can hide, and every claim is backed by a chain of dust that starts at the source),
* a pin has to find precisely the sources that the netlist names,
* across the boundary no signal is read at all, except where a linked output meets the linked input,
* where the boxes of neighbouring copies overlap, a cell that one of them fills is empty in the other.

Dust runs are at most ``max_run`` steps; levels are not modelled otherwise, so this is meant for netlists that
work with any wire length, or as a proposal that is simulated afterwards. With ``exact=True`` the losses at
comparator pins are fixed to the netlist's values or its ``slack`` ranges, and its ``orders`` relate them. The
netlist's ``faces`` say which parts have to point straight at a repeater or comparator.

``INFEASIBLE`` is a proof for the netlist, box and blocks, under these conditions: every part stands on (and
hangs at) blocks of its own copy, and reads blocks of its own copy only; inputs arrive on dust, or also as
power in a solid block where the port says so (``on_blocks``), and nothing else flows out through an input (unless it is
``mixed``); outputs are taken from dust, a torch, or a repeater or
comparator that faces outwards; a linked output that joins several parts reaches the next copy as one wire, or every
one of its parts drives the inlet directly.
"""
from __future__ import annotations

import random
import threading
import time
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from itertools import product
from typing import Any

from ortools.sat.python import cp_model

from ..core.circuit import Circuit
from ..core.spec import PortSpec
from ..core.types import (AIR, BlockState, BlockType, Coord, Direction, HORIZONTAL_DIRS, block, left_dir, offset_coord,
                          opposite_dir, right_dir)
from ..lattice.stacking import copies_near, copy_at
from .anneal import Found, InPort, OutPort
from .place_route import Netlist

T, D = BlockType, Direction
KIND = {"TORCH": T.TORCH, "REPEATER": T.REPEATER, "COMP_CMP": T.COMP_CMP, "COMP_SUB": T.COMP_SUB}
WIRES = ("SOLID", "GLASS", "DUST")
ALL_DIRS = (*HORIZONTAL_DIRS, D.U, D.D)
FLIP = {(x, z): {**({D.E: D.W, D.W: D.E} if x else {}), **({D.N: D.S, D.S: D.N} if z else {})}
        for x in (False, True) for z in (False, True)}
#: mirrored along x, mirrored along z (both: turned by 180 degrees)
Flip = tuple[bool, bool]
PLAIN: Flip = (False, False)


def supported(net: Netlist, dims: Coord, tiling: Mapping[str, Any] | None,
              domains: Mapping[Coord, Iterable[BlockState]] | None = None) -> bool:
    """Dotted dust and constant levels at torches and repeaters are left to ``cpsat_layout``."""
    if any(s.dust_dot for states in (domains or {}).values() for s in states):
        return False
    return not any((p[3] or p[5]) and not p[0].startswith("COMP") for p in net.parts)


class Stack:
    """Which cells of which copies lie at a place in or next to the module: (cell of the module, copy, flip)."""

    def __init__(self, dims: Coord, tiling: Mapping[str, Any]) -> None:
        self.dims = dims
        self.copies = [(0, copy_at(dims, {"kind": "none"}, 0)), *copies_near(dims, {"kind": "none", **tiling})]
        self._seen: dict[Coord, list[tuple[Coord, int, Flip]]] = {}

    def inside(self, c: Coord) -> bool:
        return all(0 <= x < m for x, m in zip(c, self.dims))

    def all(self, c: Coord) -> list[tuple[Coord, int, Flip]]:
        """Everything that may fill the place ``c``, the module itself first."""
        if c not in self._seen:
            out = []
            for r, g in self.copies:
                x, y, z = (a - b for a, b in zip(c, g.shift))
                q = (-x if g.mirror_x else x, y, -z if g.mirror_z else z)
                if self.inside(q):
                    out.append((q, r, (g.mirror_x, g.mirror_z)))
            self._seen[c] = out
        return self._seen[c]

    def clashes(self) -> set[tuple[Coord, Coord]]:
        """Cells of the module that fall on the same place in the stack; a cell may even clash with itself."""
        return {(min(v, q), max(v, q)) for v in product(*map(range, self.dims)) for q, r, _ in self.all(v) if r}


class _Model:
    def __init__(self) -> None:
        self.m = cp_model.CpModel()

    def var(self, name: str) -> Any:
        return self.m.new_bool_var(name)

    def add(self, *lits: Any) -> None:
        """A clause; ``False`` literals drop out, ``True`` satisfies it."""
        if any(x is True for x in lits):
            return
        keep = [x for x in lits if x is not False]
        self.m.add_bool_or(keep or [self.m.new_constant(0)])

    def when(self, linear: Any, *lits: Any) -> None:
        """A linear constraint that holds if all literals do."""
        if not any(x is False for x in lits):
            self.m.add(linear).only_enforce_if([x for x in lits if x is not True])

    def one(self, lits: Iterable[Any]) -> None:
        """Exactly one of them holds."""
        lits = [x for x in lits if x is not False]
        if True in [x for x in lits if isinstance(x, bool)]:
            for x in [x for x in lits if x is not True]:
                self.add(no(x))
        elif lits:
            self.m.add_exactly_one(lits)
        else:
            self.add()

    def every(self, name: str, lits: Sequence[Any]) -> Any:
        """A literal equal to the conjunction."""
        if any(x is False for x in lits):
            return False
        lits = [x for x in lits if x is not True]
        if len(lits) < 2:
            return lits[0] if lits else True
        v = self.var(name)
        for x in lits:
            self.add(no(v), x)
        self.add(v, *(no(x) for x in lits))
        return v

    def some(self, name: str, lits: Sequence[Any]) -> Any:
        return no(self.every(name, [no(x) for x in lits]))


def no(x: Any) -> Any:
    return (not x) if isinstance(x, bool) else ~x


def route(net: Netlist, dims: Coord, inputs: Sequence[InPort], outputs: Sequence[OutPort],
          tiling: Mapping[str, Any] | None = None, *, link: tuple[str, str] | None = None, exact: bool = False,
          max_run: int = 9,
          domains: Mapping[Coord, Iterable[BlockState]] | None = None,
          near: Sequence[Coord | None] | None = None, radius: int = 1, hint: Found | None = None,
          hint_cells: Mapping[int, Coord] | None = None, partial: bool = False, patience: float | None = None,
          worth: Mapping[tuple[Any, ...], float] | None = None, seek: float = 0,
          room: int | None = None,
          time_limit: float = 60.0, workers: int = 1, seed: int = 0, params: Mapping[str, Any] | None = None,
          name: str = "routed") -> tuple[str, Found | None, dict[str, Any]]:
    """(status, layout, statistics). ``near`` keeps a part within ``radius`` steps per axis of its cell
    there (``None``: anywhere). The search starts from ``hint``, with the parts in ``hint_cells``.

    With ``partial=True`` wanted connections may be missing (nothing unwanted may appear): the solver then looks
    for as many as possible with as few blocks as possible, and ``missing`` in the statistics lists the rest,
    ``nets`` the dust that carries each source; it stops ``patience`` seconds after the last improvement.
    ``worth`` says how many blocks a connection may cost, in the notation of ``missing`` (20 for the others).
    ``seek`` spends up to that many seconds on the question whether fewer connections can be missing than in
    ``hint``, before blocks are counted. If not, ``room`` asks for any other layout that is as complete and has
    at most that many blocks of wiring, chosen at random."""
    t0 = time.monotonic()
    tiling = tiling or {"kind": "none"}
    if not supported(net, dims, tiling, domains):
        raise ValueError("this stack or network needs cpsat_layout")
    if link and tiling.get("kind") != "shift":
        raise ValueError("carry links need a stack by plain translation")
    stack, b = Stack(dims, tiling), _Model()
    n, cells = len(net.parts), list(product(*map(range, dims)))
    # sources: the parts, the ports and, where the network has constant levels, redstone blocks
    block_level = n + len(net.inputs)
    allowed = None if domains is None else {v: set(domains.get(v, (AIR,))) for v in cells}
    extra = {s.block_type for states in (allowed or {}).values() for s in states} & {T.TARGET, T.SLAB_TOP, T.RS_BLOCK}
    const = any(p[3] or p[5] for p in net.parts) or T.RS_BLOCK in extra
    sources = range(block_level + const)
    pins_of = [({**dict(map(tuple, p[2])), **({block_level: 15 - p[3]} if p[3] else {})},
                {**dict(map(tuple, p[4])), **({block_level: 15 - p[5]} if p[5] else {})}) for p in net.parts]
    kinds = [KIND[p[0]] for p in net.parts]
    port_of = {p: n + k for k, p in enumerate(net.inputs)}

    # -- blocks ---------------------------------------------------------------------------------------------
    def lit(v: Coord, s: BlockState, label: str) -> Any:
        """The literal "state ``s`` is at ``v``", constant where the domain leaves no choice."""
        if allowed is None or s in allowed[v] and len(allowed[v]) > 1:
            return b.var(label)
        return s in allowed[v]

    may = lambda v, s: allowed is None or s in allowed[v]  # noqa: E731
    wire = {t: {v: lit(v, block(t), f"{t.name}{v}") for v in cells}
            for t in (T.SOLID, T.GLASS, T.DUST, *([T.RS_BLOCK] if const else []), *(extra - {T.RS_BLOCK}))}
    never = dict.fromkeys(cells, False)
    dust, source, target = wire[T.DUST], wire.get(T.RS_BLOCK, never), wire.get(T.TARGET, never)
    solid = {v: b.some(f"solid{v}", [wire[T.SOLID][v], target[v]]) for v in cells}
    put: list[dict[tuple[Coord, D], Any]] = []
    for i, (_, delay, *_) in enumerate(net.parts):
        k = kinds[i]
        dirs = (D.U, *HORIZONTAL_DIRS) if k is T.TORCH else HORIZONTAL_DIRS
        spots = {}
        home = None if near is None else near[i]
        known = home is not None and radius == 0
        for v in cells:
            if home is not None and max(abs(x - y) for x, y in zip(v, home)) > radius:
                continue
            for d in dirs:
                back = offset_coord(v, opposite_dir(d))
                floor = k is T.TORCH or v[1] > 0
                # what a part reads or stands on belongs to its own copy
                own = stack.inside(back) or not stack.all(back) and k is not T.TORCH and not pins_of[i][0]
                state = block(k, d, delay if k is T.REPEATER else 1)
                if own and floor and may(v, state):
                    spots[v, d] = (
                        True if known and allowed is not None and len(allowed[v]) == 1 else b.var(f"p{i}@{v}{d.name}"))
        if not spots:
            return "INFEASIBLE", None, {"why": f"no room for part {i}"}
        b.one(spots.values())
        put.append(spots)
    here: dict[Coord, list[Any]] = {v: [] for v in cells}
    for spots in put:
        for (v, _), a in spots.items():
            here[v].append(a)
    full: dict[Coord, Any] = {}

    def filled(v: Coord) -> Any:
        """The literal "there is a block at ``v``"."""
        if v not in full:
            full[v] = b.some(f"full{v}", [*(table[v] for table in wire.values()), *here[v]])
        return full[v]

    for v in cells:
        blocks_here = [*(table[v] for table in wire.values()), *here[v]]
        if any(x is True for x in blocks_here):
            b.one(blocks_here)
        else:
            b.m.add_at_most_one([x for x in blocks_here if x is not False])
            if not may(v, AIR):
                b.add(*blocks_here)

    for v, q in stack.clashes():
        b.add(no(filled(v)), no(filled(q)))
    shared: dict[tuple[int, Coord], Any] = {}

    def at(table: Mapping[Coord, Any], c: Coord) -> Any:
        """The literal "``table`` holds at the place ``c``", whichever copy fills it."""
        there = stack.all(c)
        if len(there) < 2:
            return table[there[0][0]] if there else False
        if (id(table), c) not in shared:
            shared[id(table), c] = b.some(f"at{c}", [table[q] for q, _, _ in there])
        return shared[id(table), c]

    def turned(d: D, flip: Flip) -> D:
        return FLIP[flip].get(d, d)

    def part_at(i: int, c: Coord, d: D) -> list[tuple[Any, int]]:
        """(literal, copy) for every copy whose part ``i`` may be at ``c`` and point in world direction ``d``."""
        return [(a, r) for q, r, flip in stack.all(c) if (a := put[i].get((q, turned(d, flip)), False)) is not False]

    torch = [{v: b.some(f"t{i}{v}", [put[i].get((v, d), False) for d in (D.U, *HORIZONTAL_DIRS)]) for v in cells}
             if kinds[i] is T.TORCH else None for i in range(n)]
    torches = {v: b.some(f"torch{v}", [t[v] for t in torch if t is not None]) for v in cells}
    floor_ok = {v: b.some(f"floor{v}", [table[v] for t, table in wire.items() if t is not T.DUST]) for v in cells}
    for v in cells:
        b.add(no(dust[v]), floor_ok.get(offset_coord(v, D.D), False))
    for i, spots in enumerate(put):
        for (v, d), a in spots.items():
            if kinds[i] is T.TORCH:
                b.add(no(a), solid[offset_coord(v, opposite_dir(d))])
            else:
                b.add(no(a), floor_ok[offset_coord(v, D.D)])

    # -- ports ----------------------------------------------------------------------------------------------
    linked_in = port_of[link[1]] if link else -1
    linked_out = {s for s, _ in net.outs[list(net.outputs).index(link[0])]} if link else set()
    entry: dict[int, dict[Coord, Any]] = {}                     # inputs on dust
    host: dict[int, dict[Coord, Any]] = {}                      # inputs that power a solid block
    alone_on: dict[int, bool] = {}                              # nothing else may flow out through this port
    for p in inputs:
        spots, blocks_ = ({v: b.var(f"{p.name}{word}{v}") for v in (p.cells if p.cells is not None else cells)
                           if ok and table[v] is not False}
                          for word, table, ok in (("@", dust, True), ("#", solid, p.on_blocks)))
        if not spots and not blocks_:
            return "INFEASIBLE", None, {"why": f"no cell for port {p.name}"}
        b.one([*spots.values(), *blocks_.values()])
        for table, some in ((dust, spots), (solid, blocks_)):
            for v, a in some.items():
                b.add(no(a), table[v])
        entry[port_of[p.name]], host[port_of[p.name]] = spots, blocks_
        alone_on[port_of[p.name]] = not p.mixed
    for v in cells:
        b.m.add_at_most_one([a[v] for a in (*entry.values(), *host.values()) if v in a])

    lacks: dict[tuple[Any, ...], Any] = {}

    def lacking(*what: Any) -> Any:
        """The literal that excuses a missing connection."""
        if not partial:
            return False
        if what not in lacks:
            lacks[what] = b.var(f"lacks{what}")
        return lacks[what]

    # -- labels ---------------------------------------------------------------------------------------------
    def carrier(v: Coord, s: int) -> bool:
        return not (dust[v] is False and solid[v] is False and (s != block_level or source[v] is False)
                    and (s >= n or kinds[s] is not T.TORCH or (torch[s] or {})[v] is False))

    has = {(v, s): b.var(f"has{v}{s}") if carrier(v, s) else False for v in cells for s in sources}
    far = {(v, s): b.m.new_int_var(0, max_run if s < block_level else 14, f"far{v}{s}") for v in cells for s in sources}
    strong: dict[tuple[Coord, int], Any] = {}
    dirty: dict[Coord, list[Any]] = defaultdict(list)           # powered from the next copy: nobody may read it
    for v in cells:
        for i in range(n):
            into = []
            if kinds[i] is T.TORCH:
                into += [((torch[i] or {})[q], r) for q, r, _ in stack.all(offset_coord(v, D.D))]
            else:
                into += [x for d in HORIZONTAL_DIRS for x in part_at(i, offset_coord(v, d), opposite_dir(d))]
            for a, r in into:
                if r and a is not False:
                    # strong power from the next copy may only end in a block that nothing reads
                    dirty[v].append(w := b.every(f"alien{v}{i}{r}", [solid[v], a]))
                    for d in ALL_DIRS:
                        b.add(no(w), no(at(dust, offset_coord(v, d))))
            strong[v, i] = b.every(f"strong{v}{i}", [solid[v], b.some(f"into{v}{i}", [a for a, r in into if not r])])
        for p in inputs:
            if p.on_blocks == "strong" and v in host[port_of[p.name]]:
                strong[v, port_of[p.name]] = host[port_of[p.name]][v]

    for v in cells:
        # a slice has to work at the end of the stack as well: a wire that climbs, from one copy to another too, may
        # only be cut by a block that is there whenever the wire is
        over = [(solid[q], r) for q, r, _ in stack.all(offset_coord(v, D.U)) if r]
        for (x, cut), d in product(over, HORIZONTAL_DIRS):
            for q, r, _ in stack.all(offset_coord(offset_coord(v, d), D.U)):
                if not min(0, r) <= cut <= max(0, r):
                    b.add(no(dust[v]), no(x), no(dust[q]))

    if link:
        forward = b.var("forward")                              # copy k drives copy k + 1, not k - 1
        carries = {v: b.var(f"carries{v}") for v in cells}
        for v in cells:
            b.add(no(carries[v]), dust[v])
            for s in sources:
                b.add(no(carries[v]), has[v, s] if s in linked_out else no(has[v, s]))
        # dust that meets the dust of the next copy gives it whatever it carries itself, so it may carry nothing else
        alone = {v: b.var(f"alone{v}") for v in entry[linked_in]}
        for v, x in alone.items():
            for s in sources:
                if s != linked_in:
                    b.add(no(x), no(has[v, s]))
    # what a neighbour feeds into the linked port: all of the linked output by dust, or one of its parts directly
    joints: dict[Coord, list[Any]] = defaultdict(list)
    drives: dict[tuple[Coord, int], list[Any]] = defaultdict(list)

    def driven_from_outside(v: Coord, r: int, a: Any, s: int) -> None:
        """Part ``s`` of copy ``r`` drives the dust at ``v`` whenever ``a`` holds."""
        port = entry[linked_in].get(v, False) if link else False
        if port is False or abs(r) > 1 or s not in linked_out:
            b.add(no(dust[v]), no(a))
            return
        b.add(no(dust[v]), no(a), port)
        b.add(no(dust[v]), no(a), forward if r < 0 else no(forward))
        drives[v, s].append(b.every(f"joint{v}{s}{r}", [a, port]))

    feeds: list[tuple[Coord, Coord, Any]] = []
    for v in cells:
        roof = no(at(solid, offset_coord(v, D.U)))
        backing: dict[int, list[Any]] = defaultdict(list)
        for i in range(block_level):
            direct = []
            for d in ALL_DIRS:
                u = offset_coord(v, d)
                if i < n and kinds[i] is not T.TORCH and d in HORIZONTAL_DIRS:
                    direct += part_at(i, u, opposite_dir(d))
                for q, r, _ in stack.all(u):
                    if i < n and kinds[i] is T.TORCH:
                        direct.append(((torch[i] or {})[q], r))
                    direct.append((strong.get((q, i), False), r))
            for a, r in direct:
                if a is False:
                    continue
                if r:
                    driven_from_outside(v, r, a, i)
                else:
                    b.add(no(a), no(dust[v]), has[v, i])
                    b.when(far[v, i] == 0, a, dust[v])
                    backing[i].append(a)
        for d in ALL_DIRS if const and dust[v] is not False else ():
            u = offset_coord(v, d)
            for q, r, _ in stack.all(u):
                if r:                                      # no crosstalk, but a slice must not count on it
                    b.add(no(dust[v]), no(source[q]))
            a = source.get(u, False)
            b.add(no(a), no(dust[v]), has[v, block_level])
            if a is not False:
                b.when(far[v, block_level] == 0, a, dust[v])
            backing[block_level].append(a)
        for s, spots in entry.items():
            a = spots.get(v, False)
            b.add(no(a), has[v, s])
            for other in sources if alone_on[s] else ():
                if other != s:
                    b.add(no(a), no(has[v, other]))
                    b.add(no(host[s].get(v, False)), no(strong.get((v, other), False)))
            if a is not False:
                b.when(far[v, s] == 0, a)
            backing[s].append(a)
        for d in HORIZONTAL_DIRS:
            w = offset_coord(v, d)
            wall, hi, lo = at(solid, w), offset_coord(w, D.U), offset_coord(w, D.D)
            for u, when, q in ((u, when, q) for u, when in ((w, ()), (hi, (wall, roof)), (lo, (no(wall),)))
                               for q in stack.all(u)):
                if dust[v] is False or dust[q[0]] is False or any(x is False for x in when):
                    continue
                f = b.every(f"feeds{u}>{v}", [dust[v], dust[q[0]], *when])
                if q[1] == 0:
                    feeds.append((q[0], v, f))
                    for s in sources:
                        b.add(no(f), no(has[q[0], s]), has[v, s])
                        a = b.var(f"via{q[0]}>{v}{s}")
                        b.add(no(a), f)
                        b.add(no(a), has[q[0], s])
                        b.when(far[v, s] == far[q[0], s] + 1, a)
                        if exact:
                            b.when(far[v, s] <= far[q[0], s] + 1, f, has[q[0], s])
                        backing[s].append(a)
                elif not link or abs(q[1]) > 1:
                    b.add(no(f))
                else:
                    # the linked output of one copy meets the linked input of the next, seen from either side
                    port_v, port_u = (entry[linked_in].get(x, False) for x in (v, q[0]))
                    into = b.every(f"into{u}>{v}", [f, port_v, alone.get(v, False), carries[q[0]],
                                                    forward if q[1] < 0 else no(forward)])
                    back = b.every(f"back{u}>{v}", [f, port_u, alone.get(q[0], False), carries[v],
                                                    forward if q[1] > 0 else no(forward)])
                    b.add(no(f), into, back)
                    joints[v].append(into)
        for s in sources:
            b.add(no(has[v, s]), no(dust[v]), *backing[s])
    if link:
        for v, a in entry[linked_in].items():
            for s in linked_out:
                b.add(no(a), *joints[v], *drives[v, s], lacking("link", linked_in))

    # -- power in solid blocks ------------------------------------------------------------------------------
    is_part = [{v: b.some(f"any{i}{v}", [put[i].get((v, d), False) for d in HORIZONTAL_DIRS])
                for v in cells} if kinds[i] is not T.TORCH else None for i in range(n)]
    compare = {v: b.some(f"comp{v}", [q[v] for i, q in enumerate(is_part) if q and kinds[i] is not T.REPEATER])
               for v in cells}

    def along(c: Coord, d: D) -> Any:
        return b.some(f"along{c}{d.name}", [a for i in range(n) if kinds[i] is T.REPEATER
                                            for x in (d, opposite_dir(d)) for a, _ in part_at(i, c, x)])

    joined: dict[tuple[Coord, D], Any] = {}
    for v in cells:
        if dust[v] is False:
            continue
        roof = no(at(solid, offset_coord(v, D.U)))
        for d in HORIZONTAL_DIRS:
            u = offset_coord(v, d)
            up = b.every(f"up{v}{d.name}", [roof, at(floor_ok, u), at(dust, offset_coord(u, D.U))])
            down = b.every(f"down{v}{d.name}", [no(at(solid, u)), at(dust, offset_coord(u, D.D))])
            joined[v, d] = b.some(f"joined{v}{d.name}",
                                  [*(at(some, u) for some in (dust, torches, compare, source, target)), along(u, d),
                                   up, down])
    points = {(v, d): b.some(f"points{v}{d.name}", [joined[v, d], b.every(
        f"alone{v}{d.name}", [no(joined[v, left_dir(d)]), no(joined[v, right_dir(d)])])]) for v, d in joined}

    for v in cells:
        weak = []
        for d, q in ((d, q) for d in (*HORIZONTAL_DIRS, D.U) for q in stack.all(offset_coord(v, d))):
            if dust[q[0]] is False or solid[v] is False:
                continue
            aims = True if d is D.U else points[q[0], turned(opposite_dir(d), q[2])]
            w = b.every(f"weak{v}{d.name}", [solid[v], dust[q[0]], aims])
            if q[1]:
                dirty[v].append(w)
            else:
                weak.append((q[0], w))
        for s in sources:
            backing2 = []
            full_power = strong.get((v, s), host[s].get(v) if s in host else None)
            own = full_power is not None
            if own:
                b.add(no(full_power), has[v, s])
                backing2.append(full_power)
                if exact and full_power is not False:
                    b.when(far[v, s] == 0, full_power)
            for u, w in weak:
                b.add(no(w), no(has[u, s]), has[v, s])
                a = b.every(f"soaks{u}>{v}{s}", [w, has[u, s]])
                backing2.append(a)
                if exact and a is not False:
                    b.when(far[v, s] <= far[u, s], a)
            if exact and solid[v] is not False:
                # the loss of a block is the loss of one of the dusts that power it
                picks = [b.var(f"least{v}{s}{k}") for k in range(len(backing2))]
                b.add(no(has[v, s]), no(solid[v]), *picks)
                for k, (x, a) in enumerate(zip(picks, backing2)):
                    b.add(no(x), a)
                    if a is not False:
                        b.when(far[v, s] >= (0 if own and k == 0 else far[weak[k - own][0], s]), x)
            b.add(no(has[v, s]), no(solid[v]), *backing2)
            if s < n and kinds[s] is T.TORCH:
                lit = (torch[s] or {})[v]
                b.add(no(lit), has[v, s])
                if exact and lit is not False:
                    b.when(far[v, s] == 0, lit)
                b.add(no(has[v, s]), dust[v], solid[v], lit)
            elif s == block_level:
                b.add(no(source[v]), has[v, s])
                if source[v] is not False:
                    b.when(far[v, s] == 0, source[v])
                b.add(no(has[v, s]), dust[v], solid[v], source[v])
            else:
                b.add(no(has[v, s]), dust[v], solid[v])

    # -- pins -----------------------------------------------------------------------------------------------
    pins = {(i, f, s) for i, p in enumerate(net.parts) if kinds[i] in (T.COMP_CMP, T.COMP_SUB) for f in (2, 4)
            for s in pins_of[i][f // 2 - 1]}
    span = {(i, f, s): (lo, hi) for i, f, s, lo, hi in net.slack}
    loss = {q: b.m.new_int_var(0, 14, f"loss{q}") for q in pins} if exact else {}
    named = {(i, f, s): pins_of[i][f // 2 - 1][s] for i, f, s in pins}
    for q, x in loss.items():
        lo, hi = span.get(q, (named[q], named[q]))
        b.m.add(x >= lo)
        b.m.add(x <= min(hi, 14))
    for more, less, k in net.orders if exact else ():
        b.m.add(sum(loss[tuple(q)] for q in more) >= sum(loss[tuple(q)] for q in less) + k)

    for s, faces in enumerate(net.faces):
        for (v, d), a in put[s].items() if faces is not None else ():
            front = [put[i].get((offset_coord(v, d), e), False) for i in range(n) if i != s and kinds[i] is not T.TORCH
                     for e in HORIZONTAL_DIRS if e is not opposite_dir(d)]
            for x in [front] if faces else [[no(x)] for x in front]:
                b.add(no(a), *x)

    for i, (want, lock) in enumerate(pins_of):
        reads: dict[Coord, list[Any]] = defaultdict(list)
        for (v, d), a in put[i].items():
            back = offset_coord(v, opposite_dir(d))
            if stack.inside(back):
                reads[back].append(a)
                for q, r, _ in stack.all(back)[1:]:
                    b.add(no(a), no(filled(q)))
            if kinds[i] is T.TORCH:
                continue
            for s in range(n):
                if kinds[s] is not T.TORCH and s not in want:
                    b.add(no(a), no(put[s].get((back, d), False)))
            for s in want:
                through = put[s].get((back, d), False) if s < n and kinds[s] is not T.TORCH else False
                b.add(no(a), has[back, s], through, lacking(i, 2, s))
                if (i, 2, s) in loss:
                    b.when(loss[i, 2, s] == far[back, s], a, has[back, s])
                    if through is not False:
                        b.when(loss[i, 2, s] == 0, a, through)
            found: dict[int, list[Any]] = defaultdict(list)
            nearest: dict[int, list[Any]] = defaultdict(list)
            for e in (left_dir(d), right_dir(d)):
                u = offset_coord(v, e)
                if not stack.all(u):
                    continue
                for s, x, r in ((s, x, r) for s in range(n) if kinds[s] is not T.TORCH
                                for x, r in part_at(s, u, opposite_dir(e))):
                    if r or s not in lock:
                        b.add(no(a), no(x))
                    else:
                        found[s].append(x)
                        nearest[s].append(x)
                        if (i, 4, s) in loss:
                            b.when(loss[i, 4, s] == 0, a, x)
                if kinds[i] is T.REPEATER:
                    continue
                own_level = source.get(u, False)
                if block_level in lock:
                    found[block_level].append(own_level)
                    nearest[block_level].append(own_level)
                    if (i, 4, block_level) in loss and own_level is not False:
                        b.when(loss[i, 4, block_level] == 0, a, own_level)
                elif const:
                    b.add(no(a), no(own_level))
                for q, r, _ in stack.all(u):
                    if r:
                        b.add(no(a), no(dust[q]))
                        b.add(no(a), no(source[q]))
                for s in sources if stack.inside(u) and dust[u] is not False else ():
                    if s not in lock:
                        b.add(no(a), no(dust[u]), no(has[u, s]))
                        continue
                    x = b.every(f"side{i}{u}{s}", [dust[u], has[u, s]])
                    found[s].append(x)
                    if (i, 4, s) in loss:
                        b.when(loss[i, 4, s] <= far[u, s], a, x)
                        y = b.var(f"nearest{i}{v}{u}{s}")
                        b.add(no(y), x)
                        b.when(loss[i, 4, s] >= far[u, s], a, y)
                        nearest[s].append(y)
            for s in lock:
                b.add(no(a), *found[s], lacking(i, 4, s))
                if (i, 4, s) in loss:
                    b.add(no(a), *nearest[s], lacking(i, 4, s))
        for c, lits in reads.items():
            r = b.some(f"reads{i}{c}", lits)
            for w in dirty[c]:
                b.add(no(r), no(w))
            for s in sources:
                if s not in want:
                    b.add(no(r), no(has[c, s]))
                elif kinds[i] is T.TORCH:
                    b.add(no(r), has[c, s], lacking(i, 2, s))

    # -- outputs --------------------------------------------------------------------------------------------
    exits: dict[str, dict[Coord, Any]] = {}
    for o, p in enumerate(outputs):
        if link and p.name == link[0]:
            continue
        want = {s for s, _ in net.outs[o]}
        spots = {}
        for v in p.cells if p.cells is not None else cells:
            ways = [dust[v]]
            if not p.dust_only and len(want) == 1 and (s := next(iter(want))) < n:
                ways += [a for d in (D.U, *HORIZONTAL_DIRS) if (a := put[s].get((v, d), False)) is not False
                         and (kinds[s] is T.TORCH or not all(0 <= x < m for x, m in zip(offset_coord(v, d), dims)))]
            a = spots[v] = b.var(f"{p.name}@{v}")
            nowhere = b.every(f"nowhere{o}", [lacking(p.name, s) for s in sorted(want)]) if partial else False
            b.add(no(a), *ways, nowhere)
            for s in sources:
                b.add(no(a), no(dust[v]), *([has[v, s], lacking(p.name, s)] if s in want else [no(has[v, s])]))
            for s, m in net.outs[o] if exact and p.analog else ():
                b.when(far[v, s] == m, a, dust[v])
        if not spots:
            return "INFEASIBLE", None, {"why": f"no cell for port {p.name}"}
        b.one(spots.values())
        exits[p.name] = spots

    if hint is not None:
        for t, table in wire.items():
            for v, a in table.items():
                if not isinstance(a, bool):
                    b.m.add_hint(a, hint.circuit.get(v).block_type is t)
        for i, spots in enumerate(put):
            for (v, d), a in spots.items():
                if not isinstance(a, bool):
                    q = hint.circuit.get(v)
                    b.m.add_hint(a, q.block_type is kinds[i] and q.direction is d
                                 and (hint_cells is None or hint_cells[i] == v))

    if partial:
        # slightly random prices, so that a search without progress at least ends in another layout; fixed blocks
        # are left out here
        rng = random.Random(seed)
        prices = [(a, rng.randint(95, 105)) for table in wire.values() for a in table.values()]
        prices += [(a, rng.randint(0, 40)) for spots in put for a in spots.values()]
        gaps = [(a, round(100 * (worth or {}).get(k, 20))) for k, a in lacks.items()]
        prices += gaps
        b.m.minimize(sum(x * a for a, x in prices if not isinstance(a, bool)))

    # -- solve ----------------------------------------------------------------------------------------------
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = max(0.1, time_limit)
    solver.parameters.num_workers = workers
    solver.parameters.random_seed = seed
    solver.parameters.linearization_level = 0
    solver.parameters.cp_model_probing_level = 0
    for k, x in (params or {}).items():
        setattr(solver.parameters, k, x)
    build = time.monotonic() - t0
    done = (cp_model.OPTIMAL, cp_model.FEASIBLE)
    status = cp_model.UNKNOWN

    def start_from_solution() -> None:
        full = [solver.value(b.m.get_int_var_from_proto_index(i)) for i in range(len(b.m.proto.variables))]
        b.m.clear_hints()
        for i, x in enumerate(full):
            b.m.add_hint(b.m.get_int_var_from_proto_index(i), x)

    if hint and partial:
        # the blocks alone do not make a solution; find the labels that go with them, so that the search starts there
        solver.parameters.fix_variables_to_their_hinted_value = True
        known = solver.solve(b.m) in done
        solver.parameters.fix_variables_to_their_hinted_value = False
        if known:
            start_from_solution()
            now = sum(x for a, x in gaps if solver.boolean_value(a))
            blocks = [a for table in wire.values() for a in table.values() if a is not False]
            used = sum(a is True or solver.boolean_value(a) for a in blocks)
        if known and seek and now:
            # first the plain question whether fewer connections can be missing; "no" often comes at once
            ask = b.m.clone()
            ask.clear_objective()
            ask.add(sum(x * a for a, x in gaps) < now)
            ask.add(sum(blocks) <= used + 12)
            solver.parameters.max_time_in_seconds = seek
            if solver.solve(ask) in done:
                start_from_solution()
            elif room is not None:
                ask = b.m.clone()
                ask.clear_objective()
                ask.clear_hints()
                ask.add(sum(x * a for a, x in gaps) <= now)
                ask.add(sum(blocks) <= max(used, room))
                for a in (a for spots in put for a in spots.values() if not isinstance(a, bool)):
                    if rng.random() < .3:
                        ask.add_hint(a, rng.random() < .3)
                solver.parameters.randomize_search = True
                solver.parameters.max_time_in_seconds = 2
                status = solver.solve(ask)
                solver.parameters.randomize_search = False
        solver.parameters.max_time_in_seconds = max(0.1, time_limit - (time.monotonic() - t0 - build))
    warm = time.monotonic() - t0 - build
    if status not in done:
        status = solver.solve(b.m, _Patience(patience) if patience else None)
    stats = {"variables": len(b.m.proto.variables), "constraints": len(b.m.proto.constraints),
             "conflicts": solver.num_conflicts, "build_s": round(build, 2), "warm_s": round(warm, 2), "wall_s": round(time.monotonic() - t0, 2)}
    if status not in done:
        return solver.status_name(status), None, stats

    on = lambda a: a is True or (a is not False and solver.boolean_value(a))  # noqa: E731
    blocks = {v: block(t) for t, table in wire.items() for v, a in table.items() if on(a)}
    stats["cells"] = {}
    if partial:
        stats["missing"] = [k for k, a in lacks.items() if on(a)]
        stats["nets"] = {s: [v for v in cells if on(dust[v]) and on(has[v, s])] for s in sources}
        stats["wiring"] = sum(b.block_type in wire for b in blocks.values())
    for i, spots in enumerate(put):
        for (v, d), a in spots.items():
            if on(a):
                blocks[v] = block(kinds[i], d, net.parts[i][1] if kinds[i] is T.REPEATER else 1)
                stats["cells"][i] = v

    def spec(p: InPort | OutPort, v: Coord) -> PortSpec:
        return PortSpec(name=p.name, coord=v, domain="analog_15" if p.analog else "binary_15")

    ins = []
    for p in inputs:
        ways = {**host[port_of[p.name]], **{v: a for v, a in entry[port_of[p.name]].items() if on(a)}}
        ins.append(spec(p, next(v for v, a in ways.items() if on(a))))
        if on(host[port_of[p.name]].get(ins[-1].coord, False)):
            ins[-1] = ins[-1].model_copy(update={"drive_mode": p.on_blocks})
    outs = []
    for p in outputs:
        if p.name in exits:
            outs.append(spec(p, next(v for v, a in exits[p.name].items() if on(a))))
        else:
            outs.append(spec(p, _tap(stack, next(q.coord for q in ins if q.name == link[1]), linked_out,
                                       put, carries, on)))
    return "FEASIBLE", Found(Circuit(name=name, blocks=blocks), ins, outs), stats


class _Patience(cp_model.CpSolverSolutionCallback):
    """Ends a search when no better solution has come for a while."""

    def __init__(self, seconds: float) -> None:
        super().__init__()
        self.seconds, self.timer = seconds, None

    def on_solution_callback(self) -> None:
        if self.timer:
            self.timer.cancel()
        self.timer = threading.Timer(self.seconds, self.stop_search)
        self.timer.daemon = True
        self.timer.start()


def _tap(stack: Stack, inlet: Coord, sources: set[int], put: Sequence[Mapping[tuple[Coord, D], Any]],
         carries: Mapping[Coord, Any], on: Any) -> Coord:
    """Where to read a linked output: the dust that touches the next copy, any dust that carries nothing else, or
    the part itself."""
    reach = {}
    for v, a in carries.items():
        if on(a):
            sides = [offset_coord(v, d) for d in HORIZONTAL_DIRS]
            around = [q for x, y, z in sides for dy in (0, 1, -1) for q in stack.all((x, y + dy, z))]
            reach[v] = any(r and q == inlet for q, r, _ in around)
    if reach:
        return max(reach, key=lambda v: reach[v])
    return next(v for (v, _), a in put[min(sources)].items() if on(a))
