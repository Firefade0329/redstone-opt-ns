"""CP-SAT encoding of static redstone.

Layers
------
``Structure``  one-hot block choice per voxel plus everything that depends on the layout only: which
               cell feeds which, dust shape, supports, isolation between tiled copies. Built once.
``World``      the settled signal levels at one instant, for given port levels.
relations      ``Encoder.steady(w)`` makes a world a fixed point, ``Encoder.step(w0, w1)`` advances it by
               one redstone tick (2 gt). Any number of worlds can hang off one structure, so an FSM layer
               only has to create worlds and link them.

Levels are exact (0..15) and stored as threshold literals ("level >= j"), so the whole model is Boolean and
no linear relaxation is needed. Integer level variables gave smaller models but about twice as many
conflicts; the solve times were similar.

Timing
------
The game runs due ticks one after another; the result may depend on the order. ``step`` computes the
order-free result ``out[n+1] = f(world n)``, which is what the game does whenever no part sees its input
move around the moment it fires. ``race`` selects how that condition is treated:

* ``"basic"``   an output that changed must hold for another redstone tick, repeater input and lock are
                stable while firing. Cheap, used for synthesis.
* ``"strict"``  no intermediate state inside a game tick may matter either (needs a second, "low" world per
                step). Implies equality with the event simulator for every update order.
* ``"detect"``  strict, but as an indicator per step instead of a constraint.
* ``"off"``     no condition.

Odd game ticks cannot be expressed: input changes must fall on even gt.
"""
from __future__ import annotations

import random
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from ortools.sat.python import cp_model

from ..core.circuit import Circuit
from ..core.spec import CircuitSpec, PhysicsConfig, PortSpec, load_physics
from ..core.types import (AIR, COMPARATORS, DIODES, HORIZONTAL_DIRS, TIMED, BlockState, BlockType, Coord,
                          Direction, add_coord, block, left_dir, offset_coord, opposite_dir, right_dir)
from ..physics.simulator import SimState, StaticRedstoneSimulator
from ..physics.vanilla import VanillaWorld
from .cpsat_lattice import Placement, Tiling, single

T = BlockType
D = Direction
Lit = Any            # BoolVar, its negation, or a Python bool
Site = tuple[int, Coord]     # (index into Tiling.reps, box voxel)

#: SLAB_TOP is left out of the defaults: electrically it is the same as GLASS.
PALETTE_BASIC = ("SOLID", "GLASS", "DUST", "TORCH", "REPEATER:1", "COMP_CMP", "COMP_SUB")
PALETTE_FULL = (*PALETTE_BASIC, "TARGET", "RS_BLOCK")


def palette_states(names: Iterable[str]) -> list[BlockState]:
    """Expand names to block states. ``REPEATER`` means all four delays, ``REPEATER:12`` delays 1 and 2,
    ``DUST:dot`` the dotted dust."""
    out: list[BlockState] = [AIR]
    for name in names:
        kind, _, opt = name.partition(":")
        t = T[kind]
        if t is T.AIR:
            continue
        if t is T.REPEATER:
            out += [block(t, d, int(n)) for n in (opt or "1234") for d in HORIZONTAL_DIRS]
        elif t in COMPARATORS:
            out += [block(t, d) for d in HORIZONTAL_DIRS]
        elif t is T.TORCH:
            out += [block(t, d) for d in (D.U, *HORIZONTAL_DIRS)]
        else:
            out.append(block(t, dot=(opt == "dot")))
    return list(dict.fromkeys(out))


# ------------------------------------------------------------------------------------------------
# literals with constant folding
# ------------------------------------------------------------------------------------------------
def neg(a: Lit) -> Lit:
    return (not a) if isinstance(a, bool) else ~a


class Builder:
    """A CpModel whose literals may also be plain ``True``/``False``."""

    def __init__(self) -> None:
        self.model = cp_model.CpModel()
        self._and: dict[tuple[int, ...], Lit] = {}

    def forget(self) -> None:
        """Drop cached conjunctions, for use after ``model`` was replaced."""
        self._and.clear()

    def bool(self, name: str = "") -> Lit:
        return self.model.new_bool_var(name)

    def level(self, lowest: int = 1) -> "Level":
        """A fresh level that is 0 or at least ``lowest``. ``lowest=0`` gives a level that is only ever
        tested for being positive (one literal)."""
        if lowest == 0:
            return Level([self.bool()] * 15, flag=True)
        lits = [self.bool() for _ in range(16 - lowest)]
        for x, y in zip(lits, lits[1:]):
            self.model.add_implication(y, x)
        return Level([lits[0]] * (lowest - 1) + lits)

    def and_(self, *lits: Lit) -> Lit:
        todo: dict[int, Lit] = {}
        for a in lits:
            if a is False:
                return False
            if a is not True:
                if ~a.index in todo:
                    return False
                todo[a.index] = a
        if not todo:
            return True
        if len(todo) == 1:
            return next(iter(todo.values()))
        key = tuple(sorted(todo))
        if key not in self._and:
            z = self.bool()
            for a in todo.values():
                self.model.add_implication(z, a)
            self.model.add_bool_or([z, *(~a for a in todo.values())])
            self._and[key] = z
        return self._and[key]

    def or_(self, *lits: Lit) -> Lit:
        return neg(self.and_(*(neg(a) for a in lits)))

    def clause(self, *lits: Lit) -> None:
        keep = []
        for a in lits:
            if a is True:
                return
            if a is not False:
                keep.append(a)
        self.model.add_bool_or(keep)

    def imply(self, conds: Iterable[Lit], *then: Lit) -> None:
        """conds all true -> at least one of ``then``."""
        keep = []
        for a in then:
            if a is True:
                return
            if a is not False:
                keep.append(a)
        for a in conds:
            if a is False:
                return
            if a is not True:
                keep.append(~a)
        self.model.add_bool_or(keep)

    def forbid(self, *lits: Lit) -> None:
        self.imply(lits)

    def at_least(self, expr: Any, rhs: int) -> None:
        """Linear side constraint over the block variables."""
        if not isinstance(expr, (int, bool)):
            self.model.add(expr >= rhs)
        elif expr < rhs:
            self.clause()

    def same(self, x: "Level", y: "Level", *when: Lit) -> None:
        for j in (1,) if x.flag or y.flag else range(1, 16):
            self.imply([*when, x[j]], y[j])
            self.imply([*when, y[j]], x[j])

    def maximum(self, target: "Level", sources: Sequence["Source"], when: Lit = True) -> None:
        """when -> target = max(0, level - drop over all sources with an open gate).

        Every threshold of the target is tied to the thresholds of the sources in both directions. A level
        needs a source one step higher at each dust step, so a dust loop cannot hold itself up."""
        groups = target.groups()                # thresholds imply the ones below: skip what repeats them
        open_ = [q for q in sources if q[0] is not False]
        for gate, src, drop in open_:
            above: Lit = False
            for lit, first, _ in reversed(groups):
                x = src[first + drop]
                if x is not above:
                    self.imply((when, gate, x), lit)
                above = x
        below: list[Lit] | None = None
        for lit, _, last in groups:
            support = [src[last + drop] for _, src, drop in open_]
            if below is None or any(x is not y for x, y in zip(support, below)):
                self.imply((when, lit), *(self.and_(gate, x) for (gate, _, _), x in zip(open_, support)))
            below = support


class Level:
    """A signal level as threshold literals: ``x[j]`` is true if the level is at least j."""

    __slots__ = ("ge", "flag")

    def __init__(self, ge: Sequence[Lit], flag: bool = False) -> None:
        self.ge = tuple(ge)
        self.flag = flag

    def __getitem__(self, j: int) -> Lit:
        return True if j <= 0 else self.ge[j - 1] if j <= 15 else False

    def groups(self) -> list[tuple[Lit, int, int]]:
        """Distinct literals as ``(literal, threshold it must react to, threshold that justifies it)``."""
        if self.flag:
            return [(self.ge[0], 1, 1)]
        out: list[tuple[Lit, int, int]] = []
        for j, x in enumerate(self.ge, 1):
            if out and x is out[-1][0] and not isinstance(x, bool):
                out[-1] = (x, out[-1][1], j)
            else:
                out.append((x, j, j))
        return out


def as_level(x: "int | Level") -> Level:
    return x if isinstance(x, Level) else Level([j <= x for j in range(1, 16)])


Source = tuple[Lit, Level, int]            # gate, level, dust steps lost on the way


# ------------------------------------------------------------------------------------------------
# layout
# ------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Edge:
    """``gate`` open: the level of cell ``src`` reaches the reader, reduced by ``drop``."""

    gate: Lit
    src: Site | None              # None: constant 15
    drop: Lit = False


@dataclass
class PortVar:
    spec: PortSpec
    at: dict[Coord, Lit]


class Structure:
    """Block variables and all layout-only literals."""

    def __init__(self, b: Builder, tiling: Tiling, palette: Iterable[str] = PALETTE_BASIC,
                 domains: Mapping[Coord, Iterable[BlockState]] | None = None,
                 inputs: Sequence[PortSpec] = (), outputs: Sequence[PortSpec] = (),
                 port_choices: Mapping[str, Iterable[Coord]] | None = None,
                 physics: PhysicsConfig | None = None, prune: bool = True, self_supported: bool = True,
                 share: "Structure | None" = None, isolate: bool = True) -> None:
        """``domains`` restricts single voxels (one state = fixed block). ``port_choices`` lets the solver
        place a port on any listed voxel; other ports stay at ``PortSpec.coord``.

        ``prune`` drops blocks that could be replaced by a simpler block without any effect; it never
        removes the last solution of a kind, so infeasibility proofs stay valid. ``self_supported`` demands
        that every part stands on or hangs from a block of its own copy, so that a stack can end anywhere.

        ``share`` reuses the block and port variables of another structure in different surroundings, e.g.
        the same module free-standing and inside a stack. ``isolate=False`` lets periodic copies read each
        other; the caller then has to say what may pass."""
        self.b, self.tiling, self.ph = b, tiling, physics or load_physics()
        self.self_supported = self_supported
        self._sets: dict[tuple, Lit] = {}
        self._memo: dict[tuple, Any] = {}
        self.voxels = list(tiling.voxels())
        self.sites: list[Site] = [(r, v) for r in range(len(tiling.reps)) for v in self.voxels]
        if share is not None:
            if share.voxels != self.voxels:
                raise ValueError("shared structures need the same box")
            self.dom, self.x, self._sets = share.dom, share.x, share._sets
            self.inputs, self.outputs = share.inputs, share.outputs
        else:
            self._make_blocks(palette, domains, inputs, outputs, port_choices)
        self._post_placement()
        if isolate and not tiling.stack:
            self._post_isolation()
        if prune and share is None:
            self._post_prune()

    def _make_blocks(self, palette: Iterable[str], domains: Mapping[Coord, Iterable[BlockState]] | None,
                     inputs: Sequence[PortSpec], outputs: Sequence[PortSpec],
                     port_choices: Mapping[str, Iterable[Coord]] | None) -> None:
        b, tiling = self.b, self.tiling
        base = palette_states(palette)
        self.dom: dict[Coord, list[BlockState]] = {
            v: list(dict.fromkeys(domains[v])) if domains and v in domains else list(base) for v in self.voxels}
        for v in tiling.self_overlap():
            self.dom[v] = [AIR]
        self._filter_supports()
        self.x: dict[Coord, dict[BlockState, Lit]] = {}
        for v in self.voxels:
            dom = self.dom[v]
            if not dom:
                raise ValueError(f"empty domain at {v}")
            if len(dom) == 1:
                self.x[v] = {dom[0]: True}
            else:
                self.x[v] = {s: b.bool(f"x{v}{s.block_type.name}{s.direction.value}{s.delay}") for s in dom}
                b.model.add_exactly_one(self.x[v].values())
        self.inputs = self._make_ports(inputs, port_choices, as_input=True)
        self.outputs = self._make_ports(outputs, port_choices, as_input=False)

    # -- construction helpers -----------------------------------------------------------------------
    def _filter_supports(self) -> None:
        """Drop states whose support can never exist (e.g. dust on the floor of a free box)."""
        changed = True
        while changed:
            changed = False
            for v in self.voxels:
                keep = [s for s in self.dom[v] if self._support_possible(v, s)]
                if len(keep) != len(self.dom[v]):
                    self.dom[v], changed = keep, True

    def _support_possible(self, v: Coord, s: BlockState) -> bool:
        need = self._support_kinds(s)
        if need is None:
            return True
        off = D.D if s.block_type is not T.TORCH else opposite_dir(s.direction)
        for g in self.tiling.reps:
            p = offset_coord(g(v), g.direction(off))
            if not any(o.block_type in need for h, w in self.tiling.candidates(p)
                       if h == g or not self.self_supported for o in self.dom[w]):
                return False
        return True

    def _support_kinds(self, s: BlockState) -> frozenset[BlockType] | None:
        t = s.block_type
        return (self.ph.dust_support if t is T.DUST else self.ph.diode_support if t in DIODES
                else self.ph.torch_support if t is T.TORCH else None)

    def _make_ports(self, specs: Sequence[PortSpec], choices: Mapping[str, Iterable[Coord]] | None,
                    as_input: bool) -> dict[str, PortVar]:
        out: dict[str, PortVar] = {}
        for p in specs:
            cand = list(choices[p.name]) if choices and p.name in choices else [p.coord]
            if as_input:
                ok = lambda t: (t is T.DUST or t in self.ph.conductors or t in DIODES)  # noqa: E731
            else:
                ok = lambda t: t in TIMED or t is T.DUST or t in self.ph.conductors  # noqa: E731
            if p.allowed_blocks:
                allowed = frozenset(p.allowed_blocks)
                ok = (lambda f: lambda t: f(t) and t in allowed)(ok)
            if as_input and p.drive_mode != "auto":
                kinds = {"direct": {T.DUST}, "rear_feed": DIODES}.get(p.drive_mode, self.ph.conductors)
                ok = (lambda f: lambda t: f(t) and t in kinds)(ok)
            cand = [v for v in cand if v in self.x and any(ok(s.block_type) for s in self.dom[v])]
            if not cand:
                raise ValueError(f"port {p.name!r} has nowhere to go")
            lits = {v: True for v in cand} if len(cand) == 1 else {v: self.b.bool(f"{p.name}@{v}") for v in cand}
            if len(cand) > 1:
                self.b.model.add_exactly_one(lits.values())
            for v, a in lits.items():
                self.b.imply([a], self.has(v, ok))
            out[p.name] = PortVar(p, lits)
        for v in self.voxels:                      # one signal per voxel
            here = [q.at[v] for q in out.values() if v in q.at]
            for i, a in enumerate(here):
                for c in here[:i]:
                    self.b.forbid(a, c)
        return out

    # -- block predicates ------------------------------------------------------------------------------
    def has(self, v: Coord, pred: Callable[[BlockType], bool]) -> Lit:
        return self.where(v, lambda s: pred(s.block_type))

    def where(self, v: Coord, pred: Callable[[BlockState], bool]) -> Lit:
        """Literal "the block in box voxel ``v`` satisfies ``pred``"."""
        dom = self.dom[v]
        hit = [i for i, s in enumerate(dom) if pred(s)]
        if not hit:
            return False
        if len(hit) == len(dom):
            return True
        if len(hit) == 1:
            return self.x[v][dom[hit[0]]]
        if len(hit) == len(dom) - 1:
            miss = next(i for i in range(len(dom)) if i not in hit)
            return ~self.x[v][dom[miss]]
        key = (v, *hit)
        if key not in self._sets:
            z = self.b.bool()
            self.b.model.add_exactly_one([self.x[v][dom[i]] for i in hit] + [~z])
            self._sets[key] = z
        return self._sets[key]

    def cell(self, p: Coord, pred: Callable[[BlockType], bool]) -> Lit:
        """Same for a world position, whichever copy fills it (type predicates only)."""
        return self.b.or_(*(self.has(v, pred) for _, v in self.tiling.candidates(p)))

    def cell_where(self, p: Coord, pred: Callable[[BlockState, Placement], bool]) -> Lit:
        return self.b.or_(*(self.where(v, lambda s, g=g: pred(s, g)) for g, v in self.tiling.candidates(p)))

    def is_cond(self, t: BlockType) -> bool:
        return t in self.ph.conductors

    def dust(self, v: Coord) -> Lit:
        return self.has(v, lambda t: t is T.DUST)

    def cond(self, v: Coord) -> Lit:
        return self.has(v, self.is_cond)

    def diode_out(self, g: Placement, v: Coord, d: Direction) -> Lit:
        """A diode in copy ``g`` whose output points in world direction ``d``."""
        return self.where(v, lambda s: s.block_type in DIODES and g.direction(s.direction) is d)

    # -- dust shape (world frame of any copy, computed once per class) -------------------------------------
    def _canon(self, g: Placement, d: Direction) -> tuple[int, Direction]:
        i, h = self.tiling.canon(g)
        return i, h.inverse().direction(d)

    def connects(self, g: Placement, v: Coord, d: Direction) -> Lit:
        """The dust at ``v`` of copy ``g`` has a connection towards ``d`` (valid if dust is there)."""
        r, dd = self._canon(g, d)
        key = ("conn", r, v, dd)
        if key not in self._memo:
            p = self.tiling.reps[r](v)
            u = offset_coord(p, dd)

            def side(s: BlockState, h: Placement) -> bool:
                t = s.block_type
                if t is T.REPEATER:
                    return h.direction(s.direction) in (dd, opposite_dir(dd))
                return t in (T.DUST, T.TARGET, T.TORCH, T.RS_BLOCK, T.COMP_CMP, T.COMP_SUB)

            is_dust = lambda t: t is T.DUST  # noqa: E731
            self._memo[key] = self.b.or_(
                self.cell_where(u, side),
                self.b.and_(self.cell(offset_coord(u, D.U), is_dust), neg(self.cell(offset_coord(p, D.U), self.is_cond))),
                self.b.and_(self.cell(offset_coord(u, D.D), is_dust), neg(self.cell(u, self.is_cond))))
        return self._memo[key]

    def points(self, g: Placement, v: Coord, d: Direction) -> Lit:
        """There is dust at ``v`` of copy ``g`` and it points towards ``d``."""
        r, dd = self._canon(g, d)
        key = ("pt", r, v, dd)
        if key not in self._memo:
            rep, b = self.tiling.reps[r], self.b
            if self.dust(v) is False:
                self._memo[key] = False
            else:
                c = {e: self.connects(rep, v, e) for e in HORIZONTAL_DIRS}
                dot = self.where(v, lambda s: s.dust_dot)
                alone = b.and_(neg(c[left_dir(dd)]), neg(c[right_dir(dd)]), b.or_(neg(dot), c[opposite_dir(dd)]))
                self._memo[key] = b.and_(self.dust(v), b.or_(c[dd], alone))
        return self._memo[key]

    # -- signal edges -----------------------------------------------------------------------------------------
    def _sources(self, g: Placement, v: Coord) -> tuple[list[tuple], list[tuple]]:
        """Edges into cell ``v`` of copy ``g`` as ``(gate, source copy | None, source voxel, drop, kind)``:
        first those that set the main level (dust level / strong power), then the weak extras."""
        r, h = self.tiling.canon(g)
        key = ("src", r, v)
        if key not in self._memo:
            self._memo[key] = self._sources_of_rep(self.tiling.reps[r], v)
        if h == Placement():
            return self._memo[key]
        moved = [[(gate, None if s is None else h.after(s), w, drop, kind) for gate, s, w, drop, kind in lst]
                 for lst in self._memo[key]]
        return moved[0], moved[1]

    def _sources_of_rep(self, g: Placement, v: Coord) -> tuple[list[tuple], list[tuple]]:
        b, til = self.b, self.tiling
        p = g(v)
        dv, cv = self.dust(v), self.cond(v)
        strong: list[tuple] = []
        weak: list[tuple] = []
        is_dust = lambda t: t is T.DUST  # noqa: E731

        def add(lst: list[tuple], gate: Lit, s: Placement | None, w: Coord | None, drop: Lit, kind: str) -> None:
            if gate is not False:
                lst.append((gate, s, w, drop, kind))

        for d in HORIZONTAL_DIRS:
            u = offset_coord(p, d)
            back = opposite_dir(d)
            for s, w in til.candidates(u):
                feeds = self.where(w, lambda q: q.block_type in (T.DUST, T.TORCH) or self.is_cond(q.block_type)
                                   or (q.block_type in DIODES and s.direction(q.direction) is back))
                into = b.or_(b.and_(dv, feeds), b.and_(cv, self.diode_out(s, w, back)))
                add(strong, into, s, w, self.dust(w), "side")
                add(strong, b.and_(dv, self.has(w, lambda t: t is T.RS_BLOCK)), None, None, False, "const")
                add(weak, b.and_(cv, self.points(s, w, back)), s, w, False, "point")
            open_roof = neg(self.cell(offset_coord(p, D.U), self.is_cond))
            side_cond = self.cell(u, self.is_cond)
            for s, w in til.candidates(offset_coord(u, D.U)):
                add(strong, b.and_(dv, self.dust(w), side_cond, open_roof), s, w, True, "feed")
            for s, w in til.candidates(offset_coord(u, D.D)):
                add(strong, b.and_(dv, self.dust(w), neg(side_cond)), s, w, True, "feed")
        for s, w in til.candidates(offset_coord(p, D.D)):
            into = b.or_(b.and_(dv, self.cond(w)), b.and_(cv, self.has(w, lambda t: t is T.TORCH)))
            add(strong, into, s, w, False, "below")
            add(strong, b.and_(dv, self.has(w, lambda t: t is T.RS_BLOCK)), None, None, False, "const")
        for s, w in til.candidates(offset_coord(p, D.U)):
            add(strong, b.and_(dv, self.has(w, lambda t: t is T.TORCH or self.is_cond(t))), s, w, False, "above")
            add(strong, b.and_(dv, self.has(w, lambda t: t is T.RS_BLOCK)), None, None, False, "const")
            add(weak, b.and_(cv, self.has(w, is_dust)), s, w, False, "dust_above")
        return strong, weak

    def _own(self, s: Placement, r: int) -> Site | None:
        """The site holding the signal of copy ``s`` as seen from rep ``r`` (None: a foreign copy)."""
        if self.tiling.stack:
            return (self.tiling.reps.index(s), (0, 0, 0))
        if self.tiling.phases > 1:
            return (self.tiling.canon(s)[0], (0, 0, 0))
        return (r, (0, 0, 0)) if s == self.tiling.reps[r] else None

    def level_edges(self, site: Site) -> tuple[list[Edge], list[Edge]]:
        """Main-level and weak-power edges into an own cell; foreign ones are excluded by isolation."""
        key = ("edges", site)
        if key not in self._memo:
            r, v = site
            res = []
            for lst in self._sources(self.tiling.reps[r], v):
                out = []
                for gate, s, w, drop, _ in lst:
                    if s is None:
                        out.append(Edge(gate, None))
                    elif (o := self._own(s, r)) is not None:
                        out.append(Edge(gate, (o[0], w), drop))
                res.append(out)
            self._memo[key] = tuple(res)
        return self._memo[key]

    def rear_edges(self, site: Site) -> list[tuple[Lit, Site | None]]:
        """``(gate, cell)`` pairs for the rear input of a diode at ``site``; ``None`` = constant 15.
        Exactly the gate of the cell behind it is open unless nothing there can be read."""
        key = ("rear", site)
        if key not in self._memo:
            r, v = site
            g = self.tiling.reps[r]
            out: list[tuple[Lit, Site | None]] = []
            for d in HORIZONTAL_DIRS:
                me = self.diode_out(g, v, d)
                if me is False:
                    continue
                for s, w in self.tiling.candidates(offset_coord(g(v), opposite_dir(d))):
                    own = self._own(s, r)
                    ok = self.where(w, lambda q: q.block_type in (T.DUST, T.TORCH) or self.is_cond(q.block_type)
                                    or (q.block_type in DIODES and s.direction(q.direction) is d))
                    if own is not None:
                        out.append((self.b.and_(me, ok), (own[0], w)))
                    out.append((self.b.and_(me, self.has(w, lambda t: t is T.RS_BLOCK)), None))
            self._memo[key] = [(a, s) for a, s in out if a is not False]
        return self._memo[key]

    def side_edges(self, site: Site) -> list[tuple[Lit, Site | None]]:
        """Side inputs of a comparator / lock inputs of a repeater."""
        key = ("side", site)
        if key not in self._memo:
            self._memo[key] = [(a, None if s is None else (self._own(s, site[0])[0], w))
                               for a, s, w in self._side_sources(site)
                               if s is None or self._own(s, site[0]) is not None]
        return self._memo[key]

    def _side_sources(self, site: Site) -> list[tuple[Lit, Placement | None, Coord | None]]:
        r, v = site
        g = self.tiling.reps[r]
        b = self.b
        out = []
        for d in HORIZONTAL_DIRS:
            across = self.where(v, lambda s: s.block_type in DIODES and
                                g.direction(s.direction) in (left_dir(d), right_dir(d)))
            comp = self.where(v, lambda s: s.block_type in COMPARATORS and
                              g.direction(s.direction) in (left_dir(d), right_dir(d)))
            if across is False:
                continue
            for s, w in self.tiling.candidates(offset_coord(g(v), d)):
                gate = b.or_(b.and_(across, self.diode_out(s, w, opposite_dir(d))), b.and_(comp, self.dust(w)))
                if gate is not False:
                    out.append((gate, s, w))
                const = b.and_(comp, self.has(w, lambda t: t is T.RS_BLOCK))
                if const is not False:
                    out.append((const, None, None))
        return out

    def host_edges(self, site: Site) -> list[tuple[Lit, Site]]:
        """``(torch here attached to that cell, cell)``"""
        key = ("host", site)
        if key not in self._memo:
            r, v = site
            g = self.tiling.reps[r]
            out = []
            for d in (D.U, *HORIZONTAL_DIRS):
                me = self.where(v, lambda s: s.block_type is T.TORCH and g.direction(s.direction) is d)
                if me is False:
                    continue
                for s, w in self.tiling.candidates(offset_coord(g(v), opposite_dir(d))):
                    own = self._own(s, r)
                    if own is not None:
                        out.append((self.b.and_(me, self.cond(w)), (own[0], w)))
            self._memo[key] = [(a, s) for a, s in out if a is not False]
        return self._memo[key]

    # -- constraints on the layout -------------------------------------------------------------------------------
    def _post_placement(self) -> None:
        b = self.b
        for group in self.tiling.clashing():
            filled = [self.has(v, lambda t: t is not T.AIR) for v in group]
            for i, a in enumerate(filled):
                for c in filled[:i]:
                    b.forbid(a, c)
        for r, g in enumerate(self.tiling.reps):
            for v in self.voxels:
                for kinds, support, off in self._support_rules(g):
                    me = self.where(v, kinds)
                    if me is not False:
                        b.imply([me], *(self.has(w, lambda t, s=support: t in s)
                                        for h, w in self.tiling.candidates(offset_coord(g(v), off))
                                        if h == g or not self.self_supported))

    def _support_rules(self, g: Placement):
        ph = self.ph
        yield (lambda s: s.block_type is T.DUST), ph.dust_support, D.D
        yield (lambda s: s.block_type in DIODES), ph.diode_support, D.D
        for d in (D.U, *HORIZONTAL_DIRS):
            hung = lambda s, d=d: s.block_type is T.TORCH and g.direction(s.direction) is d  # noqa: E731
            yield hung, ph.torch_support, opposite_dir(d)

    def _post_isolation(self) -> None:
        """No part of a copy may read a source of another copy, nor read through another copy's block.

        A foreign source that merely powers a block nobody reads is allowed. Constant sources
        (redstone blocks) are not signals and may be shared."""
        b, til = self.b, self.tiling
        for r, g in enumerate(til.reps):
            for v in self.voxels:
                p = g(v)
                strong, _ = self._sources(g, v)
                dv = self.dust(v)
                for gate, s, w, _, _ in strong:
                    if s is None or gate is False:
                        continue
                    if s != g:
                        # foreign dust/torch/diode into our dust; a foreign block only if it holds strong power
                        b.forbid(dv, gate, neg(self.cond(w)))
                        for g2, s2, *_ in self._sources(s, w)[0]:
                            if s2 is not None:
                                b.forbid(dv, gate, self.cond(w), g2)
                        b.forbid(dv, gate, self.cond(w), self._port_here(w, "strong"))
                    else:
                        for g2, s2, *_ in self._sources(s, w)[0]:
                            if s2 is not None and s2 != g:
                                b.forbid(dv, gate, self.cond(w), g2)
                # block readers: torches and diodes
                for d in (D.U, *HORIZONTAL_DIRS):
                    torch = self.where(v, lambda s: s.block_type is T.TORCH and g.direction(s.direction) is d)
                    diode = self.diode_out(g, v, d) if d is not D.U else False
                    reader = b.or_(torch, diode)
                    if reader is False:
                        continue
                    for s, w in til.candidates(offset_coord(p, opposite_dir(d))):
                        if s != g:
                            b.forbid(diode, self.where(w, lambda q: q.block_type in (T.DUST, T.TORCH) or (
                                q.block_type in DIODES and s.direction(q.direction) is d)))
                            b.forbid(reader, self.cond(w), self._port_here(w, "any"))
                        for lst in self._sources(s, w):
                            for g2, s2, *_ in lst:
                                if s2 is not None and (s != g or s2 != g):
                                    b.forbid(reader, self.cond(w), g2)
                for gate, s, _ in self._side_sources((r, v)):
                    if s is not None and s != g:
                        b.forbid(gate)
                out_here = b.or_(*(q.at[v] for q in self.outputs.values() if v in q.at))
                for lst in self._sources(g, v):
                    for g2, s2, *_ in lst:
                        if s2 is not None and s2 != g:
                            b.forbid(out_here, self.cond(v), g2)

    def _port_here(self, v: Coord, mode: str) -> Lit:
        """An input port on ``v`` that would give strong (``"strong"``) or any (``"any"``) block power."""
        return self.b.or_(*(q.at[v] for q in self.inputs.values() if v in q.at
                            and (mode == "any" or q.spec.drive_mode == "strong")))

    def _post_prune(self) -> None:
        b, til = self.b, self.tiling
        part = lambda t: t is T.DUST or t in DIODES  # noqa: E731
        reads = lambda t: t is T.DUST or t in DIODES  # noqa: E731
        has_glass = {v: any(s.block_type is T.GLASS for s in self.dom[v]) for v in self.voxels}
        for v in self.voxels:
            if len(self.dom[v]) == 1:
                continue
            free = {s.block_type for s in self.dom[v]}
            if T.AIR not in free:
                continue
            use = {k: [] for k in ("above", "port")}
            for g in til.reps:
                p = g(v)
                use["above"].append(self.cell(offset_coord(p, D.U), part))
            above = b.or_(*use["above"])
            port = b.or_(*(q.at[v] for q in (*self.inputs.values(), *self.outputs.values()) if v in q.at))
            b.imply([self.has(v, lambda t: t in (T.GLASS, T.SLAB_TOP))], above)
            conducts: list[Lit] = []
            attracts: list[Lit] = []
            near: list[Lit] = []
            for g in til.reps:
                p = g(v)
                conducts.append(self.cell(offset_coord(p, D.D), lambda t: t is T.DUST))
                strong = b.or_(*(gate for gate, *_ in self._sources(g, v)[0]))
                for d in (D.U, *HORIZONTAL_DIRS):
                    q = offset_coord(p, d)
                    away = lambda s, h, d=d: h.direction(s.direction) is d  # noqa: E731
                    conducts.append(self.cell_where(q, lambda s, h: s.block_type is T.TORCH and away(s, h)))
                    if d is not D.U:
                        conducts.append(self.cell_where(q, lambda s, h: s.block_type in DIODES and away(s, h)))
                        nd = self.cell(q, lambda t: t is T.DUST)
                        conducts.append(b.and_(nd, self.cond(v), strong))
                        attracts.append(nd)
                    near.append(self.cell(q, reads))
                near.append(self.cell(offset_coord(p, D.D), reads))
            b.imply([self.cond(v)], above, port, *conducts)
            if T.SOLID in free:
                b.imply([self.has(v, lambda t: t is T.TARGET)], *attracts)
            if has_glass[v]:
                b.imply([self.has(v, lambda t: t is T.RS_BLOCK)], *near)
            # a subtractor without side input is a plain comparator
            if T.COMP_CMP in free and T.COMP_SUB in free and len(til.reps) == 1:
                b.imply([self.has(v, lambda t: t is T.COMP_SUB)], *(e[0] for e in self._side_sources((0, v))))

    # -- reading back -----------------------------------------------------------------------------------------------
    def value(self, lit: Lit, solver: Any) -> bool:
        return lit if isinstance(lit, bool) else bool(solver.boolean_value(lit))

    def circuit(self, solver: Any, name: str = "synth") -> Circuit:
        return Circuit(name=name, blocks={v: s for v, opts in self.x.items() for s, a in opts.items()
                                          if s.block_type is not T.AIR and self.value(a, solver)})

    def ports(self, solver: Any) -> tuple[list[PortSpec], list[PortSpec]]:
        def fix(group: dict[str, PortVar]) -> list[PortSpec]:
            return [q.spec.model_copy(update={"coord": next(v for v, a in q.at.items() if self.value(a, solver))})
                    for q in group.values()]
        return fix(self.inputs), fix(self.outputs)

    def hint(self, circuit: Circuit, ports: Mapping[str, Coord] | None = None) -> None:
        m = self.b.model
        for v, opts in self.x.items():
            cur = circuit.get(v)
            if cur in opts:
                for s, a in opts.items():
                    if not isinstance(a, bool):
                        m.add_hint(a, s == cur)
        for name, q in {**self.inputs, **self.outputs}.items():
            if ports and name in ports:
                for v, a in q.at.items():
                    if not isinstance(a, bool):
                        m.add_hint(a, v == ports[name])


# ------------------------------------------------------------------------------------------------
# signals
# ------------------------------------------------------------------------------------------------
@dataclass
class World:
    """Settled levels at one instant. ``a`` is a cell's main level (dust level, part output, strong
    power of a block), ``b`` what a diode or torch reads from it, ``on`` the state of torches and
    repeaters, ``rear``/``side`` the inputs of diodes, ``cnt[q][k]`` = the repeater fires in k ticks."""

    name: str
    a: dict[Site, Level] = field(default_factory=dict)
    b: dict[Site, Level] = field(default_factory=dict)
    on: dict[Site, Lit] = field(default_factory=dict)
    rear: dict[Site, Level] = field(default_factory=dict)
    side: dict[Site, Level] = field(default_factory=dict)
    lock: dict[Site, Lit] = field(default_factory=dict)
    cnt: dict[Site, list[Lit]] = field(default_factory=dict)
    ports: list[dict[str, Level]] = field(default_factory=list)
    # strict race analysis only, see Encoder._strict
    unsure: dict[Site, Lit] = field(default_factory=dict)
    ghost: dict[Site, list[Lit]] = field(default_factory=dict)


class Encoder:
    def __init__(self, structure: Structure, max_run: int | None = None, binary: bool = False) -> None:
        """``binary``: all port levels are 0 or 15. Without comparators nothing but dust then cares about
        the exact level, which saves most threshold literals. ``max_run`` additionally limits how many
        steps powered dust may be away from its source (a restriction, not an equivalence)."""
        self.s, self.b = structure, structure.b
        s = structure
        self.torch = {q: s.has(q[1], lambda t: t is T.TORCH) for q in s.sites}
        self.rep = {q: s.has(q[1], lambda t: t is T.REPEATER) for q in s.sites}
        self.comp = {q: s.has(q[1], lambda t: t in COMPARATORS) for q in s.sites}
        self.sub = {q: s.has(q[1], lambda t: t is T.COMP_SUB) for q in s.sites}
        self.cmp = {q: s.has(q[1], lambda t: t is T.COMP_CMP) for q in s.sites}
        self.timed = {q: self.b.or_(self.torch[q], self.rep[q], self.comp[q]) for q in s.sites}
        self.max_delay = max((x.delay for d in s.dom.values() for x in d if x.block_type is T.REPEATER), default=0)
        self.binary = binary and all(c is False for c in self.comp.values())
        if max_run is not None and not self.binary:
            raise ValueError("max_run needs binary ports and a palette without comparators")
        self.lowest = 1 if max_run is None else max(1, 15 - max_run)
        self.races: list[Lit] = []
        #: ``latency[k]`` = some output needs more than k redstone ticks (filled by ``post_problem``)
        self.latency: list[Lit] = []

    # -- one instant ------------------------------------------------------------------------------------------
    def world(self, name: str, inputs: Mapping[str, Any] | Sequence[Mapping[str, Any]], state: World | None = None,
              low_of: tuple[World, World] | None = None) -> World:
        """Create a settled world. ``inputs`` maps port names to levels (ints or ``Level``), one mapping per
        representative copy if a list is given. With ``state`` the outputs of all timed parts are taken
        from that world (used when only the inputs change); ``low_of`` takes the smaller output of two
        consecutive worlds."""
        s = self.s
        w = World(name)
        per_rep = [inputs] * len(s.tiling.reps) if isinstance(inputs, Mapping) else list(inputs)
        w.ports = [{n: as_level(x) for n, x in i.items()} for i in per_rep]
        for q in s.sites:
            self._cell(w, q, state, low_of)
        for q in s.sites:
            self._levels(w, q)
        for q in s.sites:
            if self.rep[q] is not False or self.comp[q] is not False:
                self._diode_inputs(w, q)
        return w

    def _cell(self, w: World, q: Site, state: World | None, low_of: tuple[World, World] | None) -> None:
        s, b, v = self.s, self.b, q[1]
        timed = self.timed[q]
        onoff = b.or_(self.torch[q], self.rep[q])
        idle = s.has(v, lambda t: t in (T.AIR, T.GLASS, T.SLAB_TOP))
        rs = s.has(v, lambda t: t is T.RS_BLOCK)
        given: Level | None = None
        if state is not None:
            given = state.a[q]
        elif low_of is not None:
            given = Level([b.and_(x, y) for x, y in zip(low_of[0].a[q].ge, low_of[1].a[q].ge)])
        if onoff is not False:
            w.on[q] = given[1] if given is not None and onoff is True else state.on[q] if state is not None else b.bool()
        if idle is True or rs is True:
            w.a[q] = as_level(15 if rs is True else 0)
        elif given is not None and timed is True:
            w.a[q] = given
        elif onoff is True:
            w.a[q] = Level([w.on[q]] * 15)
        else:
            w.a[q] = b.level(self.lowest)
            if given is not None:
                b.same(w.a[q], given, timed)
            if onoff is not False:
                b.imply([onoff, w.on[q]], w.a[q][15])
                b.imply([onoff, neg(w.on[q])], neg(w.a[q][1]))
            b.imply([idle], neg(w.a[q][1]))
            b.imply([rs], w.a[q][15])
        if s.cond(v) is False:
            w.b[q] = w.a[q]
        else:
            w.b[q] = b.level(0 if self.binary else 1)

    def _port_edges(self, w: World, q: Site, modes: Sequence[str]) -> list[Source]:
        r, v = q
        out: list[Source] = []
        for name, p in self.s.inputs.items():
            if v not in p.at:
                continue
            here = p.at[v]
            mode = p.spec.drive_mode
            for m in modes:
                if m == "direct":
                    gate = self.b.and_(here, self.s.dust(v))
                elif m == "strong":
                    gate = self.b.and_(here, self.s.cond(v)) if mode == "strong" else False
                elif m == "weak":
                    gate = self.b.and_(here, self.s.cond(v)) if mode in ("auto", "weak") else False
                else:
                    gate = self.b.and_(here, self.s.has(v, lambda t: t in DIODES))
                if gate is not False:
                    out.append((gate, w.ports[r][name], 0))
        return out

    def _levels(self, w: World, q: Site) -> None:
        s, b = self.s, self.b
        dv, cv = s.dust(q[1]), s.cond(q[1])
        passive = b.or_(dv, cv)
        if passive is False:
            return
        strong, weak = s.level_edges(q)
        src: list[Source] = []
        for e in strong:
            if e.src is None:
                src.append((e.gate, as_level(15), 0))
            else:
                src.append((b.and_(e.gate, neg(e.drop)), w.a[e.src], 0))
                src.append((b.and_(e.gate, e.drop), w.a[e.src], 1))
        b.maximum(w.a[q], src + self._port_edges(w, q, ("direct", "strong")), passive)
        if cv is not False:
            b.same(w.b[q], w.a[q], neg(cv))
            b.maximum(w.b[q], [(True, w.a[q], 0), *((e.gate, w.a[e.src], 0) for e in weak),
                               *self._port_edges(w, q, ("weak",))], cv)

    def _diode_inputs(self, w: World, q: Site) -> None:
        s, b = self.s, self.b
        diode = b.or_(self.rep[q], self.comp[q])
        const = as_level(15)
        low = 0 if self.binary else 1
        w.rear[q] = b.level(low)
        b.maximum(w.rear[q], [(g, const if c is None else w.b[c], 0) for g, c in s.rear_edges(q)]
                  + self._port_edges(w, q, ("rear_feed",)), diode)
        side = [(g, const if c is None else w.a[c], 0) for g, c in s.side_edges(q)]
        w.side[q] = b.level(low) if side else as_level(0)
        if side:
            b.maximum(w.side[q], side, diode)
        for x in (w.rear[q], w.side[q]):           # unused cells: pin to zero
            b.imply([neg(diode)], neg(x[1]))
        if self.rep[q] is not False:
            w.lock[q] = b.and_(self.rep[q], w.side[q][1])

    def compare(self, q: Site, rear: Level, side: Level, out: Level) -> None:
        """``out`` = what a comparator at ``q`` computes from these inputs."""
        b, sub, cmp = self.b, self.sub[q], self.cmp[q]
        if sub is not False:
            for k in range(16):
                if side[k + 1] is True:                 # the next k says more
                    continue
                if side[k] is False:
                    break
                for j in range(1, 17 - k):
                    if j <= 15:
                        b.imply((sub, out[j], side[k]), rear[j + k])
                    if j + k <= 15:
                        b.imply((sub, rear[j + k]), side[k + 1], out[j])
        if cmp is not False:
            above = [b.and_(side[k], neg(rear[k])) for k in range(1, 16)]
            for x in above:
                b.forbid(cmp, x, out[1])
            for j in range(1, 16):
                b.imply([cmp, out[j]], rear[j])
                b.imply([cmp, rear[j]], out[j], *above)

    # -- relations -------------------------------------------------------------------------------------------------
    def steady(self, w: World) -> None:
        """Nothing is about to change: every part already shows what its inputs ask for."""
        b = self.b
        for q in self.s.sites:
            if self.torch[q] is not False:
                self._torch(w, q, w.on[q])
            if self.rep[q] is not False:
                b.imply([self.rep[q], w.rear[q][1]], w.on[q], w.lock[q])
                b.imply([self.rep[q], neg(w.rear[q][1])], neg(w.on[q]), w.lock[q])
                w.cnt[q] = [False] * 6
            if self.comp[q] is not False:
                self.compare(q, w.rear[q], w.side[q], w.a[q])

    def _torch(self, w: World, q: Site, nxt: Lit) -> None:
        for gate, host in self.s.host_edges(q):
            self.b.forbid(gate, nxt, w.b[host][1])
            self.b.imply([gate], nxt, w.b[host][1])

    def start(self, w: World) -> None:
        """Book the pending ticks of an explicitly given (not steady) first world."""
        for q in self.s.sites:
            if self.rep[q] is not False:
                w.cnt[q] = self._book(w, q, [False] * 6)

    def _late(self, w: World, q: Site) -> Lit:
        """An unlocked repeater here shows the wrong output."""
        b = self.b
        pw, on = w.rear[q][1], w.on[q]
        return b.and_(self.rep[q], neg(w.lock[q]), b.or_(b.and_(pw, neg(on)), b.and_(neg(pw), on)))

    def _book(self, w: World, q: Site, prev: list[Lit]) -> list[Lit]:
        """Countdown after instant ``w``: a running one advances; an idle one is booked if the repeater is
        unlocked and out of date."""
        b = self.b
        fresh = b.and_(neg(b.or_(*prev[2:])), self._late(w, q))
        out: list[Lit] = [False]
        for n in range(1, 5):
            has = self.s.where(q[1], lambda s: s.block_type is T.REPEATER and s.delay == n)
            out.append(b.or_(prev[n + 1], b.and_(fresh, has)))
        return [*out, False]

    def step(self, w0: World, inputs: Mapping[str, Any] | Sequence[Mapping[str, Any]], name: str,
             race: str = "basic", before: World | None = None) -> World:
        """The world one redstone tick after ``w0`` with the given new port levels. ``before`` is the world
        preceding ``w0`` if there is one."""
        s, b = self.s, self.b
        w1 = self.world(name, inputs)
        for q in s.sites:
            if self.torch[q] is not False:
                self._torch(w0, q, w1.on[q])
            if self.comp[q] is not False:
                self.compare(q, w0.rear[q], w0.side[q], w1.a[q])
            if self.rep[q] is not False:
                self._repeater(w0, w1, q, race)
        if race == "basic" and before is not None:
            self._hold(before, w0, w1)
        elif race in ("strict", "detect"):
            ports = [{n: Level([b.and_(x, y) for x, y in zip(p0[n].ge, p1[n].ge)]) for n in p1}
                     for p0, p1 in zip(w0.ports, w1.ports)]
            self._strict(w0, w1, self.world(name + ".low", ports, low_of=(w0, w1)), constrain=(race == "strict"))
        return w1

    def _repeater(self, w0: World, w1: World, q: Site, race: str) -> None:
        b, rep = self.b, self.rep[q]
        on0, on1, lk, pw = w0.on[q], w1.on[q], w0.lock[q], w0.rear[q][1]
        fire = w0.cnt[q][1]
        for x, y in ((on0, on1), (neg(on0), neg(on1))):
            b.imply([rep, neg(fire), x], y)
            b.imply([rep, lk, x], y)
        go = [rep, fire, neg(lk)]
        b.imply([*go, neg(on0)], on1)
        b.imply([*go, on0, pw], on1)
        b.imply([*go, on0, neg(pw)], neg(on1))
        w1.cnt[q] = self._book(w1, q, w0.cnt[q])
        if race == "basic":                                       # input and lock hold still while firing
            for x, y in ((pw, w1.rear[q][1]), (lk, w1.lock[q])):
                b.imply([rep, fire, x], y)
                b.imply([rep, fire, y], x)

    def _hold(self, w0: World, w1: World, w2: World) -> None:
        """An output that just changed stays for another tick (torches and comparators)."""
        b = self.b
        for q in self.s.sites:
            if self.torch[q] is not False:
                on0, on1, on2 = w0.on[q], w1.on[q], w2.on[q]
                b.imply([self.torch[q], on0, neg(on1)], neg(on2))
                b.imply([self.torch[q], neg(on0), on1], on2)
            if self.comp[q] is not False:
                moved = self.differs(w0.a[q], w1.a[q])
                b.same(w1.a[q], w2.a[q], self.comp[q], moved)

    # -- strict race analysis ------------------------------------------------------------------------------------------
    def _larger(self, x: Level, y: Level) -> Level:
        return Level([self.b.or_(p, q) for p, q in zip(x.ge, y.ge)])

    def differs(self, x: Level, y: Level) -> Lit:
        b = self.b
        return b.or_(*(b.or_(b.and_(p, neg(q)), b.and_(neg(p), q)) for p, q in zip(x.ge, y.ge)))

    def _strict(self, w0: World, w1: World, low: World, constrain: bool) -> None:
        """During the game tick of ``w1`` parts and ports switch one by one. Every level then stays between
        ``low`` and the larger of the two worlds. ``moving`` = the value a part computes is not the same
        throughout; ``unsure`` = some moment may have booked a tick that the final state does not call for.
        A part whose tick is due (or possibly booked) must not see a moving input."""
        b = self.b
        bad: list[Lit] = []
        for q in self.s.sites:
            doubt = w0.unsure.get(q, False)
            later: list[Lit] = []
            if self.torch[q] is not False:
                # some moment has the host unpowered / powered
                can_on = b.or_(*(b.and_(g, neg(low.b[h][1])) for g, h in self.s.host_edges(q)))
                can_off = b.or_(*(b.and_(g, b.or_(w0.b[h][1], w1.b[h][1])) for g, h in self.s.host_edges(q)))
                on0, on1 = w0.on[q], w1.on[q]
                due = b.or_(b.and_(on0, neg(on1)), b.and_(neg(on0), on1), doubt)
                bad.append(b.and_(self.torch[q], due, can_on, can_off))
                later.append(b.and_(self.torch[q], b.or_(b.and_(on1, can_off), b.and_(neg(on1), can_on))))
            if self.comp[q] is not False:
                hi, lo = b.level(1), b.level(1)
                self.compare(q, self._larger(w0.rear[q], w1.rear[q]), low.side[q], hi)
                self.compare(q, low.rear[q], self._larger(w0.side[q], w1.side[q]), lo)
                due = b.or_(self.differs(w0.a[q], w1.a[q]), doubt)
                bad.append(b.and_(self.comp[q], due, self.differs(hi, lo)))
                later.append(b.and_(self.comp[q], b.or_(self.differs(w1.a[q], hi), self.differs(w1.a[q], lo))))
            if later:
                w1.unsure[q] = b.or_(*later)
            if self.rep[q] is not False:
                bad += self._strict_repeater(w0, w1, low, q)
        flag = b.or_(*bad)
        self.races.append(flag)
        if constrain:
            b.forbid(flag)

    def _strict_repeater(self, w0: World, w1: World, low: World, q: Site) -> list[Lit]:
        """``ghost`` counts down a tick that may or may not have been booked. It is harmless only while the
        repeater is on with steady input, or locked, until it would have fired."""
        b, rep = self.b, self.rep[q]
        in_lo, lk_lo = low.rear[q][1], low.lock[q]
        in_hi, lk_hi = b.or_(w0.rear[q][1], w1.rear[q][1]), b.or_(w0.lock[q], w1.lock[q])
        lk_move = b.and_(lk_hi, neg(lk_lo))
        in_move = b.and_(in_hi, neg(in_lo))
        out = [b.and_(rep, w0.cnt[q][1], b.or_(lk_move, b.and_(neg(lk_lo), in_move)))]
        ghosts0 = w0.ghost.get(q, [False] * 5)
        calm = b.or_(b.and_(w1.on[q], w0.on[q], in_lo), lk_lo)
        out += [b.and_(rep, g, neg(calm)) for g in ghosts0]
        free = neg(b.or_(*w0.cnt[q][2:]))                          # no tick booked before this instant
        maybe = b.and_(free, neg(lk_lo), b.or_(b.and_(in_hi, neg(w1.on[q])), b.and_(neg(in_lo), w1.on[q])))
        fresh = b.and_(rep, maybe, neg(self._late(w1, q)))
        w1.ghost[q] = [b.or_(b.and_(fresh, self.s.where(q[1], lambda s, n=n: s.block_type is T.REPEATER and s.delay == n)),
                             ghosts0[n]) for n in range(1, 5)] + [False]
        return out

    # -- goals --------------------------------------------------------------------------------------------------------------
    def require(self, w: World, want: Mapping[str, int], *conds: Lit, min_high: int = 1) -> None:
        """Output ports show ``want`` (``"Q"`` or ``"Q@1"`` for the second representative copy). A binary
        port only needs level >= ``min_high`` for "on"."""
        for name, level in want.items():
            key, _, rep = name.partition("@")
            port = self.s.outputs[key]
            low = min_high if port.spec.domain == "binary_15" and level > 0 else level
            high = 15 if port.spec.domain == "binary_15" and level > 0 else level
            for v, a in port.at.items():
                x = w.b[(int(rep or 0), v)]
                self.b.imply([a, *conds], x[low])
                self.b.forbid(a, *conds, x[high + 1])

    def acyclic(self, limit: int) -> dict[Site, list[Lit]]:
        """Bound the signal path from the inputs to every part by ``limit`` redstone ticks and forbid
        feedback. ``result[q][k]`` = the readable level of cell ``q`` may still change k ticks after the
        inputs did.

        A repeater of delay n counts 2n-1: a glitch on its input can stretch to that. Side inputs of
        repeaters (locks) are forbidden, they store state."""
        s, b = self.s, self.b
        fresh = lambda: [True, *(b.bool() for _ in range(limit)), False]  # noqa: E731
        da = {q: fresh() for q in s.sites}
        db = {q: da[q] if s.cond(q[1]) is False else fresh() for q in s.sites}

        def later(x: list[Lit], y: list[Lit], by: int, *gate: Lit) -> None:
            """gate -> x >= y + by"""
            for k in range(0, limit + 1):
                b.imply([*gate, y[k]], x[min(k + by, limit + 1)])

        for q in s.sites:
            for x in {id(da[q]): da[q], id(db[q]): db[q]}.values():
                for k in range(1, limit):
                    b.imply([x[k + 1]], x[k])
            strong, weak = s.level_edges(q)
            for e in strong:
                if e.src is not None:
                    later(da[q], da[e.src], 0, e.gate)
            if db[q] is not da[q]:
                later(db[q], da[q], 0)
                for e in weak:
                    later(db[q], da[e.src], 0, e.gate)
            for gate, host in s.host_edges(q):
                later(da[q], db[host], 1, gate)
            for gate, c in s.rear_edges(q):
                if c is not None:
                    later(da[q], db[c], 1, gate)
                    for n in range(2, 5):
                        has = s.where(q[1], lambda x: x.block_type is T.REPEATER and x.delay == n)
                        later(da[q], db[c], 2 * n - 1, gate, has)
            for gate, c in s.side_edges(q):
                b.forbid(self.rep[q], gate)
                if c is not None:
                    later(da[q], da[c], 1, gate)
        return db


# ------------------------------------------------------------------------------------------------
# fixed circuits
# ------------------------------------------------------------------------------------------------
@dataclass
class Trajectory:
    """Levels per redstone tick (index k = game tick 2k). ``race[k]`` is set if the outcome of game tick
    2k could depend on the order in which the game runs the ticks due in it."""

    status: str
    levels: list[dict[Coord, int]] = field(default_factory=list)
    race: list[bool] = field(default_factory=list)

    def race_free(self) -> bool:
        return not any(self.race)


def _fixed_structure(circuit: Circuit, inputs: Sequence[PortSpec], physics: PhysicsConfig | None,
                     tiling: Tiling | None = None) -> tuple[Structure, Coord]:
    lo: Coord = (0, 0, 0)
    if tiling is None:
        lo = circuit.bounding_box()[0]
        shift = (-lo[0], -lo[1], -lo[2])
        circuit = circuit.translate(shift)
        inputs = [p.model_copy(update={"coord": add_coord(p.coord, shift)}) for p in inputs]
        tiling = single(circuit.size())
    dom = {v: [circuit.get(v)] for v in tiling.voxels()}
    return Structure(Builder(), tiling, domains=dom, inputs=inputs, physics=physics, prune=False), lo


def _read(solver: Any, x: Level) -> int:
    return sum(a if isinstance(a, bool) else solver.boolean_value(a) for a in x.ge)


def _shown(s: Structure, lo: Coord) -> dict[Site, Coord]:
    """Dust and timed parts with their world positions."""
    return {(r, v): add_coord(s.tiling.reps[r](v), lo) for r, v in s.sites
            if s.dom[v][0].block_type is T.DUST or s.dom[v][0].block_type in TIMED}


def verify_fixed_circuit_in_cpsat(circuit: Circuit, inputs: Sequence[PortSpec], waveform: Mapping[str, Sequence[int]],
                                  ticks: int, physics: PhysicsConfig | None = None, race: str = "detect",
                                  tiling: Tiling | None = None, stepwise: bool = True) -> Trajectory:
    """Run a finished circuit through the encoder instead of the simulator.

    ``waveform[p][k]`` is the level of port ``p`` from game tick 2k on (the last entry holds). The start
    is the freshly placed state of ``StaticRedstoneSimulator.initial_state``.

    With a ``tiling`` the circuit is one copy of a stack (coordinates inside ``tiling.box``). Status
    ``INFEASIBLE`` then means that copies are coupled. In a ``finite_stack`` coupling is simulated, the ports
    of the k-th copy are called ``A@k``, and levels of all copies are returned at world positions.

    ``stepwise`` solves one small model per tick, with the previous instant put in as constants. Otherwise
    all instants go into one model, as in synthesis; the answer is the same."""
    s, lo = _fixed_structure(circuit, inputs, physics, tiling)
    many = tiling is not None and bool(tiling.stack)
    enc = Encoder(s)
    shown = _shown(s, lo)

    def level(k: int) -> list[dict[str, int]]:
        def at(name: str) -> int:
            w = waveform.get(name, (0,))
            return int(w[min(k, len(w) - 1)])
        return [{p.name: at(f"{p.name}@{r}" if many else p.name) for p in inputs} for r in range(len(s.tiling.reps))]

    def solve() -> tuple[Any, str]:
        solver = cp_model.CpSolver()
        solver.parameters.num_workers = 1
        status = solver.solve(s.b.model)
        return solver, "OK" if status in (cp_model.OPTIMAL, cp_model.FEASIBLE) else solver.status_name(status)

    w = enc.world("w0", level(0))
    for q in s.sites:
        if enc.torch[q] is True:
            s.b.clause(w.on[q])
        elif enc.rep[q] is True:
            s.b.clause(neg(w.on[q]))
        elif enc.comp[q] is True:
            s.b.forbid(w.a[q][1])
    enc.start(w)
    worlds, flags = [w], [False]
    levels: list[dict[Coord, int]] = []

    def collect() -> str:
        """Solve and read all instants not read yet."""
        solver, status = solve()
        if status == "OK":
            levels.extend({p: _read(solver, x.a[q]) for q, p in shown.items()} for x in worlds[len(levels):])
            flags.extend(s.value(f, solver) for f in enc.races)
            enc.races.clear()
            if stepwise:
                worlds[-1] = _frozen(solver, worlds[-1])
                s.b.model = cp_model.CpModel()             # the layout is fixed, no literal of it is in there
                s.b.forget()
        return status

    for k in range(1, ticks):
        if stepwise and (status := collect()) != "OK":
            return Trajectory(status)
        worlds.append(enc.step(worlds[-1], level(k), f"w{k}", race, before=worlds[-2] if k > 1 else None))
    status = collect()
    return Trajectory("OK", levels, flags) if status == "OK" else Trajectory(status)


def _frozen(solver: Any, w: World) -> World:
    """The same instant with every literal replaced by its value."""
    lit = lambda a: a if isinstance(a, bool) else bool(solver.boolean_value(a))  # noqa: E731
    lev = lambda d: {q: as_level(_read(solver, x)) for q, x in d.items()}  # noqa: E731
    return World(w.name, lev(w.a), lev(w.b), {q: lit(a) for q, a in w.on.items()}, lev(w.rear), lev(w.side),
                 {q: lit(a) for q, a in w.lock.items()}, {q: [lit(a) for a in x] for q, x in w.cnt.items()}, w.ports,
                 {q: lit(a) for q, a in w.unsure.items()}, {q: [lit(a) for a in x] for q, x in w.ghost.items()})


def steady_states_in_cpsat(circuit: Circuit, inputs: Sequence[PortSpec], levels: Mapping[str, int], limit: int = 2,
                           physics: PhysicsConfig | None = None) -> list[dict[Coord, int]]:
    """Up to ``limit`` different fixed points of a finished circuit under held inputs."""
    s, lo = _fixed_structure(circuit, inputs, physics)
    enc = Encoder(s)
    w = enc.world("w", {p.name: int(levels.get(p.name, 0)) for p in inputs})
    enc.steady(w)
    found: list[dict[Coord, int]] = []
    shown = _shown(s, lo)
    while len(found) < limit:
        solver = cp_model.CpSolver()
        solver.parameters.num_workers = 1
        if solver.solve(s.b.model) not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            break
        now = {q: _read(solver, w.a[q]) for q in shown}
        found.append({shown[q]: x for q, x in now.items()})
        s.b.clause(*(enc.differs(w.a[q], as_level(x)) for q, x in now.items()))
    return found


# ------------------------------------------------------------------------------------------------
# problems
# ------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class SteadyCase:
    """Held inputs and the outputs they must give. With ``max_rt`` the circuit has to be free of feedback
    and every output must be reached by signals within that many redstone ticks. Without it only the
    existence of such a resting state is asked for, not that the circuit ever gets there."""

    inputs: dict[str, int]
    outputs: dict[str, int]
    max_rt: int | None = None


@dataclass(frozen=True)
class WaveCase:
    """Inputs per redstone tick, starting from a resting state.

    ``start`` and ``end`` name resting states; cases with the same name share the same state. At instant 0
    the resting state sees ``waveform[0]``. ``expect[k]`` constrains the outputs at instant k. With ``end``
    the last instant must be exactly that resting state. A state that is a cycle can be left in any of its
    phases and entered in any."""

    start: str
    waveform: tuple[dict[str, int], ...]
    expect: tuple[dict[str, int] | None, ...] = ()
    end: str | None = None


@dataclass(frozen=True)
class RestState:
    """A resting state: held inputs and the outputs shown meanwhile.

    With ``period_rt`` > 1 the state is a cycle of that many redstone ticks instead of a fixed point (a pulse
    running around a ring). An output that is 0 then stays 0 in all phases, any other level is shown in at
    least one phase."""

    inputs: dict[str, int]
    outputs: dict[str, int] = field(default_factory=dict)
    period_rt: int = 1


@dataclass
class Problem:
    """In a ``finite_stack`` the ports of single copies are called ``A@k``; a plain name means every copy."""

    inputs: list[PortSpec]
    outputs: list[PortSpec]
    steady: list[SteadyCase] = field(default_factory=list)
    waves: list[WaveCase] = field(default_factory=list)
    states: dict[str, RestState] = field(default_factory=dict)
    name: str = "task"
    min_high: int = 1
    #: pairs of input ports that may be exchanged without changing the task; breaks that symmetry
    swappable: list[tuple[str, str]] = field(default_factory=list)

    def is_binary(self) -> bool:
        """All inputs are 0 or 15 throughout."""
        used = [c.inputs for c in self.steady] + [s.inputs for s in self.states.values()]
        used += [i for w in self.waves for i in w.waveform]
        return all(x in (0, 15) for i in used for x in i.values())

    @classmethod
    def from_spec(cls, spec: CircuitSpec, max_rt: int | None = None) -> "Problem":
        """Truth-table specs. The latency bound comes from ``max_rt``, the row, or ``max_ticks``."""
        if spec.fsm is not None:
            raise ValueError("FSM specs are compiled by cpsat_fsm.py")
        rows = [SteadyCase(dict(r.inputs), dict(r.outputs),
                           max_rt or (r.max_settle_gt or spec.max_ticks) // 2) for r in spec.truth_table]
        p = cls(list(spec.ports.inputs), list(spec.ports.outputs), rows, name=spec.name)
        if spec.mode == "cyclic_combinational":
            return exact_latency_problem(p, min(r.max_rt for r in rows), closed=True)
        return p


def exact_latency_problem(p: Problem, rt: int, hold: int = 0, closed: bool = False) -> Problem:
    """Replace the path-length bound by the real thing: from the resting state of every row, switching to
    any other row shows the new outputs after ``rt`` redstone ticks (and for ``hold`` more).

    Feedback, unused slow parts and false paths are all allowed here, so an infeasible answer is a
    statement about every circuit in the box whose behaviour does not depend on update order.

    ``closed`` also asks each switch to end in the resting state of its row, so that any sequence of rows
    works. Use it to synthesise circuits with feedback."""
    states = {f"row{i}": RestState(c.inputs, c.outputs) for i, c in enumerate(p.steady)}
    waves = [WaveCase(f"row{i}", (d.inputs,) * (rt + hold + 1), (None,) * rt + (d.outputs,) * (hold + 1),
                      f"row{j}" if closed else None)
             for i in range(len(p.steady)) for j, d in enumerate(p.steady) if i != j]
    return Problem(p.inputs, p.outputs, [], waves, states, p.name, p.min_high, p.swappable)


def half_box(voxels: Iterable[Coord], box: Coord, axes: str = "xz") -> list[Coord]:
    """Keep the voxels in the lower half along the given mirror axes. Restricting ONE port like this loses
    nothing if box, tiling and all other choices are mirror symmetric."""
    return [v for v in voxels if all(2 * v["xyz".index(a)] <= box["xyz".index(a)] - 1 for a in axes)]


def post_problem(enc: Encoder, p: Problem, race: str = "basic",
                 steady: Sequence[SteadyCase] | None = None) -> dict[str, World]:
    """Create all worlds of a problem. Returns the resting-state worlds by name; the phases of a cycle are
    called ``name``, ``name~1``, ``name~2``, ..."""
    for x, y in p.swappable:
        at = [enc.s.inputs[n].at for n in (x, y)]
        rank = {v: i for i, v in enumerate(enc.s.voxels)}
        pos = [sum(rank[v] * a for v, a in port.items()) for port in at]
        enc.b.at_least(pos[1] - pos[0], 1)
    cases = list(p.steady if steady is None else steady)
    bounded = [c.max_rt for c in cases if c.max_rt is not None]
    if bounded:
        db = enc.acyclic(max(bounded))
        enc.latency = enc.latency or [enc.b.bool() for _ in range(max(bounded))]
        for name, port in enc.s.outputs.items():
            lim = min(c.max_rt for c in cases if c.max_rt is not None and name in c.outputs)
            for v, a in port.at.items():
                for r in range(len(enc.s.tiling.reps)):
                    enc.b.forbid(a, db[(r, v)][lim + 1])
                    for k, slow in enumerate(enc.latency):
                        enc.b.imply([a, db[(r, v)][k + 1]], slow)
    reps = range(len(enc.s.tiling.reps))
    each = lambda inputs: [{n.partition("@")[0]: x for n, x in inputs.items()  # noqa: E731
                            if n.partition("@")[2] in ("", str(r))} for r in reps]
    every = lambda out: {m: x for n, x in out.items()  # noqa: E731
                         for m in ([n] if "@" in n else [f"{n}@{r}" for r in reps])}
    for i, c in enumerate(cases):
        w = enc.world(f"case{i}", each(c.inputs))
        enc.steady(w)
        enc.require(w, every(c.outputs), min_high=p.min_high)
    # history of each state: the last ``period_rt`` worlds are its phases
    past: dict[str, list[World]] = {}
    for tag, st in p.states.items():
        if st.period_rt > 1:
            past[tag] = _cycle(enc, tag, each(st.inputs), st.period_rt, race)
            phases = past[tag][-st.period_rt:]
            for name, x in every(st.outputs).items():
                seen = [enc.b.bool() if x else True for _ in phases]
                enc.b.clause(*seen)
                for w, a in zip(phases, seen):
                    enc.require(w, {name: x}, a, min_high=p.min_high)
        else:
            w = enc.world(f"rest_{tag}", each(st.inputs))
            enc.steady(w)
            enc.require(w, every(st.outputs), min_high=p.min_high)
            past[tag] = [w]
    chains: dict[tuple, list[World]] = {}              # waves with a common beginning share its worlds
    for i, c in enumerate(p.waves):
        period, first = p.states[c.start].period_rt, tuple(sorted(c.waveform[0].items()))
        for phase in range(period):
            key = (c.start, phase, first)
            if key not in chains:
                if period > 1:
                    at = len(past[c.start]) - period + phase
                    old = past[c.start][:at]
                    chains[key] = [*old, enc.step(old[-1], each(c.waveform[0]), f"wave{i}.{phase}.0", race, old[-2])]
                else:
                    rest = past[c.start][0]
                    same = c.waveform[0] == p.states[c.start].inputs
                    w = rest if same else enc.world(f"wave{i}.0", each(c.waveform[0]), state=rest)
                    if not same:
                        enc.start(w)
                    chains[key] = [w]
            skip = len(chains[key]) - 1                # worlds before instant 0
            for k in range(1, len(c.waveform)):
                chain = chains[key]
                key = (*key, tuple(sorted(c.waveform[k].items())))
                if key not in chains:
                    chains[key] = [*chain, enc.step(chain[-1], each(c.waveform[k]), f"wave{i}.{phase}.{k}", race,
                                                    before=chain[-2] if len(chain) > 1 else None)]
            chain = chains[key]
            for w, want in zip(chain[skip:], c.expect):
                if want:
                    enc.require(w, every(want), min_high=p.min_high)
            if c.end is not None:
                goals = past[c.end][-p.states[c.end].period_rt:]
                into = [enc.b.bool() for _ in goals] if len(goals) > 1 else [True]
                enc.b.clause(*into)
                for w, a in zip(goals, into):
                    _same_state(enc, chain[-1], w, a)
    return {f"{tag}~{k}" if k else tag: w for tag, ws in past.items()
            for k, w in enumerate(ws[-p.states[tag].period_rt:])}


def _cycle(enc: Encoder, tag: str, inputs: Sequence[Mapping[str, int]], period: int, race: str) -> list[World]:
    """Worlds of a state that repeats after ``period`` steps, unrolled until no trace of a tick booked
    before the first one is left (a repeater keeps one for four steps)."""
    w = enc.world(f"rest_{tag}", inputs)
    for q in enc.s.sites:
        if enc.rep[q] is not False:
            w.cnt[q] = [False, *(enc.b.bool() for _ in range(4)), False]
    out = [w]
    for k in range(1, max(period, 2 if race == "basic" else 5) + period):
        out.append(enc.step(out[-1], inputs, f"rest_{tag}.{k}", race, before=out[-2] if k > 1 else None))
    _same_state(enc, out[period], w)
    return out


def _same_state(enc: Encoder, w: World, rest: World, *when: Lit) -> None:
    b = enc.b
    for q in enc.s.sites:
        if enc.timed[q] is not False:
            b.same(w.a[q], rest.a[q], enc.timed[q], *when)
            for x, y in zip(w.cnt.get(q, ()), rest.cnt.get(q, ())):
                b.imply([*when, x], y)
                b.imply([*when, y], x)


# ------------------------------------------------------------------------------------------------
# independent check of a finished circuit
# ------------------------------------------------------------------------------------------------
class EncoderMismatch(RuntimeError):
    """A CP-SAT solution that the simulators reject. Always a bug in the encoding or a missing race rule."""


def _wrong(port: PortSpec, want: int, got: int, min_high: int) -> bool:
    if port.domain == "binary_15":
        return (got >= min_high) != (want > 0) if want > 0 else got != 0
    return want != got


def _load(sim: StaticRedstoneSimulator, levels: Mapping[Coord, int], inputs: Mapping[str, int],
          pending: Mapping[Coord, int] | None = None) -> None:
    """``pending``: redstone ticks until a repeater fires; other late parts are due in the next one."""
    n = len(sim.net.comps)
    out = [levels[c.coord] for c in sim.net.comps]
    ports = [int(inputs.get(p, 0)) for p in sim.net.ports]
    due = [2 * k if (k := (pending or {}).get(c.coord)) else None for c in sim.net.comps]
    st = SimState(0, out, due, [0] * n, [0] * n, sim.solve_dust(out, ports), ports, [[] for _ in range(n)])
    st.prio = [sim._priority(st, c) for c in sim.net.comps]
    sim._notify(st, range(n), frozenset())
    sim.state = st


def _load_vanilla(w: VanillaWorld, levels: Mapping[Coord, int], inputs: Mapping[str, int],
                  pending: Mapping[Coord, int] | None = None) -> None:
    w.port_level.update({k: int(v) for k, v in inputs.items()})
    for c, x in levels.items():
        p = add_coord(c, w.origin)
        if p in w.lit:
            w.lit[p] = x > 0
        elif p in w.powered:
            w.powered[p] = x > 0
            if p in w.comp_out:
                w.comp_out[p] = x
        elif p in w.dust:
            w.dust[p] = x
    for c in levels:
        p = add_coord(c, w.origin)
        if w.kind(p) in TIMED:
            if k := (pending or {}).get(c):
                w.schedule_tick(p, 2 * k, 0)
            w.neighbor_changed(p)


_ORIGINS: tuple[Coord, ...] = ((0, 0, 0), (5, 3, 11), (-7, 1, 6))


def check_steady(circuit: Circuit, inputs: Sequence[PortSpec], outputs: Sequence[PortSpec], rows: Sequence[SteadyCase],
                 min_high: int = 1, tiling: Tiling | None = None, seeds: int = 4, rounds: int = 40,
                 physics: PhysicsConfig | None = None, ends: bool = False) -> list[str]:
    """Switch between truth-table rows in random order and compare the outputs from the promised latency
    on, in the event simulator (random update order) and in the block-level port at several world
    positions. With a periodic tiling, a ring of neighbour copies runs along on independent inputs;
    ``ends`` also checks the outer copies, which miss a neighbour, and the module on its own."""
    if ends and tiling is not None:
        alone = check_steady(circuit, inputs, outputs, rows, min_high, None, seeds, rounds, physics)
        if alone:
            return [f"free-standing: {alone[0]}"]
    copies = tiling.neighbour_copies() if tiling is not None else [Placement()]
    world = tiling.build(circuit, copies) if tiling is not None else circuit
    til = tiling or single((1, 1, 1))
    ins, outs = til.ports(inputs, copies), til.ports(outputs, copies)
    by = {p.name: p for p in outs}
    limit = max((r.max_rt or 20) for r in rows) * 2
    problems: list[str] = []
    for run in range(seeds + len(_ORIGINS)):
        rng = random.Random(run)
        order = [rng.sample(range(len(rows)), len(rows)) for _ in copies]
        pick = lambda n: [rows[o[n % len(o)]] if n % 7 else rng.choice(rows) for o in order]  # noqa: E731
        level = lambda sel: {f"{k}@{i}": x for i, r in enumerate(sel) for k, x in r.inputs.items()}  # noqa: E731
        if run < seeds:
            sim: Any = StaticRedstoneSimulator(world, ins, outs, physics, order="random", seed=run)
            sim.reset(level(pick(0)))
            show = sim.outputs
        else:
            sim = VanillaWorld(world, ins, outs, physics, origin=_ORIGINS[run - seeds])
            sim.place_all(level(pick(0)))
            show = sim.outputs
        for _ in range(60):
            sim.step()
        for n in range(max(rounds, 2 * len(rows))):
            sel = pick(n)
            sim.step(level(sel))
            for t in range(limit + 8):
                if t >= limit or t >= 2 * max(r.max_rt or 20 for r in sel):
                    got = show()
                    for i, r in enumerate(sel):
                        if i and tiling is not None and not ends:
                            break
                        for k, want in r.outputs.items():
                            if t >= 2 * (r.max_rt or 20) and _wrong(by[f"{k}@{i}"], want, got[f"{k}@{i}"], min_high):
                                problems.append(f"run {run} round {n} t+{t} copy {i}: {r.inputs} gives {k}="
                                                f"{got[f'{k}@{i}']}, expected {want}")
                                return problems
                sim.step()
    return problems


def check_waves(circuit: Circuit, problem: Problem, states: Mapping[str, Mapping[Coord, int]], seeds: int = 6,
                physics: PhysicsConfig | None = None,
                pending: Mapping[str, Mapping[Coord, int]] | None = None) -> list[str]:
    """Replay every ``WaveCase`` from its resting state in both simulators, cycles from each of their phases.
    Resting states without a wave are watched for a while. ``pending`` holds the ticks repeaters have booked
    in a phase of a cycle."""
    ins, outs = problem.inputs, problem.outputs
    by = {p.name: p for p in outs}
    named = lambda m, ports: {p.name: m[k] for p in ports  # noqa: E731
                              if (k := p.name if p.name in m else p.name.partition("@")[0]) in m}
    period = {tag: st.period_rt for tag, st in problem.states.items()}
    phase = lambda tag, k: f"{tag}~{k % period[tag]}" if k % period[tag] else tag  # noqa: E731
    timed = {p for p, b in circuit.blocks.items() if b.block_type in TIMED}
    idle = [WaveCase(tag, (st.inputs,) * (2 * st.period_rt + 5), (), tag) for tag, st in problem.states.items()]
    for i, c in enumerate([*problem.waves, *idle]):
        what = f"wave {i}" if i < len(problem.waves) else f"state {c.start}"
        rest = named(problem.states[c.start].inputs, ins)
        for run in range((seeds + len(_ORIGINS)) * period[c.start]):
            run, k0 = divmod(run, period[c.start])
            cyclic = period[c.start] > 1                      # inputs then change together with a due tick
            tag = phase(c.start, k0 - 1) if cyclic else c.start
            if run < seeds:
                sim: Any = StaticRedstoneSimulator(circuit, ins, outs, physics, order="random" if run else "fifo", seed=run)
                _load(sim, states[tag], rest, (pending or {}).get(tag))
            else:
                sim = VanillaWorld(circuit, ins, outs, physics, origin=_ORIGINS[run - seeds])
                _load_vanilla(sim, states[tag], rest, (pending or {}).get(tag))
            for k in range(len(c.waveform)):
                if k or cyclic:
                    sim.step()
                sim.step(named(c.waveform[k], ins))
                want = c.expect[k] if k < len(c.expect) else None
                for n, x in named(want or {}, outs).items():
                    got = sim.outputs()[n]
                    if _wrong(by[n], x, got, problem.min_high):
                        return [f"{what} run {run} instant {k}: {n}={got}, expected {x}"]
            if c.end is not None:
                now = ({x.coord: sim.state.out[x.index] for x in sim.net.comps} if run < seeds else
                       {p: v for p, v in sim.levels().items() if p in timed})
                diffs = [{p: (v, goal[p]) for p, v in now.items() if goal[p] != v}
                         for goal in (states[phase(c.end, k)] for k in range(period[c.end]))]
                if all(diffs):
                    return [f"{what} run {run}: ends in {min(diffs, key=len)} instead of state {c.end}"]
    return []


# ------------------------------------------------------------------------------------------------
# synthesis
# ------------------------------------------------------------------------------------------------
@dataclass
class Solution:
    circuit: Circuit
    inputs: list[PortSpec]
    outputs: list[PortSpec]
    objective: float
    #: levels of every cell in the resting states (world positions if the search box was a finite stack)
    states: dict[str, dict[Coord, int]] = field(default_factory=dict)
    #: redstone ticks until a repeater fires, for the phases of cycles
    pending: dict[str, dict[Coord, int]] = field(default_factory=dict)

    def to_circuit(self, **meta: Any) -> Circuit:
        """The circuit with its ports (and ``meta``) stored in the metadata."""
        c = self.circuit.model_copy(deep=True)
        c.metadata.update({"inputs": [p.model_dump(mode="json") for p in self.inputs],
                           "outputs": [p.model_dump(mode="json") for p in self.outputs], **meta})
        return c


@dataclass
class SynthesisResult:
    status: str                          # OPTIMAL | FEASIBLE | INFEASIBLE | UNKNOWN
    best: Solution | None = None
    bound: float | None = None
    stats: dict[str, Any] = field(default_factory=dict)
    incumbents: list[Solution] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.best is not None


DEFAULT_OBJECTIVE = {"component_count": 10, "block_count": 1}


class _Incumbents(cp_model.CpSolverSolutionCallback):
    def __init__(self, read: Callable[[Any], Solution], check: Callable[[Solution], list[str]],
                 on_solution: Callable[[Solution], None] | None, scored: bool) -> None:
        super().__init__()
        self.scored = scored
        self.read, self.check, self.on_solution = read, check, on_solution
        self.good: list[Solution] = []
        self.failed: list[tuple[Solution, list[str]]] = []
        self.crash: BaseException | None = None

    def on_solution_callback(self) -> None:
        try:
            sol = self.read(self)
            sol.objective = self.objective_value if self.scored else 0.0
            problems = self.check(sol)
            if problems:
                self.failed.append((sol, problems))
                self.stop_search()
                return
            self.good.append(sol)
            if self.on_solution:
                self.on_solution(sol)
        except BaseException as e:  # noqa: BLE001 - re-raised after the solve, OR-tools would swallow it
            self.crash = e
            self.stop_search()


def _cost(enc: Encoder, objective: Mapping[str, float]) -> Any:
    unknown = set(objective) - {"component_count", "block_count", "max_latency_rt"}
    if unknown:
        raise ValueError(f"unknown objective terms {sorted(unknown)}")
    terms: list[Any] = []
    for v in enc.s.voxels:
        for st, a in enc.s.x[v].items():
            t = st.block_type
            w = 0 if t is T.AIR else objective.get("block_count", 0)
            if t is T.DUST or t in TIMED or t in (T.TARGET, T.RS_BLOCK):
                w += objective.get("component_count", 0)
            if w:
                terms.append(w * a)
    if objective.get("max_latency_rt"):
        if not enc.latency:
            raise ValueError("max_latency_rt needs truth-table rows with max_rt")
        terms += [objective["max_latency_rt"] * a for a in enc.latency]
    return sum(terms)


def synthesize(spec: CircuitSpec | Problem, box: Coord, lattice: Tiling | None = None,
               palette: Iterable[str] = PALETTE_BASIC, time_limit: float = 60.0,
               objective: Mapping[str, float] | None = DEFAULT_OBJECTIVE,
               hints: Solution | None = None, on_solution: Callable[[Solution], None] | None = None, *,
               port_choices: Mapping[str, Iterable[Coord]] | None = None,
               domains: Mapping[Coord, Iterable[BlockState]] | None = None, race: str = "basic",
               physics: PhysicsConfig | None = None, workers: int = 2, seed: int = 0, prune: bool = True,
               ends: bool = False, self_supported: bool = True,
               max_run: int | None = None, first_rows: int = 16, max_cost: float | None = None, log: bool = False,
               params: Mapping[str, Any] | None = None) -> SynthesisResult:
    """Search the whole box for a layout meeting ``spec``.

    With a periodic ``lattice`` the module is guaranteed inside a stack; ``ends=True`` also demands that it
    works free-standing, as the last module of a stack does on its open side.

    ``max_run`` (torch/repeater palettes only) limits dust runs, a restriction that speeds the search up a lot;
    an infeasible answer then only covers circuits with such short runs.

    Solve times of large feasible problems vary by an order of magnitude with ``seed``: several short runs
    with different seeds beat one long one.

    ``objective`` maps ``component_count`` / ``block_count`` / ``max_latency_rt`` to integer weights (``None``:
    any solution); far apart weights give a lexicographic order. ``max_latency_rt`` is the longest signal path
    to an output, as bounded by ``Encoder.acyclic``. The volume is given by the box.

    Every incumbent is replayed in both simulators before it is reported; a rejected one raises
    ``EncoderMismatch``, except when the cheap race rule let an order-dependent wave solution through. Then
    the search restarts with the strict rule and ``stats["race_restarts"]`` counts it.

    Truth tables longer than ``first_rows`` start with a sample; rows a candidate fails are added (CEGAR).
    ``INFEASIBLE`` is always a proof for the whole table, since a subset of rows is already impossible."""
    if isinstance(spec, CircuitSpec):
        prob, physics = Problem.from_spec(spec), physics or spec.physics()
    else:
        prob = spec
    tiling = lattice or single(box)
    if tiling.box != box:
        raise ValueError("lattice was built for another box")
    rows = list(prob.steady)
    active = rows if len(rows) <= first_rows else random.Random(seed).sample(rows, first_rows)
    t0 = time.monotonic()
    stats: dict[str, Any] = {"rounds": 0, "race_restarts": 0, "conflicts": 0, "branches": 0}
    out = SynthesisResult("UNKNOWN", stats=stats)
    while True:
        left = time_limit - (time.monotonic() - t0)
        if left <= 0:
            break
        b = Builder()
        s = Structure(b, tiling, palette, domains, prob.inputs, prob.outputs, port_choices, physics, prune, self_supported)
        enc = Encoder(s, max_run, prob.is_binary())
        rest = post_problem(enc, prob, race, steady=active)
        if ends:
            alone = Encoder(Structure(b, single(box), physics=physics, share=s), max_run, prob.is_binary())
            alone.latency = enc.latency
            post_problem(alone, prob, race, steady=active)
        if objective:
            cost = _cost(enc, objective)
            if max_cost is not None:
                b.at_least(-cost, -int(max_cost))
            b.model.minimize(cost)
        if hints is not None:
            s.hint(hints.circuit, {p.name: p.coord for p in (*hints.inputs, *hints.outputs)})

        def read(solver: Any) -> Solution:
            ins, outs = s.ports(solver)
            seen = {q: tiling.reps[q[0]](q[1]) for q in s.sites if tiling.stack or q[0] == 0}
            states = {tag: {p: _read(solver, w.a[q]) for q, p in seen.items()} for tag, w in rest.items()}
            pending = {tag: {p: k for q, p in seen.items() for k, a in enumerate(w.cnt.get(q, ())) if s.value(a, solver)}
                       for tag, w in rest.items()}
            return Solution(s.circuit(solver, prob.name), ins, outs, 0.0, states, pending)

        missing: list[SteadyCase] = []

        def check(sol: Solution) -> list[str]:
            p = Problem(sol.inputs, sol.outputs, prob.steady, prob.waves, prob.states, prob.name, prob.min_high)
            if len(active) < len(rows):
                bad = [r for r in rows if r not in active and
                       check_steady(sol.circuit, sol.inputs, sol.outputs, [r], prob.min_high, None, 1, 1, physics)]
                if bad:
                    missing.extend(bad[:4])
                    return ["missing rows"]
            res = check_steady(sol.circuit, sol.inputs, sol.outputs, rows, prob.min_high,
                               tiling if not tiling.stack else None, physics=physics, ends=ends) if rows else []
            if res or not prob.states:
                return res
            world = sol.circuit
            if tiling.stack:
                world, p.inputs, p.outputs = tiling.build(world), tiling.ports(sol.inputs), tiling.ports(sol.outputs)
            return check_waves(world, p, sol.states, physics=physics, pending=sol.pending)

        cb = _Incumbents(read, check, on_solution, bool(objective))
        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = left
        solver.parameters.num_workers = workers
        solver.parameters.random_seed = seed
        solver.parameters.log_search_progress = log
        # the LP relaxation of gated maxima is useless and probing costs more than it saves here
        solver.parameters.linearization_level = 0
        solver.parameters.cp_model_probing_level = 0
        for k, v in (params or {}).items():
            setattr(solver.parameters, k, v)
        status = solver.solve(b.model, cb)
        stats["rounds"] += 1
        stats["conflicts"] += solver.num_conflicts
        stats["branches"] += solver.num_branches
        stats["variables"], stats["constraints"] = len(b.model.proto.variables), len(b.model.proto.constraints)
        stats["wall_s"] = round(time.monotonic() - t0, 3)
        if cb.crash is not None:
            raise cb.crash
        if missing:
            active = active + missing
            continue
        if cb.failed:
            sol, why = cb.failed[0]
            if prob.waves and race == "basic":
                race = "strict"
                stats["race_restarts"] += 1
                continue
            raise EncoderMismatch(f"{why[0]}\n{sol.to_circuit().to_json()}")
        out.incumbents += cb.good
        out.best = cb.good[-1] if cb.good else out.best
        out.status = solver.status_name(status)
        if objective and status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            out.bound = solver.best_objective_bound
        elif status == cp_model.OPTIMAL:
            out.status = "FEASIBLE"
        break
    return out
