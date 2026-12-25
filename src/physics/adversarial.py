"""Attacks a finished circuit with awkward input timing and looks for a wrong answer.

A ``Reference`` says what the circuit should do. Input sequences are played on several *engines*:
the event simulator with shuffled update order, and the block-level port of the game code at
different world positions and rotations. Nothing here proves correctness (``src.verifier`` does);
the point is an independent check that knows nothing about how the circuit was found.
"""
from __future__ import annotations

import random
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field

from pydantic import BaseModel, Field

from ..core.circuit import Circuit
from ..core.spec import PhysicsConfig, PortSpec
from ..core.types import Coord
from .simulator import StaticRedstoneSimulator, tile, tiled_ports
from .vanilla import VanillaWorld

Levels = Mapping[str, int]


# ------------------------------------------------------------------------------------------------
# what the circuit should do
# ------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Reference:
    """``start(outputs)`` reads the state after power-up, ``update(state, inputs, gt)`` is called for
    every stretch of constant inputs, ``expect(state, inputs)`` gives the settled outputs."""

    start: Callable[[Levels], Hashable]
    update: Callable[[Hashable, Levels, int], Hashable]
    expect: Callable[[Hashable, Levels], Levels]
    idle: Mapping[str, int]
    #: while these inputs are active the outputs are not looked at (they may still be changing)
    strobes: tuple[str, ...] = ()
    #: inputs that must already be stable before a pulse and stay so after it
    data: tuple[str, ...] = ()
    analog: bool = False                      # compare exact levels instead of on/off
    #: inputs played before ``start`` (reset sequence)
    prepare: tuple[tuple[Mapping[str, int], int], ...] = ()

    def right(self, got: Levels, want: Levels) -> bool:
        return all(got[k] == v if self.analog else (got[k] > 0) == (v > 0) for k, v in want.items())

    def resting(self, x: Levels) -> bool:
        return all(x[p] == self.idle[p] for p in self.strobes)

    def around(self, x: Levels) -> dict[str, int]:
        """Inputs before and after the pulse ``x``."""
        return {k: v for k, v in x.items() if k in self.data}


def function_reference(fn: Callable[[Levels], Levels], idle: Mapping[str, int], analog: bool = False) -> Reference:
    return Reference(lambda out: None, lambda s, x, gt: None, lambda s, x: fn(x), idle, analog=analog)


def toggle_reference(clk: str, out: str) -> Reference:
    return Reference(lambda o: int(o[out] > 0), lambda q, x, gt: 1 - q if x[clk] else q,
                     lambda q, x: {out: 15 * q}, {clk: 0}, (clk,))


def latch_reference(data: str, enable: str, out: str, write_level: int = 15, idle_level: int = 0,
                    analog: bool = True) -> Reference:
    return Reference(lambda o: o[out], lambda q, x, gt: x[data] if x[enable] == write_level else q,
                     lambda q, x: {out: q}, {data: 0, enable: idle_level}, (enable,), (data,), analog)


def integrator_reference(up: str, down: str, out: str, step_gt: int,
                         prepare: Sequence[tuple[Mapping[str, int], int]] = ()) -> Reference:
    def update(q, x, gt):
        return max(0, min(15, q + ((x[up] > 0) - (x[down] > 0)) * (gt // step_gt)))
    return Reference(lambda o: o[out], update, lambda q, x: {out: q}, {up: 0, down: 0}, (up, down), (), True,
                     tuple(prepare))


# ------------------------------------------------------------------------------------------------
# engines
# ------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Engine:
    kind: str                                 # "simulator" | "game"
    seed: int = 0                             # simulator: < 0 means the fixed order
    origin: Coord = (0, 0, 0)
    turns: int = 0                            # quarter turns around the vertical axis
    inputs_last: bool = False

    def __str__(self) -> str:
        if self.kind == "simulator":
            return "simulator, fixed order" if self.seed < 0 else f"simulator, random order {self.seed}"
        return (f"game code at {self.origin}, rotated {90 * self.turns} deg"
                + (", late inputs" if self.inputs_last else ""))


def default_engines(seeds: int = 4, places: int = 4) -> list[Engine]:
    spots = [(0, 0, 0), (3, 64, 5), (7, 1, 12), (-9, 70, -6), (13, 5, 2), (100, 63, -41), (6, 80, 31), (-1, -60, 9)]
    return ([Engine("simulator", s) for s in range(-1, seeds)]
            + [Engine("game", 0, spots[i % len(spots)], i % 4, bool(i % 2)) for i in range(places)])


def rotate_port(p: PortSpec, turns: int) -> PortSpec:
    x, y, z = p.coord
    for _ in range(turns % 4):
        x, z = -z, x
    return p.model_copy(update={"coord": (x, y, z)})


class _Runner:
    """One circuit on one engine: constant-input stretches in, outputs out."""

    def __init__(self, circuit: Circuit, inputs: Sequence[PortSpec], outputs: Sequence[PortSpec], engine: Engine,
                 physics: PhysicsConfig | None) -> None:
        self.engine = engine
        if engine.kind == "simulator":
            self.sim = StaticRedstoneSimulator(circuit, inputs, outputs, physics,
                                               "fifo" if engine.seed < 0 else "random", engine.seed)
        else:
            t = engine.turns
            self.world = VanillaWorld(circuit.rotate_y(t), [rotate_port(p, t) for p in inputs],
                                      [rotate_port(p, t) for p in outputs], physics, engine.origin)

    def begin(self, idle: Levels, max_gt: int = 400) -> dict[str, int]:
        if self.engine.kind == "simulator":
            self.sim.reset(idle)
            self.sim.settle(max_gt=max_gt)
            return self.sim.outputs()
        self.world.place_all(idle)
        for _ in range(max_gt):
            if not self.world.scheduled:
                break
            self.world.step()
        return self.world.outputs()

    def play(self, inputs: Levels, gt: int) -> dict[str, int]:
        if self.engine.kind == "simulator":
            st = self.sim.state
            self.sim.advance(st, inputs)
            for k in range(1, gt):
                if not any(d is not None for d in st.due):          # at rest: skip ahead
                    st.t += gt - k
                    break
                self.sim.advance(st)
            return self.sim.outputs()
        w = self.world
        w.step(inputs, self.engine.inputs_last)
        for k in range(1, gt):
            if not w.scheduled:
                w.time += gt - k
                break
            w.step()
        return w.outputs()


# ------------------------------------------------------------------------------------------------
# results
# ------------------------------------------------------------------------------------------------
Segment = tuple[dict[str, int], int]          # (input levels, gt)


class Failure(BaseModel):
    attack: str
    engine: str
    segments: list[tuple[dict[str, int], int]]
    expected: dict[str, int]
    got: dict[str, int]

    def __str__(self) -> str:
        return f"{self.attack} on {self.engine}: expected {self.expected}, got {self.got} after {self.segments[-6:]}"


class AdversarialReport(BaseModel):
    circuit: str
    runs: int = 0
    engines: int = 0
    pulse_widths_ok: list[int] = Field(default_factory=list)
    pulse_widths_failed: list[int] = Field(default_factory=list)
    #: per pulse width: shortest low time from which on every longer one works too
    min_safe_gap_gt: dict[int, int | None] = Field(default_factory=dict)
    stagger_failed_gt: list[int] = Field(default_factory=list)
    failures: list[Failure] = Field(default_factory=list)

    @property
    def survived(self) -> bool:
        return not self.failures


# ------------------------------------------------------------------------------------------------
# attacks
# ------------------------------------------------------------------------------------------------
@dataclass
class Attacker:
    circuit: Circuit
    inputs: Sequence[PortSpec]
    outputs: Sequence[PortSpec]
    reference: Reference
    settle_gt: int
    engines: Sequence[Engine] = field(default_factory=default_engines)
    physics: PhysicsConfig | None = None
    runs: int = 0

    def run(self, segments: Sequence[Segment], attack: str, engines: Iterable[Engine] | None = None) -> Failure | None:
        """Play the segments; outputs are compared at the end of every one that lasts at least
        ``settle_gt``. Returns the first failure over all engines."""
        ref = self.reference
        for eng in engines or self.engines:
            self.runs += 1
            r = _Runner(self.circuit, self.inputs, self.outputs, eng, self.physics)
            out = r.begin(ref.idle)
            for x, gt in ref.prepare:
                out = r.play({**ref.idle, **x}, gt)
            if ref.prepare:
                out = r.play(ref.idle, max(400, self.settle_gt))
            state = ref.start(out)
            for k, (x, gt) in enumerate(segments):
                x = {**ref.idle, **x}
                out = r.play(x, gt)
                state = ref.update(state, x, gt)
                want = dict(ref.expect(state, x))
                if gt >= self.settle_gt and ref.resting(x) and not ref.right(out, want):
                    return Failure(attack=attack, engine=str(eng), segments=[(dict(a), b) for a, b in segments[:k + 1]],
                                   expected=want, got={n: out[n] for n in want})
        return None

    def pulse(self, x: Levels, width: int, gap: int, n: int) -> list[Segment]:
        """``n`` pulses, then a rest long enough to check the result."""
        rest = self.reference.around(x)
        res: list[Segment] = [(rest, self.settle_gt)] if rest else []
        for k in range(n):
            res += [(dict(x), width), (dict(rest), gap if k < n - 1 else max(gap, self.settle_gt))]
        return res

    def pulse_sweep(self, x: Levels, widths: Iterable[int] = range(1, 31), n: int = 4) -> dict[int, Failure | None]:
        """Well separated pulses of every width."""
        return {w: self.run(self.pulse(x, w, self.settle_gt, n), f"pulse {dict(x)} {w} gt") for w in widths}

    def min_safe_gap(self, x: Levels, width: int, n: int = 5, longest: int | None = None) -> int | None:
        """Back-to-back pulses with shorter and shorter pauses; ``None`` if not even the longest works.
        A measurement, taken on every third engine only."""
        best = None
        for gap in range(longest or self.settle_gt, 0, -1):
            if self.run(self.pulse(x, width, gap, n), f"back-to-back {dict(x)} {width}/{gap} gt", self.engines[::3]):
                break
            best = gap
        return best

    def staggered(self, before: Levels, after: Levels,
                  offsets: Iterable[int] = range(0, 7)) -> dict[int, Failure | None]:
        """Change several inputs with a delay of ``offset`` gt between one and the next, in every
        rotation of the port order. Offset 0 changes them in the same gt."""
        names = [p for p in after if before.get(p, 0) != after[p]]
        res: dict[int, Failure | None] = {}
        for off in offsets:
            res[off] = None
            for r in range(len(names)):
                seq: list[Segment] = [(dict(before), self.settle_gt)]
                x = dict(before)
                for p in names[r:] + names[:r]:
                    x = {**x, p: after[p]}
                    if off:
                        seq.append((x, off))
                seq.append((dict(after), self.settle_gt))
                res[off] = res[off] or self.run(seq, f"staggered by {off} gt")
        return res

    def soak(self, pulses: Sequence[Levels], widths: Sequence[int], length: int = 40, seed: int = 0) -> Failure | None:
        """One long random sequence of legal pulses with random rests of at least ``settle_gt``."""
        rng = random.Random(seed)
        seq: list[Segment] = []
        for _ in range(length):
            x = rng.choice(pulses)
            rest = self.reference.around(x)
            if rest:
                seq.append((rest, self.settle_gt + rng.choice([0, 0, 1, 2, 3])))
            seq += [(dict(x), rng.choice(widths)), (dict(rest), self.settle_gt + rng.choice([0, 0, 1, 2, 3, 5, 9]))]
        return self.run(seq, f"random sequence {seed}")

    def neighbours(self, offsets: Mapping[str, Coord], pulses: Sequence[Levels], widths: Sequence[int] = (4, 7, 20),
                   shifts: Iterable[int] = (0, 1, 2, 3, 5), rounds: int = 2,
                   seed: int = 0) -> Failure | None:
        """Tiled copies with independent inputs. One copy rests or works while the others are pulsed,
        shifted against each other by every value in ``shifts``; each copy must follow its own
        reference. ``offsets`` maps copy names to their position, e.g. ``{"a": (0,0,0), "b": (1,0,0)}``."""
        world = tile(self.circuit, offsets)
        ref, tags = self.reference, list(offsets)
        ins, outs = tiled_ports(self.inputs, offsets), tiled_ports(self.outputs, offsets)

        def split(levels: Levels, tag: str) -> dict[str, int]:
            return {k.rsplit("@", 1)[0]: v for k, v in levels.items() if k.endswith(f"@{tag}")}

        def start(out: Levels):
            return tuple(ref.start(split(out, t)) for t in tags)

        idle = {f"{k}@{t}": v for t in tags for k, v in ref.idle.items()}
        joint = Attacker(world, ins, outs, Reference(
            start, lambda s, x, gt: s,
            lambda s, x: {f"{k}@{t}": v for t, q in zip(tags, s) for k, v in ref.expect(q, split(x, t)).items()},
            idle, analog=ref.analog,
            prepare=tuple(({f"{k}@{t}": v for t in tags for k, v in x.items()}, gt) for x, gt in ref.prepare)),
            self.settle_gt, self.engines, self.physics)
        rng = random.Random(seed)
        for shift in shifts:
            for w in widths:
                # every copy gets its own train of pulses; events are merged on a common time line
                edges: dict[int, dict[str, int]] = {}
                trains: dict[str, list[tuple[dict[str, int], int]]] = {t: [] for t in tags}
                slot = max(widths) + 3 * self.settle_gt + shift * len(tags)
                for r in range(rounds * len(tags)):
                    for j, t in enumerate(tags):
                        if len(tags) > 1 and t == tags[r % len(tags)]:
                            continue                                  # this copy rests in this round
                        x = dict(rng.choice(pulses))
                        t0 = r * slot + j * shift + self.settle_gt
                        for k, v in ref.around(x).items():
                            edges.setdefault(t0 - self.settle_gt, {})[f"{k}@{t}"] = v
                        edges.setdefault(t0, {}).update({f"{k}@{t}": v for k, v in x.items()})
                        edges.setdefault(t0 + w, {}).update({f"{k}@{t}": ref.idle[k] for k in x if k not in ref.data})
                        trains[t].append((x, r))
                times = sorted(edges)
                segs, x = [], {}
                for a, b in zip(times, [*times[1:], times[-1] + self.settle_gt]):
                    x = {**x, **edges[a]}
                    segs.append((x, b - a))
                want = _tiled_expectation(ref, tags, trains, w)
                bad = joint._run_tiled(segs, want, f"neighbours shifted {shift} gt, pulses {w} gt")
                self.runs += len(joint.engines)
                if bad:
                    return bad
        return None

    def _run_tiled(self, segments: Sequence[Segment], final: Callable, attack: str) -> Failure | None:
        ref = self.reference
        for eng in self.engines:
            r = _Runner(self.circuit, self.inputs, self.outputs, eng, self.physics)
            out = r.begin(ref.idle)
            for x, gt in ref.prepare:
                r.play({**ref.idle, **x}, gt)
            if ref.prepare:
                out = r.play(ref.idle, max(400, self.settle_gt))
            state = ref.start(out)
            for x, gt in segments:
                out = r.play({**ref.idle, **x}, gt)
            want = dict(ref.expect(final(state), ref.idle))
            if not ref.right(out, want):
                return Failure(attack=attack, engine=str(eng), segments=[(dict(a), b) for a, b in segments],
                               expected=want, got={n: out[n] for n in want})
        return None


def _tiled_expectation(ref: Reference, tags: Sequence[str], trains: Mapping[str, list], width: int) -> Callable:
    def final(states: tuple) -> tuple:
        res = []
        for t, q in zip(tags, states):
            for x, _ in trains[t]:
                q = ref.update(q, {**ref.idle, **x}, width)
            res.append(q)
        return tuple(res)
    return final


def attack_pulsed(circuit: Circuit, inputs: Sequence[PortSpec], outputs: Sequence[PortSpec], reference: Reference,
                  pulses: Sequence[Levels], settle_gt: int, widths: Iterable[int] = range(1, 31),
                  required: tuple[int, int] = (4, 20), tiles: Mapping[str, Coord] | None = None,
                  engines: Sequence[Engine] | None = None, physics: PhysicsConfig | None = None,
                  soak_length: int = 40) -> AdversarialReport:
    """Full programme for a pulse-driven circuit. Widths outside ``required`` are reported but only
    those inside count as failures."""
    a = Attacker(circuit, inputs, outputs, reference, settle_gt, list(engines or default_engines()), physics)
    rep = AdversarialReport(circuit=circuit.name, engines=len(a.engines))
    bad: dict[int, Failure] = {}
    widths = list(widths)
    for x in pulses:
        for w, f in a.pulse_sweep(x, widths).items():
            if f:
                bad.setdefault(w, f)
    rep.pulse_widths_ok = [w for w in widths if w not in bad]
    rep.pulse_widths_failed = sorted(bad)
    rep.failures += [f for w, f in sorted(bad.items()) if required[0] <= w <= required[1]]
    probe = sorted({required[0], (required[0] + required[1]) // 2, required[1]} - set(bad))
    for w in probe:
        gaps = [a.min_safe_gap(x, w) for x in pulses]
        rep.min_safe_gap_gt[w] = None if None in gaps else max(gaps)

    for seed in range(3):
        if not rep.failures and (f := a.soak(pulses, range(required[0], required[1] + 1), soak_length, seed)):
            rep.failures.append(f)
    if tiles and not rep.failures:
        f = a.neighbours(tiles, pulses, [w for w in (required[0], required[0] + 3, required[1]) if w <= required[1]])
        if f:
            rep.failures.append(f)
    rep.runs = a.runs
    return rep


def attack_function(circuit: Circuit, inputs: Sequence[PortSpec], outputs: Sequence[PortSpec],
                    fn: Callable[[Levels], Levels], vectors: Sequence[Levels], settle_gt: int,
                    analog: bool = False, tiles: Mapping[str, Coord] | None = None,
                    engines: Sequence[Engine] | None = None, physics: PhysicsConfig | None = None,
                    max_pairs: int = 256) -> AdversarialReport:
    """Combinational circuits: every switch between two input vectors (sampled above ``max_pairs``),
    all inputs at once and staggered."""
    ref = function_reference(fn, dict(vectors[0]), analog)
    a = Attacker(circuit, inputs, outputs, ref, settle_gt, list(engines or default_engines()), physics)
    rep = AdversarialReport(circuit=circuit.name, engines=len(a.engines))
    pairs = [(x, y) for x in vectors for y in vectors if x != y]
    random.Random(0).shuffle(pairs)
    walk: list[Segment] = [(dict(v), settle_gt) for p in pairs[:max_pairs] for v in p]
    if f := a.run(walk, "input switches"):
        rep.failures.append(f)
    failed = set()
    for x, y in pairs[:min(max_pairs, 24)]:
        for off, f in a.staggered(x, y, (1, 2, 3)).items():
            if f:
                failed.add(off)
                rep.failures.append(f)
    rep.stagger_failed_gt = sorted(failed)
    if tiles and not rep.failures:
        world = tile(circuit, tiles)
        rng = random.Random(1)

        def joint(x: Levels) -> dict[str, int]:
            return {f"{k}@{t}": v for t in tiles
                    for k, v in fn({n[:-len(t) - 1]: lv for n, lv in x.items() if n.endswith(f"@{t}")}).items()}

        mix = [{f"{k}@{t}": v for t in tiles for k, v in rng.choice(vectors).items()} for _ in range(60)]
        b = Attacker(world, tiled_ports(inputs, tiles), tiled_ports(outputs, tiles),
                     function_reference(joint, mix[0], analog), settle_gt, a.engines, physics)
        if f := b.run([(m, settle_gt) for m in mix], "independent neighbours"):
            rep.failures.append(f)
        a.runs += b.runs
    rep.runs = a.runs
    return rep
