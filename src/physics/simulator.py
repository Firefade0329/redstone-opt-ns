"""Event-driven simulator for static redstone, one game tick (gt) per step.

Timed parts are not delay lines. Each holds its output and at most one pending scheduled tick, and
looks at its input again when that tick fires. Ticks due in the same gt run one after another,
ordered by priority; ties are broken by ``order``:

* ``"fifo"``   - by scheduling order, components in coordinate order (deterministic)
* ``"random"`` - ties, notification order and input timing are shuffled. A layout that behaves the
  same under many seeds does not rely on update order, i.e. on where it is built in the world.

``vanilla.py`` holds an independent block-by-block port of the game code used to check this one.
"""
from __future__ import annotations

import random
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

from ..core.circuit import Circuit
from ..core.spec import PhysicsConfig, PortSpec, load_physics
from ..core.types import BlockType, Coord, add_coord
from .rules import Component, Netlist, PlacementError, compile_netlist, validate_placement

PRIO_EXTREMELY_HIGH, PRIO_VERY_HIGH, PRIO_HIGH, PRIO_NORMAL = -3, -2, -1, 0


@dataclass
class SimState:
    """Complete dynamic state between two game ticks."""

    t: int
    out: list[int]                       # per component: 0/15 for torch and repeater, 0..15 for comparators
    due: list[int | None]                # per component: gt at which its scheduled tick fires
    prio: list[int]
    seq: list[int]
    dust: list[int]
    ports: list[int]
    offs: list[list[int]]                # per component: recent torch turn-off times
    next_seq: int = 0
    burned: set[int] = field(default_factory=set)

    def copy(self) -> "SimState":
        return SimState(self.t, self.out[:], self.due[:], self.prio[:], self.seq[:], self.dust[:],
                        self.ports[:], [o[:] for o in self.offs], self.next_seq, set(self.burned))

    def key(self) -> tuple:
        """Hashable state with absolute time removed (torch burn-out history excluded)."""
        return (tuple(self.out), tuple(None if d is None else d - self.t for d in self.due), tuple(self.ports))


@dataclass(frozen=True)
class TickSnapshot:
    t: int
    inputs: dict[str, int]
    outputs: dict[str, int]
    dust: dict[Coord, int]
    comps: dict[Coord, int]
    pending: int
    burned_out: tuple[Coord, ...] = ()


class StaticRedstoneSimulator:
    def __init__(self, circuit: Circuit, inputs: Iterable[PortSpec] = (), outputs: Iterable[PortSpec] = (),
                 physics: PhysicsConfig | None = None, order: str = "fifo", seed: int = 0) -> None:
        self.physics = physics or load_physics()
        validate_placement(circuit, self.physics)
        self.circuit = circuit
        self._start(compile_netlist(circuit, inputs, outputs, self.physics), order, seed)

    @classmethod
    def from_netlist(cls, net: Netlist, order: str = "fifo", seed: int = 0) -> "StaticRedstoneSimulator":
        """Simulate a compiled netlist without any blocks."""
        sim = cls.__new__(cls)
        sim.physics, sim.circuit = net.physics, Circuit(name="network")
        sim._start(net, order, seed)
        return sim

    def _start(self, net: Netlist, order: str, seed: int) -> None:
        self.net: Netlist = net
        if order not in ("fifo", "random"):
            raise ValueError(f"unknown order {order!r}")
        self.order = order
        self.rng = random.Random(seed)
        self._feeds_out: list[list[int]] = [[] for _ in self.net.dusts]
        for d in self.net.dusts:
            for u in d.feeds:
                self._feeds_out[u].append(d.index)
        self.state = self.initial_state({})

    # -- state ------------------------------------------------------------------------------------
    def initial_state(self, inputs: Mapping[str, int] | None = None) -> SimState:
        """Freshly placed parts: torches lit, diodes off, every mismatched part has its tick booked."""
        n = len(self.net.comps)
        st = SimState(0, [15 if c.kind is BlockType.TORCH else 0 for c in self.net.comps], [None] * n, [0] * n,
                      [0] * n, [], [0] * len(self.net.ports), [[] for _ in range(n)])
        for i, name in enumerate(self.net.ports):
            st.ports[i] = int((inputs or {}).get(name, 0))
        st.dust = self.solve_dust(st.out, st.ports)
        self._notify(st, range(n), frozenset())
        return st

    def reset(self, inputs: Mapping[str, int] | None = None) -> None:
        self.state = self.initial_state(inputs)

    def solve_dust(self, out: Sequence[int], ports: Sequence[int]) -> list[int]:
        """The unique fixed point ``level = max(direct, neighbour - 1)`` (strongest sources first)."""
        level = [d.direct.value(out, (), ports) for d in self.net.dusts]
        buckets: list[list[int]] = [[] for _ in range(16)]
        for i, v in enumerate(level):
            buckets[v].append(i)
        for v in range(15, 1, -1):
            for i in buckets[v]:
                if level[i] != v:
                    continue
                for w in self._feeds_out[i]:
                    if level[w] < v - 1:
                        level[w] = v - 1
                        buckets[v - 1].append(w)
        return level

    # -- component logic --------------------------------------------------------------------------
    def _locked(self, st: SimState, c: Component) -> bool:
        return c.kind is BlockType.REPEATER and any(st.out[i] > 0 for i in c.side.comps)

    def target(self, st: SimState, c: Component) -> int:
        """Output this part would take if its tick fired right now (ignoring a lock)."""
        rear = c.rear.value(st.out, st.dust, st.ports)
        if c.kind is BlockType.TORCH:
            return 0 if rear > 0 else 15
        if c.kind is BlockType.REPEATER:
            return 15 if rear > 0 else 0
        side = c.side.value(st.out, st.dust, st.ports)
        if c.kind is BlockType.COMP_SUB:
            return max(0, rear - side)
        return rear if rear >= side else 0

    def _schedule(self, st: SimState, i: int, delay: int, prio: int) -> None:
        if st.due[i] is None:
            st.due[i], st.prio[i], st.seq[i] = st.t + delay, prio, st.next_seq
            st.next_seq += 1

    @staticmethod
    def _priority(st: SimState, c: Component) -> int:
        if c.kind is BlockType.REPEATER:
            return (PRIO_EXTREMELY_HIGH if c.faces_diode
                    else PRIO_VERY_HIGH if st.out[c.index] > 0 else PRIO_HIGH)
        return PRIO_HIGH if c.faces_diode else PRIO_NORMAL

    def _notify(self, st: SimState, who: Iterable[int], waiting: Iterable[int]) -> None:
        """Neighbour update: book a tick for each listed part whose output is out of date."""
        order = list(who)
        if self.order == "random":
            self.rng.shuffle(order)
        for i in order:
            if st.due[i] is not None or i in waiting:
                continue
            c = self.net.comps[i]
            if self._locked(st, c) or self.target(st, c) == st.out[i]:
                continue
            self._schedule(st, i, c.delay_gt, self._priority(st, c))

    def _propagate(self, st: SimState, waiting: Iterable[int], comp: tuple[int, int] | None = None,
                   port: tuple[int, int] | None = None) -> None:
        """Recompute dust after one part or port changed (given as ``(index, previous value)``)
        and notify every part that reads something new."""
        old_dust = st.dust
        st.dust = self.solve_dust(st.out, st.ports)
        dusts = {i for i, (a, b) in enumerate(zip(old_dust, st.dust)) if a != b}
        ci, pi = comp[0] if comp else -1, port[0] if port else -1
        who = [c.index for c in self.net.comps
               if any(ci in r.comps or pi in r.ports or not dusts.isdisjoint(r.dusts) for r in (c.rear, c.side))]
        self._notify(st, who, waiting)
        if self.order == "random" and who:
            old_out, old_ports = st.out, st.ports
            if comp:
                old_out = st.out[:]
                old_out[ci] = comp[1]
            if port:
                old_ports = st.ports[:]
                old_ports[pi] = port[1]
            for i in who:
                if st.due[i] is None and i not in waiting and self.rng.random() < 0.5:
                    self._glitch(st, self.net.comps[i], (old_out, old_dust, old_ports))

    def _glitch(self, st: SimState, c: Component, old: tuple) -> None:
        """Rear and side of a part never change at the same instant in the game. If one of the
        half-updated combinations asks for a new output, a tick may get booked although the final
        input does not need one."""
        now = (st.out, st.dust, st.ports)
        for r, s in ((now, old), (old, now)):
            rear, side = c.rear.value(*r), c.side.value(*s)
            if c.kind is BlockType.COMP_SUB:
                want = max(0, rear - side)
            elif c.kind is BlockType.COMP_CMP:
                want = rear if rear >= side else 0
            elif c.kind is BlockType.REPEATER and side == 0:
                want = 15 if rear > 0 else 0
            else:
                continue
            if want != st.out[c.index]:
                self._schedule(st, c.index, c.delay_gt, self._priority(st, c))
                return

    def _toggled_too_often(self, st: SimState, i: int, record: bool) -> bool:
        if record:
            st.offs[i].append(st.t)
        return len(st.offs[i]) >= self.physics.torch_burnout_max_offs

    def _fire(self, st: SimState, i: int, waiting: Iterable[int]) -> None:
        c = self.net.comps[i]
        now, want = st.out[i], self.target(st, c)
        if c.kind is BlockType.TORCH:
            st.offs[i] = [t for t in st.offs[i] if st.t - t <= self.physics.torch_burnout_window_gt]
            if now and not want:
                st.out[i] = 0
                self._propagate(st, waiting, (i, now))
                if self._toggled_too_often(st, i, True):
                    st.burned.add(i)
                    self._schedule(st, i, self.physics.torch_burnout_retry_gt, PRIO_NORMAL)
            elif not now and want and not self._toggled_too_often(st, i, False):
                st.burned.discard(i)
                st.out[i] = 15
                self._propagate(st, waiting, (i, now))
        elif c.kind is BlockType.REPEATER:
            if self._locked(st, c):
                return
            if now and not want:
                st.out[i] = 0
                self._propagate(st, waiting, (i, now))
            elif not now:
                st.out[i] = 15
                self._propagate(st, waiting, (i, now))
                if not want:
                    self._schedule(st, i, c.delay_gt, PRIO_VERY_HIGH)
        elif now != want:
            st.out[i] = want
            self._propagate(st, waiting, (i, now))

    # -- running ----------------------------------------------------------------------------------
    def _apply_input(self, st: SimState, i: int, level: int, waiting: Iterable[int]) -> None:
        old = st.ports[i]
        if level != old:
            st.ports[i] = level
            self._propagate(st, waiting, port=(i, old))

    def advance(self, st: SimState, inputs: Mapping[str, int] | None = None) -> None:
        """Run one game tick in place. New input levels arrive one port at a time, before the ticks
        of that gt (in random order: each port before or after them)."""
        st.t += 1
        due = [i for i, d in enumerate(st.due) if d == st.t]
        early = [(i, int(inputs[n])) for i, n in enumerate(self.net.ports) if n in inputs] if inputs else []
        late: list[tuple[int, int]] = []
        if self.order == "random":
            due.sort(key=lambda i: (st.prio[i], self.rng.random()))
            self.rng.shuffle(early)
            cut = self.rng.randint(0, len(early))
            early, late = early[:cut], early[cut:]
        else:
            due.sort(key=lambda i: (st.prio[i], st.seq[i]))
        for i in due:
            st.due[i] = None
        waiting = set(due)
        for i, v in early:
            self._apply_input(st, i, v, waiting)
        for i in due:
            waiting.discard(i)
            self._fire(st, i, waiting)
        for i, v in late:
            self._apply_input(st, i, v, waiting)

    def step(self, inputs: Mapping[str, int] | None = None) -> TickSnapshot:
        self.advance(self.state, inputs)
        return self.snapshot()

    def snapshot(self, st: SimState | None = None) -> TickSnapshot:
        st = st or self.state
        return TickSnapshot(
            t=st.t, inputs=dict(zip(self.net.ports, st.ports)), outputs=self.outputs(st),
            dust={d.coord: st.dust[d.index] for d in self.net.dusts},
            comps={c.coord: st.out[c.index] for c in self.net.comps},
            pending=sum(d is not None for d in st.due),
            burned_out=tuple(self.net.comps[i].coord for i in sorted(st.burned)))

    def outputs(self, st: SimState | None = None) -> dict[str, int]:
        st = st or self.state
        return {k: r.value(st.out, st.dust, st.ports) for k, r in self.net.outputs.items()}

    def run(self, waveform: Mapping[str, Sequence[int]], ticks: int | None = None) -> list[TickSnapshot]:
        """Play per-port level lists; entry ``k`` is applied in the k-th tick from now, the last one holds."""
        n = ticks if ticks is not None else max((len(w) for w in waveform.values()), default=0)
        return [self.step({p: w[min(k, len(w) - 1)] for p, w in waveform.items() if len(w)}) for k in range(n)]

    def settle(self, inputs: Mapping[str, int] | None = None, max_gt: int = 200) -> int | None:
        """Hold ``inputs`` until nothing is scheduled. Returns the gt of the last change of any part
        or dust (0 = nothing moved), or ``None`` if the circuit is still busy after ``max_gt``."""
        last = 0
        for k in range(1, max_gt + 1):
            before = (self.state.out[:], self.state.dust[:])
            self.advance(self.state, inputs)
            if k > 1 and before != (self.state.out, self.state.dust):
                last = k - 1                      # tick 1 only applies the new inputs
            if all(d is None for d in self.state.due):
                return last
        return None


# ------------------------------------------------------------------------------------------------
# tiled worlds
# ------------------------------------------------------------------------------------------------
def tile(circuit: Circuit, offsets: Mapping[str, Coord]) -> Circuit:
    """Place one copy per offset; overlapping voxels are an error."""
    world = Circuit(name=f"{circuit.name}_tiled")
    for off in offsets.values():
        for c, b in circuit.blocks.items():
            p = add_coord(c, off)
            if p in world.blocks:
                raise PlacementError(f"copies collide at {p}")
            world.blocks[p] = b
    return world


def tiled_ports(ports: Iterable[PortSpec], offsets: Mapping[str, Coord]) -> list[PortSpec]:
    """Port ``A`` of copy ``k`` becomes ``A@k``."""
    return [p.model_copy(update={"name": f"{p.name}@{tag}", "coord": add_coord(p.coord, off)})
            for tag, off in offsets.items() for p in ports]


def run_tiled(circuit: Circuit, inputs: Sequence[PortSpec], outputs: Sequence[PortSpec], offsets: Mapping[str, Coord],
              waveform: Mapping[str, Sequence[int]], ticks: int, physics: PhysicsConfig | None = None,
              order: str = "fifo", seed: int = 0) -> list[TickSnapshot]:
    """Simulate several copies side by side with independent inputs (``"A@left"``, ``"A@mid"``, ...)."""
    sim = StaticRedstoneSimulator(tile(circuit, offsets), tiled_ports(inputs, offsets),
                                  tiled_ports(outputs, offsets), physics, order, seed)
    return sim.run(waveform, ticks)
