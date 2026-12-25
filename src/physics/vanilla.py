"""Block-by-block port of the Java 1.20-1.21 redstone code (default wire algorithm).

Unlike ``simulator.py`` nothing is precompiled here: every block asks its neighbours for power the
way the game does, dust recurses through neighbour updates, and updates run in the game's own order
(including the hash order that makes dust position dependent). It is slow and exists as a second
opinion: a layout must behave the same here at any world position before it is reported as working.

Method names follow the Mojang mappings so that each one can be compared with the game source.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping

from ..core.circuit import Circuit
from ..core.spec import PhysicsConfig, PortSpec, load_physics
from ..core.types import (COMPARATORS, DIODES, BlockType, Coord, Direction, add_coord, left_dir, offset_coord,
                          opposite_dir, right_dir)
from .rules import port_mode, validate_placement

D = Direction
T = BlockType
DIRECTION_VALUES = (D.D, D.U, D.N, D.S, D.W, D.E)              # Direction.values()
UPDATE_ORDER = (D.W, D.E, D.D, D.U, D.N, D.S)                  # NeighborUpdater.UPDATE_ORDER
PLANE = (D.N, D.E, D.S, D.W)                                   # Direction.Plane.HORIZONTAL


def _java_hash_order(cells: Iterable[Coord]) -> list[Coord]:
    """Iteration order of a java.util.HashSet<BlockPos> (up to 12 entries, table size 16)."""
    buckets: list[list[Coord]] = [[] for _ in range(16)]
    for c in cells:
        h = ((c[1] + c[2] * 31) * 31 + c[0]) & 0xFFFFFFFF      # Vec3i.hashCode
        h ^= h >> 16
        b = buckets[h & 15]
        if c not in b:
            b.append(c)
    return [c for b in buckets for c in b]


class VanillaWorld:
    def __init__(self, circuit: Circuit, inputs: Iterable[PortSpec] = (), outputs: Iterable[PortSpec] = (),
                 physics: PhysicsConfig | None = None, origin: Coord = (0, 0, 0)) -> None:
        self.ph = physics or load_physics()
        validate_placement(circuit, self.ph)
        self.origin = origin
        self.blocks = {add_coord(c, origin): b for c, b in circuit.blocks.items()}
        self.in_ports = {p.name: (add_coord(p.coord, origin), port_mode(p, circuit.get(p.coord), self.ph))
                         for p in inputs}
        self.out_ports = {p.name: add_coord(p.coord, origin) for p in outputs}
        self.port_level = {n: 0 for n in self.in_ports}
        self.time = 0
        self.dust = {c: 0 for c, b in self.blocks.items() if b.block_type is T.DUST}
        self.lit = {c: True for c, b in self.blocks.items() if b.block_type is T.TORCH}
        self.powered = {c: False for c, b in self.blocks.items() if b.block_type in DIODES}
        self.comp_out = {c: 0 for c, b in self.blocks.items() if b.block_type in COMPARATORS}
        self.shape = {c: self._get_connection_state(c) for c in self.dust}
        self.should_signal = True
        self.scheduled: dict[Coord, tuple[int, int, int]] = {}
        self.sub_tick = 0
        self.will_tick_this_tick: set[Coord] = set()
        self.recent_toggles: list[tuple[Coord, int]] = []
        self._stack: list[list] = []
        self._added: list[list] = []
        self._count = 0

    # -- block access -----------------------------------------------------------------------------
    def kind(self, p: Coord) -> BlockType:
        b = self.blocks.get(p)
        return b.block_type if b else T.AIR

    def is_conductor(self, p: Coord) -> bool:
        return self.kind(p) in self.ph.conductors

    def _should_connect_to(self, p: Coord, d: Direction | None) -> bool:
        t = self.kind(p)
        if t is T.DUST:
            return True
        if t is T.REPEATER:
            return d is not None and self.blocks[p].direction in (d, opposite_dir(d))
        return t in (T.TORCH, T.RS_BLOCK, T.TARGET, T.COMP_CMP, T.COMP_SUB) and d is not None

    def _get_connecting_side(self, p: Coord, d: Direction, open_above: bool) -> bool:
        n = offset_coord(p, d)
        if open_above and self.kind(n) in self.ph.dust_support and self._should_connect_to(offset_coord(n, D.U), None):
            return True
        if self._should_connect_to(n, d):
            return True
        return not self.is_conductor(n) and self._should_connect_to(offset_coord(n, D.D), None)

    def _get_connection_state(self, p: Coord) -> dict[Direction, bool]:
        open_above = not self.is_conductor(offset_coord(p, D.U))
        s = {d: self._get_connecting_side(p, d, open_above) for d in PLANE}
        if self.blocks[p].dust_dot and not any(s.values()):
            return s
        n, so, e, w = s[D.N], s[D.S], s[D.E], s[D.W]
        no_ns, no_ew = not n and not so, not e and not w
        if not w and no_ns:
            s[D.W] = True
        if not e and no_ns:
            s[D.E] = True
        if not n and no_ew:
            s[D.N] = True
        if not so and no_ew:
            s[D.S] = True
        return s

    # -- signals: ``d`` points from the asking block towards ``p`` -----------------------------------
    def _block_get_signal(self, p: Coord, d: Direction) -> int:
        t = self.kind(p)
        if t is T.DUST:
            if not self.should_signal or d is D.D:
                return 0
            i = self.dust[p]
            if i == 0:
                return 0
            return i if d is D.U or self.shape[p][opposite_dir(d)] else 0
        if t is T.TORCH:
            # standing torch: nothing downwards; wall torch: nothing into its host
            return 15 if self.lit[p] and d is not self.blocks[p].direction else 0
        if t is T.RS_BLOCK:
            return 15
        if t in DIODES:
            if not self.powered[p] or d is not opposite_dir(self.blocks[p].direction):
                return 0
            return 15 if t is T.REPEATER else self.comp_out[p]
        return 0

    def _block_get_direct_signal(self, p: Coord, d: Direction) -> int:
        t = self.kind(p)
        if t is T.DUST:
            return self._block_get_signal(p, d) if self.should_signal else 0
        if t is T.TORCH:
            return self._block_get_signal(p, d) if d is D.D else 0
        if t in DIODES:
            return self._block_get_signal(p, d)
        return 0

    def _get_direct_signal_to(self, p: Coord) -> int:
        best = max(self._block_get_direct_signal(offset_coord(p, d), d) for d in DIRECTION_VALUES)
        for name, (c, mode) in self.in_ports.items():
            if c == p and (mode == "strong" or (mode == "weak" and self.should_signal)):
                best = max(best, self.port_level[name])
        return best

    def get_signal(self, p: Coord, d: Direction) -> int:
        i = self._block_get_signal(p, d)
        return max(i, self._get_direct_signal_to(p)) if self.is_conductor(p) else i

    def _get_best_neighbor_signal(self, p: Coord) -> int:
        return max(self.get_signal(offset_coord(p, d), d) for d in DIRECTION_VALUES)

    # -- neighbour updater (CollectingNeighborUpdater) -----------------------------------------------
    def neighbor_changed(self, p: Coord) -> None:
        self._add_and_run([iter((p,))])

    def update_neighbors_at(self, p: Coord, skip: Direction | None = None) -> None:
        self._add_and_run([iter([offset_coord(p, d) for d in UPDATE_ORDER if d is not skip])])

    def _add_and_run(self, update: list) -> None:
        nested = self._count > 0
        self._count += 1
        (self._added if nested else self._stack).append(update)
        if nested:
            return
        try:
            while self._stack or self._added:
                while self._added:
                    self._stack.append(self._added.pop())
                top = self._stack[-1]
                while not self._added:
                    p = next(top[0], None)
                    if p is None:
                        self._stack.pop()
                        break
                    self._handle_neighbor_changed(p)
        finally:
            self._stack.clear()
            self._added.clear()
            self._count = 0

    def _handle_neighbor_changed(self, p: Coord) -> None:
        t = self.kind(p)
        if t is T.DUST:
            self._update_power_strength(p)
        elif t is T.TORCH:
            if self.lit[p] == self._torch_has_signal(p) and p not in self.will_tick_this_tick:
                self.schedule_tick(p, self.ph.torch_delay_gt, 0)
        elif t is T.REPEATER:
            if not self._is_locked(p):
                on, want = self.powered[p], self._input_signal(p) > 0
                if on != want and p not in self.will_tick_this_tick:
                    prio = -3 if self._should_prioritize(p) else -2 if on else -1
                    self.schedule_tick(p, self._repeater_delay(p), prio)
        elif t in COMPARATORS and p not in self.will_tick_this_tick:
            i = self._calculate_output_signal(p)
            if i != self.comp_out[p] or self.powered[p] != self._comparator_should_turn_on(p):
                self.schedule_tick(p, self.ph.comparator_delay_gt, -1 if self._should_prioritize(p) else 0)

    # -- dust (DefaultRedstoneWireEvaluator) ---------------------------------------------------------
    def _calculate_target_strength(self, p: Coord) -> int:
        self.should_signal = False
        i = self._get_best_neighbor_signal(p)
        for name, (c, mode) in self.in_ports.items():
            if c == p and mode == "direct":
                i = max(i, self.port_level[name])
        self.should_signal = True
        j = 0
        if i < 15:
            above_conducts = self.is_conductor(offset_coord(p, D.U))
            for d in PLANE:
                n = offset_coord(p, d)
                j = max(j, self.dust.get(n, 0))
                if self.is_conductor(n):
                    if not above_conducts:
                        j = max(j, self.dust.get(offset_coord(n, D.U), 0))
                else:
                    j = max(j, self.dust.get(offset_coord(n, D.D), 0))
        return max(i, j - 1)

    def _update_power_strength(self, p: Coord) -> None:
        i = self._calculate_target_strength(p)
        if self.dust[p] != i:
            self.dust[p] = i
            for q in _java_hash_order([p, *(offset_coord(p, d) for d in DIRECTION_VALUES)]):
                self.update_neighbors_at(q)

    # -- diodes ----------------------------------------------------------------------------------------
    def _repeater_delay(self, p: Coord) -> int:
        return self.blocks[p].delay * self.ph.repeater_delay_gt_per_step

    def _input_signal(self, p: Coord) -> int:
        d = opposite_dir(self.blocks[p].direction)             # blockstate FACING
        n = offset_coord(p, d)
        i = max(self.get_signal(n, d), self.dust.get(n, 0))
        for name, (c, mode) in self.in_ports.items():
            if c == p and mode == "rear_feed":
                i = max(i, self.port_level[name])
        return i

    def _alternate_signal(self, p: Coord, diodes_only: bool) -> int:
        best = 0
        d0 = self.blocks[p].direction
        for d in (left_dir(d0), right_dir(d0)):
            n = offset_coord(p, d)
            t = self.kind(n)
            if t in DIODES:
                best = max(best, self._block_get_direct_signal(n, d))
            elif not diodes_only and t is T.RS_BLOCK:
                best = 15
            elif not diodes_only and t is T.DUST:
                best = max(best, self.dust[n])
            elif not diodes_only and t is T.TORCH:
                best = max(best, self._block_get_direct_signal(n, d))
        return best

    def _is_locked(self, p: Coord) -> bool:
        return self._alternate_signal(p, True) > 0

    def _should_prioritize(self, p: Coord) -> bool:
        out = self.blocks[p].direction
        n = offset_coord(p, out)
        return self.kind(n) in DIODES and opposite_dir(self.blocks[n].direction) is not out

    def _calculate_output_signal(self, p: Coord) -> int:
        i = self._input_signal(p)
        if i == 0:
            return 0
        j = self._alternate_signal(p, False)
        if j > i:
            return 0
        return i - j if self.kind(p) is T.COMP_SUB else i

    def _comparator_should_turn_on(self, p: Coord) -> bool:
        i = self._input_signal(p)
        if i == 0:
            return False
        j = self._alternate_signal(p, False)
        return i > j or (i == j and self.kind(p) is T.COMP_CMP)

    def _update_neighbors_in_front(self, p: Coord) -> None:
        out = self.blocks[p].direction
        front = offset_coord(p, out)
        self.neighbor_changed(front)
        self.update_neighbors_at(front, skip=opposite_dir(out))

    # -- torch -----------------------------------------------------------------------------------------
    def _torch_has_signal(self, p: Coord) -> bool:
        d = opposite_dir(self.blocks[p].direction)
        return self.get_signal(offset_coord(p, d), d) > 0

    def _set_torch(self, p: Coord, lit: bool) -> None:
        self.lit[p] = lit
        for d in DIRECTION_VALUES:
            self.update_neighbors_at(offset_coord(p, d))
        self.update_neighbors_at(p)

    def _toggled_too_frequently(self, p: Coord, log: bool) -> bool:
        if log:
            self.recent_toggles.append((p, self.time))
        return sum(q == p for q, _ in self.recent_toggles) >= self.ph.torch_burnout_max_offs

    # -- scheduled ticks -------------------------------------------------------------------------------
    def schedule_tick(self, p: Coord, delay: int, prio: int) -> None:
        if p not in self.scheduled:
            self.scheduled[p] = (self.time + delay, prio, self.sub_tick)
        self.sub_tick += 1

    def _tick_block(self, p: Coord) -> None:
        t = self.kind(p)
        if t is T.TORCH:
            powered = self._torch_has_signal(p)
            while self.recent_toggles and self.time - self.recent_toggles[0][1] > self.ph.torch_burnout_window_gt:
                self.recent_toggles.pop(0)
            if self.lit[p]:
                if powered:
                    self._set_torch(p, False)
                    if self._toggled_too_frequently(p, True):
                        self.schedule_tick(p, self.ph.torch_burnout_retry_gt, 0)
            elif not powered and not self._toggled_too_frequently(p, False):
                self._set_torch(p, True)
        elif t is T.REPEATER:
            if self._is_locked(p):
                return
            on, want = self.powered[p], self._input_signal(p) > 0
            if on and not want:
                self.powered[p] = False
                self._update_neighbors_in_front(p)
            elif not on:
                self.powered[p] = True
                self._update_neighbors_in_front(p)
                if not want:
                    self.schedule_tick(p, self._repeater_delay(p), -2)
        elif t in COMPARATORS:
            i = self._calculate_output_signal(p)
            j, self.comp_out[p] = self.comp_out[p], i
            if i != j or t is T.COMP_CMP:
                on = self._comparator_should_turn_on(p)
                if on != self.powered[p]:
                    self.powered[p] = on
                    self._update_neighbors_in_front(p)
                self._update_neighbors_in_front(p)

    # -- driving ---------------------------------------------------------------------------------------
    def place_all(self, inputs: Mapping[str, int] | None = None) -> None:
        """Set the inputs and give every block one neighbour update, as after pasting the build."""
        self.port_level.update({k: int(v) for k, v in (inputs or {}).items()})
        for p in sorted(self.blocks):
            self.neighbor_changed(p)

    def set_inputs(self, inputs: Mapping[str, int]) -> None:
        for name, v in inputs.items():
            if self.port_level[name] != int(v):
                self.port_level[name] = int(v)
                c = self.in_ports[name][0]
                self.neighbor_changed(c)
                self.update_neighbors_at(c)

    def step(self, inputs: Mapping[str, int] | None = None, inputs_last: bool = False) -> None:
        """One game tick. ``inputs_last`` applies input changes after the scheduled ticks."""
        self.time += 1
        if inputs and not inputs_last:
            self.set_inputs(inputs)
        due = sorted((k for k, v in self.scheduled.items() if v[0] <= self.time), key=lambda k: self.scheduled[k])
        for p in due:
            del self.scheduled[p]
        self.will_tick_this_tick = set(due)
        for p in due:
            self.will_tick_this_tick.discard(p)
            self._tick_block(p)
        self.will_tick_this_tick = set()
        if inputs and inputs_last:
            self.set_inputs(inputs)

    def output(self, p: Coord) -> int:
        """Level seen at a world position: component output, dust level or stored block power."""
        t = self.kind(p)
        if t is T.DUST:
            return self.dust[p]
        if t is T.TORCH:
            return 15 if self.lit[p] else 0
        if t is T.REPEATER:
            return 15 if self.powered[p] else 0
        if t in COMPARATORS:
            return self.comp_out[p]
        if t is T.RS_BLOCK:
            return 15
        return self._get_direct_signal_to(p) if self.is_conductor(p) else 0

    def outputs(self) -> dict[str, int]:
        return {n: self.output(p) for n, p in self.out_ports.items()}

    def levels(self) -> dict[Coord, int]:
        """Levels of all dust and timed parts in circuit coordinates."""
        o = self.origin
        return {(p[0] - o[0], p[1] - o[1], p[2] - o[2]): self.output(p)
                for p in (*self.dust, *self.lit, *self.powered)}
