"""Does a slice near the end of a stack work like one in the middle?

A single module and an endless stack can both be right while a stack of four is wrong. Example: a wire of one slice
climbs to a wire of the next, and only a block of the slice after that keeps the two apart; on top of the stack that
block is missing. ``end_effects`` therefore builds every stack that is short enough to make a difference and compares
what each part of a slice reads with what it reads alone and in the endless stack.
"""
from __future__ import annotations

from collections.abc import Iterable, Iterator
from itertools import product

from ..core.circuit import Circuit
from ..core.spec import PhysicsConfig, PortSpec, load_physics
from ..core.types import BlockState, Coord
from ..export.testbench import _part_pins, _pin
from ..lattice.quotient import INTERACTION_REACH
from ..lattice.stacking import Stacking, copies_near, copy_at
from ..physics.rules import compile_netlist


def short_stacks(dims: Coord, tiling: Stacking) -> Iterator[tuple[int, int]]:
    """``(before, after)``: how many slices stand on either side of the one looked at, the endless stack first."""
    far = max((abs(k) for k, _ in copies_near(dims, tiling, 2 * INTERACTION_REACH)), default=0)
    yield from sorted(product(range(far + 1), repeat=2), key=lambda e: -sum(e))


def end_effects(module: Circuit, inputs: Iterable[PortSpec], outputs: Iterable[PortSpec], dims: Coord,
                tiling: Stacking, physics: PhysicsConfig | None = None) -> str:
    """The first difference in words, "" if there is none. Whether slices may read each other at all is the matter of
    ``isolation_check``; here they must not read more in a short stack than in an endless one."""
    ph, inputs, outputs = physics or load_physics(), tuple(inputs), tuple(outputs)

    def pins(before: int, after: int) -> dict:
        blocks: dict[Coord, BlockState] = {}
        ins, outs = [], []
        for k in range(-before, after + 1):
            g = copy_at(dims, tiling, k)
            blocks |= {g.coord(c): g.block(b) for c, b in module.blocks.items()}
            for ports, some in ((inputs, ins), (outputs, outs)):
                some += [p.model_copy(update={"name": f"{p.name}@{k}", "coord": g.coord(p.coord)}) for p in ports]
        world = Circuit(name="stack", blocks=blocks)
        net = compile_netlist(world, ins, outs, ph)
        found = {(c, pin): x for (c, pin), x in _part_pins(net, {}).items() if c in module.blocks}
        for p in outputs:
            found[p.coord, f"output {p.name}"] = _pin(net, net.outputs[f"{p.name}@0"], {}, {})
        return found

    def own(sources: Iterable[tuple]) -> set[tuple]:
        return {(kind, s) for kind, s in sources if (s.endswith("@0") if isinstance(s, str) else s in module.blocks)}

    alone = pins(0, 0)
    ends = list(short_stacks(dims, tiling))
    endless = pins(*ends[0])
    for before, after in ends:
        for key, (const, sources) in pins(before, after).items():
            level, mine = alone[key]
            other = sources - own(sources)
            if const != level or own(sources) != own(mine) or not other <= endless[key][1]:
                return f"{key[1]} of {key[0]} differs with {before} slices before and {after} after it"
    return ""


__all__ = ["end_effects", "short_stacks"]
