"""Litematica files, and plain-text slices for reading a layout on screen.

Files are written as Minecraft 1.20.1 (data version 3465, litematic version 6) by default. The
game upgrades older data when loading but never downgrades newer data, and no block used here
changed between 1.20 and 1.21, so this one file opens in Litematica on 1.20.x and 1.21.x.
"""
from __future__ import annotations

import json
import re
import warnings
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

from litemapy import BlockState as McBlock
from litemapy import Region, Schematic, TileEntity
from nbtlib.tag import Byte, Compound, Int, List, String

from ..core.circuit import Circuit, glyph
from ..core.spec import PhysicsConfig, PortSpec, load_physics
from ..core.types import (AIR, COMPARATORS, DIODES, HORIZONTAL_DIRS, TIMED, BlockState, BlockType, Coord,
                          Direction, add_coord, opposite_dir, sub_coord)
from ..physics.rules import Netlist, compile_netlist, dust_shape
from ..physics.simulator import StaticRedstoneSimulator

#: game version -> (data version, litematic format version)
MC_VERSIONS = {"1.20.1": (3465, 6), "1.21": (3953, 7)}
DEFAULT_MC_VERSION = "1.20.1"
DEFAULT_AUTHOR = "RedstoneOpt-NS"

MODULE_SOLID = "minecraft:smooth_stone"
SLAB = "minecraft:smooth_stone_slab"

_NAME = {Direction.N: "north", Direction.S: "south", Direction.E: "east", Direction.W: "west"}
_DIR = {v: k for k, v in _NAME.items()}


def _flag(on: object) -> str:
    return "true" if on else "false"


# ------------------------------------------------------------------------------------------------
# circuit -> game blocks
# ------------------------------------------------------------------------------------------------
def settled_levels(circuit: Circuit, inputs: Iterable[PortSpec] = (), resting: Mapping[str, int] | None = None,
                   physics: PhysicsConfig | None = None, max_gt: int = 400) -> dict[Coord, int]:
    """Level of every dust and timed part once the freshly placed circuit has come to rest."""
    sim = StaticRedstoneSimulator(circuit, inputs, (), physics)
    sim.reset(resting)
    if sim.settle(dict(resting or {}), max_gt) is None:
        warnings.warn(f"{circuit.name}: still switching after {max_gt} gt, exporting that moment", stacklevel=2)
    snap = sim.snapshot()
    return {**snap.dust, **snap.comps}


def block_to_mc(circuit: Circuit, coord: Coord, levels: Mapping[Coord, int], net: Netlist,
                solid: str = MODULE_SOLID) -> McBlock:
    """Full blockstate, including the state it has while the circuit is at ``levels``."""
    b = circuit.get(coord)
    t = b.block_type
    level = levels.get(coord, 0)
    if t is BlockType.SOLID:
        return McBlock(solid)
    if t is BlockType.GLASS:
        return McBlock("minecraft:glass")
    if t is BlockType.SLAB_TOP:
        return McBlock(SLAB, type="top", waterlogged="false")
    if t is BlockType.TARGET:
        return McBlock("minecraft:target", power="0")
    if t is BlockType.RS_BLOCK:
        return McBlock("minecraft:redstone_block")
    if t is BlockType.DUST:
        shape = dust_shape(circuit.get, coord, net.physics)
        return McBlock("minecraft:redstone_wire", power=str(level), **{_NAME[d]: shape[d] for d in HORIZONTAL_DIRS})
    if t is BlockType.TORCH:
        if b.direction is Direction.U:
            return McBlock("minecraft:redstone_torch", lit=_flag(level))
        return McBlock("minecraft:redstone_wall_torch", facing=_NAME[b.direction], lit=_flag(level))
    facing = _NAME[opposite_dir(b.direction)]                     # the game names the input side
    if t is BlockType.REPEATER:
        side = net.comps[net.comp_at[coord]].side.comps
        locked = any(levels.get(net.comps[i].coord, 0) for i in side)
        return McBlock("minecraft:repeater", facing=facing, delay=str(b.delay), locked=_flag(locked),
                       powered=_flag(level))
    if t in COMPARATORS:
        mode = "compare" if t is BlockType.COMP_CMP else "subtract"
        return McBlock("minecraft:comparator", facing=facing, mode=mode, powered=_flag(level))
    raise ValueError(f"cannot export {t.name}")


def _json_text(s: str) -> String:
    return String(json.dumps({"text": s}, ensure_ascii=False))


def sign_data(lines: Iterable[str]) -> Compound:
    text = (list(lines) + [""] * 4)[:4]

    def face(rows: list[str]) -> Compound:
        return Compound({"messages": List[String]([_json_text(r) for r in rows]), "color": String("black"),
                         "has_glowing_text": Byte(0)})

    return Compound({"id": String("minecraft:sign"), "front_text": face(text), "back_text": face([""] * 4),
                     "is_waxed": Byte(0)})


def items_for_level(level: int) -> int:
    """Fewest 64-stack items that make a comparator read ``level`` from a 27-slot container."""
    return 0 if level <= 0 else max(1, -(-(level - 1) * 27 * 64 // 14))


def barrel_data(level: int, title: str, data_version: int) -> Compound:
    left, slots = items_for_level(level), []
    while left > 0:
        n = min(64, left)
        # 1.20.5 renamed the item count tag
        count = {"count": Int(n)} if data_version >= 3837 else {"Count": Byte(n)}
        slots.append(Compound({"Slot": Byte(len(slots)), "id": String("minecraft:redstone"), **count}))
        left -= n
    return Compound({"id": String("minecraft:barrel"), "Items": List[Compound](slots), "CustomName": _json_text(title)})


# ------------------------------------------------------------------------------------------------
# writing
# ------------------------------------------------------------------------------------------------
def export_litematic(circuit: Circuit, path: str | Path, *, name: str | None = None, author: str = DEFAULT_AUTHOR,
                     description: str = "", levels: Mapping[Coord, int] | None = None,
                     inputs: Iterable[PortSpec] = (), outputs: Iterable[PortSpec] = (),
                     resting: Mapping[str, int] | None = None, testbench: bool = False,
                     mc_version: str = DEFAULT_MC_VERSION, solid: str = MODULE_SOLID,
                     physics: PhysicsConfig | None = None) -> Path:
    """Write ``circuit`` with every block already in its working state.

    ``levels`` (per dust / timed part) picks the stored state; without it the circuit is simulated
    from power-up at the ``resting`` input levels. ``testbench=True`` adds levers, lamps and signs
    around the module (see ``testbench.build_testbench``) and raises ``TestbenchError`` when they
    cannot be attached without changing the circuit. Coordinates are kept in the region position,
    so a file read back has the same coordinates.
    """
    if not circuit.blocks:
        raise ValueError("cannot export an empty circuit")
    if mc_version not in MC_VERSIONS:
        raise ValueError(f"mc_version must be one of {sorted(MC_VERSIONS)}")
    ph = physics or load_physics()
    inputs, outputs, resting = tuple(inputs), tuple(outputs), dict(resting or {})
    data_version, format_version = MC_VERSIONS[mc_version]
    levels = dict(levels) if levels is not None else settled_levels(circuit, inputs, resting, ph)

    world, extra, extra_data = circuit, {}, {}
    if testbench:
        from .testbench import build_testbench
        bench = build_testbench(circuit, inputs, outputs, resting, ph)
        world, levels = bench.model, {**levels, **bench.levels(levels)}
        extra, extra_data = bench.game_blocks(levels, data_version)
        description = "\n".join(x for x in (description, *bench.notes) if x)

    net = compile_netlist(world, (), (), ph)
    placed = {c: block_to_mc(world, c, levels, net, solid) for c in world.blocks if c not in extra}
    placed.update(extra)
    data = dict(extra_data)
    for c, b in world.blocks.items():
        if b.block_type in COMPARATORS:
            data[c] = Compound({"id": String("minecraft:comparator"), "OutputSignal": Int(levels.get(c, 0))})

    lo: Coord = tuple(min(c[i] for c in placed) for i in range(3))  # type: ignore[assignment]
    hi = tuple(max(c[i] for c in placed) for i in range(3))
    region = Region(*lo, *(h - l + 1 for l, h in zip(lo, hi)))
    for c, mc in sorted(placed.items()):
        region[sub_coord(c, lo)] = mc
    for c, tag in sorted(data.items()):
        te = TileEntity(tag)
        te.position = sub_coord(c, lo)
        region.tile_entities.append(te)
    title = name or circuit.name
    schem = Schematic(name=title, author=author, description=description, regions={title: region},
                      lm_version=format_version, mc_version=data_version)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    schem.save(str(path))
    return path


# ------------------------------------------------------------------------------------------------
# reading
# ------------------------------------------------------------------------------------------------
@dataclass
class LitematicContents:
    circuit: Circuit
    levels: dict[Coord, int] = field(default_factory=dict)
    #: blocks outside the vocabulary (levers, lamps, signs, ...)
    foreign: dict[Coord, str] = field(default_factory=dict)
    author: str = ""
    description: str = ""
    data_version: int = 0


#: opaque full cubes commonly used under redstone
_SOLID = re.compile(r"minecraft:(.*_(concrete|planks|wool|terracotta|log|wood|bricks|ore)|terracotta|bricks|stone|"
                    r"smooth_(stone|sandstone|quartz|red_sandstone|basalt)|cobble(stone|d_deepslate)|(polished_)?"
                    r"(andesite|diorite|granite|deepslate|blackstone|basalt)|(cut_|red_)?sandstone|dirt|grass_block|"
                    r"(quartz|iron|gold|diamond|lapis|emerald|copper|netherite|coal)_block|obsidian|end_stone)")
_GLASS = re.compile(r"minecraft:(.*_stained_)?glass|minecraft:glowstone")


def _from_mc(mc: McBlock) -> tuple[BlockState, int | None] | None:
    """Vocabulary block and its stored level, or ``None`` for a foreign block."""
    p = dict(mc.properties())
    n = mc.id
    T = BlockType
    if n in ("minecraft:air", "minecraft:cave_air", "minecraft:void_air"):
        return AIR, None
    if n == "minecraft:redstone_wire":
        dot = all(p.get(s, "none") == "none" for s in _DIR)
        return BlockState(block_type=T.DUST, dust_dot=dot), int(p.get("power", 0))
    if n in ("minecraft:redstone_torch", "minecraft:redstone_wall_torch"):
        d = Direction.U if n == "minecraft:redstone_torch" else _DIR[p.get("facing", "north")]
        return BlockState(block_type=T.TORCH, direction=d), 15 if p.get("lit", "true") == "true" else 0
    if n in ("minecraft:repeater", "minecraft:comparator"):
        d = opposite_dir(_DIR[p.get("facing", "north")])
        on = 15 if p.get("powered") == "true" else 0
        if n == "minecraft:repeater":
            return BlockState(block_type=T.REPEATER, direction=d, delay=int(p.get("delay", 1))), on
        return BlockState(block_type=T.COMP_SUB if p.get("mode") == "subtract" else T.COMP_CMP, direction=d), on
    if n == "minecraft:redstone_block":
        return BlockState(block_type=T.RS_BLOCK), None
    if n == "minecraft:target":
        return BlockState(block_type=T.TARGET), None
    if n.endswith("_slab") and p.get("type") in ("top", "double"):
        return BlockState(block_type=T.SLAB_TOP if p["type"] == "top" else T.SOLID), None
    if _GLASS.fullmatch(n):
        return BlockState(block_type=T.GLASS), None
    if _SOLID.fullmatch(n):
        return BlockState(block_type=T.SOLID), None
    return None


def read_litematic(path: str | Path) -> LitematicContents:
    """Everything this project understands from a ``.litematic`` file (all regions merged)."""
    schem = Schematic.load(str(path))
    out = LitematicContents(Circuit(name=schem.name), author=schem.author, description=schem.description,
                            data_version=schem.mc_version)
    for region in schem.regions.values():
        origin = (region.x, region.y, region.z)
        # regions may have negative sizes; tile entities count from the minimum corner
        corner = add_coord(origin, (region.min_x(), region.min_y(), region.min_z()))
        for pos in region.block_positions():
            mc = region[pos]
            c = add_coord(pos, origin)
            got = _from_mc(mc)
            if got is None:
                out.foreign[c] = mc.to_block_state_identifier()
                continue
            out.circuit.set(c, got[0])
            if got[1] is not None:
                out.levels[c] = got[1]
        for te in region.tile_entities:
            c = add_coord(te.position, corner)
            if "OutputSignal" in te.data and out.circuit.get(c).block_type in COMPARATORS:
                out.levels[c] = int(te.data["OutputSignal"])
    return out


def import_litematic(path: str | Path, foreign: str = "error") -> Circuit:
    """Read a file back into a circuit.

    Blocks with no counterpart (levers, lamps, pistons, ...) raise an error; ``foreign="drop"``
    leaves them out and lists them in ``metadata["foreign"]``.
    """
    if foreign not in ("error", "drop"):
        raise ValueError("foreign must be 'error' or 'drop'")
    got = read_litematic(path)
    if got.foreign:
        if foreign == "error":
            some = ", ".join(f"{c}: {b}" for c, b in list(got.foreign.items())[:5])
            raise ValueError(f"{len(got.foreign)} block(s) outside the static redstone vocabulary: {some}")
        got.circuit.metadata["foreign"] = [[*c, b] for c, b in sorted(got.foreign.items())]
    return got.circuit


# ------------------------------------------------------------------------------------------------
# text slices
# ------------------------------------------------------------------------------------------------
_LEGEND = {"##": "solid block", "GG": "glass", "__": "top slab", "++": "dust", "+.": "dust set to a dot",
           "XX": "target block", "RR": "redstone block", "t": "torch (u standing, arrow = away from its block)",
           "c": "comparator, compare", "s": "comparator, subtract", "1": "repeater, 1-4 = delay"}
_FOREIGN_CODES = {"lever": "LV", "redstone_lamp": "LP", "barrel": "BR", "oak_sign": "sg"}


def _plain_name(blockstate: str) -> str:
    return blockstate.split("[")[0].removeprefix("minecraft:").replace("_wall_sign", "_sign")


def _cell(b: BlockState, level: int | None) -> str:
    g = glyph(b)
    if level is None or (b.block_type is not BlockType.DUST and b.block_type not in TIMED):
        return g
    if b.block_type is BlockType.DUST:
        return ("." if b.dust_dot else "+") + f"{level:02d}"
    return g + (f"{level:X}" if b.block_type in COMPARATORS else "*" if level else "-")


def render_ascii_slices(circuit: Circuit, levels: Mapping[Coord, int] | None = None, *,
                        foreign: Mapping[Coord, str] | None = None) -> str:
    """Horizontal slices from bottom to top, north at the top of each slice, west on the left."""
    foreign = foreign or {}
    cells = [*circuit.blocks, *foreign]
    if not cells:
        return f"{circuit.name}: empty"
    lo = [min(c[i] for c in cells) for i in range(3)]
    hi = [max(c[i] for c in cells) for i in range(3)]
    codes = {c: _FOREIGN_CODES.get(_plain_name(b), "??") for c, b in foreign.items()}

    def text(c: Coord) -> str:
        if c in codes:
            return codes[c]
        b = circuit.get(c)
        return "." if b.block_type is BlockType.AIR else _cell(b, None if levels is None else levels.get(c, 0))

    xs = range(lo[0], hi[0] + 1)
    grid = {(x, y, z): text((x, y, z)) for y in range(lo[1], hi[1] + 1) for z in range(lo[2], hi[2] + 1) for x in xs}
    w = max(3, *(len(s) for s in grid.values()), *(len(str(x)) for x in xs))
    size = [h - l + 1 for l, h in zip(lo, hi)]
    lines = [f"{circuit.name}: {size[0]} x {size[1]} x {size[2]} (x, y, z), {circuit.block_count()} blocks, "
             f"{circuit.component_count()} redstone parts"]
    for y in range(lo[1], hi[1] + 1):
        lines += ["", f"y = {y}" + ("  (bottom)" if y == lo[1] else "  (top)" if y == hi[1] else ""),
                  "z\\x".rjust(4) + " " + " ".join(str(x).rjust(w) for x in xs)]
        lines += [str(z).rjust(4) + " " + " ".join(grid[x, y, z].rjust(w) for x in xs)
                  for z in range(lo[2], hi[2] + 1)]
    used = {glyph(b) for b in circuit.blocks.values()}
    keys = sorted(k for k in _LEGEND if k in used or any(g[0] == k or (k == "1" and g[0] in "234") for g in used))
    lines += ["", "north is up, east is right; arrows show where the signal goes",
              *(f"  {k:<3} {_LEGEND[k]}" for k in keys)]
    if levels is not None:
        lines.append("  levels: +07 = dust at 7, last mark on parts: * on, - off, hex digit = comparator output")
    lines += [f"  {_FOREIGN_CODES.get(n, '??'):<3} {n}" for n in sorted({_plain_name(b) for b in foreign.values()})]
    return "\n".join(lines)
