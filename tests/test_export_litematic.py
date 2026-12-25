import json
import random
from itertools import product

import nbtlib
import pytest
from litemapy import Schematic

from src.core import Circuit, PortSpec, block, load_physics
from src.core.types import CARDINAL_6_DIRS, DIODES, BlockType, Direction, offset_coord, opposite_dir
from src.export import (TestbenchError, build_testbench, export_litematic, import_litematic, read_litematic,
                        render_ascii_slices, settled_levels)
from src.export.__main__ import main
from src.export.litematic_io import items_for_level
from src.physics.rules import compile_netlist, dust_points, placement_problems
from src.physics.simulator import StaticRedstoneSimulator


def port(name, c, **kw):
    return PortSpec(name=name, coord=c, **kw)


def raw_blocks(path):
    """Decode the packed block array with nothing but nbtlib: {(x, y, z): (name, properties)}."""
    root = nbtlib.load(str(path))
    out = {}
    for reg in root["Regions"].values():
        pos = [int(reg["Position"][k]) for k in "xyz"]
        sx, sy, sz = (int(reg["Size"][k]) for k in "xyz")
        palette = [(str(b["Name"]), {str(k): str(v) for k, v in b.get("Properties", {}).items()})
                   for b in reg["BlockStatePalette"]]
        bits = max(2, (len(palette) - 1).bit_length())
        big = 0
        for i, v in enumerate(reg["BlockStates"]):
            big |= (int(v) & (2 ** 64 - 1)) << (64 * i)
        for y, z, x in product(range(sy), range(sz), range(sx)):
            i = (y * sz + z) * sx + x
            name, props = palette[(big >> (i * bits)) & (2 ** bits - 1)]
            if name != "minecraft:air":
                out[pos[0] + x, pos[1] + y, pos[2] + z] = (name, props)
    return root, out


def tiles(root):
    reg = next(iter(root["Regions"].values()))
    pos = [int(reg["Position"][k]) for k in "xyz"]
    return {tuple(int(t[k]) + o for k, o in zip("xyz", pos)): t for t in reg["TileEntities"]}


def test_blockstates_written_as_the_game_spells_them(tmp_path):
    c = Circuit(name="parts", blocks={
        (0, 0, 0): block("SOLID"), (0, 1, 0): block("REPEATER", "E", 3),
        (1, 0, 0): block("GLASS"), (1, 1, 0): block("DUST"),
        (2, 0, 0): block("SLAB_TOP"), (2, 1, 0): block("COMP_SUB", "S"),
        (3, 0, 0): block("TARGET"), (3, 1, 0): block("TORCH", "U"),
        (3, 0, 1): block("TORCH", "S"), (4, 0, 0): block("RS_BLOCK"),
        (2, 0, 2): block("SOLID"), (2, 1, 2): block("COMP_CMP", "W")})
    f = export_litematic(c, tmp_path / "a.litematic", inputs=[port("A", (0, 1, 0))], resting={"A": 15},
                         levels={(0, 1, 0): 15, (1, 1, 0): 15, (3, 1, 0): 0, (3, 0, 1): 15, (2, 1, 0): 7})
    root, b = raw_blocks(f)
    assert int(root["MinecraftDataVersion"]) == 3465 and int(root["Version"]) == 6
    assert b[0, 1, 0] == ("minecraft:repeater", {"facing": "west", "delay": "3", "locked": "false", "powered": "true"})
    assert b[2, 1, 0] == ("minecraft:comparator", {"facing": "north", "mode": "subtract", "powered": "true"})
    assert b[2, 1, 2] == ("minecraft:comparator", {"facing": "east", "mode": "compare", "powered": "false"})
    assert b[3, 1, 0] == ("minecraft:redstone_torch", {"lit": "false"})
    assert b[3, 0, 1] == ("minecraft:redstone_wall_torch", {"facing": "south", "lit": "true"})
    assert b[2, 0, 0] == ("minecraft:smooth_stone_slab", {"type": "top", "waterlogged": "false"})
    assert b[1, 1, 0] == ("minecraft:redstone_wire", {"power": "15", "north": "none", "south": "none",
                                                      "east": "side", "west": "side"})
    assert [b[x, 0, 0][0] for x in (0, 1, 3, 4)] == ["minecraft:smooth_stone", "minecraft:glass", "minecraft:target",
                                                     "minecraft:redstone_block"]
    te = tiles(root)
    assert {k: (str(t["id"]), int(t["OutputSignal"])) for k, t in te.items()} == {
        (2, 1, 0): ("minecraft:comparator", 7), (2, 1, 2): ("minecraft:comparator", 0)}


def test_dust_shapes_cross_dot_line_and_climb(tmp_path):
    c = Circuit(blocks={(0, 0, 0): block("SOLID"), (0, 1, 0): block("DUST"),
                        (4, 0, 0): block("SOLID"), (4, 1, 0): block("DUST", dot=True),
                        (8, 0, 0): block("SOLID"), (8, 1, 0): block("DUST"),
                        (9, 1, 0): block("SOLID"), (9, 2, 0): block("DUST")})
    _, b = raw_blocks(export_litematic(c, tmp_path / "d.litematic"))
    sides = lambda p: "".join(b[p][1][s][0] for s in ("north", "south", "east", "west"))  # noqa: E731
    assert sides((0, 1, 0)) == "ssss"            # isolated dust must be a cross, not the all-none dot
    assert sides((4, 1, 0)) == "nnnn"
    assert sides((8, 1, 0)) == "nnus"            # climbs east, straightened to the west
    assert sides((9, 2, 0)) == "nnss"


def test_steady_state_is_stored_when_no_levels_are_given(tmp_path):
    # inverter + locked repeater
    c = Circuit.from_layers(["## ## ## ##\n.. ## .. ..", "++ ## t> ++\n.. 1^ .. .."])
    c.set((1, 1, 1), block("AIR"))
    f = export_litematic(c, tmp_path / "i.litematic", inputs=[port("A", (0, 1, 0))], resting={"A": 15})
    _, b = raw_blocks(f)
    assert b[2, 1, 0][1]["lit"] == "false" and b[3, 1, 0][1]["power"] == "0" and b[0, 1, 0][1]["power"] == "15"
    _, b = raw_blocks(export_litematic(c, f, inputs=[port("A", (0, 1, 0))]))
    assert b[2, 1, 0][1]["lit"] == "true" and b[3, 1, 0][1]["power"] == "15"
    lock = Circuit.from_layers(["## ## ##\n.. ## ..", "++ 1> ++\n.. 1^ .."])
    ports = [port("A", (0, 1, 0)), port("L", (1, 1, 1))]
    _, b = raw_blocks(export_litematic(lock, f, inputs=ports, resting={"L": 15}))
    assert b[1, 1, 0][1]["locked"] == "true" and b[1, 1, 1][1]["locked"] == "false"


def random_circuit(rng):
    c = Circuit(name="rnd")
    for x, y, z in product(range(4), range(3), range(4)):
        below = c.get((x, y - 1, z)).block_type
        kind = rng.choice(["AIR", "SOLID", "GLASS", "SLAB_TOP", "TARGET", "RS_BLOCK", "DUST", "DUST", "TORCH",
                           "REPEATER", "COMP_CMP", "COMP_SUB"])
        d = rng.choice("NSEW")
        if kind in ("AIR", "SOLID", "GLASS", "SLAB_TOP", "TARGET", "RS_BLOCK"):
            c.set((x, y, z), block(kind))
        elif kind == "TORCH":
            c.set((x, y, z), block(kind, rng.choice("NSEWU")))
        elif below not in (BlockType.AIR, BlockType.DUST, BlockType.TORCH, *DIODES):
            c.set((x, y, z), block(kind, "U" if kind == "DUST" else d, rng.randint(1, 4) if kind == "REPEATER" else 1))
    while bad := placement_problems(c):
        for p, _ in bad:
            c.set(p, block("AIR"))
    return c


@pytest.mark.filterwarnings("ignore:.*still switching")
@pytest.mark.parametrize("mc", ["1.20.1", "1.21"])
def test_round_trip_keeps_blocks_levels_and_coordinates(tmp_path, mc):
    rng = random.Random(3)
    for k in range(12):
        c = random_circuit(rng).translate((rng.randint(-5, 5), rng.randint(0, 3), rng.randint(-5, 5)))
        levels = settled_levels(c)
        f = export_litematic(c, tmp_path / f"{k}.litematic", levels=levels, mc_version=mc, description="d", name="n")
        got = read_litematic(f)
        assert got.circuit.blocks == c.blocks and got.circuit.name == "n" and got.description == "d"
        assert got.levels == levels and not got.foreign
        meta = Schematic.load(str(f))
        assert meta.regions["n"].count_blocks() == c.block_count()


def test_import_reports_foreign_blocks(tmp_path):
    c = Circuit.from_layers(["## ##", "++ 1>"])
    f = export_litematic(c, tmp_path / "t.litematic", inputs=[port("A", (0, 1, 0))], outputs=[port("Q", (1, 1, 0))],
                         testbench=True)
    with pytest.raises(ValueError, match="outside the static redstone vocabulary"):
        import_litematic(f)
    got = import_litematic(f, foreign="drop")
    assert {b.split("[")[0] for *_, b in got.metadata["foreign"]} >= {"minecraft:lever", "minecraft:redstone_lamp"}
    assert all(got.get(p) == b for p, b in c.blocks.items())


# -- test bench ----------------------------------------------------------------------------------------
def bench_outputs(bench, values):
    """Lit lamps per output, simulated with each lever cell swapped for its electrical effect."""
    world = Circuit(blocks=dict(bench.model.blocks))
    for p in bench.parts:
        for c, look in p.looks.items():
            if look == "lever":
                world.set(c, block("RS_BLOCK") if values[p.port] else block("AIR"))
    probes = {}
    for p in bench.parts:
        for lamp in p.lamps:
            probes[f"{lamp}"] = (p.port, lamp, lamp, None)
            for d in CARDINAL_6_DIRS:
                n = offset_coord(lamp, d)
                b = world.get(n)
                lights = (b.block_type in (BlockType.SOLID, BlockType.TARGET, BlockType.RS_BLOCK)
                          or (b.block_type in DIODES and offset_coord(n, b.direction) == lamp)
                          or (b.block_type is BlockType.TORCH and b.direction is not d)
                          or (b.block_type is BlockType.DUST and d is not Direction.D
                              and (d is Direction.U or dust_points(world.get, n, load_physics())[opposite_dir(d)])))
                if lights:
                    probes[f"{lamp}{d.value}"] = (p.port, lamp, n, d)
    sim = StaticRedstoneSimulator(world, [p.drive for p in bench.parts if p.drive],
                                  [port(k, v[2]) for k, v in probes.items()])
    sim.reset(values)
    assert sim.settle(values, 100) is not None
    lit = {(probes[k][0], probes[k][1]) for k, v in sim.outputs().items() if v > 0}
    return {p.port: sum((p.port, lamp) in lit for lamp in p.lamps) for p in bench.parts if p.lamps}


def test_testbench_levers_and_lamp_follow_the_module():
    # two inverters into a wired OR = NAND
    c = Circuit.from_layers(["## ## ## ##\n.. .. .. ##\n## ## ## ##", "++ ## t> ++\n.. .. .. ++\n++ ## t> ++"], name="nand")
    ins, outs = [port("A", (0, 1, 0)), port("B", (0, 1, 2))], [port("Q", (3, 1, 1))]
    bench = build_testbench(c, ins, outs)
    assert len(bench.notes) == 3
    for a, b in product((0, 15), repeat=2):
        assert bench_outputs(bench, {"A": a, "B": b}) == {"Q": int(not (a and b))}


def test_testbench_file_contents(tmp_path):
    c = Circuit.from_layers(["## ## ##", "++ 2> ++"], name="wire")
    f = export_litematic(c, tmp_path / "w.litematic", inputs=[port("A", (0, 1, 0))], outputs=[port("Q", (2, 1, 0))],
                         testbench=True, resting={"A": 15})
    root, b = raw_blocks(f)
    by = lambda n: [(p, v[1]) for p, v in b.items() if v[0] == "minecraft:" + n]  # noqa: E731
    (lever, lp), = by("lever")
    (lamp, mp), = by("redstone_lamp")
    assert lp["powered"] == "true" and mp["lit"] == "true"
    host = {"north": (0, 0, 1), "south": (0, 0, -1), "east": (-1, 0, 0), "west": (1, 0, 0)}[lp["facing"]] \
        if lp["face"] == "wall" else (0, -1, 0)
    assert tuple(a + d for a, d in zip(lever, host)) in b
    signs = [t for t in tiles(root).values() if t["id"] == "minecraft:sign"]
    assert {json.loads(str(t["front_text"]["messages"][1]))["text"] for t in signs} == {"A", "Q"}
    assert b[1, 1, 0][1]["powered"] == "true"
    assert "A: lever at" in str(root["Metadata"]["Description"])


@pytest.mark.parametrize("rest", [0, 7, 15])
def test_testbench_analog_barrel_and_bar_display(tmp_path, rest):
    c = Circuit.from_layers(["## ## ##", "++ c> ++"], name="buf")
    ins, outs = [port("D", (0, 1, 0), domain="analog_15")], [port("Q", (2, 1, 0), domain="analog_15")]
    bench = build_testbench(c, ins, outs, {"D": rest})
    for v in (0, 1, 6, 15):
        assert bench_outputs(bench, {"D": v}) == {"Q": v}      # as many lamps as the level
    f = export_litematic(c, tmp_path / "b.litematic", inputs=ins, outputs=outs, testbench=True, resting={"D": rest})
    root, b = raw_blocks(f)
    assert sum(p["lit"] == "true" for n, p in b.values() if n == "minecraft:redstone_lamp") == rest
    barrel = next(t for t in tiles(root).values() if t["id"] == "minecraft:barrel")
    n = sum(int(i["Count"]) for i in barrel["Items"])
    assert (0 if n == 0 else 1 + 14 * n // (27 * 64)) == rest
    assert b[2, 1, 0][1]["power"] == str(rest)


def test_items_for_level_matches_the_container_formula():
    for level in range(16):
        n = items_for_level(level)
        read = lambda k: 0 if k <= 0 else 1 + 14 * k // (27 * 64)  # noqa: E731
        assert read(n) == level and (level == 0 or read(n - 1) < level)


def test_testbench_never_changes_the_module_netlist():
    rng = random.Random(11)
    built = 0
    for _ in range(60):
        c = random_circuit(rng)
        spots = [p for p, b in c.blocks.items() if b.block_type in (BlockType.DUST, BlockType.SOLID, *DIODES)]
        probes = [p for p, b in c.blocks.items() if b.block_type in (BlockType.DUST, BlockType.TORCH, *DIODES)]
        if len(spots) < 2 or not probes:
            continue
        a, d = rng.sample(spots, 2)
        ins, outs = [port("A", a), port("D", d)], [port("Q", rng.choice(probes))]
        try:
            bench = build_testbench(c, ins, outs)
        except TestbenchError:
            continue
        built += 1
        assert all(bench.model.get(p) == b for p, b in c.blocks.items())
        n0 = compile_netlist(c, ins, outs)
        n1 = compile_netlist(bench.model, [p.drive for p in bench.parts if p.drive], outs)
        own = lambda net, r: ({net.comps[i].coord for i in r.comps if net.comps[i].coord in c.blocks},  # noqa: E731
                              {net.dusts[i].coord for i in r.dusts if net.dusts[i].coord in c.blocks}, r.const)
        for x in n0.comps:
            y = n1.comps[n1.comp_at[x.coord]]
            assert (own(n0, x.rear), own(n0, x.side), x.faces_diode) == (own(n1, y.rear), own(n1, y.side), y.faces_diode)
        for x in n0.dusts:
            y = n1.dusts[n1.dust_at[x.coord]]
            assert own(n0, x.direct) == own(n1, y.direct)
            assert {n0.dusts[u].coord for u in x.feeds} == {n1.dusts[u].coord for u in y.feeds}
    assert built >= 5


def test_testbench_reports_an_unreachable_port():
    shell = Circuit(name="sealed", blocks={v: block("SOLID") for v in product(range(5), repeat=3)})
    shell.set((2, 2, 2), block("DUST"))
    with pytest.raises(TestbenchError, match="'A'"):
        build_testbench(shell, [port("A", (2, 2, 2))], [])


# -- text ------------------------------------------------------------------------------------------------
def test_ascii_slices_and_cli(tmp_path, capsys):
    c = Circuit.from_layers(["## ## XX", "++ s> tu"], name="demo")
    text = render_ascii_slices(c, {(0, 1, 0): 9, (1, 1, 0): 11, (2, 1, 0): 15})
    assert "3 x 2 x 1" in text and "+09" in text and "s>B" in text and "tu*" in text
    assert "target block" in text and "glass" not in text
    f, j, back = tmp_path / "demo.litematic", tmp_path / "demo.json", tmp_path / "back.litematic"
    j.write_text(c.to_json())
    assert main(["convert", str(j), str(f)]) == 0 and import_litematic(f).blocks == c.blocks
    assert main(["convert", str(f), str(back)]) == 0 and import_litematic(back).blocks == c.blocks
    assert main(["show", str(f), "--levels"]) == 0
    assert "y = 1  (top)" in capsys.readouterr().out
    assert main(["show", str(tmp_path / "missing.json")]) == 1
    assert "error:" in capsys.readouterr().err


def test_bad_arguments(tmp_path):
    with pytest.raises(ValueError, match="empty"):
        export_litematic(Circuit(), tmp_path / "x.litematic")
    with pytest.raises(ValueError, match="mc_version"):
        export_litematic(Circuit.from_layers(["##"]), tmp_path / "x.litematic", mc_version="1.8")
