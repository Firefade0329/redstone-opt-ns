"""The machines in ``machines/`` are the files that were tested in the game, and the adder adds in our simulator too."""
import hashlib
import random
import re
import zipfile
from pathlib import Path

import nbtlib
import pytest
import yaml

from src.core.circuit import Circuit
from src.core.spec import PortSpec
from src.core.types import BlockState, BlockType, Coord, Direction
from src.export.litematic_io import read_litematic
from src.physics.simulator import StaticRedstoneSimulator

ROOT = Path(__file__).parents[1] / "machines"
MACHINES = yaml.safe_load((ROOT / "machines.yaml").read_text(encoding="utf-8"))["machines"]
ADDER = ROOT / "java/hex_adder_2high"
SLICE, DEMO = (ADDER / f"hex_cca_2high_5hz_6x10_{x}.litematic" for x in ("1slice", "8digit_demo"))


def test_every_file_is_the_one_that_was_tested():
    listed = {ROOT / m["folder"] / name: key for m in MACHINES for name, key in m["files"].items()}
    here = {p for p in ROOT.rglob("*") if p.suffix in (".litematic", ".mcworld", ".mcstructure")}
    assert here == set(listed)
    assert {p.name: hashlib.sha256(p.read_bytes()).hexdigest()[:12] for p in here} == \
        {p.name: key for p, key in listed.items()}


@pytest.mark.parametrize("m", [m for m in MACHINES if m["edition"] == "基岩版"], ids=lambda m: m["main"])
def test_bedrock_structures(m):
    s = nbtlib.File.load(ROOT / m["folder"] / m["main"], gzipped=False, byteorder="little")
    names = [str(b["name"]) for b in s["structure"]["palette"]["default"]["block_palette"]]
    cells = [names[i] for i in s["structure"]["block_indices"][0] if i >= 0]
    assert [int(x) for x in s["size"]] == m["outline"]
    assert sum(n != "minecraft:air" for n in cells) == m["blocks"]
    for name in m["files"]:
        if name.endswith(".mcworld"):
            with zipfile.ZipFile(ROOT / m["folder"] / name) as z:
                assert z.testzip() is None and {"level.dat", "levelname.txt", "db/CURRENT"} <= set(z.namelist())
    # a player has to see at once that this is not for Java
    page = (ROOT / m["folder"] / "README.md").read_text(encoding="utf-8")
    assert "只能用在基岩版" in page.split("\n## ")[0]


# -- the adder ---------------------------------------------------------------------------------------------------
def port(name: str) -> Coord:
    """Where the page says that the port is."""
    x = re.search(rf"{name} 在 \((\d+), (\d+), (\d+)\)", (ADDER / "README.md").read_text(encoding="utf-8"))
    return int(x[1]), int(x[2]), int(x[3])


def adder(digits: int, held: bool) -> StaticRedstoneSimulator:
    """Wired as the page says: inputs one slice above the sum, the lowest slice without inputs."""
    one, c = read_litematic(SLICE), Circuit(name="adder")
    ins, outs = [], []
    for k in range(digits + 1):
        for (x, y, z), b in one.circuit.blocks.items():
            c.set((x, y + 2 * k, z), b)
        for x, y, z in one.foreign:                                 # a full barrel that only a comparator reads
            c.set((x, y + 2 * k, z), BlockState(block_type=BlockType.RS_BLOCK))
    for x in range(6):
        for z in range(10):
            c.set((x, -1, z), BlockState(block_type=BlockType.SOLID))
    for k in range(digits):
        for q in "AB":
            x, y, z = port(q)
            ins.append(PortSpec(name=f"{q}{k}", coord=(x, y + 2 * (k + 1), z), domain="analog_15", drive_mode="strong"))
        x, y, z = port("S")
        c.set((x - 1, y + 2 * k - 1, z), BlockState(block_type=BlockType.SLAB_TOP))
        c.set((x - 1, y + 2 * k, z), BlockState(block_type=BlockType.COMP_CMP, direction=Direction.W))
        outs.append(PortSpec(name=f"S{k}", coord=(x - 1, y + 2 * k, z), domain="analog_15"))
    if held:
        ins.append(PortSpec(name="held", coord=(5, 3, 9), domain="analog_15"))
    return StaticRedstoneSimulator(c, ins, outs)


def wrong(digits: int, held: int, pairs: list[tuple[int, int]]) -> list[int]:
    """New numbers every 4 gt. How many sums are wrong when read 14, 15, 16 and 17 gt after their numbers?"""
    def levels(a: int, b: int) -> dict[str, int]:
        digit = {f"{q}{k}": v >> 4 * k & 15 for q, v in (("A", a), ("B", b)) for k in range(digits)}
        return digit | ({"held": held} if held else {})

    sim, seen = adder(digits, bool(held)), []
    sim.settle(levels(0, 0))
    for a, b in [*pairs, *[(0, 0)] * 5]:
        for _ in range(4):
            sim.step(levels(a, b))
            seen.append(sum(v << 4 * int(q[1:]) for q, v in sim.outputs().items()))
    return [sum(seen[4 * i + lag] != a + b & (1 << 4 * digits) - 1 for i, (a, b) in enumerate(pairs))
            for lag in range(14, 18)]


def numbers(digits: int, n: int, seed: int) -> list[tuple[int, int]]:
    """Random ones, and as many whose carry runs through many digits."""
    rng, top = random.Random(seed), (1 << 4 * digits) - 1
    out = []
    for i in range(n):
        a = rng.randint(0, top)
        out.append((a, rng.randint(0, top) if i % 2 else top - a + rng.randint(0, 1) & top))
    return out


@pytest.mark.parametrize("digits, held", [(1, 0), (7, 0), (8, 14)])
def test_adder(digits, held):
    assert wrong(digits, held, numbers(digits, 200, digits)) == [0] * 4


@pytest.mark.parametrize("held", [0, 13, 15])
def test_eight_digits_need_exactly_14(held):
    assert min(wrong(8, held, numbers(8, 100, 1))) > 0


def test_the_finished_adder_is_a_stack_of_slices():
    one, demo = read_litematic(SLICE), read_litematic(DEMO)
    m = next(m for m in MACHINES if m["main"] == SLICE.name)
    blocks = {**one.circuit.blocks, **one.foreign}
    assert len(blocks) == m["blocks"]
    assert [max(c[i] for c in blocks) + 1 for i in range(3)] == m["outline"]
    for k in range(9):
        there = {(x - 2, y - 1 - 2 * k, z): b for (x, y, z), b in {**demo.circuit.blocks, **demo.foreign}.items()}
        assert all(there.get(c) == b for c, b in blocks.items())
    # the sums that were stored with it: 2468ACE1 + 1B97531F
    x, y, z = port("S")
    assert sum(demo.levels[0, y + 1 + 2 * k, z] << 4 * k for k in range(8)) == 0x2468ACE1 + 0x1B97531F
