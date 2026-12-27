"""The machines in ``machines/`` are the files that were tested in the game, and the adders add in our simulator too."""
import hashlib
import random
import re
import zipfile
from itertools import product
from pathlib import Path

import nbtlib
import pytest
import yaml

from src.core.circuit import Circuit
from src.core.spec import PortSpec
from src.core.types import COMPARATORS, HORIZONTAL_DIRS, BlockState, BlockType, Direction, offset_coord
from src.export.litematic_io import read_litematic
from src.physics.simulator import StaticRedstoneSimulator

ROOT = Path(__file__).parents[1] / "machines"
MACHINES = yaml.safe_load((ROOT / "machines.yaml").read_text(encoding="utf-8"))["machines"]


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


# -- the adders --------------------------------------------------------------------------------------------------
class Adder:
    """An adder, wired as its page says. The pages were wrong once, although the files were right."""

    def __init__(self, folder: str) -> None:
        self.entry = next(m for m in MACHINES if m["folder"] == folder)
        one, demo = (ROOT / folder / name for name in self.entry["files"])
        self.one, self.demo = read_litematic(one), read_litematic(demo)
        self.text = (ROOT / folder / "README.md").read_text(encoding="utf-8")
        self.port = {q: self.numbers(rf"{q} 在 \((\d+), (\d+), (\d+)\)") for q in "ABS"}
        #: slices from the lowest one up to the inputs and to the sum of the first digit; slices more than digits
        self.up_in, self.up_out = self.numbers(r"A、B 接在第 k\+(\d) 份上，它的和从第 k(?:\+(\d))? 份的 S 读")
        self.spare, = self.numbers(r"N 位要叠 N\+(\d) 份")
        self.latency, = self.numbers(r"从 A、B 口到和的口 (\d+) gt")
        nth, x, y, z = self.numbers(r"从下往上数第 (\d) 份，图上绿框的红石粉 \((\d), (\d), (\d)\)")
        self.held = x, y + 2 * (nth - 1), z

    def numbers(self, pattern: str) -> tuple[int, ...]:
        found = {tuple(int(x or 0) for x in (m if isinstance(m, tuple) else (m,))) for m in re.findall(pattern, self.text)}
        assert len(found) == 1, pattern
        return found.pop()

    def build(self, digits: int, held: int) -> tuple[StaticRedstoneSimulator, dict[str, int]]:
        """The simulator, and the inputs that never change."""
        c, ins, outs = Circuit(name="adder"), [], []
        for k in range(digits + self.spare):
            for (x, y, z), b in self.one.circuit.blocks.items():
                c.set((x, y + 2 * k, z), b)
            for x, y, z in self.one.foreign:                            # a full barrel: 15 for whoever reads it
                c.set((x, y + 2 * k, z), BlockState(block_type=BlockType.SOLID))
        fixed = {}
        for (x, y, z), k, d in product(self.one.foreign, range(digits + self.spare), HORIZONTAL_DIRS):
            reader = offset_coord((x, y + 2 * k, z), d)
            if c.get(reader).block_type in COMPARATORS and c.get(reader).direction is d:
                ins.append(PortSpec(name=f"full{k}", coord=reader, domain="analog_15"))
                fixed[f"full{k}"] = 15
        assert len(fixed) == digits + self.spare
        for x in range(self.entry["outline"][0]):
            for z in range(self.entry["outline"][2]):
                c.set((x, -1, z), BlockState(block_type=BlockType.SOLID))
        for k in range(digits):
            for q in "AB":
                x, y, z = self.port[q]
                at = (x, y + 2 * (k + self.up_in), z)
                ins.append(PortSpec(name=f"{q}{k}", coord=at, domain="analog_15",
                                    drive_mode="auto" if c.get(at).block_type is BlockType.DUST else "strong"))
            x, y, z = self.port["S"]
            y += 2 * (k + self.up_out)
            c.set((x - 1, y - 1, z), BlockState(block_type=BlockType.SLAB_TOP))
            c.set((x - 1, y, z), BlockState(block_type=BlockType.COMP_CMP, direction=Direction.W))
            outs.append(PortSpec(name=f"S{k}", coord=(x - 1, y, z), domain="analog_15"))
        if held:
            assert c.get(self.held).block_type is BlockType.DUST
            ins.append(PortSpec(name="held", coord=self.held, domain="analog_15"))
            fixed["held"] = held
        return StaticRedstoneSimulator(c, ins, outs), fixed

    def wrong(self, digits: int, held: int, pairs: list[tuple[int, int]]) -> list[int]:
        """New numbers every 4 gt. How many sums are wrong, read in each of the 4 gt from the time on that the page
        gives (and 2 gt more for the comparator that reads)?"""
        (sim, fixed), seen = self.build(digits, held), []

        def levels(a: int, b: int) -> dict[str, int]:
            return fixed | {f"{q}{k}": v >> 4 * k & 15 for q, v in (("A", a), ("B", b)) for k in range(digits)}

        sim.settle(levels(0, 0))
        for a, b in [*pairs, *[(0, 0)] * 6]:
            for _ in range(4):
                sim.step(levels(a, b))
                seen.append(sum(v << 4 * int(q[1:]) for q, v in sim.outputs().items()))
        return [sum(seen[4 * i + lag] != a + b & (1 << 4 * digits) - 1 for i, (a, b) in enumerate(pairs))
                for lag in range(self.latency + 2, self.latency + 6)]


def numbers(digits: int, n: int, seed: int) -> list[tuple[int, int]]:
    """Random ones, and as many whose carry runs through many digits."""
    rng, top = random.Random(seed), (1 << 4 * digits) - 1
    out = []
    for i in range(n):
        a = rng.randint(0, top)
        out.append((a, rng.randint(0, top) if i % 2 else top - a + rng.randint(0, 1) & top))
    return out


@pytest.fixture(scope="module", params=[m["folder"] for m in MACHINES if "adder" in m["folder"]])
def adder(request):
    return Adder(request.param)


@pytest.mark.parametrize("digits, held", [(1, 0), (7, 0), (8, 14)])
def test_adder(adder, digits, held):
    assert adder.wrong(digits, held, numbers(digits, 200, digits)) == [0] * 4


@pytest.mark.parametrize("held", [0, 13, 15])
def test_eight_digits_need_exactly_14(adder, held):
    assert min(adder.wrong(8, held, numbers(8, 100, 1))) > 0


def test_the_finished_adder_is_a_stack_of_slices(adder):
    blocks = {**adder.one.circuit.blocks, **adder.one.foreign}
    assert len(blocks) == adder.entry["blocks"]
    assert [max(c[i] for c in blocks) + 1 for i in range(3)] == adder.entry["outline"]
    for k in range(8 + adder.spare):
        there = {(x - 2, y - 1 - 2 * k, z): b
                 for (x, y, z), b in {**adder.demo.circuit.blocks, **adder.demo.foreign}.items()}
        assert all(there.get(c) == b for c, b in blocks.items())
    # the sums that were stored with it: 2468ACE1 + 1B97531F
    x, y, z = adder.port["S"]
    assert sum(adder.demo.levels[x, y + 1 + 2 * (k + adder.up_out), z] << 4 * k for k in range(8)) == \
        0x2468ACE1 + 0x1B97531F
