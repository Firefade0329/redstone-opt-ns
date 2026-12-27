"""What goes into and comes out of the Rust searches (``rust/redstone_search``).

They work on whole behaviours: input waveforms with the levels expected at the end of each segment. The calls
themselves are in ``place_route``. Nothing they return counts as solved until ``src.verifier`` has checked it.
"""
from __future__ import annotations

import os
import shutil
import subprocess
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from ..core.circuit import Circuit
from ..core.spec import REPO_ROOT, PortSpec
from ..core.types import BlockState, BlockType, Coord, Direction

CRATE = REPO_ROOT / "rust" / "redstone_search"
BINARY = CRATE / "target" / "release" / "redstone_search"

@dataclass
class Segment:
    """Hold ``levels`` for ``gt`` game ticks; ``expect`` is checked at the end (missing = any)."""

    levels: Mapping[str, int]
    gt: int
    expect: Mapping[str, int] = field(default_factory=dict)


@dataclass
class Run:
    init: Mapping[str, int]
    segments: Sequence[Segment]
    settle_gt: int = 60


@dataclass
class InPort:
    name: str
    cells: Sequence[Coord] | None = None
    analog: bool = False
    #: may also be a solid block that dust ("weak") or a repeater ("strong") from outside points at (exact placement
    #: only)
    on_blocks: Literal["", "weak", "strong"] = ""
    #: the wire at the port may carry other signals as well (exact placement only; the others are checked afterwards)
    mixed: bool = False


@dataclass
class OutPort:
    name: str
    mode: str = "bool"                 # bool | level | toggle
    cells: Sequence[Coord] | None = None
    dust_only: bool = False
    analog: bool = False


@dataclass
class Found:
    circuit: Circuit
    inputs: list[PortSpec]
    outputs: list[PortSpec]
    cost: float = 0.0
    latency_gt: int = 0
    stats: dict[str, Any] = field(default_factory=dict)

    def save(self, path: str | Path, **meta: Any) -> Path:
        c = self.circuit.model_copy()
        c.metadata = {**c.metadata, **meta, "inputs": [p.model_dump(mode="json") for p in self.inputs],
                      "outputs": [p.model_dump(mode="json") for p in self.outputs]}
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(c.to_json(), encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: str | Path) -> "Found":
        c = Circuit.from_json(Path(path).read_text(encoding="utf-8"))
        return cls(c, [PortSpec(**p) for p in c.metadata["inputs"]], [PortSpec(**p) for p in c.metadata["outputs"]])


def _cells(cells: Iterable[Coord] | None) -> list[list[int]] | None:
    return None if cells is None else [list(c) for c in cells]


def _raw(c: Coord, b: BlockState) -> list[Any]:
    return [*c, b.block_type.name, b.direction.value, b.delay]


def binary() -> Path:
    """Path of the compiled program; builds it on first use."""
    override = os.environ.get("REDSTONE_SEARCH_BIN")
    if override:
        return Path(override)
    if not BINARY.exists():
        if shutil.which("cargo") is None:
            raise RuntimeError("the search needs a Rust toolchain (cargo) to build rust/redstone_search")
        subprocess.run(["cargo", "build", "--release"], cwd=CRATE, check=True)
    return BINARY


def _parse(o: Mapping[str, Any], wanted: Iterable[InPort | OutPort], name: str) -> Found:
    blocks = {(x, y, z): BlockState(block_type=BlockType[t], direction=Direction(d), delay=n)
              for x, y, z, t, d, n, _ in o["blocks"]}
    analog = {p.name: p.analog for p in wanted}

    def ports(m: Mapping[str, list[int]]) -> list[PortSpec]:
        return [PortSpec(name=k, coord=tuple(v), domain="analog_15" if analog[k] else "binary_15")
                for k, v in m.items()]

    return Found(Circuit(name=name, blocks=blocks), ports(o["inputs"]), ports(o["outputs"]), o["cost"],
                 o["latency_gt"], {k: o[k] for k in ("seconds", "evaluations", "thread", "round")})
