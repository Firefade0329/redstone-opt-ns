"""Every design in ``results`` still does what its summary says, and its files hold that very design."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.core.circuit import Circuit
from src.core.spec import CircuitSpec
from src.export.litematic_io import import_litematic
from src.meta_agent.strength import weakest_input, weakest_output
from src.meta_agent.task import Task, part_count, stack_volume
from src.solver.anneal import Found
from src.solver.lns import ports_from_metadata

ROOT = Path(__file__).resolve().parents[1]
DESIGNS = [(p.parent, row) for p in sorted((ROOT / "results").glob("phase*/*/designs/summary.json"))
           for row in json.loads(p.read_text(encoding="utf-8"))]


def shape(c: Circuit) -> set:
    low = [min(v[i] for v in c.blocks) for i in range(3)]
    return {(*(a - b for a, b in zip(v, low)), s) for v, s in c.blocks.items()}


@pytest.mark.parametrize("folder, row", DESIGNS, ids=lambda x: x["name"] if isinstance(x, dict) else "")
def test_published_design(folder: Path, row: dict):
    task = Task.of(CircuitSpec.from_yaml(ROOT / f"configs/benchmarks/{folder.parent.name}.yaml"))
    c = Circuit.from_json((folder / f"{row['name']}.json").read_text(encoding="utf-8"))
    f, dims, tiling = Found(c, *ports_from_metadata(c)), tuple(c.metadata["dims"]), c.metadata["tiling"]
    v = task.verify(f, dims, tiling)
    assert v.ok, v.reason
    assert (stack_volume(f, dims, tiling), v.latency_gt, part_count(c)) == \
        (row["stack_volume"], row["max_latency_gt"], row["component_count"])
    assert (weakest_input(task, f), weakest_output(task, f)) == (row["input_at_least"], row["output_at_least"])
    assert row["z3"] == row["search"] == "proved"
    assert (folder / f"{row['name']}.z3.cert.json").exists()
    assert shape(import_litematic(folder / f"{row['name']}.litematic")) == shape(c)
