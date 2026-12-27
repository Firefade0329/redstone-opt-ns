"""Check finished layouts against a task file and write them out like the results of a search run.

::

    python scripts/publish.py configs/benchmarks/half_adder.yaml OUT layout.json:"how it was found" ...

Every layout goes through the exhaustive check inside its stack and loses the blocks it does not need. Module, test
bench, layout and certificates land in ``OUT/designs``. All layouts are kept, also those that another one beats, and
designs that are there already stay unless ``--remove`` names them. Afterwards run ``scripts/catalog.py``.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.core.circuit import Circuit  # noqa: E402
from src.core.spec import CircuitSpec, PortSpec  # noqa: E402
from src.meta_agent.dsl import network_of  # noqa: E402
from src.meta_agent.orchestrator import stack_volume  # noqa: E402
from src.meta_agent.pareto_archive import Design, ParetoArchive  # noqa: E402
from src.meta_agent.task import NO_TILING, Task, part_count  # noqa: E402
from src.solver.anneal import Found  # noqa: E402


def load(path: str | Path) -> tuple[Found, tuple[int, int, int], dict[str, Any], str]:
    """A layout file of the solvers: circuit with ports, box and stacking in its metadata."""
    c = Circuit.from_json(Path(path).read_text(encoding="utf-8"))
    m: Mapping[str, Any] = c.metadata
    ports = [[PortSpec(**p) for p in m[k]] for k in ("inputs", "outputs")]
    tiling = m.get("tiling")
    if tiling is None:
        steps = m.get("translations") or []
        tiling = {"kind": "shift", "pitch": steps[0][0], "dy": steps[0][1], "dz": steps[0][2]} if steps else NO_TILING
    return Found(c, *ports), tuple(m.get("dims") or m["box"]), dict(tiling), m.get("found_by", "")


def merge(folder: Path, old: Sequence[Mapping[str, Any]], new: Sequence[Mapping[str, Any]], gone: Sequence[str]) -> None:
    """One summary for the designs that were there and the new ones."""
    names = {r["name"] for r in new} | set(gone)
    rows = [*(r for r in old if r["name"] not in names), *new]
    rows.sort(key=lambda r: (r["stack_volume"], r["max_latency_gt"]))
    (folder / "summary.json").write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")
    for n in gone:
        for p in (*folder.glob(f"{n}.*"), *folder.glob(f"{n}_testbench.*"), *folder.glob(f"{n}_x4.*")):
            p.unlink()


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Check layouts and write them out with files for the game and proofs.")
    ap.add_argument("spec")
    ap.add_argument("out", help="folder of the task; designs that are there already stay")
    ap.add_argument("layouts", nargs="*", metavar='FILE:"how it was found"')
    ap.add_argument("--remove", nargs="+", default=[], metavar="NAME", help="designs to take out")
    a = ap.parse_args(argv)
    spec, folder = CircuitSpec.from_yaml(a.spec), Path(a.out) / "designs"
    task, archive = Task.of(spec), ParetoArchive()
    for entry in a.layouts:
        path, _, how = entry.partition(":")
        f, dims, tiling, found_by = load(path)
        f.circuit.name = spec.name
        v = task.verify(f, dims, tiling)
        if not v.ok:
            print(f"{path}: refuted, {v.reason}")
            return 1
        f, v = task.tidy(f, dims, tiling, v)
        net = network_of(f.circuit, f.inputs, f.outputs)
        archive.members.append(Design(
            f, dims, tiling, {"stack_volume": stack_volume(f, dims, tiling), "max_latency_gt": v.latency_gt,
                              "component_count": part_count(f.circuit)},
            how or found_by or "unknown", v.settle_gt, json.dumps({"parts": net.parts, "outs": net.outs,
                                                                   "inputs": net.inputs, "outputs": net.outputs}),
            v.next_slice))
    summary = folder / "summary.json"
    old = json.loads(summary.read_text(encoding="utf-8")) if summary.exists() else []
    rows = archive.export(spec, folder)
    merge(folder, old, rows, a.remove)
    for r in rows:
        print(json.dumps(r))
    return 0 if all(r["z3"] == "proved" and r["search"] == "proved" for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
