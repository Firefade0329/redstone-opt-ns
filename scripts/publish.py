"""Check finished layouts against a task file and write them out like the results of a search run.

::

    python scripts/publish.py configs/benchmarks/half_adder.yaml OUT layout.json:"how it was found" ...

Every layout goes through the exhaustive check inside its stack; module, test bench, layout and certificates
land in ``OUT/designs``. All layouts are kept, also those that another one beats.
"""
from __future__ import annotations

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


def main(argv: Sequence[str] | None = None) -> int:
    spec_file, out, *files = sys.argv[1:] if argv is None else argv
    spec = CircuitSpec.from_yaml(spec_file)
    task, archive = Task.of(spec), ParetoArchive()
    for entry in files:
        path, _, how = entry.partition(":")
        f, dims, tiling, found_by = load(path)
        f.circuit.name = spec.name
        v = task.verify(f, dims, tiling)
        if not v.ok:
            print(f"{path}: refuted, {v.reason}")
            return 1
        net = network_of(f.circuit, f.inputs, f.outputs)
        archive.members.append(Design(
            f, dims, tiling, {"stack_volume": stack_volume(f, dims, tiling), "max_latency_gt": v.latency_gt,
                              "component_count": part_count(f.circuit)},
            how or found_by or "unknown", v.settle_gt, json.dumps({"parts": net.parts, "outs": net.outs,
                                                                   "inputs": net.inputs, "outputs": net.outputs}),
            v.next_slice))
    rows = archive.export(spec, Path(out) / "designs")
    for r in rows:
        print(json.dumps(r))
    return 0 if all(r["z3"] == "proved" and r["search"] == "proved" for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
