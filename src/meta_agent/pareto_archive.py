"""Archive of verified designs that no other design beats in every respect.

Only layouts that passed the checkers belong here. Two layouts that differ by a turn, a reflection or a shift
are the same design (``lattice.symmetry``). Everything is stored as JSON after each change, so a run can be
stopped at any time and resumed.
"""
from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ..core.circuit import Circuit
from ..core.spec import CircuitSpec, PortSpec
from ..core.types import Coord
from ..export.litematic_io import export_litematic
from ..export.testbench import TestbenchError
from ..lattice.symmetry import canonical_key
from ..solver.anneal import Found
from ..verifier import write_certificate
from .strength import weakest_input, weakest_output
from .task import NO_TILING, Task

METRICS = ("stack_volume", "max_latency_gt", "component_count")
#: copies in the exported piece of a stack
ROW = 4


@dataclass
class Design:
    """A layout with its stacking, measured costs and the story of how it was found."""

    found: Found
    dims: Coord
    tiling: Mapping[str, Any]
    metrics: dict[str, int]
    #: "from scratch", "from sketch (<author>)" or "from start layout (<author>)", plus the steps taken
    provenance: str
    settle_gt: int = 0
    netlist: str = ""
    next_slice: Coord | None = None
    notes: dict[str, Any] = field(default_factory=dict)

    @property
    def key(self) -> str:
        """Equal for the same design in another orientation or with another stacking step of the same size."""
        form = canonical_key(self.found.circuit, [*self.found.inputs, *self.found.outputs],
                             "full" if self.tiling["kind"] == "none" else "mirror")
        t = self.tiling
        step = (t["kind"], t.get("pitch", 0), abs(t.get("dy", 0)), abs(t.get("dz", 0)))
        if t.get("axis") == "y":
            step += ("y", abs(t.get("dx", 0)))
        return hashlib.sha256(repr((form, step)).encode()).hexdigest()[:16]

    def to_json(self) -> dict[str, Any]:
        d = {k: v for k, v in asdict(self).items() if k != "found"}
        f = self.found
        return {**d, "circuit": json.loads(f.circuit.to_json()),
                "inputs": [p.model_dump(mode="json") for p in f.inputs],
                "outputs": [p.model_dump(mode="json") for p in f.outputs]}

    @classmethod
    def from_json(cls, d: Mapping[str, Any]) -> "Design":
        d = dict(d)
        ports = lambda k: [PortSpec(**p) for p in d.pop(k)]  # noqa: E731
        f = Found(Circuit.from_json(d.pop("circuit")), ports("inputs"), ports("outputs"))
        d["dims"] = tuple(d["dims"])
        d["next_slice"] = d["next_slice"] and tuple(d["next_slice"])
        return cls(f, **d)


class ParetoArchive:
    def __init__(self, metrics: Sequence[str] = METRICS, path: str | Path | None = None) -> None:
        self.metrics = tuple(metrics)
        self.path = Path(path) if path else None
        self.members: list[Design] = []
        if self.path and self.path.exists():
            data = json.loads(self.path.read_text(encoding="utf-8"))
            self.metrics = tuple(data["metrics"])
            self.members = [Design.from_json(d) for d in data["members"]]

    def __iter__(self) -> Iterator[Design]:
        return iter(self.members)

    def __len__(self) -> int:
        return len(self.members)

    def cost(self, d: Design) -> tuple[int, ...]:
        return tuple(d.metrics[m] for m in self.metrics)

    def covered(self, cost: Sequence[int]) -> bool:
        """Some member is at least as good in every metric."""
        return any(all(a <= b for a, b in zip(self.cost(m), cost)) for m in self.members)

    def add(self, d: Design) -> bool:
        """Insert ``d`` and drop what it dominates; False if it brings nothing new. Of two designs with equal
        costs the first one stays."""
        new = self.cost(d)
        if self.covered(new) or any(m.key == d.key for m in self.members):
            return False
        self.members = [m for m in self.members if not all(a <= b for a, b in zip(new, self.cost(m)))]
        self.members.append(d)
        self.members.sort(key=self.cost)
        self.save()
        return True

    def front(self, *metrics: str) -> list[Design]:
        """Members that stay non-dominated when only these metrics count."""
        at = lambda d: tuple(d.metrics[m] for m in metrics)  # noqa: E731
        out: list[Design] = []
        for d in sorted(self.members, key=lambda d: (at(d), self.cost(d))):
            if not any(all(a <= b for a, b in zip(at(o), at(d))) for o in out):
                out.append(d)
        return out

    def best(self, metric: str, **limits: int) -> Design | None:
        """Lowest ``metric`` among members whose other metrics respect ``limits``."""
        ok = [m for m in self.members if all(m.metrics[k] <= v for k, v in limits.items())]
        return min(ok, key=lambda m: m.metrics[metric], default=None)

    def save(self) -> None:
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            data = {"metrics": self.metrics, "members": [m.to_json() for m in self.members]}
            tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
            os.replace(tmp, self.path)

    def table(self) -> str:
        head = [m.removeprefix("max_") for m in self.metrics]
        rows = [[str(x) for x in self.cost(d)] + [stack_text(d.tiling), d.provenance] for d in self.members]
        return "\n".join("| " + " | ".join(r) + " |" for r in
                         [[*head, "stacking", "origin"], ["---"] * (len(head) + 2), *rows])

    def export(self, spec: CircuitSpec, directory: str | Path, timeout_s: float = 120.0,
               mc_version: str = "1.20.1") -> list[dict[str, Any]]:
        """For every member: module, test bench and a piece of the stack as ``.litematic``, layout as JSON, and
        certificates (Z3 where it succeeds, always the exhaustive search). Returns one summary per member."""
        d, task, out = Path(directory), Task.of(spec), []
        d.mkdir(parents=True, exist_ok=True)
        for m in self.members:
            f = m.found
            size = m.metrics
            name = f"{spec.name}_v{size['stack_volume']}_t{size['max_latency_gt']}_n{size['component_count']}"
            text = f"{spec.name}: " + ", ".join(f"{k} {v}" for k, v in m.metrics.items()) + f"; {m.provenance}"
            row: dict[str, Any] = {"name": name, **size, "stacking": stack_text(m.tiling), "provenance": m.provenance}
            how = dict(name=name, description=text, inputs=f.inputs, outputs=f.outputs, resting=task.idle,
                       mc_version=mc_version)
            export_litematic(f.circuit, d / f"{name}.litematic", **how)
            try:
                export_litematic(f.circuit, d / f"{name}_testbench.litematic", testbench=True, **how)
                row["testbench"] = True
            except TestbenchError as e:
                row["testbench"] = f"not possible: {e}"
            if m.tiling["kind"] != "none":
                row["stack_file"] = _export_row(task, m, d / f"{name}_x{ROW}.litematic", mc_version)
                if task.link and m.next_slice and (does := task.stack_does(f, m.next_slice)):
                    row["stack_does"] = does
            f.save(d / f"{name}.json", dims=m.dims, tiling=dict(m.tiling), metrics=m.metrics, provenance=m.provenance,
                   netlist=m.netlist, next_slice=m.next_slice)
            proof = task.prove(f, m.settle_gt, timeout_s)
            write_certificate(proof, f.circuit, f.inputs, f.outputs, d, f"{name}.z3")
            check = task.verify(f, m.dims, m.tiling)
            if check.result is not None:
                write_certificate(check.result, f.circuit, f.inputs, f.outputs, d, f"{name}.search",
                                  f"{spec.name}: {task.env(check.settle_gt).description}; outputs final "
                                  f"{check.settle_gt} gt after the last input change")
            row["z3"] = proof.status + (f" ({proof.reason})" if proof.reason else "")
            row["search"] = "proved" if check.ok else f"FAILED: {check.reason}"
            row["input_at_least"] = weakest_input(task, f)
            row["output_at_least"] = weakest_output(task, f)
            out.append(row)
        (d / "summary.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
        return out


def _export_row(task: Task, m: Design, path: Path, mc_version: str) -> str:
    """``ROW`` copies next to each other, with levers and lamps where they can be attached."""
    world, ins, outs = task.row(m.found, m.dims, m.tiling, m.next_slice, ROW)
    level = {f"{n}{k}": v for n, v in task.idle.items() for k in range(ROW)}
    idle = {p.name: level[p.name] for p in ins}
    how = dict(name=path.stem, description=f"{ROW} copies, {stack_text(m.tiling)}", inputs=ins, outputs=outs,
               resting=idle, mc_version=mc_version)
    shown = [(outs, "with levers and lamps")]
    if task.link:                                          # signals between copies need no lamp to try it by hand
        inner = {f"{task.link[0]}{i}" for i in range(ROW - 1)}
        shown.append(([p for p in outs if p.name not in inner], "with levers and lamps, none between the copies"))
    for lamps, text in shown:
        try:
            export_litematic(world, path, testbench=True, **{**how, "outputs": lamps})
            return text
        except TestbenchError as e:
            reason = e
    export_litematic(world, path, **how)
    return f"bare modules: {reason}"


def stack_text(t: Mapping[str, Any]) -> str:
    if t["kind"] == "none":
        return "free-standing"
    word = {"shift": "every", "mirror_x": "mirrored in x every", "mirror_z": "mirrored in z every",
            "turn": "turned by 180 degrees every"}[t["kind"]]
    if t.get("axis") == "y":
        word = f"tower, {word}"
    off = "".join(f", {t[k]:+d} {k[1]}" for k in ("dx", "dy", "dz") if t.get(k))
    return f"{word} {t['pitch']} block{'s' if t['pitch'] > 1 else ''}{off}"


__all__ = ["METRICS", "NO_TILING", "Design", "ParetoArchive", "stack_text"]
