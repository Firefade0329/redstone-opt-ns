"""Proof certificates: a JSON file plus the SMT-LIB2 formulas it rests on.

Every formula states "the property is violated", so any SMT solver that supports QF_BV can confirm
the proof by answering ``unsat``. ``recheck_certificate`` does this with a fresh Z3 instance.

What a re-check covers: the circuit file is unchanged, the formulas are unchanged and unsatisfiable.
What it cannot cover: that the formulas describe the circuit. For that, run the proof function again
and compare the hashes (the encoding is deterministic).
"""
from __future__ import annotations

import gzip
import hashlib
import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import z3
from pydantic import BaseModel, Field

from ..core.circuit import Circuit
from ..core.spec import PortSpec
from .explicit import CheckResult
from .z3_equiv import ProofResult


class Query(BaseModel):
    name: str
    file: str
    sha256: str                                    # of the uncompressed text
    expected: str = "unsat"


class Certificate(BaseModel):
    format: int = 1
    circuit_name: str
    circuit_sha256: str
    circuit: dict[str, Any]
    ports: dict[str, list[dict[str, Any]]]
    property: str
    method: str
    result: str                                    # proved | refuted | unknown
    reason: str = ""
    assumptions: list[str] = Field(default_factory=list)
    steps: list[dict[str, Any]] = Field(default_factory=list)
    stats: dict[str, Any] = Field(default_factory=dict)
    z3_version: str = ""
    wall_time_s: float = 0.0
    queries: list[Query] = Field(default_factory=list)


class RecheckReport(BaseModel):
    ok: bool
    problems: list[str] = Field(default_factory=list)
    checked: int = 0
    wall_time_s: float = 0.0


def circuit_hash(circuit: Circuit) -> str:
    """Depends on the blocks and their coordinates only, not on name or metadata."""
    blocks = json.loads(circuit.to_json())["blocks"]
    return hashlib.sha256(json.dumps(blocks, separators=(",", ":")).encode()).hexdigest()


def write_certificate(result: ProofResult | CheckResult, circuit: Circuit, inputs: Sequence[PortSpec],
                      outputs: Sequence[PortSpec], directory: str | Path, name: str | None = None,
                      prop: str = "") -> Path:
    """Save ``<name>.cert.json`` and ``<name>.<k>.smt2.gz``; returns the path of the JSON file."""
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    name = name or circuit.name
    cert = Certificate(
        circuit_name=circuit.name, circuit_sha256=circuit_hash(circuit), circuit=json.loads(circuit.to_json()),
        ports={k: [p.model_dump(mode="json", exclude_none=True) for p in v]
               for k, v in (("inputs", inputs), ("outputs", outputs))},
        property=prop, method="", result=result.status, reason=result.reason, wall_time_s=round(result.wall_time_s, 3))
    if isinstance(result, CheckResult):
        cert.method = "explicit-state search (all reachable states, all update orders)"
        cert.stats = {"states": result.states, "circuit_states": result.circuit_states, "transitions": result.edges,
                      "max_switch_offs_per_torch_in_61_gt": result.burnout}
    else:
        cert.property, cert.method = result.property, result.method
        cert.assumptions, cert.stats = result.assumptions, result.stats
        cert.z3_version = z3.get_version_string()
        cert.steps = [{"property": p.property, "method": p.method, "result": p.status, "reason": p.reason}
                      for p in result.parts]
        for k, (qname, text) in enumerate(result.queries):
            f = f"{name}.{k}.smt2.gz"
            (d / f).write_bytes(gzip.compress(text.encode(), mtime=0))
            cert.queries.append(Query(name=qname, file=f, sha256=hashlib.sha256(text.encode()).hexdigest()))
    path = d / f"{name}.cert.json"
    path.write_text(cert.model_dump_json(indent=2), encoding="utf-8")
    return path


def recheck_certificate(path: str | Path, circuit: Circuit | None = None, timeout_s: float = 600.0) -> RecheckReport:
    """Verify hashes and let a fresh solver decide every formula again."""
    t0 = time.perf_counter()
    path = Path(path)
    cert = Certificate.model_validate_json(path.read_text(encoding="utf-8"))
    problems, checked = [], 0
    if circuit_hash(Circuit.from_json(cert.circuit)) != cert.circuit_sha256:
        problems.append("the embedded circuit does not match its hash")
    if circuit is not None and circuit_hash(circuit) != cert.circuit_sha256:
        problems.append("the certificate belongs to a different circuit")
    if cert.result != "proved":
        problems.append(f"the certificate does not claim a proof (result: {cert.result})")
    if not cert.queries:
        problems.append("no formulas to check; repeat the exhaustive search instead")
    for q in cert.queries:
        f = path.parent / q.file
        if not f.exists():
            problems.append(f"{q.file} is missing")
            continue
        text = gzip.decompress(f.read_bytes()).decode()
        if hashlib.sha256(text.encode()).hexdigest() != q.sha256:
            problems.append(f"{q.file} was modified")
            continue
        s = z3.Solver(ctx=z3.Context())
        s.set("timeout", int(timeout_s * 1000))
        s.from_string(text)
        answer = str(s.check())
        checked += 1
        if answer != q.expected:
            problems.append(f"{q.file}: solver answers {answer}, expected {q.expected}")
    return RecheckReport(ok=not problems, problems=problems, checked=checked,
                         wall_time_s=round(time.perf_counter() - t0, 3))
