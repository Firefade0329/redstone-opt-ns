"""Why is a synthesis task infeasible? Finds a minimal set of rules that cannot hold together and
says where in the box they clash.

The caller splits its model into *groups*, one per (rule, place), e.g. "dust connections at voxel
(0,2,2)" or "truth table row 3". ``diagnose`` drops groups until every remaining one is needed.
"""
from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import z3
from ortools.sat.python import cp_model

from ..core.spec import ConflictItem, UnsatDiagnosticReport
from ..core.types import Coord

#: sentence per rule; ``{where}`` is the voxel list, other fields come from ``ConstraintGroup.params``
RULE_TEXT: dict[str, str] = {
    "PLACEMENT_SUPPORT": "Parts at {where} need a block to stand on or hang from.",
    "PORT_FIXED": "Port {port} is pinned to {where}.",
    "TRUTH_TABLE_ROW": "The outputs must be right for inputs {row}.",
    "DUST_STRENGTH": "The dust level at {where} is its strongest source minus the distance (max 15 steps).",
    "DUST_REDIRECTION": "Dust at {where} is bent by its neighbours and no longer points at its target.",
    "DUST_REDIRECTION_CROSSTALK": "Dust at {where} connects to the neighbouring copy and mixes independent signals.",
    "POWER_CROSSTALK": "Blocks at {where} are powered by the neighbouring copy.",
    "LATTICE_COLLISION": "Voxels {where} fall on the same place modulo the stacking vectors.",
    "DUST_CUT": "The block above {where} cuts the diagonal dust connection.",
    "ONE_WAY_DUST": "Glass or a top slab at {where} lets the signal climb but not descend.",
    "COMPARATOR": "The comparator at {where} must output rear {mode} side.",
    "REPEATER_LOCK": "The repeater at {where} is locked while its side input is on.",
    "TORCH_INVERTS": "The torch at {where} is lit exactly when its host block is unpowered.",
    "TORCH_BURNOUT": "The torch at {where} would switch off 8 times within 60 gt.",
    "FIXED_POINT": "State {state} must hold itself while the inputs rest.",
    "WAVEFORM_ROBUSTNESS_CONFLICT": "A pulse of {width} gt must end in the same state as all other widths.",
    "RACE": "Parts at {where} may not depend on the order of updates within one gt.",
    "LATENCY_BOUND": "Outputs must be stable {limit} gt after an input change.",
    "VOLUME_BOUND": "The module may use at most {limit} voxels.",
    "BOX_LIMIT": "Nothing may be placed outside the box {box}.",
    "COMPONENT_BOUND": "At most {limit} redstone parts are allowed.",
}


@dataclass(frozen=True)
class ConstraintGroup:
    key: str
    rule: str
    voxels: tuple[Coord, ...] = ()
    params: Mapping[str, Any] = field(default_factory=dict)
    detail: str = ""                          # overrides the standard sentence

    def item(self) -> ConflictItem:
        where = ", ".join(str(tuple(v)).replace(" ", "") for v in self.voxels) or "the module"
        text = self.detail
        if not text:
            class _Fields(dict):
                def __missing__(self, k: str) -> str:
                    return f"<{k}>"
            text = RULE_TEXT.get(self.rule, "Constraint {rule} at {where}.").format_map(
                _Fields({**self.params, "where": where, "rule": self.rule}))
        return ConflictItem(rule=self.rule, voxels=list(self.voxels), detail=text)


#: ``build(active)`` returns a CP-SAT model holding exactly the listed groups (plus rules that are
#: never questioned), optionally with one enforcement literal per group
BuildFn = Callable[[frozenset[str]], "cp_model.CpModel | tuple[cp_model.CpModel, Mapping[str, Any]]"]


class _Stats:
    def __init__(self) -> None:
        self.t0 = time.perf_counter()
        self.solves = self.conflicts = self.branches = 0
        self.unsure = 0

    def dump(self) -> dict[str, float]:
        return {"wall_time_s": round(time.perf_counter() - self.t0, 3), "conflicts": self.conflicts,
                "branches": self.branches, "solves": self.solves, "groups_kept_without_proof": self.unsure}


def _shrink(core: list[str], infeasible: Callable[[frozenset[str]], tuple[bool | None, set[str] | None]],
            deadline: float, stats: _Stats) -> list[str]:
    """Deletion-based minimisation: leave a group out, keep it out if the rest still clashes."""
    i = 0
    while i < len(core):
        if time.perf_counter() > deadline:
            stats.unsure += len(core) - i
            break
        rest = frozenset(core[:i] + core[i + 1:])
        verdict, smaller = infeasible(rest)
        if verdict:
            core = [k for k in core if k in (smaller if smaller is not None else rest)]
            # groups before position i were shown to be necessary, so i stays valid
        else:
            stats.unsure += verdict is None
            i += 1
    return core


def diagnose(build: BuildFn, groups: Sequence[ConstraintGroup], task: str = "unnamed",
             lattice_volume: int | None = None, time_limit_s: float = 60.0,
             per_solve_s: float = 10.0) -> UnsatDiagnosticReport:
    """Minimal conflicting set of a CP-SAT model."""
    by_key = {g.key: g for g in groups}
    if len(by_key) != len(groups):
        raise ValueError("group keys must be unique")
    stats = _Stats()

    def infeasible(active: frozenset[str]) -> tuple[bool | None, set[str] | None]:
        built = build(active)
        model, lits = built if isinstance(built, tuple) else (built, {})
        if lits:
            model.clear_assumptions()
            model.add_assumptions([lits[k] for k in sorted(active) if k in lits])
        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = per_solve_s
        solver.parameters.num_workers = 1                     # cores are only reported by one worker
        status = solver.solve(model)
        stats.solves += 1
        stats.conflicts += solver.num_conflicts
        stats.branches += solver.num_branches
        if status == cp_model.INFEASIBLE:
            used = None
            if lits:
                hit = set(solver.sufficient_assumptions_for_infeasibility())
                names = {lits[k].index: k for k in active if k in lits}
                used = {names[i] for i in hit if i in names} | {k for k in active if k not in lits}
            return True, used
        return (False if status in (cp_model.OPTIMAL, cp_model.FEASIBLE) else None), None

    verdict, used = infeasible(frozenset(by_key))
    return _report(verdict, used, by_key, infeasible, stats, task, lattice_volume, time_limit_s)


def diagnose_z3(groups: Sequence[tuple[ConstraintGroup, Sequence[Any]]], hard: Sequence[Any] = (),
                task: str = "unnamed", lattice_volume: int | None = None, time_limit_s: float = 60.0,
                per_solve_s: float = 10.0) -> UnsatDiagnosticReport:
    """The same for Z3: ``groups`` pairs each group with its formulas, ``hard`` is never questioned."""
    by_key = {g.key: g for g, _ in groups}
    if len(by_key) != len(groups):
        raise ValueError("group keys must be unique")
    stats = _Stats()
    solver = z3.Solver()
    solver.set("timeout", int(per_solve_s * 1000))
    solver.add(*hard)
    lits = {g.key: z3.Bool(f"group!{g.key}") for g, _ in groups}
    names = {str(v): k for k, v in lits.items()}
    for g, formulas in groups:
        solver.add(z3.Implies(lits[g.key], z3.And(list(formulas))))

    def infeasible(active: frozenset[str]) -> tuple[bool | None, set[str] | None]:
        r = solver.check([lits[k] for k in sorted(active)])
        stats.solves += 1
        if r == z3.unsat:
            return True, {names[str(c)] for c in solver.unsat_core()}
        return (False if r == z3.sat else None), None

    verdict, used = infeasible(frozenset(by_key))
    return _report(verdict, used, by_key, infeasible, stats, task, lattice_volume, time_limit_s)


def _report(verdict: bool | None, used: set[str] | None, by_key: Mapping[str, ConstraintGroup],
            infeasible: Callable, stats: _Stats, task: str, volume: int | None, limit: float) -> UnsatDiagnosticReport:
    if not verdict:
        return UnsatDiagnosticReport(task=task, status="UNKNOWN" if verdict is None else "SAT",
                                     lattice_volume_tested=volume, solver_stats=stats.dump())
    core = [k for k in by_key if used is None or k in used]
    core = _shrink(core, infeasible, stats.t0 + limit, stats)
    return UnsatDiagnosticReport(task=task, status="UNSAT", lattice_volume_tested=volume,
                                 conflict_core_summary=[by_key[k].item() for k in core], solver_stats=stats.dump())


def explain(report: UnsatDiagnosticReport) -> str:
    """The report as text for people (or a language model)."""
    if report.status != "UNSAT":
        return f"{report.task}: {report.status}, nothing to explain."
    size = f" in {report.lattice_volume_tested} voxels" if report.lattice_volume_tested else ""
    unsure = report.solver_stats.get("groups_kept_without_proof", 0)
    lines = [f"{report.task}: impossible{size}. These {len(report.conflict_core_summary)} rules cannot hold together"
             + (f" (up to {int(unsure)} of them may be superfluous):" if unsure
                else "; dropping any one resolves the clash:")]
    return "\n".join(lines + [f"  - [{c.rule}] {c.detail}" for c in report.conflict_core_summary])
