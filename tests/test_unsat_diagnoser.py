import json

import z3
from ortools.sat.python import cp_model

from src.core.spec import UnsatDiagnosticReport
from src.verifier.unsat_diagnoser import ConstraintGroup, diagnose, diagnose_z3, explain

BOX = 4
GROUPS = [
    ConstraintGroup("port_a", "PORT_FIXED", ((0, 0, 0),), {"port": "A"}),
    ConstraintGroup("port_y", "PORT_FIXED", ((3, 0, 0),), {"port": "Y"}),
    ConstraintGroup("connected", "DUST_STRENGTH", tuple((x, 0, 0) for x in range(BOX))),
    ConstraintGroup("support", "PLACEMENT_SUPPORT", ((1, 0, 0),)),
    ConstraintGroup("small", "VOLUME_BOUND", (), {"limit": 3}),
    ConstraintGroup("free", "LATENCY_BOUND", (), {"limit": 8}),
]


def wire_model(active, literals=False, limit=3):
    """A dust line of 4 cells between two fixed ports cannot fit into 3 voxels."""
    m = cp_model.CpModel()
    used = [m.new_bool_var(f"u{x}") for x in range(BOX)]
    late = m.new_int_var(0, 20, "latency")
    rules = {"port_a": [used[0] >= 1], "port_y": [used[3] >= 1],
             "connected": [used[x] + 1 >= used[a] + used[b] for a in range(BOX) for b in range(BOX)
                           for x in range(a + 1, b)],
             "support": [used[1] <= 1], "small": [sum(used) <= limit], "free": [late <= 8]}
    lits = {}
    for g in active:
        if literals:
            lits[g] = m.new_bool_var(g)
        for c in rules[g]:
            ct = m.add(c)
            if literals:
                ct.only_enforce_if(lits[g])
    return (m, lits) if literals else m


NEEDED = ["PORT_FIXED", "PORT_FIXED", "DUST_STRENGTH", "VOLUME_BOUND"]


def test_minimal_core_from_cp_sat():
    for literals in (False, True):
        r = diagnose(lambda active: wire_model(active, literals), GROUPS, "wire", 3)
        assert r.status == "UNSAT" and [c.rule for c in r.conflict_core_summary] == NEEDED
        assert r.lattice_volume_tested == 3 and r.solver_stats["groups_kept_without_proof"] == 0
    text = explain(r)
    assert "Port A is pinned to (0,0,0)" in text and "at most 3 voxels" in text
    data = json.loads(r.model_dump_json())
    assert set(data) == {"task", "status", "lattice_volume_tested", "conflict_core_summary", "solver_stats"}
    assert UnsatDiagnosticReport(**data) == r


def test_feasible_model_is_reported_as_such():
    r = diagnose(lambda active: wire_model(active, limit=4), GROUPS, "wire")
    assert r.status == "SAT" and not r.conflict_core_summary


def test_every_core_member_is_needed():
    r = diagnose(wire_model, GROUPS, "wire")
    core = {g.key for g in GROUPS if g.item() in r.conflict_core_summary}
    for k in core:
        assert cp_model.CpSolver().solve(wire_model(core - {k})) == cp_model.OPTIMAL


def test_z3_backend_and_custom_detail():
    x, y = z3.Ints("x y")
    groups = [(ConstraintGroup("a", "LATTICE_COLLISION", ((0, 0, 0), (2, 0, 0))), [x == y]),
              (ConstraintGroup("b", "RACE", ((1, 1, 1),)), [x < 5]),
              (ConstraintGroup("c", "HOUSE_RULE", detail="x must lie above y"), [x > y])]
    r = diagnose_z3(groups, [y > 0], "tiny")
    assert [c.rule for c in r.conflict_core_summary] == ["LATTICE_COLLISION", "HOUSE_RULE"]
    assert r.conflict_core_summary[1].detail == "x must lie above y"
    assert "(0,0,0), (2,0,0)" in r.conflict_core_summary[0].detail
    assert diagnose_z3(groups[:2]).status == "SAT"


def test_time_limit_is_not_hidden():
    r = diagnose(wire_model, GROUPS, "wire", time_limit_s=0.0)
    assert r.status == "UNSAT" and r.solver_stats["groups_kept_without_proof"] > 0
    assert "may be superfluous" in explain(r)
