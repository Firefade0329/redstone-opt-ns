"""Phase 4: sketches, bounds and cuts, the archive, and the whole propose-search-check loop.

The end-to-end tests start from an empty box. Nothing here hands the search a finished circuit; stored circuits
serve only to test the archive and to show that no cut excludes a circuit that is known to work.
"""
from __future__ import annotations

import json
import time
from dataclasses import replace
from itertools import product
from pathlib import Path

import pytest

from src.core import BlockState, BlockType, Circuit, PortSpec
from src.core.spec import CircuitSpec
from src.export.litematic_io import import_litematic
from src.lattice.symmetry import Transform
from src.meta_agent import dsl
from src.meta_agent import orchestrator as orc
from src.meta_agent import prompts
from src.meta_agent.pareto_archive import METRICS, Design, ParetoArchive
from src.meta_agent.task import IntegratorTask, LatchTask, PulseTask, Task, TruthTask, part_count, stack_volume
from src.physics.rules import PlacementError
from src.physics.simulator import StaticRedstoneSimulator
from src.solver import cutting_planes as cp
from src.solver.anneal import Found, InPort, OutPort, Run, Segment
from src.solver.cpsat_lattice import periodic
from src.solver.cpsat_layout import embed
from src.solver.cpsat_physics import Problem, SteadyCase, check_steady
from src.solver.lns import ports_from_metadata
from src.verifier import recheck_certificate

ROOT = Path(__file__).parents[1]
TASKS = ROOT / "configs" / "benchmarks"
ON = 15


def spec(name: str) -> CircuitSpec:
    return CircuitSpec.from_yaml(TASKS / f"{name}.yaml")


def stored_tff() -> Found:
    """Found by the netlist search and the placer in Phase 3."""
    c = Circuit.from_json((ROOT / "tests" / "data" / "tff_3wide.json").read_text())
    return Found(c, *ports_from_metadata(c))


STACK3 = {"kind": "shift", "pitch": 3, "dy": 0, "dz": 0}


# ------------------------------------------------------------------------------------------------
# task files
# ------------------------------------------------------------------------------------------------
KINDS = {"half_adder": TruthTask, "half_adder_dual_rail": TruthTask, "xor": TruthTask, "full_adder_slice": TruthTask,
         "t_flip_flop": PulseTask, "ab_t_flip_flop": PulseTask, "ripple_counter_slice": PulseTask,
         "mod4_counter": PulseTask,
         "hex_memory": LatchTask, "analog_updown_integrator": IntegratorTask}


def test_every_task_file_is_covered():
    assert {p.stem for p in TASKS.glob("*.yaml")} == set(KINDS)


@pytest.mark.parametrize("name", KINDS)
def test_task_files(name, tmp_path):
    s = spec(name)
    s.to_yaml(tmp_path / "copy.yaml")
    assert CircuitSpec.from_yaml(tmp_path / "copy.yaml") == s
    task = Task.of(s)
    assert type(task) is KINDS[name]
    runs = task.runs()
    assert any(seg.expect for r in runs for seg in r.segments)
    assert all(set(seg.levels) == set(task.ins) for r in runs for seg in r.segments)
    assert s.name in prompts.task_text(task) and task.bounds()


def test_rails_that_never_agree():
    """Input vectors that the table leaves out never occur, in the exhaustive check and in the proof. Asked for
    all sixteen vectors the same circuit fails."""
    f = Found.load(ROOT / "results/phase2/half_adder_dual_rail/designs/half_adder_dual_rail_v18_t2_n3.json")
    s, dims = spec("half_adder_dual_rail"), tuple(f.circuit.metadata["dims"])
    task = Task.of(s)
    v = task.verify(f, dims)
    assert v.ok and v.latency_gt == 2
    assert task.prove(f, v.settle_gt).ok
    rows = [s.truth_table[0].model_copy(update={
        "inputs": dict(zip(task.ins, x)), "outputs": {"S": x[0] ^ x[1], "C": x[0] & x[1]}})
        for x in product((0, ON), repeat=4)]
    every = Task.of(s.model_copy(update={"truth_table": rows}))
    assert not every.verify(f, dims).ok
    assert not every.prove(f, v.settle_gt).ok


def test_failed_rehearsal_is_a_counterexample():
    """A circuit that already fails the plain stimuli is not searched state by state."""
    f, task = stored_tff(), Task.of(spec("t_flip_flop"))
    torch = next(v for v, b in f.circuit.blocks.items() if b.block_type is BlockType.TORCH)
    broken = replace(f, circuit=Circuit(blocks={v: b for v, b in f.circuit.blocks.items() if v != torch}))
    v = task.verify(broken, (3, 4, 6), STACK3)
    assert not v.ok and v.result.states == 0
    net = dsl.network_of(f.circuit, f.inputs, f.outputs)
    assert dsl.behaves(net, [v.counterexample], task.modes)


def test_narrow_stacks_have_no_room_for_locks():
    """The rule that spares the search hopeless boxes agrees with exact placement."""
    net, two = dsl.parse(TFF_SKETCH).netlist(), {**STACK3, "pitch": 2}
    assert orc.width_allows(net, STACK3) and not orc.width_allows(net, two)
    ins, outs = [InPort("CLK", None)], [OutPort("Q", "toggle", None)]
    assert embed(net, (2, 3, 5), ins, outs, two, time_limit=60).status == "INFEASIBLE"
    free = dsl.parse("sketch s\nin A\nout Q\nx = not(A)\ny = not(x)\nQ = y").netlist()
    assert all(orc.width_allows(free, {**STACK3, "pitch": p}) for p in (1, 2, 3))
    side = dsl.parse("sketch s\nin A B\nout Q\nx = (A) - (B)\nQ = x").netlist()
    assert [orc.width_allows(side, {**STACK3, "pitch": p}) for p in (1, 2, 3)] == [False, True, True]


def test_mirrored_copies_in_a_second_row():
    """Flip-flops four blocks wide, every other one mirrored behind its neighbours: two blocks of the stack each."""
    f = Found.load(ROOT / "results/phase3/ab_t_flip_flop/designs/ab_t_flip_flop_v36_t10_n5.json")
    task, box, rows = Task.of(spec("ab_t_flip_flop")), (4, 3, 3), {"kind": "mirror_z", "pitch": 2, "dy": 0, "dz": 3}
    assert (box, rows) in orc.geometries(task) and orc.volume(box, rows) == stack_volume(f, box, rows) == 36
    v = task.verify(f, box, rows)
    assert v.ok, v.reason
    with pytest.raises(PlacementError):
        task.verify(f, box, {**rows, "pitch": 1})
    # the inner z face is hidden, the top is not
    cells = task.port_cells(box, rows, True)
    assert (0, 1, 0) in cells and (0, 2, 2) in cells and (0, 1, 2) not in cells
    assert all(p.coord in cells for p in (*f.inputs, *f.outputs))
    assert orc.resized(rows, box, (4, 3, 2)) == {**rows, "dz": 2}
    assert orc.resized(rows, box, (2, 3, 3)) == {**rows, "pitch": 1}
    assert orc.resized(STACK3, (3, 4, 6), (2, 4, 6)) == {**STACK3, "pitch": 2}


@pytest.mark.parametrize("path", sorted((ROOT / "results").glob("phase3/*t_flip_flop/designs/*_v*[0-9].json")),
                         ids=lambda p: p.stem)
def test_copies_in_a_row_keep_to_themselves(path):
    f = Found.load(path)
    m = f.circuit.metadata
    world, ins, outs = Task.of(spec("t_flip_flop")).row(f, tuple(m["dims"]), m["tiling"], n=4)
    assert [p.name for p in (*ins, *outs)] == [f"{q}{k}" for q in ("CLK", "Q") for k in range(4)]
    sim, idle = StaticRedstoneSimulator(world, ins, outs), {f"CLK{k}": 0 for k in range(4)}
    for _ in range(40):
        shot = sim.step(idle)
    for k in (2, 0, 3, 1, 2):
        before = dict(shot.outputs)
        for t in range(40):
            shot = sim.step({**idle, f"CLK{k}": ON * (t < 6)})
        assert [q for q in before if (before[q] > 0) != (shot.outputs[q] > 0)] == [f"Q{k}"]


# ------------------------------------------------------------------------------------------------
# sketches
# ------------------------------------------------------------------------------------------------
TFF_SKETCH = """\
sketch t_flip_flop
in CLK
out Q
hold = repeater1(inv) locked by gate    # keeps its output while the gate is on
inv = not(hold)
gate = repeater1(late | CLK)
late = not(slow)
slow = repeater1(CLK)
Q = hold
"""


def test_complete_sketch_behaves():
    task = Task.of(spec("t_flip_flop"))
    s = dsl.parse(TFF_SKETCH)
    assert s.complete and dsl.behaves(s.netlist(), task.runs(), task.modes)
    broken = dsl.parse(TFF_SKETCH.replace("late | CLK", "late"))
    assert not dsl.behaves(broken.netlist(), task.runs(), task.modes)


@pytest.mark.parametrize("text", [
    TFF_SKETCH,
    TFF_SKETCH.replace("not(slow)", "HOLE(slow | HOLE)").replace("repeater1(CLK)", "repeater?(CLK~)") + "free 2\n",
    "sketch g\nin A B\nout S C\np = (A-1 | 3) - (B)\nq = (A) if >= (HOLE)\nr = HOLE\nS = p | r~\nbox 3 4 6\n"
    "stack mirror_z 2 0 -1\nport A at z0 (1,2,3)\nlink C -> A\nfix (0,0,0) REPEATER E 2\nfix (1,0,0) SOLID\n"])
def test_sketch_round_trip(text):
    s = dsl.parse(text)
    again = dsl.parse(str(s))
    assert again == s and str(again) == str(s)


@pytest.mark.parametrize("text, line, why", [
    ("in A\nout Q\np = nott(A)\nQ = p", 3, "expected not"),
    ("in A\nout Q\n\nQ = z", 4, "z is not defined"),
    ("in A\nout Q\nt = not(A)\np = repeater1(A) locked by t\nQ = p", 4, "cannot lock"),
    ("in A\nout Q\np = (A) - (A | )\nQ = p", 3, "empty term"),
    ("in A\nin A", 2, "repeated port name"),
    ("in A\nout Q\nQ = A\nport A at z9", 4, "neither a face"),
    ("in A\nout Q\nQ = A\nbox 3 4", 4, "malformed"),
    ("in A\nout Q\np = not(Q)\nQ = p", 3, "is an output"),
])
def test_sketch_errors_name_the_line(text, line, why):
    with pytest.raises(dsl.SketchError, match=why) as e:
        dsl.parse(text)
    assert e.value.line == line


def test_holes_are_filled_and_the_rest_is_kept():
    task = Task.of(spec("t_flip_flop"))
    text = TFF_SKETCH.replace("not(slow)", "HOLE").replace("repeater1(late | CLK)", "repeater1(CLK | HOLE)")
    nets = dsl.fill(dsl.parse(text), task.runs(), task.modes, seconds=10, threads=2, seed=1, want=20)
    assert nets
    for n in nets[:10]:
        assert dsl.behaves(n, task.runs(seed=5), task.modes)
        kinds = [p[0] for p in n.parts]
        assert "TORCH" in kinds and "REPEATER" in kinds     # hold and inv are given


# ------------------------------------------------------------------------------------------------
# bounds and cuts
# ------------------------------------------------------------------------------------------------
def table(fn, outs, *names, rt=3) -> Problem:
    free = lambda n: PortSpec(name=n, coord=(0, 0, 0), allowed_blocks=[BlockType.DUST])  # noqa: E731
    rows = [SteadyCase(dict(zip(names, v)), {q: ON * bool(x) for q, x in zip(outs, fn(*(a > 0 for a in v)))}, rt)
            for v in product((0, ON), repeat=len(names))]
    return Problem([free(n) for n in names], [free(q) for q in outs], rows)


XOR = table(lambda a, b: [a != b], "S", "A", "B")
AND = table(lambda a, b: [a and b], "C", "A", "B")
HALF = table(lambda a, b: [a != b, a and b], "SC", "A", "B")


@pytest.mark.parametrize("problem, rt, torches", [
    (table(lambda a, b: [a or b], "Q", "A", "B"), 0, 0), (table(lambda a: [not a], "Q", "A"), 1, 1),
    (XOR, 1, 3), (AND, 2, 3), (HALF, 2, 4)])
def test_bounds(problem, rt, torches):
    assert cp.latency_lower_bound(problem.steady)[0] == rt
    assert cp.min_torches(problem.steady) == torches


def test_impossible_latency_is_refused_at_once():
    r = cp.solve_with_cuts(table(lambda a, b: [a and b], "C", "A", "B", rt=1), (6, 6, 6), time_limit=60)
    assert r.status == "INFEASIBLE" and r.stats["wall_s"] < 1


@pytest.mark.parametrize("name", ["xor_2wide_2x4x4", "half_adder_2wide_2x4x6", "half_adder_2wide_2x5x5"])
def test_no_cut_excludes_a_known_circuit(name):
    c = Circuit.from_json((ROOT / "results" / "phase2" / f"{name}.json").read_text())
    ins, outs = ports_from_metadata(c)
    p = replace(XOR if "xor" in name else HALF, inputs=ins, outputs=outs)
    box = tuple(b + 1 for b in c.bounding_box()[1])
    lattice = periodic(box, (2, 0, 0))
    assert not check_steady(c, ins, outs, p.steady, tiling=lattice)
    assert cp.cuts_off(c, p, box, lattice) == []
    torches = [v for v, b in c.blocks.items() if b.block_type is BlockType.TORCH]
    if "xor" in name and len(torches) == 3:                 # and they do bite: two torches are too few
        fewer = Circuit(name="cut", blocks={v: b for v, b in c.blocks.items() if v != torches[0]})
        assert "torch_count" in cp.cuts_off(fewer, p, box, lattice, random_sets=0)


def test_reach_cut_rejects_a_severed_wire():
    p = table(lambda a: [a], "Q", "A")
    p.inputs = [p.inputs[0].model_copy(update={"coord": (0, 1, 0)})]
    p.outputs = [p.outputs[0].model_copy(update={"coord": (3, 1, 0)})]
    row = {(x, y, 0): t for x in range(4) for y, t in ((0, "SOLID"), (1, "DUST"))}
    assert cp.cuts_off(circuit(row), p, (4, 2, 1)) == []
    assert "reach" in cp.cuts_off(circuit({c: t for c, t in row.items() if c != (2, 1, 0)}), p, (4, 2, 1))


def test_cut_loop_finds_a_circuit_and_proves_a_limit():
    p = table(lambda a, b: [not (a or b)], "Q", "A", "B")
    solve = lambda box: cp.solve_with_cuts(p, box, time_limit=60, workers=2, port_choices={  # noqa: E731
        n: [c for c in product(*map(range, box)) if c[1] > 0] for n in "ABQ"})
    r = solve((3, 2, 3))
    assert r.ok and not check_steady(r.best.circuit, r.best.inputs, r.best.outputs, p.steady)
    assert solve((1, 2, 2)).status == "INFEASIBLE"


# ------------------------------------------------------------------------------------------------
# archive
# ------------------------------------------------------------------------------------------------
def circuit(cells) -> Circuit:
    """Blocks without direction, by name."""
    return Circuit.from_json(json.dumps({"name": "test", "blocks": [[*c, t, "U", 1, 0] for c, t in cells.items()],
                                         "metadata": {}}))


def design(f: Found, *cost: int, tiling=None, dims=(3, 4, 6)) -> Design:
    return Design(f, dims, tiling or {"kind": "none"}, dict(zip(METRICS, cost)), "from scratch")


def variant(k: int) -> Found:
    """Different circuits that need not do anything."""
    blocks = {(x, 0, 0): "SOLID" for x in range(k + 1)} | {(0, 1, 0): "DUST"}
    return Found(circuit(blocks), [PortSpec(name="A", coord=(0, 1, 0))], [PortSpec(name="Q", coord=(0, 1, 0))])


def test_archive_keeps_exactly_the_front(tmp_path):
    a = ParetoArchive(path=tmp_path / "archive.json")
    costs = [(60, 10, 5), (72, 8, 5), (60, 10, 6), (80, 8, 5), (50, 12, 5), (60, 8, 5), (90, 12, 3)]
    assert [a.add(design(variant(i), *c)) for i, c in enumerate(costs)] == [True, True, False, False, True, True, True]
    assert [a.cost(d) for d in a] == [(50, 12, 5), (60, 8, 5), (90, 12, 3)]
    assert [a.cost(d) for d in a.front("stack_volume", "max_latency_gt")] == [(50, 12, 5), (60, 8, 5)]
    assert a.best("stack_volume", max_latency_gt=10).metrics["stack_volume"] == 60
    assert a.best("stack_volume", max_latency_gt=6) is None
    again = ParetoArchive(path=tmp_path / "archive.json")
    assert [d.key for d in again] == [d.key for d in a] and again.table() == a.table()


def test_reflected_design_is_the_same_design():
    f = stored_tff()
    t = Transform(mirror_x=True, shift=(2, 0, 0))
    g = Found(t.circuit(f.circuit), t.ports(f.inputs), t.ports(f.outputs))
    a = ParetoArchive()
    assert a.add(design(f, 72, 10, 5, tiling=STACK3))
    assert design(g, 71, 10, 5, tiling=STACK3).key == next(iter(a)).key
    assert not a.add(design(g, 71, 10, 5, tiling=STACK3))


def test_export_writes_schematics_and_certificates(tmp_path):
    s, f = spec("t_flip_flop"), stored_tff()
    task = Task.of(s)
    v = task.verify(f, (3, 4, 6), STACK3)
    assert v.ok
    a = ParetoArchive()
    costs = dict(zip(METRICS, (stack_volume(f, (3, 4, 6), STACK3), v.latency_gt, part_count(f.circuit))))
    a.add(Design(f, (3, 4, 6), STACK3, costs, "from start layout (test)", v.settle_gt))
    (row,) = a.export(s, tmp_path)
    assert row["z3"] == row["search"] == "proved" and row["stack_volume"] == 72
    assert import_litematic(tmp_path / f"{row['name']}.litematic").block_count() == f.circuit.block_count()
    assert len(list(tmp_path.glob("*.cert.json"))) == 2
    (certificate,) = tmp_path.glob("*.z3.cert.json")
    assert recheck_certificate(certificate).ok
    assert Found.load(tmp_path / f"{row['name']}.json").circuit.blocks == f.circuit.blocks


# ------------------------------------------------------------------------------------------------
# checking and learning
# ------------------------------------------------------------------------------------------------
def test_refuted_layout_becomes_a_stimulus():
    """Remove one part of the flip-flop: the checker must return an input sequence that shows the damage."""
    f = stored_tff()
    task = Task.of(spec("t_flip_flop"))
    part = next(c for c, b in f.circuit.blocks.items() if b.block_type is BlockType.REPEATER)
    cut = Circuit(name="cut", blocks={c: b for c, b in f.circuit.blocks.items() if c != part})
    v = task.verify(replace(f, circuit=cut), (3, 4, 6), STACK3)
    assert not v.ok and v.counterexample is not None
    assert any(s.expect for s in v.counterexample.segments)
    assert dsl.behaves(dsl.parse(TFF_SKETCH).netlist(), [v.counterexample], task.modes)   # a right network passes it


def test_impossible_box_covers_smaller_ones():
    t2, t3 = ({"kind": "shift", "pitch": p, "dy": 0, "dz": 0} for p in (2, 3))
    x = orc.Impossible((2, 3, 5), t2, 6, ["TRUTH_TABLE_ROW", "LATTICE_ISOLATION"], "")
    assert x.covers((2, 2, 5), t2, 6) and x.covers((2, 3, 4), t2, 4)
    assert not x.covers((2, 3, 4), t3, 6) and not x.covers((2, 3, 4), t2, 8) and not x.covers((2, 4, 4), t2, 6)
    assert replace(x, rules=["TRUTH_TABLE_ROW"]).covers((2, 3, 4), t3, 6)
    ports = replace(x, rules=["PORT_FIXED"])
    assert ports.covers((2, 2, 5), t3, 6) and not ports.covers((2, 3, 4), t2, 6)


def test_exact_search_reports_the_conflict(tmp_path):
    o = orc.Orchestrator(spec("xor"), tmp_path, log=lambda line: None)
    r = o.step(orc.Proposal("exact", box=(2, 2, 3), tiling={"kind": "shift", "pitch": 2, "dy": 0, "dz": 0}, seconds=60))
    assert "proven impossible" in r["text"] and r["report"]["status"] == "UNSAT"
    assert o.impossible[0].covers((2, 2, 3), {"kind": "shift", "pitch": 2, "dy": 0, "dz": 0}, 6)
    assert "Proven impossible" in prompts.round_prompt(o.view(10, 10))


def comfortable(name: str, **box) -> CircuitSpec:
    s = spec(name)
    return s.model_copy(update={"lattice": s.lattice.model_copy(update={
        "type": "none", "basis": [], "carry_links": [], "bounding_hint": box})})


def fence(sketch: str = "", **reply) -> str:
    return f"```json\n{json.dumps(reply)}\n```" + (f"\n```sketch\n{sketch}```" if sketch else "")


def test_model_answers_are_read_strictly(tmp_path):
    view = orc.Orchestrator(spec("t_flip_flop"), tmp_path, log=lambda line: None).view(60, 60)
    text = "I would try this.\n" + fence(TFF_SKETCH, action="place", box=[3, 4, 6], tiling=STACK3)
    p = orc.parse_reply(text, view, "m")
    assert (p.action, p.box, p.author, p.tiling) == ("place", (3, 4, 6), "m", STACK3)
    for text, why in [("place it", "no ```json"), (fence(action="rm -rf"), "action must be"),
                      (fence(action="place", box=[3, 4, 6]), "no network is known"),
                      (fence(action="place", code="import os"), "unknown keys"),
                      (fence(action="netlists", parts=99), "from 1 to 16"),
                      (fence(TFF_SKETCH.replace("CLK", "T"), action="netlists"), "must have inputs"),
                      (fence(TFF_SKETCH + "Q = inv\n", action="netlists"), "line 10: Q is defined twice"),
                      (fence(action="squeeze", design=0), "archive is empty")]:
        with pytest.raises(ValueError, match=why):
            orc.parse_reply(text, view)


def test_loop_with_a_scripted_model(tmp_path):
    """The model's first answer is broken and comes back with the reason; then a sketch is placed in an empty box,
    checked and archived; when the script ends the fixed policy takes over."""
    model = orc.ScriptedClient([fence(TFF_SKETCH + "Q = inv\n", action="netlists"),
                                fence(TFF_SKETCH, action="netlists", why="edge detector and lock", seconds=5),
                                fence(action="place", box=[4, 4, 6], tiling={"kind": "none"}, seconds=60)])
    o = orc.Orchestrator(comfortable("t_flip_flop", max_x=6, max_y=5, max_z=7), tmp_path, orc.LLMArchitect(model),
                         log=lambda line: None)
    o.run(2, max_rounds=2)
    assert "defined twice" in model.prompts[1] and "1 networks with latency" in model.prompts[2]
    d = next(iter(o.archive))
    assert d.provenance == "from sketch (scripted)" and o.records[-1]["archived"]
    assert Task.of(o.spec).verify(d.found, d.dims, d.tiling).ok
    o.run(1, max_rounds=1)
    assert o.records[-1]["author"] == "offline" and "no usable answer from scripted" in o.records[-1]["why"]


def learn(o: orc.Orchestrator, seconds: float) -> None:
    """Run until something is archived, then check that counterexamples were needed for it."""
    end = time.monotonic() + seconds
    while not len(o.archive) and time.monotonic() < end:
        o.run(1, max_rounds=1)
    assert len(o.archive)
    assert o.counterexamples and sum(r.get("dropped", 0) for r in o.records) > 0
    d = next(iter(o.archive))
    assert d.provenance == "from scratch" and o.task.verify(d.found, d.dims, d.tiling).ok


def test_counterexamples_repair_a_weak_specification(tmp_path, monkeypatch):
    """Counterexample-guided search for an AND gate. The first stimuli only show "both off" and "both on", so plain
    wires and OR gates look right until the checker refutes them."""
    monkeypatch.setattr(orc, "EXACT_LIMIT", 0)             # the complete search would not need the lesson
    s = comfortable("half_adder", max_x=4, max_y=4, max_z=5)
    ports = s.ports.model_copy(update={"outputs": [p for p in s.ports.outputs if p.name == "C"]})
    rows = [r.model_copy(update={"outputs": {"C": r.outputs["C"]}}) for r in s.truth_table]
    s = s.model_copy(update={"name": "and_gate", "ports": ports, "truth_table": rows})
    low, high = {"A": 0, "B": 0}, {"A": ON, "B": ON}
    weak = Run(low, [Segment(low, 20, {"C": 0}), Segment(high, 20, {"C": ON}), Segment(low, 20, {"C": 0})])
    learn(orc.Orchestrator(s, tmp_path, first_runs=[weak], log=print), 90)


@pytest.mark.slow
def test_counterexamples_teach_long_pulses(tmp_path):
    """The same for a flip-flop: at first the search only knows pulses of 4 gt and accepts circuits that toggle
    twice during a longer one."""
    s = comfortable("t_flip_flop", max_x=5, max_y=5, max_z=6)
    segs = [Segment({"CLK": 0}, 20, {"Q": 0})]
    for k in range(3):
        segs += [Segment({"CLK": ON}, 4), Segment({"CLK": 0}, 26, {"Q": ON * (k % 2 == 0)})]
    learn(orc.Orchestrator(s, tmp_path, first_runs=[Run({"CLK": 0}, segs)], log=print), 300)


def test_run_can_be_continued(tmp_path):
    s = comfortable("xor", max_x=5, max_y=4, max_z=6)
    o = orc.Orchestrator(s, tmp_path, log=lambda line: None)
    o.step(orc.Proposal("netlists", parts=3, seconds=4))
    o.counterexamples.append(o.task.runs(seed=9)[0])
    o._save()
    again = orc.Orchestrator(s, tmp_path, log=lambda line: None)
    assert again.known == o.known and again.records == json.loads(json.dumps(o.records))
    assert again.counterexamples == o.counterexamples
    assert orc.OfflineArchitect().propose(again.view(60, 60)) == orc.OfflineArchitect().propose(o.view(60, 60))
    with pytest.raises(ValueError, match="another task"):
        orc.Orchestrator(spec("half_adder"), tmp_path)


def test_idle_parts_are_taken_out(tmp_path):
    o, f = orc.Orchestrator(spec("t_flip_flop"), tmp_path, log=lambda line: None), stored_tff()
    idle = {(0, 0, 6): BlockState(block_type=BlockType.SOLID), (0, 1, 6): BlockState(block_type=BlockType.TORCH)}
    g = replace(f, circuit=f.circuit.model_copy(update={"blocks": {**f.circuit.blocks, **idle}}))
    v = o.task.verify(g, (3, 4, 7), STACK3)
    assert v.ok
    h, w = o.task.tidy(g, (3, 4, 7), STACK3, v)
    assert w.ok and w.latency_gt <= v.latency_gt
    assert h.circuit.blocks.items() <= f.circuit.blocks.items() and part_count(h.circuit) == part_count(f.circuit)


def test_failed_step_does_not_end_the_run(tmp_path):
    o = orc.Orchestrator(spec("ripple_counter_slice"), tmp_path, log=lambda line: None)
    assert o.step(orc.Proposal("compress", design=0))["error"]
    assert "no known network" in o.step(orc.Proposal("place", box=(4, 4, 6)))["text"]


def test_task_files_keep_all_their_limits():
    """Several transitions for one pulse count together, the strictest time limit holds, and odd stacks are refused."""
    raw = spec("t_flip_flop").model_dump()
    split = [{**t, "input_waveforms": [{**t["input_waveforms"][0], "pulse_widths_gt": w, "max_settle_gt": s}]}
             for t in raw["fsm"]["transitions"] for w, s in (([4, 6], 12), ([10, 20], 16))]
    task = Task.of(CircuitSpec.model_validate({**raw, "fsm": {**raw["fsm"], "transitions": split}}))
    assert {e[1:3] for e in task.edges.values()} == {(4, 20)} and task.settle == 12
    split[1]["to_state"] = split[1]["from_state"]
    with pytest.raises(ValueError, match="cannot be told apart"):
        Task.of(CircuitSpec.model_validate({**raw, "fsm": {**raw["fsm"], "transitions": split}}))
    rows = spec("xor").model_dump()
    rows["truth_table"][0]["max_settle_gt"] = 6
    assert Task.of(CircuitSpec.model_validate(rows)).settle == 6
    with pytest.raises(ValueError, match="along x"):
        Task.of(CircuitSpec.model_validate({**raw, "lattice": {**raw["lattice"], "basis": [[0, 0, 3]]}}))


def test_stack_files_of_ports_whose_names_end_in_a_digit(tmp_path):
    path = ROOT / "results/phase2/xor/designs/xor_v28_t2_n2.json"
    raw, f = spec("xor").model_dump(), Found.load(path)
    names = dict(zip((p["name"] for p in raw["ports"]["inputs"]), ("A0", "A1")))
    for p in raw["ports"]["inputs"]:
        p["name"] = names[p["name"]]
    for row in raw["truth_table"]:
        row["inputs"] = {names[k]: v for k, v in row["inputs"].items()}
    f.inputs = [p.model_copy(update={"name": names[p.name]}) for p in f.inputs]
    s, m = CircuitSpec.model_validate(raw), f.circuit.metadata
    archive = ParetoArchive()
    archive.members.append(Design(f, tuple(m["dims"]), m["tiling"], m["metrics"], "test", 8))
    row, = archive.export(s, tmp_path)
    assert row["z3"] == row["search"] == "proved"


def test_ripple_counters_say_which_way_they_count():
    task = Task.of(spec("ripple_counter_slice"))
    does = {}
    for name in ("v36_t8_n5", "v48_t4_n5"):
        f = Found.load(ROOT / f"results/phase4/ripple_counter_slice/designs/ripple_counter_slice_{name}.json")
        does[name] = task.stack_does(f, tuple(f.circuit.metadata["next_slice"]))
    assert does == {"v36_t8_n5": "counts up", "v48_t4_n5": "counts down"}


def test_grown_layout_is_tightened(tmp_path):
    """From scattered parts in a roomy box to a complete layout, and from there plane by plane to a small one."""
    o = orc.Orchestrator(spec("t_flip_flop"), tmp_path, threads=2, log=lambda line: None)
    r = o.step(orc.Proposal("grow", sketch=TFF_SKETCH, box=(5, 4, 5), seconds=200,
                            tiling={"kind": "shift", "pitch": 5, "dy": 0, "dz": 0}))
    assert r["found"] and r["archived"], r["text"]
    volumes = [d.metrics["stack_volume"] for d in o.archive]
    assert min(volumes) < 100 and o.task.verify((d := next(iter(o.archive))).found, d.dims, d.tiling).ok


def test_a_model_needs_a_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    with pytest.raises(RuntimeError, match="no API key"):
        orc.AnthropicClient()


# ------------------------------------------------------------------------------------------------
# longer runs
# ------------------------------------------------------------------------------------------------
@pytest.mark.slow
@pytest.mark.parametrize("name, minutes", [("ripple_counter_slice", 4), ("xor", 3)])
def test_end_to_end_from_scratch(name, minutes, tmp_path):
    """One command, no hints: every exported design is new, works in its stack and carries both proofs."""
    argv = [str(TASKS / f"{name}.yaml"), "--minutes", str(minutes), "--out", str(tmp_path), "--threads", "2"]
    assert orc.main(argv) == 0
    res = json.loads((tmp_path / "summary.json").read_text())
    assert res["designs"]
    for d in res["designs"]:
        assert d["z3"] == d["search"] == "proved" and d["provenance"] == "from scratch"
        assert (tmp_path / "designs" / f"{d['name']}.litematic").exists()
    certificates = list((tmp_path / "designs").glob("*.z3.cert.json"))
    assert len(certificates) == len(res["designs"]) and all(recheck_certificate(c).ok for c in certificates)
