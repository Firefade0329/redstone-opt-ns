"""Texts for a language model that steers the search.

The model decides *what to try next*: a sketch of the network, a box, a stacking, how to spend the time. It
never writes coordinates of whole layouts and never writes code. Whatever it answers is parsed strictly
(``dsl.parse``, ``orchestrator.parse_reply``), and nothing it claims is believed: only the checkers decide.
Every round is one self-contained message, so the state of a run lives in its files and not in a chat history.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from ..core.spec import UnsatDiagnosticReport
from ..solver.anneal import Run
from ..verifier import explain
from . import dsl

if TYPE_CHECKING:
    from .orchestrator import View
    from .pareto_archive import ParetoArchive
    from .task import Task

PHYSICS = """\
Only static redstone is allowed: solid blocks, glass, top slabs, dust, torches, repeaters, comparators, target
blocks, redstone blocks. No pistons, observers or other moving or random parts. Java Edition 1.20-1.21.

Time: 1 redstone tick (rt) = 2 game ticks (gt). All times in tasks and reports are gt.
- torch: 15 unless the block it hangs on is powered, i.e. NOT(OR of everything it reads); 1 rt. More than 7
  switch-offs within 60 gt burn it out.
- repeater: 15 if its rear input is above 0; 1 to 4 rt. A pulse shorter than its delay is stretched to the delay.
  While a powered repeater or comparator points into its side it is locked and keeps its output: one bit of
  memory, and the only thing that can lock it.
- comparator: 1 rt. Subtracting: max(rear - side, 0). Comparing: rear if rear >= side, else 0. Levels 0..15.
- dust: a wired OR (maximum) of everything that feeds it, minus one level per step of dust. No delay.
- parts that change in the same tick act on each other in an order the player does not control. A good design
  works for every order.

What costs space: every part needs a block to stand or hang on, a repeater or comparator needs its rear and
front cell, dust next to other dust joins it, and dust powers the block it points at. Layouts found so far use 11
to 16 cells per timed part. Dust that crosses other dust needs two layers, so networks in which each
part feeds one or two others are far easier to place than ones with many crossings."""

ACTIONS = """\
netlists  look for networks. Either "parts" (any network with that many timed parts) or a sketch with holes.
fit       put known networks (with "parts": only those with at most that many) into a box: "box" [x, y, z] and
          "tiling". Complete search for one network after the other: a layout or a proof that this network does
          not fit. The best choice up to about 9 parts and 200 cells.
place     the same by simulated annealing, which is quick on roomy boxes but proves nothing.
grow      for 7 parts and more: starts from scattered parts and adds one connection after the other, moving what is
          in the way. Give it about 35 cells per part and at least 300 seconds; the result is tightened afterwards.
squeeze   take planes of blocks out of an archived design (its number in "design"), one after the other, and place
          the parts next to the cut anew. The network stays the same.
compress  re-solve small windows of an archived design exactly, which may change the network (truth tables only).
exact     complete search of a small box (truth tables, up to about 40 cells): a layout or a proof that none exists.
stop      end the run early."""

REPLY = """\
Answer with one JSON object in a ```json block, and with a ```sketch block if the action uses a sketch:

```json
{"action": "fit", "why": "one sentence", "seconds": 60, "box": [3, 4, 6],
 "tiling": {"kind": "shift", "pitch": 3, "dy": 0, "dz": 0}, "max_latency_gt": 10}
```

Keys: action, why, seconds, parts, box, tiling (kind none, shift, mirror_x, mirror_z or turn; with "axis": "y" the
slices stand on top of each other, "pitch" is their height and "turn" may use half of it), max_latency_gt (use only
networks at least this fast), design. Leave out what does not apply. A sketch without holes is tested and goes
straight into the pool of known networks."""


def system_prompt() -> str:
    """Constant text, so that it can be cached."""
    grammar = (dsl.__doc__ or "").partition("::")[2]
    return f"""\
You design compact redstone circuits by steering a search engine. The engine finds networks, places them into a
box and proves or refutes the result by exhaustive checking. You choose the next step. Aim for designs that no
archived one beats in stack volume, latency and number of parts at the same time.

# Physics

{PHYSICS}

# Sketch language

A sketch says what reads what. Example with comments:
{grammar.rstrip()}

# Actions

{ACTIONS}

# Reply

{REPLY}
"""


# ------------------------------------------------------------------------------------------------
# the state of a run
# ------------------------------------------------------------------------------------------------
def task_text(task: "Task") -> str:
    s = task.spec
    rows = [f"Task {s.name}: inputs {', '.join(task.ins)}; outputs {', '.join(task.outs)}."]
    if s.fsm is None:
        rows.append("Truth table (levels), outputs final within the given time:")
        rows += [f"  {dict(r.inputs)} -> {dict(r.outputs)}  within {r.max_settle_gt or s.max_ticks} gt"
                 for r in s.truth_table]
    else:
        rows.append(f"State machine: {len(s.fsm.states)} states, inputs rest at {task.idle}.")
        shown = s.fsm.transitions[:6]
        for t in shown:
            waves = ", ".join(f"{w.port} at {w.high_value} for any of {w.pulse_widths_gt} gt"
                              for w in t.input_waveforms)
            hold = f" while {t.static_inputs}" if t.static_inputs else ""
            out = s.fsm.outputs.get(t.to_state)
            rows.append(f"  {t.from_state} -> {t.to_state}: {waves}{hold}" + (f"; then shows {out}" if out else "")
                        + f", final {t.input_waveforms[0].max_settle_gt} gt after the pulse")
        if len(s.fsm.transitions) > len(shown):
            rows.append(f"  ... and {len(s.fsm.transitions) - len(shown)} more of the same kind")
    lat = s.lattice
    if lat.type == "none":
        rows.append("Free-standing, all four sides reachable.")
    else:
        rows.append(f"Copies are stacked along x ({lat.type}, wanted period {list(lat.basis[0])}) and must not "
                    "influence each other; ports are reachable from the two z sides only.")
    for link in lat.carry_links:
        rows.append(f"Output {link['from']} drives input {link['to']} of the next copy.")
    if lat.bounding_hint:
        rows.append(f"Box limits: {dict(lat.bounding_hint)}.")
    return "\n".join(rows)


def run_text(run: Run, wrong: Sequence[str] = ()) -> str:
    """A counterexample as a list of stretches of constant input."""
    parts = [f"{dict(s.levels)} for {s.gt} gt" + (f" (then expect {dict(s.expect)})" if s.expect else "")
             for s in run.segments]
    return "; ".join(parts) + "".join(f"\n  {w}" for w in wrong[:3])


def unsat_text(report: UnsatDiagnosticReport) -> str:
    """The minimal conflict, with the usual ways out."""
    hints = {"LATTICE_ISOLATION": "a larger pitch, a mirrored neighbour or a stagger in y or z",
             "PORT_FIXED": "other cells or sides for the ports", "VOLUME_BOUND": "a larger box",
             "WAVEFORM_ROBUSTNESS_CONFLICT": "room for an edge detector, or a network that locks during the pulse",
             "TRUTH_TABLE_ROW": "a larger box, or more ticks for the slowest output", "FIXED_POINT": "a larger box"}
    ways = dict.fromkeys(hints[c.rule] for c in report.conflict_core_summary if c.rule in hints)
    return explain(report) + ("\nUsual ways out: " + "; ".join(ways) + "." if ways else "")


def pool_text(pools: Mapping[Any, Sequence[Any]], show: int = 3) -> str:
    """How many networks are known, by latency, and the simplest ones."""
    if not pools:
        return "No network is known yet."
    rows = []
    for latency, nets in sorted(pools.items()):
        sizes = sorted({len(n.parts) for n in nets})
        rows.append(f"{len(nets)} networks with latency {latency} gt, {', '.join(map(str, sizes))} timed parts")
    best = sorted((n for nets in pools.values() for n in nets), key=lambda n: n.weight)[:show]
    for n in best:
        rows.append("e.g.\n" + "\n".join("    " + x for x in n.describe().splitlines()))
    return "\n".join(rows)


def archive_text(archive: "ParetoArchive") -> str:
    if not len(archive):
        return "The archive is empty."
    head = ", ".join(archive.metrics)
    return f"Archive ({head}):\n" + "\n".join(
        f"  design {i}: {archive.cost(d)}, box {list(d.dims)}, {d.tiling['kind']} {d.tiling.get('pitch', '')}".rstrip()
        for i, d in enumerate(archive))


def round_prompt(view: "View", problem: str = "") -> str:
    """Everything the model needs for its next decision. ``problem``: why its last answer was unusable."""
    parts = [task_text(view.task), "Known bounds:\n" + "\n".join(f"  {b}" for b in view.bounds) if view.bounds else "",
             archive_text(view.archive), pool_text(view.pools)]
    if view.records:
        parts.append("Last rounds:\n" + "\n".join(f"  {r['round']}. {r['text']}" for r in view.records[-12:]))
    if view.counterexamples:
        parts.append("Input sequences that broke earlier layouts (now part of every search):\n"
                     + "\n".join(f"  {run_text(r)}" for r in view.counterexamples[-3:]))
    if view.reports:
        parts.append("Proven impossible:\n" + "\n".join(f"  {t}" for t in view.reports[-3:]))
    parts.append(f"{view.left_s:.0f} seconds remain. What next?")
    if problem:
        parts.append(f"Your previous answer could not be used: {problem}\nPlease send a corrected one.")
    return "\n\n".join(p for p in parts if p)


__all__ = ["ACTIONS", "PHYSICS", "REPLY", "archive_text", "pool_text", "round_prompt", "run_text", "system_prompt",
           "task_text", "unsat_text"]
