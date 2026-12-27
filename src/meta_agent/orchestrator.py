"""The outer loop: propose, search, check, learn, repeat.

::

    python -m src.meta_agent.orchestrator configs/benchmarks/ripple_counter_slice.yaml --minutes 30 --out results/x

An *architect* looks at everything known so far (``View``) and names the next step (``Proposal``); the
``Orchestrator`` carries it out. Nothing an architect says is trusted: a design enters the archive only after
the exhaustive check over all input sequences and update orders, inside its stack, and gets its Z3 proof on
export. What fails is not lost:

* an input sequence that breaks a layout joins the stimuli of every later search, and networks that
  already fail it on paper are dropped (CEGIS);
* a box in which nothing was found is tried again with twice the time, or left for a larger one;
* a box proven impossible rules out all smaller ones, and the conflict core says whether the stacking and the
  port positions had any part in it.

``OfflineArchitect`` is a fixed policy and needs no network access. ``LLMArchitect`` asks a language model and
falls back to the fixed policy if the answer is unusable. A run is limited by wall clock, writes its whole
state after each round and continues where it stopped when started again with the same directory.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import random
import re
import time
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from itertools import islice, zip_longest
from pathlib import Path
from statistics import median
from typing import Any, Protocol

from ..core.spec import CircuitSpec, UnsatDiagnosticReport
from ..core.types import Coord
from ..lattice.stacking import PAIRS, axis, box_volume
from ..solver.anneal import Found, InPort, Run, Segment, _raw
from ..solver.cpsat_fsm import diagnose_fsm, problem_from_spec
from ..solver.cpsat_layout import EmbedResult, LayoutCompressor, embed, stacking
from ..solver.cpsat_lattice import Tiling, single
from ..solver.cpsat_physics import PALETTE_BASIC, Builder, Encoder, Problem, Structure, post_problem
from ..solver.cutting_planes import solve_with_cuts
from ..solver.grow import LayoutGrower
from ..solver.lns import compress, solution_from_circuit
from ..solver.place_route import (PALETTE_WIRES, Netlist, PlaceJob, loss_orders, loss_ranges, loss_rules, place,
                                  repeater_variants, search_netlists, tick_variants, wiring_effort)
from ..verifier.unsat_diagnoser import ConstraintGroup, diagnose
from . import dsl, prompts
from .pareto_archive import METRICS, Design, ParetoArchive, stack_text
from .task import NO_TILING, Task, Tiling as Stacking, TruthTask, Verdict, part_count, stack_volume

ACTIONS = ("netlists", "fit", "place", "grow", "squeeze", "compress", "exact", "stop")
#: cells of the largest box that is worth a complete search
EXACT_LIMIT = 40
#: ``Known.fits`` value: proven that the network does not fit
NO_FIT = -1.0


# ------------------------------------------------------------------------------------------------
# what architects see and say
# ------------------------------------------------------------------------------------------------
@dataclass
class Proposal:
    action: str
    why: str = ""
    seconds: float = 20.0
    #: netlists: exact number of parts; fit, place: largest number of parts of the networks used
    parts: int | None = None
    #: cool slowly: fewer but better tries, for tasks with many outputs
    slow: bool = False
    sketch: str | None = None
    box: Coord | None = None
    tiling: dict[str, Any] | None = None
    max_latency_gt: int | None = None
    design: int | None = None
    author: str = "offline"


@dataclass
class Known:
    """A network that passed all stimuli so far."""

    net: Netlist
    origin: str
    latency_gt: int
    #: layouts of it that turned out wrong
    fails: int = 0
    #: placement attempts, and how much closer to a layout (negative) they came than others in the same box
    tests: int = 0
    lead: float = 0.0
    #: verdict of the exhaustive check of the bare network
    sound: bool | None = None
    #: exact placement: box and stacking -> seconds spent without an answer, or NO_FIT
    fits: dict[str, float] = field(default_factory=dict)

    def may_fit(self, box: Sequence[int], tiling: Stacking, linked: bool) -> bool:
        return self.fits.get(place_name(box, tiling)) != NO_FIT and (linked or width_allows(self.net, tiling))

    @property
    def tolerant(self) -> bool:
        """Works for nearly all wire lengths and update orders, so it is far easier to place."""
        return self.net.tolerance >= .9


def width_allows(net: Netlist, tiling: Stacking) -> bool:
    """False if the network needs parts across a stack that is too narrow for them. A repeater is locked by a part
    that points at its side; that part, the cell behind it and the repeater are three cells in a row, so less than
    three blocks leave one of them to a neighbour. One block leaves no side at all. Mirrored copies in a row of
    their own give each slice twice its pitch. Slices of a tower have room on all sides."""
    if tiling["kind"] == "none" or axis(tiling) == 1:
        return True
    wide = tiling["pitch"] * (2 if tiling["kind"] != "shift" and tiling.get("dz") else 1)
    return wide > 2 or not any(side and (kind == "REPEATER" or wide == 1) for kind, _, _, _, side, _ in net.parts)


def recipe(net: Netlist) -> tuple[str, ...]:
    """The kinds of parts of a network."""
    return tuple(sorted(p[0] for p in net.parts))


def placeable(known: Iterable[Known], cap: int | None = None, parts: int | None = None,
              doubt: Mapping[tuple[str, ...], int] | None = None) -> list[Known]:
    """Networks worth placing, best first. Sensitive ones are left out when there are enough tolerant ones, unless
    they do with far fewer parts: then the two kinds take turns.
    ``doubt`` counts per recipe the layouts that Z3 could not prove: such races come from the parts and not from
    the geometry, so other recipes get their turn."""
    doubt = doubt or {}
    ok = [k for k in known if k.fails < 3 and k.sound is not False and (cap is None or k.latency_gt <= cap)
          and (parts is None or len(k.net.parts) <= parts) and k.net.locks_are_direct()]
    ok.sort(key=lambda k: k.net.weight - 5 * k.net.tolerance + .4 * k.lead * k.tests / (k.tests + 1)
            + .6 * sum(lo == hi for *_, lo, hi in k.net.slack) + doubt.get(recipe(k.net), 0))
    good = [k for k in ok if k.tolerant]
    if len(good) < 10:
        return ok
    least = min(len(k.net.parts) for k in good)
    small = [k for k in ok if len(k.net.parts) < least - 1]
    return [k for pair in zip_longest(good, small) for k in pair if k is not None]


@dataclass
class Impossible:
    """A box in which a complete search found nothing."""

    box: Coord
    tiling: Stacking
    max_latency_gt: int | None
    #: rules in the conflict core
    rules: list[str]
    text: str

    def covers(self, box: Coord, tiling: Stacking, cap: int | None) -> bool:
        """The proof also holds for this case: same or smaller box, same or stricter latency, and the
        stacking and port positions are the same or were not needed for the conflict."""
        if self.max_latency_gt is not None and (cap is None or cap > self.max_latency_gt):
            return False
        if "LATTICE_ISOLATION" in self.rules and dict(tiling) != dict(self.tiling):
            return False
        sizes = [b <= a for a, b in zip(self.box, box)]
        if "PORT_FIXED" in self.rules:                     # ports sit on the sides of the box, or on its top
            top = box[1] == self.box[1] or sizes[1] and not self.tiling.get("dz")
            return top and (box[0], box[2]) == (self.box[0], self.box[2])
        return all(sizes) and (self.tiling["kind"] not in PAIRS or (box[0], box[2]) == (self.box[0], self.box[2]))


@dataclass
class View:
    task: Task
    archive: ParetoArchive
    known: list[Known]
    records: list[dict[str, Any]]
    counterexamples: list[Run]
    impossible: list[Impossible]
    bounds: list[str]
    left_s: float
    total_s: float

    @property
    def pools(self) -> dict[int, list[Netlist]]:
        out: dict[int, list[Netlist]] = {}
        for k in self.known:
            out.setdefault(k.latency_gt, []).append(k.net)
        return out

    @property
    def reports(self) -> list[str]:
        return [x.text for x in self.impossible]


class Architect(Protocol):
    def propose(self, view: View) -> Proposal: ...


# ------------------------------------------------------------------------------------------------
# the fixed policy
# ------------------------------------------------------------------------------------------------
def wanted_pitch(task: Task) -> int:
    """Blocks per slice along the stack that the task asks for; 0 for free-standing modules."""
    lat = task.spec.lattice
    return 0 if lat.type == "none" else max(lat.basis[0]) // (2 if lat.type == "ab_tileable_1d" else 1)


def geometries(task: Task) -> list[tuple[Coord, dict[str, Any]]]:
    """Every box and stacking inside the limits of the task. Stacks may be two blocks tighter or wider than the
    wanted period: volume counts per slice, so a wider and lower slice can win. Towers of flat slices come last."""
    lat = task.spec.lattice
    top, deep = lat.bounding_hint.get("max_y", 6), lat.bounding_hint.get("max_z", 8)
    out: list[tuple[Coord, dict[str, Any]]] = []
    if lat.type == "none":
        wide = lat.bounding_hint.get("max_x", deep)
        return [((x, y, z), dict(NO_TILING)) for x in range(2, wide + 1) for y in range(2, top + 1)
                for z in range(x, deep + 1)]
    out, axes = [], lat.axes if max(lat.basis[0]) == lat.basis[0][0] else ["y"]
    if "y" in axes:
        out = towers(top, deep, bool(task.link))
    if "x" not in axes:
        return out
    tall, out = out, []
    want, kinds = wanted_pitch(task), ["shift"]
    if lat.type == "ab_tileable_1d":
        first = lat.ab_transform if lat.ab_transform.startswith("mirror") else "shift"
        kinds = [first] + [k for k in PAIRS if k != first]
    for kind in kinds:
        for pitch in range(max(1, want - 2), want + 3):
            out += [((pitch, y, z), {"kind": kind, "pitch": pitch, "dy": 0, "dz": 0})
                    for y in range(2, top + 1) for z in range(2, deep + 1)]
            if kind == "mirror_z":
                # all mirrored copies in a second row, back to back with the first or one block into it
                out += [((2 * pitch, y, z), {"kind": kind, "pitch": pitch, "dy": 0, "dz": dz})
                        for y in range(2, top + 1) for z in range(2, deep) for dz in (z - 1, z) if z + dz <= deep]
    return out + tall


def towers(top: int, deep: int, linked: bool = False) -> list[tuple[Coord, dict[str, Any]]]:
    """Slices on top of each other. A pair of slices that are turned by 180 degrees can share its height: every other
    slice then fills the columns that its neighbours leave free, and each one rises by as little as one block."""
    flat = [(x, z) for x in range(2, deep + 1) for z in range(x, deep + 1)]
    out = [((x, p, z), {"kind": "shift", "axis": "y", "pitch": p}) for p in range(2, min(top, 4) + 1) for x, z in flat]
    if not linked:
        out += [((x, y, z), {"kind": "turn", "axis": "y", "pitch": p}) for p in (1, 2)
                for y in range(p + 1, min(2 * p, top) + 1) for x, z in flat if x * z >= 12]
    return out


def resized(tiling: Stacking, old: Coord, new: Coord) -> dict[str, Any]:
    """The same stacking for a box of another size: neighbours stay as close as they were."""
    if tiling["kind"] == "none":
        return dict(tiling)
    a, dz = axis(tiling), tiling.get("dz", 0)
    if dz and tiling["kind"] != "shift":
        dz += (new[2] - old[2]) * (1 if dz > 0 else -1)
    return {**tiling, "pitch": -(-tiling["pitch"] * new[a] // old[a]), **({"dz": dz} if "dz" in tiling else {})}


def place_name(box: Sequence[int], tiling: Stacking) -> str:
    return f"box {box[0]}x{box[1]}x{box[2]}, {stack_text(tiling)}"


def volume(box: Coord, tiling: Stacking) -> int:
    return box_volume(box, tiling)


class OfflineArchitect:
    """Finds networks of growing size, then works on several goals in turn: the smallest design at all, and the
    smallest one for each latency the known networks can reach. Boxes start roomy, shrink after a success and
    get more time or grow after a failure. The policy reads only the records, so it survives a restart."""

    #: cells per timed part to begin with
    ROOMY = 12
    #: exact placement gets slow beyond this many parts or cells
    FIT_PARTS, FIT_CELLS = 9, 220
    #: from this many parts on layouts are grown window by window, in boxes with this many cells per part
    GROW_PARTS, GROW_ROOM = 7, 35

    def __init__(self, seed: int = 0) -> None:
        self.seed = seed

    def propose(self, v: View) -> Proposal:
        self.unit = min(60.0, max(4.0, v.total_s / 50))
        return self.networks(v) or self.follow_up(v) or self.layout(v) or \
            Proposal("stop", "every box inside the limits was tried or proven impossible")

    # -- networks -----------------------------------------------------------------------------------------
    def networks(self, v: View) -> Proposal | None:
        """Sizes upwards until something works, then the next sizes: larger networks can be faster, and they
        depend less on exact wire lengths."""
        done = [r for r in v.records if r["action"] == "netlists" and not r["sketch"]]
        if v.known:
            least = min(len(k.net.parts) for k in v.known)
            for n in range(least + 1, least + (3 if sum(k.tolerant for k in v.known) >= 20 else 5)):
                if not any(r["parts"] == n for r in done):
                    return Proposal("netlists", "larger networks can be faster or easier to place", max(10, self.unit),
                                    n,
                                    slow=any(r["slow"] and r["found"] for r in done))
            idle = dropped = 0
            for r in reversed(v.records):
                if r["action"] == "netlists" or r["archived"]:
                    break
                idle += r["action"] in ("fit", "place", "grow")
                dropped += r.get("dropped", 0)
            if dropped > len(v.known) or idle >= 4 and not len(v.archive):
                # Every search ends in some family of networks, and only a few families are easy to place. So a poor one
                # is given up soon, and the sizes that have tolerant networks take turns.
                seen = Counter(r["parts"] for r in done)
                n = min({len(k.net.parts) for k in v.known if k.tolerant} or {len(k.net.parts) for k in v.known},
                        key=lambda n: (seen[n], n))
                return Proposal("netlists", "most networks were refuted: search again with what was learned" if dropped
                                else "none of the networks fits: look for others", max(10, self.unit), n)
            if idle >= 12 and len(v.archive):
                rng = random.Random(self.seed + len(v.records))
                d = rng.choice(list(v.archive))
                if d.netlist:
                    s = dsl.random_sketch(rng, _netlist(json.loads(d.netlist)), 2)
                    s.free = rng.randrange(2)
                    return Proposal("netlists", "no progress: vary a network that could be placed", self.unit,
                                    sketch=str(s))
            return None
        low = 2 if isinstance(v.task, TruthTask) else 3
        plan = [(n, slow) for slow in (False, True) for n in range(low, 11)]
        n, slow = plan[len(done) % len(plan)]
        return Proposal("netlists", "no network yet: try the next size", self.unit * (1 + n / 5) * (1 + slow)
                        * (1 + len(done) // len(plan)), n, slow)

    # -- improve what was just found ----------------------------------------------------------------------
    def follow_up(self, v: View) -> Proposal | None:
        worked = {(r["action"], r["key"]) for r in v.records if r["key"]}
        for i, d in enumerate(v.archive):
            if ("squeeze", d.key) not in worked and d.netlist and d.notes.get("steps", ["-"])[-1] != "squeeze":
                return Proposal("squeeze", "take planes of blocks out", 5 * self.unit, design=i)
            if isinstance(v.task, TruthTask) and not v.task.link and ("compress", d.key) not in worked:
                return Proposal("compress", "re-solve small windows exactly", 2 * self.unit, design=i)
        return None

    # -- layouts --------------------------------------------------------------------------------------------
    def goals(self, v: View) -> list[tuple[int, int | None]]:
        """(latency limit, limit on the number of parts) worth working on. The first goal is any design at all.
        Of several latency limits with the same best design only the loosest is kept, because it may use every
        network of the others. The last goals are designs with fewer parts than any so far."""
        caps = sorted({k.latency_gt for k in placeable(v.known)}, reverse=True)
        best = [v.archive.best("stack_volume", max_latency_gt=c) for c in caps]
        if best[0] is None:
            return [(caps[0], None)]
        out: list[tuple[int, int | None]] = [(c, None) for i, c in enumerate(caps)
                                             if i == 0 or best[i] is not best[i - 1]]
        have = min(d.metrics["component_count"] for d in v.archive)
        sizes = {len(k.net.parts) for k in placeable(v.known)}
        return out + [(max(k.latency_gt for k in v.known), n) for n in sorted(sizes) if n < have]

    def layout(self, v: View) -> Proposal | None:
        spec, tried, turns, spent = v.task.spec, Counter(), Counter(), Counter()
        for r in v.records:
            spent[r["action"]] += r["used_s"]
            if r["action"] in ("fit", "place", "grow", "exact"):
                goal = (r["max_latency_gt"], r["parts"])
                tried[_case(r["action"], r["box"], r["tiling"], goal)] += 1
                turns[goal] += 1
        want = wanted_pitch(v.task)
        for goal in sorted(self.goals(v), key=lambda g: turns[g]):
            cap, parts = goal
            nets = placeable(v.known, cap, parts)
            if not nets:
                continue
            limits = {"max_latency_gt": cap} | ({"component_count": parts} if parts else {})
            best = v.archive.best("stack_volume", **limits)
            misses = sum(r["action"] in ("fit", "place", "grow") and (r["max_latency_gt"], r["parts"]) == goal
                         and not r["archived"] for r in v.records)
            limit = best.metrics["stack_volume"] if best else 10 ** 6
            size = median(len(k.net.parts) for k in nets)

            def boxes(least: float, most: float) -> list[tuple[Coord, dict[str, Any]]]:
                return [(box, t) for box, t in geometries(v.task) if least <= volume(box, t) < most
                        and not any(x.covers(box, t, cap) for x in v.impossible)
                        and any(k.may_fit(box, t, bool(v.task.link)) for k in nets)]

            def rank(g: tuple[Coord, dict[str, Any]]) -> tuple[float, Coord]:
                """Volume near the aim, compact, near the wanted period, not tried too often. Towers double the number of
                choices, so without any layout yet the stacking that the task names goes first."""
                (x, y, z), t = g
                tall = t["kind"] != "none" and axis(t) == 1
                off = 0 if t["kind"] == "none" else abs(x - z) if tall else abs(t["pitch"] - want)
                late = .4 if tall and not best and max(spec.lattice.basis[0]) == spec.lattice.basis[0][0] else 0
                return (late + abs(volume(*g) - aim) / aim + .06 * ((0 if tall else abs(y - 4)) + abs(z - 5) + off)
                        + .35 * (tried[_case("place", *g, goal)] + tried[_case("fit", *g, goal)]), g[0])

            aim = .85 * limit if best else min(size * self.ROOMY * 1.1 ** misses, 400)
            below = boxes(0, limit)
            how: dict[str, Any] = dict(max_latency_gt=cap, parts=parts, why=f"aim below volume {limit}" if best
                                       else "first layout for this goal")
            if spec.fsm is None and not v.task.link and len(v.task.ins) <= 3 and spent["exact"] < spent["place"] / 2:
                # small truth tables: a third of the time goes to complete searches, where those are affordable
                small = [(b, t) for b, t in below if b[0] * b[1] * b[2] <= EXACT_LIMIT
                         and not tried[_case("exact", b, t, goal)]]
                if small:
                    aim = min(aim, .8 * EXACT_LIMIT)
                    box, t = min(small, key=rank)
                    return Proposal("exact", seconds=max(30.0, 3 * self.unit), box=box, tiling=t, **how)
            # Annealing alternates between boxes below the limit and roomy ones, whose layouts are squeezed afterwards.
            # Most of the time goes to exact placement, which is hopeless for large cases.
            ways = [("place", aim, below)]
            if best:
                ways.insert(misses % 2, ("place", 1.6 * limit, boxes(limit, 2 * limit)))
            if size <= self.FIT_PARTS:
                fit = ("fit", aim, [g for g in below if volume(*g) <= self.FIT_CELLS])
                ways.insert(0 if spent["fit"] <= 3 * spent["place"] else 2, fit)
            if size >= self.GROW_PARTS:
                # both fail on many parts; growing them step by step takes minutes, but it gets there
                roomy = 1.6 * limit if best else size * self.GROW_ROOM
                ways.insert(0, ("grow", roomy, boxes(limit if best else 0, 2.5 * roomy)))
            action, aim, some = next((w for w in ways if w[2]), ("", aim, []))
            if not some or not below:
                continue
            box, t = min(some, key=rank)
            seconds = max(40.0, 2 * self.unit) if action == "fit" else self.unit
            if action == "grow":
                seconds = max(300.0, v.total_s / 5)
            elif best and volume(box, t) >= limit:
                seconds, how["why"] = 4 * self.unit, f"a roomy start, to be squeezed below volume {limit}"
            return Proposal(action, seconds=seconds * 2 ** min(tried[_case(action, box, t, goal)], 4), box=box,
                            tiling=t, **how)
        return None


def _case(action: str, box: Sequence[int], tiling: Mapping[str, Any], goal: tuple[int | None, int | None]) -> tuple:
    return action, tuple(box), tuple(sorted(tiling.items())), goal


# ------------------------------------------------------------------------------------------------
# language models
# ------------------------------------------------------------------------------------------------
class LLMClient(Protocol):
    name: str

    def complete(self, system: str, prompt: str) -> str:
        """The model's answer as text. Any exception means that no answer could be had."""
        ...


class AnthropicClient:
    """Claude through the official SDK (``pip install anthropic``), which is loaded only here."""

    def __init__(self, model: str = "claude-opus-5-6", effort: str = "high", max_tokens: int = 64_000) -> None:
        if not self.configured():
            raise RuntimeError("no API key: set ANTHROPIC_API_KEY, or run without a language model")
        try:
            import anthropic
        except ImportError as e:
            raise RuntimeError("the language model needs the 'llm' extra: pip install anthropic") from e
        self.name, self.effort, self.max_tokens = model, effort, max_tokens
        self.client = anthropic.Anthropic()

    @staticmethod
    def configured() -> bool:
        return bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))

    def complete(self, system: str, prompt: str) -> str:
        # streamed, since long thinking can outlast the time limit of a plain request
        with self.client.beta.messages.stream(
                model=self.name, max_tokens=self.max_tokens, output_config={"effort": self.effort},
                system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
                messages=[{"role": "user", "content": prompt}],
                betas=["server-side-fallback-2026-07-01"], fallbacks="default") as stream:
            answer = stream.get_final_message()
        if answer.stop_reason != "end_turn":
            raise RuntimeError(f"no complete answer: {answer.stop_reason}")
        return "".join(b.text for b in answer.content if b.type == "text")


class ScriptedClient:
    """Plays back given answers; for tests and for replaying a run."""

    name = "scripted"

    def __init__(self, answers: Sequence[str]) -> None:
        self.answers, self.prompts = list(answers), []

    def complete(self, system: str, prompt: str) -> str:
        self.prompts.append(prompt)
        if not self.answers:
            raise RuntimeError("the script has ended")
        return self.answers.pop(0)


_KEYS = {"action", "why", "seconds", "parts", "box", "tiling", "max_latency_gt", "design"}


def parse_reply(text: str, view: View, author: str = "llm") -> Proposal:
    """Strict reading of a model's answer; every ``ValueError`` says what to change."""
    m = re.search(r"```json\s*(\{.*?\})\s*```", text, re.S)
    if not m:
        raise ValueError("there is no ```json block with one object")
    try:
        d = json.loads(m[1])
    except json.JSONDecodeError as e:
        raise ValueError(f"the JSON block cannot be read: {e}") from None
    if extra := set(d) - _KEYS:
        raise ValueError(f"unknown keys {sorted(extra)}; allowed are {sorted(_KEYS)}")
    if d.get("action") not in ACTIONS:
        raise ValueError(f"action must be one of {', '.join(ACTIONS)}")

    def whole(name: str, x: Any, lo: int, hi: int) -> int:
        if isinstance(x, bool) or not isinstance(x, (int, float)) or x != int(x) or not lo <= x <= hi:
            raise ValueError(f"{name} must be a whole number from {lo} to {hi}, not {x!r}")
        return int(x)

    p = Proposal(d["action"], str(d.get("why", ""))[:300], author=author)
    p.seconds = whole("seconds", d.get("seconds", 30), 1, 900)
    if d.get("parts") is not None:
        p.parts = whole("parts", d["parts"], 1, 16)
    if d.get("max_latency_gt") is not None:
        p.max_latency_gt = whole("max_latency_gt", d["max_latency_gt"], 0, 200)
    if d.get("box") is not None:
        if not isinstance(d["box"], list) or len(d["box"]) != 3:
            raise ValueError("box must be [x, y, z]")
        p.box = tuple(whole("box size", x, 1, 16) for x in d["box"])  # type: ignore[assignment]
        if p.box[0] * p.box[1] * p.box[2] > 600:
            raise ValueError("boxes above 600 cells are beyond this search")
    if d.get("tiling") is not None:
        t = d["tiling"]
        if not isinstance(t, dict) or t.get("kind") not in ("none", *dsl.TILINGS):
            raise ValueError(f"tiling needs a kind: none, {', '.join(dsl.TILINGS)}")
        p.tiling = dict(NO_TILING) if t["kind"] == "none" else {
            "kind": t["kind"], "pitch": whole("pitch", t.get("pitch"), 1, 16),
            **({"axis": "y"} if t.get("axis") == "y" else {}),
            **{k: whole(k, t.get(k, 0), -8, 8) for k in (("dx" if t.get("axis") == "y" else "dy"), "dz")}}
    if s := re.search(r"```sketch\s*\n(.*?)```", text, re.S):
        p.sketch = s[1]
        check_sketch(p.sketch, view.task)
    if p.action in ("squeeze", "compress"):
        if not len(view.archive):
            raise ValueError("the archive is empty, there is nothing to improve")
        p.design = whole("design", d.get("design"), 0, len(view.archive) - 1)
    if p.action == "netlists" and not p.sketch and p.parts is None:
        raise ValueError("netlists needs parts or a sketch")
    if p.action in ("fit", "place", "grow", "exact"):
        sk = dsl.parse(p.sketch) if p.sketch else None
        if p.box is None and not (sk and sk.box):
            raise ValueError(f"{p.action} needs a box")
        if p.action != "exact" and not (sk or view.known):
            raise ValueError("no network is known yet; send a sketch or search for netlists first")
    return p


def check_sketch(text: str, task: Task) -> dsl.Sketch:
    s = dsl.parse(text)
    if sorted(s.inputs) != sorted(task.ins) or sorted(s.outputs) != sorted(task.outs):
        raise ValueError(f"the sketch must have inputs {task.ins} and outputs {task.outs}")
    if s.links and s.links != [task.link]:
        raise ValueError(f"the task has {'the link ' + ' -> '.join(task.link) if task.link else 'no link'}")
    return s


class LLMArchitect:
    """Asks a language model for each step. An unusable answer is returned once with the reason; after that,
    and whenever the model cannot be reached, the fixed policy decides."""

    def __init__(self, client: LLMClient, fallback: Architect | None = None) -> None:
        self.client, self.fallback = client, fallback or OfflineArchitect()
        self.system = prompts.system_prompt()

    def propose(self, view: View) -> Proposal:
        problem = ""
        for _ in range(2):
            try:
                answer = self.client.complete(self.system, prompts.round_prompt(view, problem))
            except Exception as e:                         # noqa: BLE001  network, quota, refusal: all the same here
                problem = f"{type(e).__name__}: {e}"
                break
            try:
                return parse_reply(answer, view, self.client.name)
            except ValueError as e:
                problem = str(e)
        p = self.fallback.propose(view)
        return replace(p, why=f"{p.why} [no usable answer from {self.client.name}: {problem[:200]}]")


# ------------------------------------------------------------------------------------------------
# exact answers for small boxes
# ------------------------------------------------------------------------------------------------
def diagnose_table(problem: Problem, box: Coord, tiling: Tiling, spots: Mapping[str, Sequence[Coord]],
                   time_limit_s: float = 30.0, per_solve_s: float = 10.0) -> UnsatDiagnosticReport:
    """Which demands of a truth table clash in this box: rows, port positions, or the neighbours in the stack?"""
    cells = [(x, y, z) for x in range(box[0]) for y in range(box[1]) for z in range(box[2])]
    groups = []
    if tiling.translations or tiling.partner:
        groups.append(ConstraintGroup("stacking", "LATTICE_ISOLATION", detail="Copies may not exchange signals."))
    groups += [ConstraintGroup(f"port {n}", "PORT_FIXED", (), {"port": n}, f"Port {n} must be reachable from outside.")
               for n in spots]
    groups += [ConstraintGroup(f"row {i}", "TRUTH_TABLE_ROW", params={"row": dict(r.inputs)})
               for i, r in enumerate(problem.steady)]

    def build(active: frozenset[str]) -> Any:
        b = Builder()
        where = {n: s if f"port {n}" in active else cells for n, s in spots.items()}
        s = Structure(b, tiling if "stacking" in active else single(box), PALETTE_BASIC, None, problem.inputs,
                      problem.outputs, where)
        post_problem(Encoder(s, None, problem.is_binary()), problem, "basic",
                     steady=[r for i, r in enumerate(problem.steady) if f"row {i}" in active])
        return b.model

    return diagnose(build, groups, problem.name, box[0] * box[1] * box[2], time_limit_s, per_solve_s)


# ------------------------------------------------------------------------------------------------
# the loop
# ------------------------------------------------------------------------------------------------
class Orchestrator:
    #: typical time to place one network in a small box, or to prove that it does not fit
    FIT_SECONDS = 3.0

    def __init__(self, spec: CircuitSpec, out: str | Path, architect: Architect | None = None, *, threads: int = 2,
                 seed: int = 0, metrics: Sequence[str] = METRICS, first_runs: Sequence[Run] | None = None,
                 need_z3: bool = True, log: Any = print) -> None:
        """``first_runs`` replaces the first stimuli of the task, e.g. with weaker ones. ``need_z3=False`` also
        archives designs that only the exhaustive search has verified."""
        self.spec, self.task, self.out = spec, Task.of(spec), Path(out)
        self.architect, self.threads, self.seed, self.log = architect or OfflineArchitect(seed), threads, seed, log
        self.need_z3 = need_z3
        self.first_runs = list(first_runs) if first_runs is not None else None
        self.known: list[Known] = []
        self.records: list[dict[str, Any]] = []
        self.counterexamples: list[Run] = []
        self.impossible: list[Impossible] = []
        self.out.mkdir(parents=True, exist_ok=True)
        self.archive = ParetoArchive(metrics, self.out / "archive.json")
        self._load()
        self.bounds = self.task.bounds()

    # -- state on disk ------------------------------------------------------------------------------------
    def _load(self) -> None:
        file = self.out / "state.json"
        if not file.exists():
            return
        d = json.loads(file.read_text(encoding="utf-8"))
        if d["spec"] != self.spec.model_dump(mode="json"):
            raise ValueError(f"{file} belongs to another task; choose another directory")
        self.records = d["records"]
        self.known = [Known(_netlist(k.pop("net")), **k) for k in d["known"]]
        self.counterexamples = [Run(r["init"], [Segment(**s) for s in r["segments"]], r["settle_gt"])
                                for r in d["counterexamples"]]
        self.impossible = [Impossible(tuple(x.pop("box")), **x) for x in d["impossible"]]

    def _save(self) -> None:
        rows = lambda xs: [asdict(x) for x in xs]  # noqa: E731
        d = {"spec": self.spec.model_dump(mode="json"), "records": self.records, "known": rows(self.known),
             "counterexamples": rows(self.counterexamples), "impossible": rows(self.impossible)}
        tmp = self.out / "state.tmp"
        tmp.write_text(json.dumps(d), encoding="utf-8")
        os.replace(tmp, self.out / "state.json")

    # -- main -----------------------------------------------------------------------------------------------
    def view(self, left: float, total: float) -> View:
        return View(self.task, self.archive, [k for k in self.known if k.fails < 3], self.records, self.counterexamples,
                    self.impossible, self.bounds, left, total)

    def run(self, minutes: float, first: Sequence[Proposal] = (), max_rounds: int = 10 ** 6) -> ParetoArchive:
        """Work until the time is up. ``first`` is carried out before the architect is asked."""
        t0, total, queue = time.monotonic(), 60 * minutes, list(first)
        for _ in range(max_rounds):
            left = total - (time.monotonic() - t0)
            if left < 2:
                break
            p = queue.pop(0) if queue else self.architect.propose(self.view(left, total))
            if p.action == "stop":
                self.log(f"stop: {p.why}")
                break
            self.step(replace(p, seconds=min(p.seconds, left)))
        return self.archive

    def step(self, p: Proposal) -> dict[str, Any]:
        """Carry out one proposal and write down what came of it."""
        t0 = time.monotonic()
        rec: dict[str, Any] = {"round": len(self.records) + 1, **asdict(p), "found": 0, "archived": False, "key": "",
                               "counterexamples": 0}
        try:
            rec["text"] = getattr(self, f"_{p.action}")(p, rec)
        except (RuntimeError, ValueError) as e:             # a wrong idea must not end the run
            rec["text"], rec["error"] = f"{p.action} failed: {str(e)[:300]}", True
        rec["used_s"] = round(time.monotonic() - t0, 1)
        self.records.append(rec)
        self._save()
        with open(self.out / "rounds.jsonl", "a", encoding="utf-8") as f:
            front = [self.archive.cost(d) for d in self.archive]
            f.write(json.dumps({**rec, "archive": front, "time": time.strftime("%Y-%m-%dT%H:%M:%S")}) + "\n")
        self.log(f"{rec['round']:3d} {rec['used_s']:6.1f}s {p.action:8s} {rec['text']}  ({p.why})")
        return rec

    def runs(self) -> list[Run]:
        """The stimuli of the search: the task's own and the counterexamples, newest ones if there are many."""
        return (self.first_runs or self.task.runs(self.seed)) + self.counterexamples[-8:]

    # -- networks -----------------------------------------------------------------------------------------
    def _netlists(self, p: Proposal, rec: dict[str, Any]) -> str:
        what = f"sketch {check_sketch(p.sketch, self.task).name}" if p.sketch else f"{p.parts} parts"
        new = self._search(p, p.seconds)
        rec["found"] = len(new)
        text = f"{what}: {len(new)} new networks"
        if new:
            lat = sorted({k.latency_gt for k in new})
            text += f", {sum(k.tolerant for k in new)} of them tolerant, latencies {lat} gt"
        return text

    def _search(self, p: Proposal, seconds: float) -> list[Known]:
        task, runs = self.task, self.runs()
        pitch = 0 if task.link else wanted_pitch(task)
        # half of the time for networks that a narrow stack has room for (see ``width_allows``)
        special = [{"no_side": True}] if pitch == 1 else [{"no_lock": True}] if pitch == 2 and task.spec.fsm else []
        # The first search for a size does without constant levels: every redstone block needs room for itself and a
        # wire, so these networks are harder to place, and they would take the time of the others.
        again = any(r["action"] == "netlists" and not r["sketch"] and r["parts"] == p.parts for r in self.records)
        ways = [{"consts": c, **x} for c in (task.consts if again else task.consts[:1]) for x in ({}, *special)]
        how: dict[str, Any] = dict(kinds=task.kinds, max_loss=task.max_loss, seconds=seconds / len(ways),
                                   threads=self.threads, seed=self.seed + 1 + len(self.records), want=4000, slack=3,
                                   w_yield=2 if "level" in task.modes.values() else 6, t_hi=6, t_lo=.5, sweep=200_000)
        if p.slow:
            how |= dict(t_lo=.3, sweep=600_000)
        if p.sketch:
            s = check_sketch(p.sketch, task)
            nets = dsl.fill(s, runs, task.modes, **{**how, "seconds": seconds}, consts=task.consts[-1])
            origin = f"from sketch ({p.author})"
        else:
            modes = {q: task.modes[q] for q in task.outs}
            nets = [n for x in ways for n in search_netlists(p.parts, task.ins, modes, runs, **how, **x)]
            origin = "from scratch"
        have, new = {_id(k.net) for k in self.known}, []
        tolerant = [n for n in nets if n.tolerance >= .9]
        for n in tolerant[:800] if len(tolerant) >= 10 else sorted(nets, key=lambda n: -n.tolerance)[:150]:
            if _id(n) not in have:
                have.add(_id(n))
                latency, _ = task.measure(lambda order, seed, n=n: dsl.netlist_simulator(n, order, seed), 1)
                new.append(Known(n, origin, latency))
        self.known += new
        return new

    # -- layouts --------------------------------------------------------------------------------------------
    def _candidates(self, p: Proposal, rec: dict[str, Any]
                    ) -> tuple[Callable[[], list[Known]], Coord, Stacking, dsl.Sketch | None]:
        """A request to place something: function that lists the networks for it, best first, and where to put them."""
        sk, mine = None, lambda k: True
        if p.sketch:
            sk = check_sketch(p.sketch, self.task)
            have = {_id(k.net) for k in self.known}
            self._search(p, p.seconds / 3)
            origin, complete = f"from sketch ({p.author})", sk.complete
            mine = lambda k: k.origin == origin and (complete or _id(k.net) not in have)  # noqa: E731
        box, tiling = p.box or sk.box, p.tiling or (sk and sk.tiling) or dict(NO_TILING)
        rec["box"], rec["tiling"] = box, tiling
        doubt = Counter(tuple(r["unproved_recipe"]) for r in self.records if r.get("unproved_recipe"))
        fits = lambda k: mine(k) and k.may_fit(box, tiling, bool(self.task.link))  # noqa: E731
        return lambda: placeable(filter(fits, self.known), p.max_latency_gt, None if p.sketch else p.parts, doubt), \
            box, tiling, sk

    @staticmethod
    def _where(p: Proposal, box: Coord, tiling: Stacking) -> str:
        return f"{place_name(box, tiling)}, latency <= {p.max_latency_gt or 'any'}" + \
            (f", at most {p.parts} parts" if p.parts and not p.sketch else "")

    def _fit(self, p: Proposal, rec: dict[str, Any]) -> str:
        """Exact placement of one network after the other until a layout holds."""
        end, task = time.monotonic() + p.seconds, self.task
        listed, box, tiling, sk = self._candidates(p, rec)
        stacked, name, where = tiling["kind"] != "none", place_name(box, tiling), self._where(p, box, tiling)
        ins, outs = task.in_ports(box, tiling), task.out_ports(box, tiling)
        for q in (*ins, *outs) if sk else ():
            q.cells = sk.port_cells(q.name, box, isinstance(q, InPort)) or q.cells
        fixed = {c: [b] for c, b in sk.fixed.items()} if sk else None
        bound = bool(sk and (sk.fixed or sk.ports))        # then "does not fit" only holds for this sketch
        count: Counter[str] = Counter()
        with multiprocessing.get_context("fork").Pool(self.threads) as pool:
            nets = self._sound(pool, listed, int(self.threads * p.seconds / self.FIT_SECONDS), end - p.seconds / 2, rec)
            nets.sort(key=lambda k: k.fits.get(name, 0.0))
            jobs = [(i, k.net, box, ins, outs, dict(tiling), dict(
                link=task.link if stacked else None, exact=bool(k.net.slack) or task.analog_out, domains=fixed,
                name=self.spec.name, seed=self.seed + 100 * len(self.records) + i),
                max(5 * self.FIT_SECONDS, 2 * k.fits.get(name, 0.0)), end)
                for i, k in enumerate(nets)]
            for i, r in pool.imap_unordered(_fit_one, jobs):
                k = nets[i]
                if r is None:
                    continue
                count[r.status] += 1
                if r.status == "INFEASIBLE":
                    if not bound:
                        k.fits[name] = NO_FIT
                    continue
                k.fits[name] = max(k.fits.get(name, 0.0), r.stats.get("wall_s", 0.0))
                if r.found is None:
                    continue
                rec["found"] += 1
                v = task.verify(r.found, box, tiling)
                if not v.ok:
                    self._learn(v, k, rec)
                    continue
                text = self._admit(r.found, box, tiling, v, k.origin, rec)
                if rec["archived"] or "unproved" not in rec:
                    return f"{where}: {text}"
                rec["unproved_recipe"] = recipe(k.net)
        rec["fits"] = dict(count)
        if not nets:
            return f"{where}: no known network is left for this request"
        parts = [f"{count['INFEASIBLE']} networks proven not to fit"] * bool(count["INFEASIBLE"]) + \
            [f"{count['UNKNOWN']} undecided"] * bool(count["UNKNOWN"]) + \
            [f"{rec['found']} layouts not accepted"] * bool(rec["found"])
        return f"{where}: " + (", ".join(parts) or "no answer in time")

    def _sound(self, pool: Any, listed: Callable[[], list[Known]], want: int, end: float, rec: dict[str, Any]
               ) -> list[Known]:
        """Networks that hold for all input sequences and update orders, so that no time goes into placing wrong ones.
        Those that depend on wire lengths also get the lengths they tolerate, and variants with repeaters."""
        while True:
            nets = listed()
            good, new = [k for k in nets if k.sound], [k for k in nets if k.sound is None][:self.threads]
            if len(good) >= want or not new or time.monotonic() > end:
                return good[:want]
            jobs = [(self.task, k.net, k.tolerant and not self.task.analog_out, self.runs()) for k in new]
            for k, (ok, run, variants) in zip(new, pool.map(check_net, jobs)):
                k.sound = ok
                if variants:
                    k.net, have = variants[0], {_id(q.net) for q in self.known}
                    self.known += [Known(n, k.origin, k.latency_gt, sound=True) for n in variants[1:]
                                   if _id(n) not in have]
                self._teach(run, rec)

    def _place(self, p: Proposal, rec: dict[str, Any]) -> str:
        end, task = time.monotonic() + p.seconds, self.task
        listed, box, tiling, sk = self._candidates(p, rec)
        ranked = listed()
        # mostly the best ones, some others for a chance
        rng = random.Random(self.seed + len(self.records))
        pool = ranked[:40] + rng.sample(ranked[40:], min(20, len(ranked[40:])))
        if not pool:
            return "no known network fits this request"
        stacked, where = tiling["kind"] != "none", self._where(p, box, tiling)
        ins, outs = task.in_ports(box, tiling), task.out_ports(box, tiling)
        fixed = {}
        if sk:
            fixed = {"fixed": [_raw(c, b) for c, b in sk.fixed.items()]}
            for q in (*ins, *outs):
                q.cells = sk.port_cells(q.name, box, isinstance(q, InPort)) or q.cells
        # large boxes need more air, or the dust of the random start layout joins up into one net
        palette = {**PALETTE_WIRES, "AIR": 14, "DUST": 4} if box[0] * box[1] * box[2] > 180 else PALETTE_WIRES
        for k in range(6):
            left = end - time.monotonic()
            if left < 1 or not pool:
                break
            notes: list[str] = []
            found = place(PlaceJob(box, [q.net for q in pool], ins, outs, self.runs(), tiling, palette,
                                   task.link if stacked else None, left, self.threads,
                                   self.seed + 1000 * len(self.records) + k,
                                   {"stop_after": 1, "verbose": True, "sweep": 300_000, **fixed}),
                          self.spec.name, notes)
            low = self._rank(pool, notes)
            if not found:
                rec["lowest"] = low
                text = f"{where}: no layout" + (f", {rec['found']} refuted" if rec["found"] else "")
                return text if low is None else \
                    f"{text}; the best try lacks about {max(1, round(low / 5))} connections"
            f, entry = found[-1], pool[found[-1].stats["netlist"]]
            rec["found"] += 1
            v = task.verify(f, box, tiling)
            if v.ok:
                texts = [self._admit(f, box, tiling, v, entry.origin, rec)]
                if "unproved" in rec:
                    rec["unproved_recipe"] = recipe(entry.net)
                elif not rec["archived"] and (left := end - time.monotonic()) > 10:
                    texts += self._tighten(f, box, tiling, entry.net, entry.origin, rec, left)
                return f"{where}: " + "; ".join(texts)
            self._learn(v, entry, rec)
            pool = [q for q in pool if q.fails < 3 and q in self.known]
        return f"{where}: {rec['found']} layouts, all refuted by the checker"

    def _grow(self, p: Proposal, rec: dict[str, Any]) -> str:
        """Layouts built up window by window, one chain per process; the first complete one is then tightened."""
        end, task = time.monotonic() + p.seconds, self.task
        listed, box, tiling, sk = self._candidates(p, rec)
        if sk and sk.fixed:
            raise ValueError("grow starts from an empty box; use fit or place for sketches with fixed blocks")
        stacked, where = tiling["kind"] != "none", self._where(p, box, tiling)
        ins, outs = task.in_ports(box, tiling), task.out_ports(box, tiling)
        gaps = []
        with multiprocessing.get_context("fork").Pool(self.threads) as pool:
            easy = lambda k: wiring_effort(k.net) + sum(lo == hi for *_, lo, hi in k.net.slack)  # noqa: E731
            nets = sorted(self._sound(pool, lambda: sorted(listed(), key=easy), 2 * self.threads,
                                      end - p.seconds / 2, rec), key=easy)
            if not nets:
                return f"{where}: no known network is left for this request"
            jobs = [(nets[i % len(nets)], LayoutGrower(
                nets[i % len(nets)].net, box, ins, outs, tiling, task.link if stacked else None,
                bool(nets[i % len(nets)].net.slack) or task.analog_out, self.seed + 1000 * len(self.records) + i,
                self.spec.name), end - p.seconds / 5) for i in range(self.threads)]
            for i, (f, gap) in pool.imap_unordered(_grow_one, [(i, g, e) for i, (_, g, e) in enumerate(jobs)]):
                gaps.append(gap)
                if f is None:
                    continue
                rec["found"] += 1
                entry, v = jobs[i][0], task.verify(f, box, tiling)
                if not v.ok:
                    self._learn(v, entry, rec)
                    continue
                pool.terminate()
                texts = [self._admit(f, box, tiling, v, entry.origin, rec)]
                texts += self._tighten(f, box, tiling, entry.net, entry.origin, rec, max(30.0, end - time.monotonic()))
                return f"{where}: " + "; ".join(texts)
        low = min((g for g in gaps if g > 0), default=0)
        return f"{where}: no complete layout" + (f"; the best one lacks {low} connections" if low else "")

    @staticmethod
    def _rank(pool: Sequence[Known], notes: Sequence[str]) -> float | None:
        """Read how close each network came to a layout; returns the lowest cost."""
        lows = [(int(m[1]), float(m[2])) for x in notes if (m := re.search(r"netlist (\d+) lowest ([\d.]+)", x))]
        if not lows:
            return None
        mid = median(low for _, low in lows)
        for i, low in lows:
            k = pool[i]
            k.lead, k.tests = (k.lead * k.tests + max(-8.0, min(8.0, low - mid))) / (k.tests + 1), k.tests + 1
        return min(low for _, low in lows)

    def _admit(self, f: Found, box: Coord, tiling: Stacking, v: Verdict, provenance: str, rec: dict[str, Any],
               parent: Design | None = None) -> str:
        """Put a verified layout into the archive, provided that Z3 can prove it too."""
        f, v = self.task.tidy(f, box, tiling, v)
        net = json.dumps(asdict(dsl.network_of(f.circuit, f.inputs, f.outputs)))
        d = Design(f, box, dict(tiling), {"stack_volume": stack_volume(f, box, tiling), "max_latency_gt": v.latency_gt,
                                          "component_count": part_count(f.circuit)}, provenance, v.settle_gt, net,
                   v.next_slice, {"round": len(self.records) + 1, "check": v.reason,
                                  "steps": [*(parent.notes["steps"] if parent else []), rec["action"]]})
        rec["verified"] = d.metrics
        if self.need_z3 and not self.archive.covered(self.archive.cost(d)):
            proof = self.task.prove(f, v.settle_gt)
            if not proof.ok:
                rec["unproved"] = proof.reason
                return f"passes the exhaustive check, but Z3 says {proof.status}: {proof.reason[:120]}"
        new = self.archive.add(d)
        rec["archived"] |= new
        return ("NEW " if new else "verified, not better: ") + ", ".join(f"{k} {x}" for k, x in d.metrics.items())

    def _learn(self, v: Verdict, entry: Known | None, rec: dict[str, Any]) -> None:
        """Remember why a layout failed. Networks that fail the same input sequence without any geometry go."""
        rec.setdefault("refuted", []).append(v.reason)
        if entry:
            entry.fails += 1
        self._teach(v.counterexample, rec)

    def _teach(self, run: Run | None, rec: dict[str, Any]) -> None:
        """Add an input sequence to the stimuli and drop the networks that fail it."""
        if run is None or run in self.counterexamples:
            return
        self.counterexamples.append(run)
        rec["counterexamples"] += 1
        before = len(self.known)
        self.known = [k for k in self.known if dsl.behaves(k.net, [run], self.task.modes, seeds=3)]
        rec["dropped"] = rec.get("dropped", 0) + before - len(self.known)

    # -- improve a design ---------------------------------------------------------------------------------
    def _squeeze(self, p: Proposal, rec: dict[str, Any]) -> str:
        """Take planes out of an archived design with its network unchanged."""
        d = list(self.archive)[p.design]
        rec["key"], net = d.key, _netlist(json.loads(d.netlist))
        if any(q[0].startswith("COMP") for q in net.parts):
            net = check_net((self.task, net, False, self.runs()))[2][0]
        texts = self._tighten(d.found, d.dims, d.tiling, net, d.provenance, rec, p.seconds, d)
        return f"design {p.design}: " + ("; ".join(texts) or "no plane of blocks could be taken out")

    def _tighten(self, f: Found, box: Coord, tiling: Stacking, net: Netlist, provenance: str, rec: dict[str, Any],
                 seconds: float, parent: Design | None = None) -> list[str]:
        """Every smaller layout on the way is a candidate for the archive."""
        task, texts, stacked = self.task, [], tiling["kind"] != "none"

        def accept(g: Found, b: Coord) -> bool:
            t = resized(tiling, box, b)
            v = task.verify(g, b, t)
            if v.ok:
                texts.append(f"{place_name(b, t)}: {self._admit(g, b, t, v, provenance, rec, parent)}")
            else:
                self._learn(v, None, rec)
            return v.ok

        LayoutCompressor(net, lambda b: resized(tiling, box, b),
                         lambda b: tuple(ports(b, resized(tiling, box, b)) for ports in (task.in_ports, task.out_ports)),
                         accept,
                         task.link if stacked else None, bool(net.slack) or task.analog_out,
                         step_time=max(12.0, seconds / 8), processes=self.threads,
                         seed=self.seed + len(self.records)).run(f, box, seconds)
        return texts

    def _compress(self, p: Proposal, rec: dict[str, Any]) -> str:
        if not isinstance(self.task, TruthTask) or self.task.link:
            raise ValueError("compress works on truth tables without a carry link")
        d = list(self.archive)[p.design]
        rec["key"] = d.key
        problem = Problem.from_spec(self.spec, max(1, d.metrics["max_latency_gt"] // 2))
        start = solution_from_circuit(d.found.circuit, replace(problem, inputs=d.found.inputs, outputs=d.found.outputs))
        sides = lambda name, c, box: c in self._spots(box, d.tiling)[name]  # noqa: E731
        r = compress(problem, start, d.dims, p.seconds, tiling_for=lambda box: stacking(box, d.tiling),
                     free_ports=True, port_spots=sides, workers=self.threads, seed=self.seed + len(self.records),
                     window_time=max(2.0, p.seconds / 8))
        if not r.history:
            return f"design {p.design}: nothing gained" + (", every window proven optimal" if r.window_optimal else "")
        f = Found(r.best.circuit, list(r.best.inputs), list(r.best.outputs))
        v = self.task.verify(f, r.box, d.tiling)
        if not v.ok:
            self._learn(v, None, rec)
            return f"design {p.design}: the smaller layout was refuted: {v.reason}"
        return f"design {p.design}: " + self._admit(f, r.box, d.tiling, v, d.provenance, rec, d)

    # -- complete search of a small box -------------------------------------------------------------------
    def _spots(self, box: Coord, tiling: Stacking) -> dict[str, list[Coord]]:
        return {q.name: list(q.cells) for q in (*self.task.in_ports(box, tiling), *self.task.out_ports(box, tiling))
                if q.cells is not None}

    def _exact(self, p: Proposal, rec: dict[str, Any]) -> str:
        if self.task.link:
            raise ValueError("the complete search does not know carry links")
        sk = check_sketch(p.sketch, self.task) if p.sketch else None
        box, t = p.box or sk.box, p.tiling or (sk and sk.tiling) or dict(NO_TILING)
        rec["box"], rec["tiling"] = box, t
        where = f"box {box[0]}x{box[1]}x{box[2]}, {stack_text(t)}"
        if box[0] * box[1] * box[2] > 2 * EXACT_LIMIT:
            raise ValueError(f"{where} is too large for a complete search")
        tiling, spots = stacking(box, t), self._spots(box, t)
        if self.spec.fsm is not None:
            # race="off" leaves out no layout that is free of races, but it cannot find one either
            report, scope = diagnose_fsm(problem_from_spec(self.spec), box, tiling, port_choices=spots,
                                         time_limit_s=p.seconds, per_solve_s=p.seconds), "free of races"
            cap = None
        else:
            cap, scope = p.max_latency_gt, "without feedback"
            problem = Problem.from_spec(self.spec, max(1, cap // 2) if cap else None)
            r = solve_with_cuts(problem, box, tiling, time_limit=p.seconds * .7, port_choices=spots, race="basic",
                                workers=self.threads, seed=self.seed)
            rec["solver"] = r.stats
            if r.best is not None:
                rec["found"] = 1
                f = Found(r.best.circuit, list(r.best.inputs), list(r.best.outputs))
                v = self.task.verify(f, box, t)
                if v.ok:
                    return f"{where}: " + self._admit(f, box, t, v, "from scratch", rec)
                self._learn(v, None, rec)
                return f"{where}: the layout was refuted: {v.reason}"
            if r.status != "INFEASIBLE":
                return f"{where}: undecided after {r.stats['wall_s']:.0f} s"
            report = diagnose_table(problem, box, tiling, spots, max(2.0, p.seconds * .3), max(2.0, p.seconds * .1))
        rec["report"] = report.model_dump(mode="json")
        if report.status != "UNSAT" and self.spec.fsm is not None:
            return f"{where}: undecided ({report.status})"
        rules = [c.rule for c in report.conflict_core_summary] or ["LATTICE_ISOLATION", "PORT_FIXED"]
        limit = f" within {cap} gt" if cap else ""
        text = f"{where}: no layout {scope}{limit}. {prompts.unsat_text(report)}"
        self.impossible.append(Impossible(box, t, cap, sorted(set(rules)), text))
        return f"{where}: proven impossible {scope}{limit}; needed for the conflict: {', '.join(sorted(set(rules)))}"

    # -- layouts brought in from outside ------------------------------------------------------------------
    def bring(self, path: str | Path) -> str:
        """Start from an existing layout (a JSON file as written by ``Found.save``). It must pass the same check,
        and everything derived from it is labelled."""
        f = Found.load(path)
        meta = f.circuit.metadata
        lo, hi = f.circuit.bounding_box()
        box = tuple(meta.get("dims") or [b + 1 for b in hi])
        tiling = dict(meta.get("tiling") or NO_TILING)
        v = self.task.verify(f, box, tiling)
        if not v.ok:
            raise ValueError(f"{path} does not meet the task: {v.reason}")
        return self._admit(f, box, tiling, v, f"from start layout ({Path(path).name})",
                           {"action": "start", "archived": False})

    # -- results ---------------------------------------------------------------------------------------------
    def finish(self, timeout_s: float = 120.0) -> dict[str, Any]:
        """Export every archived design with certificates and write ``summary.md`` and ``summary.json``."""
        rows = self.archive.export(self.spec, self.out / "designs", timeout_s)
        trade = self.archive.front("stack_volume", "max_latency_gt")
        res = {"task": self.spec.name, "rounds": len(self.records),
               "seconds": round(sum(r["used_s"] for r in self.records)),
               "counterexamples": len(self.counterexamples), "bounds": self.bounds,
               "volume_latency_front": [self.archive.cost(d) for d in trade], "designs": rows,
               "impossible": [asdict(x) for x in self.impossible]}
        (self.out / "summary.json").write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
        columns = ("name", *self.archive.metrics, "stacking", "z3", "search", "provenance")
        table = ["| " + " | ".join(str(r[c]) for c in columns) + " |" for r in rows]
        (self.out / "summary.md").write_text("\n".join(
            [f"# {self.spec.name}", "", f"{res['rounds']} rounds, {res['seconds']} s of search, "
             f"{res['counterexamples']} counterexamples learned, "
             f"{len(trade)} trade-offs between volume and latency.", "",
             "| " + " | ".join(columns) + " |", "|---" * len(columns) + "|", *table, "",
             *(f"- {b}" for b in self.bounds),
             *(f"- {x.text.splitlines()[0]}" for x in self.impossible)]) + "\n", encoding="utf-8")
        return res


# -- work done in other processes ------------------------------------------------------------------------------
def check_net(job: tuple[Task, Netlist, bool, list[Run]]) -> tuple[bool, Run | None, list[Netlist]]:
    """(sound, counterexample, variants with their tick priorities and loss rules, the network itself first). The rules
    rest on the stimuli only, which is enough: every layout is checked in full."""
    task, net, tolerant, runs = job
    ok, run = task.sound(net)
    if tolerant or all(p[0] == "TORCH" for p in net.parts):
        return ok, run, []
    quick = lambda n: dsl.behaves(n, runs, task.modes, seeds=1)  # noqa: E731
    ways = tick_variants(net, lambda n: quick(n) and task.sound(n)[0])[:3]
    if not ways:
        return False, run, []
    if any(p[0].startswith("COMP") for p in net.parts):
        more = (n for n in repeater_variants(net) if quick(n) and task.sound(n)[0])
        const = any(p[3] or p[5] for p in net.parts)        # only the slower way also learns which levels will do
        ways = [not const and loss_orders(n, quick) or loss_rules(n, quick, walk=400) or loss_ranges(n, quick, limit=60)
                for n in [*ways, *islice(more, 4)]]
    return True, None, ways


def _fit_one(job: tuple) -> tuple[int, EmbedResult | None]:
    i, net, box, ins, outs, tiling, options, seconds, end = job
    left = min(seconds, end - time.monotonic())
    return i, embed(net, box, ins, outs, tiling, time_limit=left, **options) if left > 2 else None


def _grow_one(job: tuple[int, LayoutGrower, float]) -> tuple[int, tuple[Found | None, int]]:
    i, grower, end = job
    return i, (grower.run(max(1.0, end - time.monotonic())), grower.missing)


def _netlist(d: Mapping[str, Any]) -> Netlist:
    return Netlist(**{**d, "inputs": tuple(d["inputs"]), "outputs": tuple(d["outputs"])})


def _id(n: Netlist) -> str:
    return json.dumps([n.parts, n.outs, n.faces])


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Search for Pareto-optimal designs of a task file.")
    ap.add_argument("spec")
    ap.add_argument("--minutes", type=float, default=10)
    ap.add_argument("--out", help="directory; an existing run there is continued (default: results/<name>)")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sketch", help="file with a sketch to start from (results are labelled as such)")
    ap.add_argument("--start", action="append", default=[], help="layout JSON to improve (labelled as such)")
    ap.add_argument("--llm", action="store_true", help="let Claude choose the steps (ANTHROPIC_API_KEY; costs money)")
    ap.add_argument("--model", default="claude-opus-5-6")
    ap.add_argument("--effort", default="high", choices=["low", "medium", "high", "xhigh", "max"])
    a = ap.parse_args(argv)
    spec = CircuitSpec.from_yaml(a.spec)
    architect: Architect = OfflineArchitect(a.seed)
    if a.llm:
        architect = LLMArchitect(AnthropicClient(a.model, a.effort), architect)
    o = Orchestrator(spec, a.out or f"results/{spec.name}", architect, threads=a.threads, seed=a.seed)
    print(f"{spec.name}: " + "; ".join(o.bounds) + (f"; continuing after round {len(o.records)}" if o.records else ""))
    for path in a.start:
        print(f"{path}: {o.bring(path)}")
    first = []
    if a.sketch:
        text = Path(a.sketch).read_text(encoding="utf-8")
        sk = check_sketch(text, o.task)
        first = [Proposal("place" if sk.box else "netlists", "given sketch", 30 * a.minutes, sketch=text,
                          author="human")]
    o.run(a.minutes, first)
    res = o.finish()
    print((o.out / "summary.md").read_text(encoding="utf-8"))
    ok = bool(res["designs"]) and all(r["z3"] == "proved" and r["search"] == "proved" for r in res["designs"])
    return 0 if ok else 1


__all__ = ["AnthropicClient", "Architect", "Impossible", "Known", "LLMArchitect", "LLMClient", "OfflineArchitect",
           "Orchestrator", "Proposal", "ScriptedClient", "View", "check_sketch", "diagnose_table",
           "geometries", "main", "parse_reply"]

if __name__ == "__main__":
    raise SystemExit(main())
