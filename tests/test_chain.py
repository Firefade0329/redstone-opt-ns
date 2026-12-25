"""Torch wear in long ripple chains: the bound has to cover whatever a simulated chain does."""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pytest

from src.core import BlockType
from src.core.spec import CircuitSpec
from src.meta_agent.task import Task
from src.physics.simulator import StaticRedstoneSimulator
from src.solver.anneal import Found
from src.verifier import RippleChain
from src.verifier.chain import _repeated

ROOT = Path(__file__).parents[1]
ADDERS = ROOT / "results/phase4/full_adder_slice/designs"
TASK = Task.of(CircuitSpec.from_yaml(ROOT / "configs/benchmarks/full_adder_slice.yaml"))


def chain(name: str) -> tuple[RippleChain, Found]:
    f = Found.load(ADDERS / f"{name}.json")
    step = tuple(f.circuit.metadata["next_slice"])
    return RippleChain(f.circuit, f.inputs, f.outputs, TASK.link, step, TASK.settle), f


@pytest.mark.parametrize("name, n, burns_at", [("full_adder_slice_v180_t8_n6", 5, 6), ("full_adder_slice_v150_t10_n6", 3, 7)])
def test_no_simulated_chain_is_worse_than_the_bound(name, n, burns_at):
    ripple, f = chain(name)
    bound = ripple.limit(longest=n, burns_at=burns_at)
    assert bound.safe == n and [w.slices for w in bound.wear] == list(range(1, n + 1))
    world, ins, outs = TASK.stack(f, ripple.step, n)
    rng, most, last = random.Random(5), 0, 0
    for seed in range(4):
        sim = StaticRedstoneSimulator(world, ins, outs, order="random", seed=seed)
        torches = [c.index for c in sim.net.comps if c.kind is BlockType.TORCH]
        for _ in range(40):
            x, before = {p.name: rng.choice((0, 15)) for p in ins}, None
            for t in range(TASK.settle * n):
                sim.step(x)
                if (now := tuple(sim.state.out)) != before and before is not None:
                    last = max(last, t)
                before = now
            offs = [sim.state.offs[i] for i in torches]
            most = max([most, *(sum(0 <= b - a <= 60 for b in o) for o in offs for a in o)])
    assert 2 <= most <= bound.wear[-1].switch_offs
    assert last <= bound.wear[-1].quiet_gt


def test_the_count_stops_where_a_torch_may_burn_out():
    ripple, _ = chain("full_adder_slice_v180_t8_n6")
    r = ripple.limit(burns_at=5)
    assert r.safe == 4 and r.wear[-1].slices == r.wear[-1].switch_offs == 5
    assert ripple.limit(budget=1000).safe == 1            # out of memory: only what was finished counts


def test_changes_that_follow_each_other_add_up():
    # one torch that goes out in gt 2 and in gt 10 after every change
    most = np.zeros((11, 1, 61), int)
    for t in range(11):
        for k in range(61):
            most[t, 0, k] = sum(t - k <= x <= t for x in (2, 10))
    assert _repeated(most, 100, 60) == 2
    assert _repeated(most, 60, 60) == 3                    # 2, 10, 62
    assert _repeated(most, 30, 60) == 5                    # 2, 10, 32, 40, 62
    assert _repeated(most, 24, 60) == 6                    # 2, 10, 26, 34, 50, 58


@pytest.mark.slow
def test_published_adders_state_their_limit():
    rows = {r["name"]: r for r in json.loads((ADDERS / "summary.json").read_text())}
    for name, safe in (("full_adder_slice_v180_t8_n6", 7), ("full_adder_slice_v150_t10_n6", 4)):
        ripple, f = chain(name)
        assert f"up to {safe} slices" in rows[name]["stack_does"] == TASK.stack_does(f, ripple.step)
