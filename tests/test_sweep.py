"""Small networks, placed box by box (``src.meta_agent.sweep``)."""
from pathlib import Path

import pytest

from src.core.spec import CircuitSpec
from src.meta_agent.pareto_archive import ParetoArchive
from src.meta_agent.sweep import Sweep, family
from src.solver.place_route import Netlist, loss_rules

ROOT = Path(__file__).parents[1]


def spec(name):
    return CircuitSpec.from_yaml(ROOT / f"configs/benchmarks/{name}.yaml")


#: A - B or B - A
XOR = Netlist([["COMP_SUB", 1, [[2, 0]], 0, [[3, 0]], 0], ["COMP_SUB", 1, [[3, 0]], 0, [[2, 0]], 0]],
              [[[0, 0], [1, 0]]], inputs=("A", "B"), outputs=("S",))


def test_networks_of_a_family_differ_in_wire_lengths_only():
    longer = Netlist([["COMP_SUB", 1, [[2, 3]], 0, [[3, 1]], 0], ["COMP_SUB", 1, [[3, 0]], 0, [[2, 0]], 0]], XOR.outs)
    other = Netlist([["COMP_CMP", *XOR.parts[0][1:]], XOR.parts[1]], XOR.outs)
    assert family(XOR) == family(longer) != family(other)


def test_the_search_finds_an_exclusive_or_of_two_parts():
    s = Sweep(spec("xor"), threads=2, log=lambda line: None)
    nets = s.networks([2], latency_gt=2, seconds=4, most=2)
    assert nets and all(n.latency_gt <= 2 and len(n.parts) >= 2 for n in nets)
    assert min(len(n.parts) for n in nets) == 2


def test_what_comes_out_is_checked_and_what_does_not_fit_is_counted(tmp_path):
    lines = []
    s = Sweep(spec("xor"), threads=2, log=lines.append)
    net = loss_rules(XOR, lambda n: s.task.sound(n)[0], walk=200)
    archive = ParetoArchive(path=tmp_path / "archive.json")
    s.places = lambda below: [((2, 4, 5), {"kind": "shift", "axis": "y", "pitch": 4})]
    count = s.run([net], 41, .8, archive, seconds=40)
    assert count == {"found": 1} and len(archive) == 1
    d, = archive
    assert d.metrics["stack_volume"] <= 40 and d.metrics["max_latency_gt"] == 2 and "NEW" in lines[-1]
    assert s.task.verify(d.found, d.dims, d.tiling).ok
    s.places = lambda below: [((2, 2, 3), {"kind": "shift", "axis": "y", "pitch": 2}),
                              ((9, 9, 9), {"kind": "shift", "axis": "y", "pitch": 9})]
    assert s.run([net], 40, .5, archive) == {"does not fit": 1, "no longer of interest": 1}


@pytest.mark.parametrize("side", [0, 2])
def test_loss_rules_cover_constant_levels(side):
    """``(X | constant) >= CLK`` with X like CLK needs a constant below the level of CLK, whatever that is."""
    net = Netlist([["COMP_CMP", 1, [[1, 0]], 9, [[1, side]], 0]], [[[0, 0]]], inputs=("CLK",), outputs=("Q",))

    def works(n):
        (_, _, ((_, rear),), const, ((_, low),), _), = n.parts
        return rear <= low and const < 15 - low

    got = loss_rules(net, works)
    for q in got.slack:
        assert 0 <= q[3] <= q[4] <= 14
    assert [0, 2, 2] in [q[:3] for q in got.slack]          # the redstone block is the source after the last port
    pins = {(0, 2, 1): 0, (0, 4, 1): 4, (0, 2, 2): 14}
    assert all(sum(pins[tuple(q)] for q in a) >= sum(pins[tuple(q)] for q in b) + k for a, b, k in got.orders)
