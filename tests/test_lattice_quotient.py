import random
from itertools import product

import pytest

from src.core import Circuit, LatticeSpec, PortSpec, block
from src.core.types import add_coord
from src.lattice import (Lattice, Transform, ab_pair, box_symmetries, canonical_form, canonical_key, cross_couplings,
                         is_lex_leader, isolation_check, neighbor_offsets, port_placements, tiled_simulation_check,
                         tiled_world)
from src.lattice.symmetry import ORIENTATIONS
from src.physics.rules import PlacementError, compile_netlist

BOX = list(product(range(-5, 6), repeat=3))


# -- lattice arithmetic ---------------------------------------------------------------------------
@pytest.mark.parametrize("basis", [
    [], [(2, 0, 0)], [(-3, 1, 2)], [(0, 0, -4)], [(1, 1, 0), (0, 2, 3)], [(0, 3, 1), (0, 1, 2)],
    [(2, 0, 0), (1, 3, 0), (0, 1, 2)], [(1, 2, 3), (-2, 1, 0), (3, -1, 2)]])
def test_canon_is_a_unique_class_representative(basis):
    lat = Lattice(basis)
    rng = random.Random(1)
    for c in rng.sample(BOX, 200):
        rep, n = lat.decompose(c)
        assert add_coord(rep, lat.point(n)) == c
        shift = lat.point([rng.randint(-4, 4) for _ in basis])
        assert lat.canon(add_coord(c, shift)) == rep


def test_canon_classes_match_brute_force_membership():
    lat = Lattice([(2, 1, 0), (0, 3, 1)])
    points = {lat.point(n) for n in product(range(-15, 16), repeat=2)}
    rng = random.Random(2)
    for _ in range(2000):
        a, b = rng.choice(BOX), rng.choice(BOX)
        assert lat.congruent(a, b) == (tuple(p - q for p, q in zip(a, b)) in points)


def test_rank3_class_count_is_the_determinant():
    lat = Lattice([(1, 2, 3), (-2, 1, 0), (3, -1, 2)])
    assert lat.stack_volume() == 7
    assert len(set(lat.representatives())) == 7 == len({lat.canon(c) for c in BOX})


def test_dependent_basis_is_rejected():
    with pytest.raises(ValueError, match="dependent"):
        Lattice([(1, 2, 0), (2, 4, 0)])


def test_lattices_compare_as_point_sets():
    assert Lattice([(2, 0, 0), (0, 0, 3)]) == Lattice([(2, 0, 3), (-2, 0, 0)])
    assert Lattice([(2, 0, 0)]) != Lattice([(4, 0, 0)])


def test_points_near_matches_brute_force():
    lat = Lattice([(1, 1, 0), (0, 2, 3)])
    lo, hi = (-3, -4, -5), (4, 3, 6)
    want = {p for n in product(range(-20, 21), repeat=2) if any(p := lat.point(n))
            and all(lo[i] <= p[i] <= hi[i] for i in range(3))}
    assert set(lat.points_near(lo, hi)) == want


# -- volume and collisions --------------------------------------------------------------------------
def bar(*cells):
    return Circuit(blocks={c: block("SOLID") for c in cells})


def test_stack_volume_by_rank():
    c = bar((0, 0, 0), (2, 1, 4))                               # 3 x 2 x 5
    assert Lattice().stack_volume(c) == 30
    assert Lattice([(1, 0, 0)]).stack_volume(c) == 10            # a sparse module may interlock
    assert Lattice([(1, 1, 0)]).stack_volume(c) == 10            # shearing the stack is free
    assert Lattice([(2, 0, 0), (0, 0, 3)]).stack_volume(c) == 12  # 6 columns, 2 high
    assert Lattice([(2, 0, 0), (0, 2, 0), (1, 0, 3)]).stack_volume(c) == 12


def test_collisions_allow_interlocking_shapes():
    hook = bar((0, 0, 0), (1, 1, 0))
    assert Lattice([(1, 0, 0)]).collisions(hook) == []
    assert Lattice([(1, 1, 0)]).collisions(hook) == [((0, 0, 0), (1, 1, 0))]


def test_lattice_from_spec():
    assert Lattice.from_spec(LatticeSpec(type="lattice_1d", basis=[(2, 0, 0)])).rank == 1


def test_neighbor_offsets_cover_every_close_copy():
    c = bar((0, 0, 0), (0, 2, 3))
    lat = Lattice([(1, 1, 0), (0, 0, 4)])
    got = set(neighbor_offsets(lat, c))
    for n in product(range(-8, 9), repeat=2):
        g = lat.point(n)
        close = any(max(abs(a[i] + g[i] - b[i]) for i in range(3)) <= 2 for a in c.blocks for b in c.blocks)
        assert (g in got) == (close and any(g))


# -- isolation ----------------------------------------------------------------------------------------
def inp(name, c, **kw):
    return PortSpec(name=name, coord=c, **kw)


WIRE = Circuit.from_layers(["##\n##\n##", "++\n1v\n++"])         # one column, runs south
A, Q = inp("A", (0, 1, 0)), inp("Q", (0, 1, 2))


def test_adjacent_dust_lines_couple_and_spaced_ones_do_not():
    close = cross_couplings(WIRE, [A], [Q], Lattice([(1, 0, 0)]))
    assert {(c.reader, c.pin, c.source_copy) for c in close} >= {((0, 1, 0), "feed", "+1,0,0"), ((0, 1, 2), "feed", "-1,0,0")}
    assert isolation_check(WIRE, [A], [Q], Lattice([(2, 0, 0)])).ok


def test_solid_wall_neighbour_changes_the_reads_without_a_foreign_signal():
    # the neighbour's floor block sits above our lower dust and cuts the staircase
    stairs = Circuit(blocks={(0, 0, 0): block("SOLID"), (0, 1, 0): block("DUST"),
                             (0, 1, 1): block("SOLID"), (0, 2, 1): block("DUST")})
    roof = {"roof": (0, 2, 0)}
    rep = isolation_check(stairs, [inp("A", (0, 1, 0))], [inp("Q", (0, 2, 1))], roof)
    cut = [d for d in rep.differences if d.reader == (0, 2, 1) and d.pin == "feed"]
    assert cut and cut[0].alone == ("dust (0, 1, 0)",) and cut[0].tiled == ()


def test_strong_power_through_a_neighbours_block_is_found():
    # our repeater drives the neighbour's block, whose dust then sees our signal
    m = Circuit(blocks={(0, 0, 0): block("SOLID"), (0, 1, 0): block("REPEATER", "E"),
                        (-1, 1, 0): block("SOLID"), (-1, 2, 0): block("DUST")})
    lat = Lattice([(2, 0, 0)])
    hits = cross_couplings(m, [inp("A", (0, 1, 0))], [], lat)
    assert {(c.reader, c.pin, c.source_copy, c.source) for c in hits} == {
        ((-1, 2, 0), "direct", "-2,0,0", (0, 1, 0)),             # dust on the block both copies share
        ((0, 1, 0), "rear", "-2,0,0", (0, 1, 0))}                 # and our own repeater reads it too


def test_support_from_a_neighbour_is_reported_when_missing():
    floating = Circuit(blocks={(0, 0, 0): block("SOLID"), (1, 1, 0): block("DUST")})
    assert not isolation_check(floating, copies={"far": (5, 0, 0)}).ok
    rep = isolation_check(floating, copies={"r": (1, 0, 0), "far": (9, 0, 0)})
    assert not [d for d in rep.differences if d.pin == "placement"]


def test_shared_bus_and_carry_links_are_not_reported():
    bus = [A.model_copy(update={"shared_across_slices": True})]
    left = cross_couplings(WIRE, bus, [Q], Lattice([(1, 0, 0)]))
    assert left and all(c.reader == (0, 1, 2) for c in left)
    chain = Lattice([(0, 0, 3)])
    assert cross_couplings(WIRE, [A], [Q], chain)
    assert not cross_couplings(WIRE, [A], [Q], chain, carry_links=[{"from": "Q", "to": "A"}])
    with pytest.raises(ValueError, match="unknown ports"):
        cross_couplings(WIRE, [A], [Q], chain, shared=["nope"])


def test_overlapping_copies_are_an_error():
    with pytest.raises(PlacementError):
        tiled_world(bar((0, 0, 0), (1, 0, 0)), copies=Lattice([(1, 0, 0)]))


def test_dynamic_check_agrees_with_the_static_one():
    assert tiled_simulation_check(WIRE, [A], [Q], Lattice([(2, 0, 0)]), trials=2, steps=6, settle_gt=12) == []
    assert tiled_simulation_check(WIRE, [A], [Q], Lattice([(1, 0, 0)]), trials=3, steps=6, settle_gt=12)


# -- A/B pairs -------------------------------------------------------------------------------------------
def test_height_shifted_ab_pair_isolates_one_wide_wires():
    pair = ab_pair(WIRE, "shift_half", shift=(1, 2, 0))
    assert pair.lattice == Lattice([(2, 0, 0)])
    assert pair.collisions() == []
    assert pair.stack_volume() == 2 * 4 * 3 / 2
    assert pair.b.get((1, 3, 1)) == block("REPEATER", "S")
    assert pair.ports_b([A])[0].coord == (1, 3, 0)
    # one step up is not enough: dust climbs one block
    assert not isolation_check(ab_pair(WIRE, "shift_half", shift=(1, 1, 0)), [A], [Q]).ok
    rep = isolation_check(pair, [A], [Q])
    assert rep.ok, rep


def test_mirrored_pair_flips_directions():
    c = Circuit.from_layers(["## ##", "++ 2>"])
    p = ab_pair(c, "mirror_x", shift=(2, 0, 0))
    assert p.b.get((2, 1, 0)) == block("REPEATER", "W", 2) and p.b.get((3, 1, 0)) == block("DUST")
    z = ab_pair(WIRE, "mirror_z", shift=(1, 0, 0))
    assert z.b.get((1, 1, 1)) == block("REPEATER", "N") and z.lattice == Lattice([(2, 0, 0)])


# -- symmetry ----------------------------------------------------------------------------------------------
def random_layout(rng):
    c = Circuit()
    for v in product(range(3), range(2), range(4)):
        k = rng.choice([".", ".", "##", "++", "1>", "3v", "s<", "t^", "tu", "c^"])
        if k != ".":
            c.set(v, Circuit.from_layers([k]).get((0, 0, 0)))
    return c


def test_canonical_key_is_invariant_and_canonical_form_consistent():
    rng = random.Random(5)
    for _ in range(30):
        c = random_layout(rng)
        ports = {"A": rng.choice(c.non_air_coords())}
        t = rng.choice(ORIENTATIONS)
        t = Transform(t.mirror_x, t.mirror_z, t.turns, tuple(rng.randint(-4, 4) for _ in range(3)))
        moved, mports = t.circuit(c), {"A": t.coord(ports["A"])}
        assert canonical_key(c, ports) == canonical_key(moved, mports)
        f1, t1 = canonical_form(c, ports)
        f2, t2 = canonical_form(moved, mports)
        assert f1.blocks == f2.blocks and f1.bounding_box()[0] == (0, 0, 0)
        assert t1.coord(ports["A"]) == t2.coord(mports["A"])
        assert t1.circuit(c).blocks == f1.blocks


def test_canonical_key_separates_different_layouts():
    assert canonical_key(Circuit.from_layers(["1>"])) == canonical_key(Circuit.from_layers(["1^"]))
    assert canonical_key(Circuit.from_layers(["1>"]), group="translation") != canonical_key(
        Circuit.from_layers(["1^"]), group="translation")
    assert canonical_key(Circuit.from_layers(["1>"])) != canonical_key(Circuit.from_layers(["2>"]))
    assert canonical_key(WIRE, {"A": (0, 1, 0)}) != canonical_key(WIRE, {"A": (0, 1, 2)})


def test_transforms_match_circuit_methods_and_preserve_the_netlist():
    assert Transform(mirror_x=True).circuit(WIRE).blocks == WIRE.mirror("x").blocks
    assert Transform(turns=1).circuit(WIRE).blocks == WIRE.rotate_y(1).blocks
    rng = random.Random(6)
    for _ in range(20):
        c = random_layout(rng)
        t = rng.choice(ORIENTATIONS)
        n, m = compile_netlist(c), compile_netlist(t.circuit(c))
        where = {t.coord(x.coord): x for x in n.comps}
        for x in m.comps:
            o = where[x.coord]
            assert {m.dusts[i].coord for i in x.rear.dusts} == {t.coord(n.dusts[i].coord) for i in o.rear.dusts}
            assert {m.comps[i].coord for i in x.side.comps} == {t.coord(n.comps[i].coord) for i in o.side.comps}
            assert (x.rear.const, x.faces_diode) == (o.rear.const, o.faces_diode)


def test_box_symmetries_and_lex_leader():
    assert len(box_symmetries((3, 2, 3))) == 7 and len(box_symmetries((2, 5, 3))) == 3
    assert len(box_symmetries((3, 2, 3), Lattice([(3, 0, 0)]))) == 3
    assert box_symmetries((3, 2, 4), Lattice([(3, 1, 0)])) == [Transform(mirror_z=True, shift=(0, 0, 3))]
    dims = (2, 1, 2)
    kinds = [block("AIR"), *(block("REPEATER", d) for d in "NSEW")]
    leaders, orbits = 0, set()
    for combo in product(kinds, repeat=4):
        c = Circuit(blocks=dict(zip(product(range(2), range(1), range(2)), combo)))
        images = [c, *(t.circuit(c) for t in box_symmetries(dims))]
        orbits.add(frozenset(tuple(sorted((v, i.get(v).model_dump_json()) for v in i.blocks)) for i in images))
        leaders += is_lex_leader(c, dims)
    assert leaders == len(orbits)


def test_port_placements_drop_symmetric_duplicates():
    dims = (2, 1, 2)
    cells = list(product(range(2), range(1), range(2)))
    assert len(port_placements(dims, {"A": cells})) == 1
    assert len(port_placements(dims, {"A": cells, "B": cells})) == 2      # next to each other, or diagonal
    line = [(0, 0, z) for z in range(3)]
    assert len(port_placements((1, 1, 3), {"A": line, "B": line})) == 3
    assert len(port_placements((1, 1, 3), {"A": line, "B": line}, interchangeable=[("A", "B")])) == 2
