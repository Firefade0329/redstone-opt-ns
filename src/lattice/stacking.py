"""Where the copies of a stacked module stand: one definition for all searches and checks.

A stacking is a mapping with

* ``kind``: ``none``, ``shift`` (every copy is the module moved on), or a pair of alternating slices whose odd
  copies are reflected (``mirror_x``, ``mirror_z``) or turned by 180 degrees about the vertical (``turn``) inside
  the box of the module;
* ``axis``: ``x`` (default, slices side by side) or ``y`` (a tower);
* ``pitch``: blocks per slice along that axis;
* ``dy``, ``dz`` for rows or ``dx``, ``dz`` for towers: sideways offset, from one copy to the next for ``shift`` and
  of all odd copies for pairs.

The boxes of neighbouring copies may overlap: slices then interlock, and only cells that are filled in one of them
must be empty in the other. A turn needs no offset, because two copies that are turned into each other always share
their centre: give the module the common outline of both as its box.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ..core.types import Coord
from .symmetry import Transform

#: kind -> (reflect along x, reflect along z) for the odd copies
PAIRS: dict[str, tuple[bool, bool]] = {"mirror_x": (True, False), "mirror_z": (False, True), "turn": (True, True)}
KINDS = ("shift", *PAIRS)

Stacking = Mapping[str, Any]


def axis(t: Stacking) -> int:
    """0 for rows along x, 1 for towers."""
    return "xy".index(t.get("axis", "x"))


def step(t: Stacking) -> Coord:
    """The pitch along the axis together with the sideways offset."""
    s = [t.get("dx", 0), t.get("dy", 0), t.get("dz", 0)]
    s[axis(t)] = t["pitch"]
    return (s[0], s[1], s[2])


def period(t: Stacking) -> Coord:
    """The shortest translation that maps the stack onto itself."""
    if t["kind"] == "shift":
        return step(t)
    p = [0, 0, 0]
    p[axis(t)] = 2 * t["pitch"]
    return (p[0], p[1], p[2])


def copy_at(dims: Coord, t: Stacking, k: int) -> Transform:
    """From module coordinates (the box ``0..dims-1``) to those of copy ``k``."""
    if t["kind"] == "none":
        if k:
            raise ValueError("a free-standing module has no copies")
        return Transform()
    s = step(t)
    if t["kind"] == "shift":
        return Transform(shift=(k * s[0], k * s[1], k * s[2]))
    odd = k % 2
    mx, mz = PAIRS[t["kind"]] if odd else (False, False)
    at = [odd * x for x in s]
    at[axis(t)] = k * t["pitch"]
    return Transform(mirror_x=mx, mirror_z=mz, shift=(at[0] + mx * (dims[0] - 1), at[1], at[2] + mz * (dims[2] - 1)))


def copies_near(dims: Coord, t: Stacking, reach: int = 3) -> list[tuple[int, Transform]]:
    """All other copies ``(k, placement)`` whose box comes within ``reach`` cells of the module's, nearest first."""
    if t["kind"] == "none":
        return []
    a = axis(t)
    far = (dims[a] + reach) // t["pitch"] + 1
    out = []
    for k in sorted((k for k in range(-far, far + 1) if k), key=lambda k: (abs(k), k)):
        g = copy_at(dims, t, k)
        ends = g.coord((0, 0, 0)), g.coord((dims[0] - 1, dims[1] - 1, dims[2] - 1))
        if all(min(p, q) <= m - 1 + reach and max(p, q) >= -reach for p, q, m in zip(*ends, dims)):
            out.append((k, g))
    return out


def interlocking(dims: Coord, t: Stacking) -> bool:
    """Do the boxes of two copies overlap?"""
    return bool(copies_near(dims, t, 0))


def box_volume(dims: Coord, t: Stacking) -> int:
    """Blocks per slice if the module fills its box: pitch times the common outline seen along the axis."""
    if t["kind"] == "none":
        return dims[0] * dims[1] * dims[2]
    a, s, v = axis(t), step(t), t["pitch"]
    for i in range(3):
        if i != a:
            v *= dims[i] + (abs(s[i]) if t["kind"] != "shift" else 0)
    return v


__all__ = ["KINDS", "PAIRS", "Stacking", "axis", "box_volume", "copies_near", "copy_at", "interlocking", "period",
           "step"]
