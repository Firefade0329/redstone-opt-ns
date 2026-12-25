"""Compare our event simulator with MCHPRS on random layouts driven by levers.

    python scripts/oracle/compare.py <path to mchprs_oracle> [--want 2000] [--seed 0]

Only order-independent runs count: where shuffled ties change the outcome there is no single right
answer. Runs with a burnt-out torch are skipped too, MCHPRS does not model burn-out. MCHPRS works in
steps of 2 gt, so all levers flip on even gt.
"""
from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.core import BlockType, PortSpec, block  # noqa: E402
from src.physics.simulator import StaticRedstoneSimulator  # noqa: E402
from tests.test_simulator_fuzz import random_circuit  # noqa: E402

SETTLE, SHUFFLES = 60, 8
TRACKED = {BlockType.DUST, BlockType.TORCH, BlockType.REPEATER, BlockType.COMP_CMP, BlockType.COMP_SUB}


def make_case(seed: int):
    """Random core at x >= 0; up to three lever + repeater feeds enter it from the west."""
    rng = random.Random(seed)
    c = random_circuit(rng)
    depth = c.bounding_box()[1][2]
    y = rng.randint(1, 2)
    levers, ports = [], []
    for z in range(rng.randint(0, 1), depth + 1, 2):
        c.set((-1, y - 1, z), block("SOLID"))
        c.set((-2, y - 1, z), block("SOLID"))
        c.set((-1, y, z), block("REPEATER", "E", rng.randint(1, 2)))
        levers.append((-2, y, z))
        ports.append(PortSpec(name=f"L{len(ports)}", coord=(-1, y, z), drive_mode="rear_feed"))
    if not levers or sum(b.block_type in TRACKED for b in c.blocks.values()) < len(levers) + 3:
        return None
    flips: list[list[int]] = []
    while len(flips) < 60:
        flips.append([i for i in range(len(levers)) if rng.random() < 0.6])
        flips += [[] for _ in range(rng.choice([0, 1, 1, 2, 2, 3, 4, 7, 12]))]
    return c, levers, ports, flips


def ours(c, ports, flips, order, seed=0):
    sim = StaticRedstoneSimulator(c, ports, order=order, seed=seed)
    level = [0] * len(ports)
    for _ in range(2 * SETTLE + 1):          # MCHPRS has made SETTLE + 1 steps when it reports step 0
        sim.step()
    out = []
    for f in flips:
        for i in f:
            level[i] ^= 15
        snap = sim.step({p.name: v for p, v in zip(ports, level)})
        out.append([{**snap.dust, **snap.comps}[p] for p, b in c.blocks.items() if b.block_type in TRACKED])
        if sim.step().burned_out:
            return None
    return out


def to_line(c, levers, flips) -> str:
    blocks = [[*p, b.block_type.name, b.direction.value, b.delay, int(b.dust_dot)] for p, b in c.blocks.items()]
    return json.dumps({"blocks": blocks, "levers": levers, "flips": flips, "settle": SETTLE})


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("oracle")
    ap.add_argument("--want", type=int, default=2000, help="active order-independent runs to compare")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    stats: Counter[str] = Counter()
    batch, seed = [], a.seed
    while stats["active"] < a.want:
        case, seed = make_case(seed), seed + 1
        if case is None:
            stats["too small"] += 1
            continue
        c, levers, ports, flips = case
        ref = ours(c, ports, flips, "fifo")
        if ref is None:
            stats["burnt torch"] += 1
        elif any(ours(c, ports, flips, "random", s) != ref for s in range(SHUFFLES)):
            stats["order dependent"] += 1
        else:
            stats["active" if any(r != ref[0] for r in ref) else "idle"] += 1
            batch.append((seed - 1, case, ref))

    text = "\n".join(to_line(c, lv, fl) for _, (c, lv, _, fl), _ in batch) + "\n"
    res = subprocess.run([a.oracle], input=text, capture_output=True, text=True, check=True)
    bad = 0
    for (s, (c, levers, ports, flips), ref), line in zip(batch, res.stdout.splitlines(), strict=True):
        got = json.loads(line)
        if got == ref:
            continue
        if any(ours(c, ports, flips, "random", k) != ref for k in range(100, 160)):
            stats["order dependent (rare tie)"] += 1
            continue
        bad += 1
        if bad <= 5:
            k = next(i for i in range(len(ref)) if got[i] != ref[i])
            cells = [p for p, b in c.blocks.items() if b.block_type in TRACKED]
            diff = {p: (x, y) for p, x, y in zip(cells, ref[k], got[k]) if x != y}
            print(f"\nseed {s}, step {k} ({2 * k} gt): (ours, MCHPRS) = {diff}\nlevers {levers}, flips "
                  f"{[(i, f) for i, f in enumerate(flips[:k + 1]) if f]}, x starts at {c.bounding_box()[0][0]}")
            print("\n--\n".join(c.to_layers()))
    print(f"\nseeds {a.seed}..{seed - 1}: {dict(stats)}; compared {len(batch)}, disagreements {bad}")
    return bad > 0


if __name__ == "__main__":
    raise SystemExit(main())
