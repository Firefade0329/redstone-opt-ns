"""Draw layouts as isometric pictures.

::

    python scripts/render.py OUT.png results/phase3/hex_memory/designs/hex_memory_v48_t10_n4.litematic ...

Every file gets one tile. Blocks are drawn back to front; solid blocks and glass are translucent so that the wiring
behind them stays visible.
"""
from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.core.circuit import Circuit  # noqa: E402
from src.core.spec import load_physics  # noqa: E402
from src.core.types import BlockState, BlockType, Coord, Direction, opposite_dir  # noqa: E402
from src.export.litematic_io import import_litematic  # noqa: E402
from src.physics.rules import dust_points  # noqa: E402

T, D = BlockType, Direction
CELL, SS = 26, 3                         # half the width of a block, supersampling
STEP = {D.E: (1, 0, 0), D.W: (-1, 0, 0), D.S: (0, 0, 1), D.N: (0, 0, -1), D.U: (0, 1, 0), D.D: (0, -1, 0)}
FACES = {T.SOLID: (168, 172, 180, 150), T.GLASS: (176, 214, 232, 60), T.SLAB_TOP: (190, 180, 160, 120),
         T.TARGET: (232, 190, 180, 170), T.RS_BLOCK: (196, 40, 30, 255)}
RED, STONE, BODY = (214, 30, 24, 255), (205, 205, 208, 255), (120, 84, 50, 255)


class Tile:
    def __init__(self, circuit: Circuit) -> None:
        self.c = circuit
        x, y, z = (max(v[i] for v in circuit.blocks) + 1 for i in range(3))
        k = CELL * SS
        self.origin = (z * k + k, y * k * 1.15 + k)
        self.im = Image.new("RGBA", (int((x + z + 2) * k), int((x + z) * k * .58 + y * k * 1.15 + 2 * k)))

    def at(self, p: Sequence[float]) -> tuple[float, float]:
        k = CELL * SS
        x, y, z = p
        return self.origin[0] + (x - z) * k, self.origin[1] + (x + z) * k * .58 - y * k * 1.15

    def face(self, points: Sequence[Sequence[float]], color: tuple[int, int, int, int], edge: bool = True) -> None:
        layer = Image.new("RGBA", self.im.size)
        line = (60, 64, 72, min(255, color[3] + 40))
        ImageDraw.Draw(layer).polygon([self.at(p) for p in points], fill=color, outline=line if edge else None,
                                      width=SS)
        self.im.alpha_composite(layer)

    def box(self, a: Sequence[float], b: Sequence[float], color: tuple[int, int, int, int], edge: bool = True) -> None:
        """The three visible sides: top, south, east."""
        (x, y, z), (u, v, w) = a, b
        shade = lambda f: (*(int(q * f) for q in color[:3]), color[3])  # noqa: E731
        self.face([(x, y, w), (u, y, w), (u, v, w), (x, v, w)], shade(.82), edge)
        self.face([(u, y, z), (u, y, w), (u, v, w), (u, v, z)], shade(.68), edge)
        self.face([(x, v, z), (u, v, z), (u, v, w), (x, v, w)], color, edge)

    def draw(self, p: Coord, b: BlockState) -> None:
        x, y, z = p
        t = b.block_type
        if t in FACES:
            self.box((x, y + (.5 if t is T.SLAB_TOP else 0), z), (x + 1, y + 1, z + 1), FACES[t])
        elif t is T.DUST:
            points = dust_points(self.c.get, p, load_physics())
            for d, on in points.items():
                if on:
                    dx, _, dz = STEP[d]
                    ends = sorted((.5 + .5 * dx, .5)), sorted((.5 + .5 * dz, .5))
                    r = .07
                    self.face([(x + ends[0][0] - r * (dx == 0), y + .03, z + ends[1][0] - r * (dz == 0)),
                               (x + ends[0][1] + r * (dx == 0), y + .03, z + ends[1][0] - r * (dz == 0)),
                               (x + ends[0][1] + r * (dx == 0), y + .03, z + ends[1][1] + r * (dz == 0)),
                               (x + ends[0][0] - r * (dx == 0), y + .03, z + ends[1][1] + r * (dz == 0))], RED, False)
            self.face([(x + .36, y + .04, z + .36), (x + .64, y + .04, z + .36), (x + .64, y + .04, z + .64),
                       (x + .36, y + .04, z + .64)], RED, False)
        elif t is T.TORCH:
            dx, _, dz = STEP[opposite_dir(b.direction)] if b.direction is not D.U else (0, 0, 0)
            cx, cz, low = x + .5 + .28 * dx, z + .5 + .28 * dz, y + (.2 if dx or dz else 0)
            self.box((cx - .07, low, cz - .07), (cx + .07, low + .5, cz + .07), BODY, False)
            self.box((cx - .1, low + .5, cz - .1), (cx + .1, low + .7, cz + .1), (255, 70, 40, 255), False)
        else:
            self.box((x + .03, y, z + .03), (x + .97, y + .12, z + .97), STONE)
            dx, _, dz = STEP[b.direction]
            mid = (x + .5, z + .5)
            color = RED if t is T.REPEATER else (214, 140, 24, 255)
            tip, tail = (mid[0] + .36 * dx, mid[1] + .36 * dz), (mid[0] - .32 * dx, mid[1] - .32 * dz)
            w = .22
            self.face([(tip[0], y + .13, tip[1]), (tail[0] - w * dz, y + .13, tail[1] + w * dx),
                       (tail[0] + w * dz, y + .13, tail[1] - w * dx)], color, False)

    def picture(self) -> Image.Image:
        for p, b in sorted(self.c.blocks.items(), key=lambda q: (q[0][1], q[0][0] + q[0][2], q[0])):
            self.draw(p, b)
        return self.im.resize((self.im.width // SS, self.im.height // SS), Image.LANCZOS)


def main() -> None:
    cli = argparse.ArgumentParser(description="Draw layouts as isometric pictures.")
    cli.add_argument("out")
    cli.add_argument("files", nargs="+")
    cli.add_argument("--columns", type=int, default=4)
    a = cli.parse_args()
    tiles = []
    for f in a.files:
        t = Tile(import_litematic(f, foreign="drop")).picture()
        tiles.append((Path(f).stem, t.crop(t.getbbox())))
    rows = [tiles[i:i + a.columns] for i in range(0, len(tiles), a.columns)]
    gap, line, font = 30, 34, ImageFont.load_default(20)
    widths = [max(max(r[k][1].width, int(font.getlength(r[k][0]))) for r in rows if k < len(r))
              for k in range(len(rows[0]))]
    heights = [max(t.height for _, t in r) for r in rows]
    sheet = Image.new("RGB", (sum(widths) + gap * (len(widths) + 1), sum(heights) + (gap + line) * len(rows) + gap),
                      (250, 250, 252))
    pen, y = ImageDraw.Draw(sheet), gap
    for r, h in zip(rows, heights):
        x = gap
        for (name, t), w in zip(r, widths):
            sheet.paste(t, (x + (w - t.width) // 2, y + h - t.height), t)
            pen.text((x + w // 2, y + h + 6), name, fill=(60, 64, 72), font=font, anchor="ma")
            x += w + gap
        y += h + line + gap
    sheet.save(a.out)


if __name__ == "__main__":
    main()
