"""Write the list of designs from what lies in ``results``, so that no number is ever copied by hand.

::

    python scripts/catalog.py            # rewrite docs/DESIGNS.md and the table in README.md
    python scripts/catalog.py --check    # only say whether they are up to date (the tests do this)
    python scripts/catalog.py --picture  # draw docs/img/designs.png again, with the first design of every task

Names, remarks and the record of tests in the real game come from ``results/catalog.yaml``; everything else is read from
the ``summary.json`` and the layout next to each design. The machines that were designed separately are listed in
``machines/machines.yaml``. A game test counts for a design only as long as its blocks are
the ones that were tested: ``python scripts/catalog.py --digest NAME ...`` prints the digests for a new record.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.core.spec import CircuitSpec  # noqa: E402
from src.solver.anneal import Found  # noqa: E402
from src.verifier.access import backflow, port_access  # noqa: E402

RESULTS = ROOT / "results"
MACHINES = ROOT / "machines"
BEGIN, END = "<!-- 成品表：由 scripts/catalog.py 生成，不要手改 -->", "<!-- 成品表结束 -->"
BEGIN_MACHINES, END_MACHINES = "<!-- 机器表：由 scripts/catalog.py 生成，不要手改 -->", "<!-- 机器表结束 -->"
KINDS = {"shift": "每隔 {p} 格放一份", "mirror_x": "左右镜像交替，每隔 {p} 格", "mirror_z": "前后镜像交替，每隔 {p} 格",
         "turn": "转 180° 交替，每隔 {p} 格"}


def digest(layout: Mapping[str, Any]) -> str:
    """Changes with any block or port."""
    m = layout["metadata"]
    what = [sorted(layout["blocks"]), [[p["name"], p["coord"]] for k in ("inputs", "outputs") for p in m[k]]]
    return hashlib.sha256(json.dumps(what, sort_keys=True).encode()).hexdigest()[:12]


def stacking(t: Mapping[str, Any]) -> str:
    if t["kind"] == "none":
        return "单个使用"
    text = KINDS[t["kind"]].format(p=t["pitch"])
    off = "，".join(f"错开 {t[k]:+d} 格（{k[1]} 方向）" for k in ("dx", "dy", "dz") if t.get(k))
    return ("往上叠，" if t.get("axis") == "y" else "横着排，") + text + ("，" + off if off else "")


NAMES = {"DUST": "红石粉", "REPEATER": "中继器", "COMP_CMP": "比较器", "SOLID": "实体方块", "GLASS": "玻璃（垫底）"}
FACING = {"E": "朝东", "W": "朝西", "S": "朝南", "N": "朝北"}


def wiring(f: Found, task: Mapping[str, Any]) -> str:
    """One way to connect every port, as found and checked by ``port_access``, counted from the lowest corner."""
    links = CircuitSpec.from_yaml(ROOT / task["task"]).lattice.carry_links
    m, low = f.circuit.metadata, f.circuit.bounding_box()[0]
    linked = {x for l in links for x in l.values()} if m["tiling"]["kind"] != "none" else set()
    leads = port_access(f.circuit, f.inputs, f.outputs, tuple(m["dims"]), m["tiling"], linked).leads
    at = lambda c: "({}, {}, {})".format(*(a - b for a, b in zip(c, low)))  # noqa: E731
    out = []
    for p in (*f.inputs, *f.outputs):
        if p.name in linked:
            out.append(f"{p.name} {at(p.coord)}：和相邻的片直接连着")
            continue
        parts = sorted(leads[p.name].blocks.items(), key=lambda x: (x[1].block_type.name == "GLASS", x[0]))
        out.append(f"{p.name} {at(p.coord)}：" + "，".join(
            f"{at(c)} 放{NAMES[b.block_type.name]}" + (FACING[b.direction.value] if "REP" in b.block_type.name
                                                       or "COMP" in b.block_type.name else "") for c, b in parts))
    return "；".join(out)


def out_level(row: Mapping[str, Any]) -> str:
    levels = row["output_at_least"]
    return "，".join(f"{q} {x}" for q, x in levels.items()) if len(levels) > 1 else str(*levels.values()) or "0–15 都有"


def designs(folder: Path) -> list[dict[str, Any]]:
    rows = []
    for row in json.loads((folder / "designs/summary.json").read_text(encoding="utf-8")):
        layout = json.loads((folder / f"designs/{row['name']}.json").read_text(encoding="utf-8"))
        cells = [b[:3] for b in layout["blocks"]]
        f = Found.load(folder / f"designs/{row['name']}.json")
        mixed = [p for p in f.inputs if p.name in backflow(f.circuit, f.inputs, f.outputs)]
        rows.append({**row, "tiling": layout["metadata"]["tiling"], "digest": digest(layout), "mixed": mixed, "found": f,
                     "outline": "×".join(str(max(c[i] for c in cells) - min(c[i] for c in cells) + 1) for i in range(3))})
    return rows


def tested(name: str, key: str, tests: Sequence[Mapping[str, Any]]) -> int | None:
    """Number of the latest game test of exactly these blocks."""
    return next((i for i, t in reversed(list(enumerate(tests, 1))) if t["designs"].get(name) == key), None)


def overview(catalog: Mapping[str, Any]) -> str:
    out = ["| 做什么 | 每片格数 | 最慢延迟 | 元件数 | 堆叠 | 文件 |", "|---|---|---|---|---|---|"]
    for t in catalog["designs"]:
        for i, r in enumerate(designs(RESULTS / t["folder"])):
            out.append(f"| {t['title'] if not i else '〃'} | {r['stack_volume']} | {r['max_latency_gt']} gt | "
                       f"{r['component_count']} | {stacking(r['tiling'])} | "
                       f"[{r['name']}](results/{t['folder']}/designs/{r['name']}.litematic) |")
    return "\n".join(out)


def machine_table(index: Mapping[str, Any]) -> str:
    out = ["| 做什么 | 哪个版本 | 能算什么 | 速度 | 大小 | 说明和文件 |", "|---|---|---|---|---|---|"]
    for m in index["machines"]:
        out.append(f"| {m['title']} | **{m['edition']}** {m['needs']} | {m['range']} | {m['speed']} | {m['size']} | "
                   f"[{m['folder']}](machines/{m['folder']}/README.md) |")
    return "\n".join(out)


def machine_details(index: Mapping[str, Any]) -> list[str]:
    out = ["## 另外做的机器", "", index["intro"].strip(), "",
           "| 做什么 | 哪个版本 | 能算什么 | 速度 | 大小 | 实测 | 说明和文件 |", "|" + "---|" * 7]
    for m in index["machines"]:
        out.append(f"| {m['title']} | **{m['edition']}** {m['needs']} | {m['range']} | {m['speed']} | {m['size']} | "
                   f"{m['tested']} | [{m['folder']}](../machines/{m['folder']}/README.md) |")
    return [*out, ""]


def details(catalog: Mapping[str, Any], index: Mapping[str, Any]) -> str:
    tests = catalog["game_tests"]
    out = ["# 成品目录", "", "<!-- 由 scripts/catalog.py 从 results/ 和 results/catalog.yaml 生成，不要手改 -->", "",
           catalog["intro"].strip(), ""]
    for t in catalog["designs"]:
        out += [f"## {t['title']}", "", t["what"].strip(), "",
                f"任务文件：[{Path(t['task']).name}](../{t['task']})", "",
                "| 文件名 | 每片格数 | 外形（宽×高×深） | 最慢延迟 | 元件数 | 堆叠 | 输入至少 | 输出至少 | 证明 | 游戏实测 |",
                "|" + "---|" * 10]
        rows = designs(RESULTS / t["folder"])
        for r in rows:
            n = tested(r["name"], r["digest"], tests)
            proof = "两道都通过" if r["z3"] == r["search"] == "proved" else f"Z3 {r['z3']}；穷举 {r['search']}"
            out.append(f"| [{r['name']}](../results/{t['folder']}/designs/{r['name']}.litematic) | {r['stack_volume']} | "
                       f"{r['outline']} | {r['max_latency_gt']} gt | {r['component_count']} | {stacking(r['tiling'])} | "
                       f"{r['input_at_least']} | {out_level(r)} | {proof} | {f'第 {n} 次' if n else '还没测'} |")
        out.append("")
        if t.get("note"):
            out += [t["note"].strip(), ""]
        for r in rows:
            if r["mixed"]:
                part = "比较器" if any(p.domain == "analog_15" for p in r["mixed"]) else "中继器（或者火把、拉杆）"
                out += [f"接线：`{r['name']}` 的输入 {'、'.join(p.name for p in r['mixed'])} 的线上还会有别的信号，直接拿红石粉接，"
                        f"信号会倒流回去。要先各过一个{part}再接进来，它们没有算进格数和延迟。", ""]
        out += ["<details><summary>每个接口的位置，和一种查过的接法</summary>", ""]
        out += [f"- `{r['name']}`：{wiring(r['found'], t)}" for r in rows] + ["", "</details>", ""]
        out += ["来源（搜索程序的原始记录）：", ""]
        out += [f"- `{r['name']}`：{r['provenance']}" for r in rows] + [""]
    out += ["## 在真实游戏里测过什么", "", catalog["game_tests_intro"].strip(), "",
            "| 次 | 日期 | 版本 | 成品 | 电路数 | 输出检查 | 错误 |", "|---|---|---|---|---|---|---|"]
    here = {r["name"] for t in catalog["designs"] for r in designs(RESULTS / t["folder"])}
    for i, t in enumerate(tests, 1):
        names = "、".join(n if n in here else f"{n}（已撤下）" for n in t["designs"])
        out.append(f"| {i} | {t['date']}{f"（提交 `{t['commit']}`）" if t.get('commit') else ''} | {'、'.join(t['versions'])} | {names} | "
                   f"{t['circuits']} | {t['checks']} | {t['wrong']} |")
    return "\n".join([*out, "", *machine_details(index)])


def between(text: str, begin: str, end: str, table: str) -> str:
    head, _, rest = text.partition(begin)
    _, _, tail = rest.partition(end)
    if not tail:
        raise SystemExit(f"README.md needs the lines {begin} and {end}")
    return f"{head}{begin}\n{table}\n{end}{tail}"


def pages(catalog: Mapping[str, Any]) -> dict[Path, str]:
    index = yaml.safe_load((MACHINES / "machines.yaml").read_text(encoding="utf-8"))
    readme = between((ROOT / "README.md").read_text(encoding="utf-8"), BEGIN, END, overview(catalog))
    return {ROOT / "README.md": between(readme, BEGIN_MACHINES, END_MACHINES, machine_table(index)),
            ROOT / "docs/DESIGNS.md": details(catalog, index)}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate the list of designs.")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--picture", action="store_true")
    ap.add_argument("--digest", nargs="+", metavar="NAME")
    a = ap.parse_args(argv)
    catalog = yaml.safe_load((RESULTS / "catalog.yaml").read_text(encoding="utf-8"))
    if a.digest:
        known = {r["name"]: r["digest"] for t in catalog["designs"] for r in designs(RESULTS / t["folder"])}
        print("\n".join(f'      {n}: "{known[n]}"' for n in a.digest))
        return 0
    if a.picture:
        first = [RESULTS / t["folder"] / f"designs/{designs(RESULTS / t['folder'])[0]['name']}.litematic"
                 for t in catalog["designs"]]
        return subprocess.run([sys.executable, ROOT / "scripts/render.py", ROOT / "docs/img/designs.png", *first,
                               "--columns", "3"], check=False).returncode
    stale = [p for p, text in pages(catalog).items() if not p.exists() or p.read_text(encoding="utf-8") != text]
    if a.check:
        print("\n".join(f"{p.relative_to(ROOT)} is out of date" for p in stale) or "up to date")
        return bool(stale)
    for p, text in pages(catalog).items():
        p.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
