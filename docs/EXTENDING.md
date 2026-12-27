# 扩展指南

想加东西的时候，照着对应的一节做。每一节都写了要改哪几处、怎么确认没改坏。

- [加一个任务](#加一个任务)
- [加一个成品](#加一个成品)
- [登记一次游戏实测](#登记一次游戏实测)
- [放一台另外做的机器](#放一台另外做的机器)
- [加一种堆叠方式](#加一种堆叠方式)
- [加一道检查](#加一道检查)
- [改红石规则，或加一种方块](#改红石规则或加一种方块)
- [提交之前](#提交之前)

## 几条约定

1. **数字只写一处。** 成品的格数、延迟、元件数由程序从 `results/` 读出来，写进 README 和 [DESIGNS.md](DESIGNS.md)。不要手抄。
2. **谁找到的都要过同一道门。** 不管布局来自搜索、别的程序还是手工，都要经过 `Task.verify`（`src/meta_agent/task.py`），没有例外通道。
   过不了这道门的（太大、用了别的方块、基岩版）不放进 `results/`，放进 `machines/`，单独列表，写明是怎么测的。
3. **一件事只在一个地方定义。** 堆叠方式在 `src/lattice/stacking.py`，红石规则在 `src/physics/rules.py`，任务的含义在 `src/meta_agent/task.py`。
   别处要用就引用，不要再写一份。
4. **真实游戏说了算。** 规则和文档、规范冲突时，以官方服务端的实测为准。
5. **仓库是公开的。** 不放个人信息、别人没有同意公开的文件，也不放 Minecraft 的服务端程序。

## 加一个任务

在 `configs/benchmarks/` 里照着最像的一个改：

| 像什么 | 参考 | 程序里对应的类 |
|---|---|---|
| 输入定了，输出就定了 | `xor.yaml`、`half_adder.yaml` | `TruthTask` |
| 每来一个脉冲换一个状态 | `t_flip_flop.yaml`、`mod4_counter.yaml` | `PulseTask` |
| 来脉冲时记住一个强度 | `hex_memory.yaml` | `LatchTask` |
| 按住就加、按住就减 | `analog_updown_integrator.yaml` | `IntegratorTask` |
| 上一片的输出接下一片的输入 | `full_adder_slice.yaml`、`ripple_counter_slice.yaml` | 前两类，加 `carry_links` |

各项的意思：

| 项 | 意思 |
|---|---|
| `lattice.type` | `none` 单个使用；`lattice_1d` 一片挨一片；`ab_tileable_1d` 两种片交替 |
| `lattice.basis` | 想要的间距，例如 `[3, 0, 0]` 是每 3 格一片。搜索会试宽或窄 2 格以内的 |
| `lattice.axes` | 允许往哪边堆：`x` 横着排，`y` 往上叠。不写就是两种都试 |
| `lattice.bounding_hint` | 尺寸上限 |
| `lattice.carry_links` | 哪个输出接下一片的哪个输入 |
| `ports.*.domain` | `binary_15` 只分亮和灭；`analog_15` 要看具体强度 |
| `ports.*.behind_diode` | 写 `true` 表示这个输入一定经过中继器、比较器或火把接进来，那根线上可以有别的信号。不写就不允许 |
| `truth_table` / `fsm` | 要它做什么。没写进来的情况不作保证 |
| `max_settle_gt` | 输入变完以后，最多多少 gt 输出要稳定 |

`ports.*.coord` 只是示意，搜索会自己选位置。

先用 `python -m src.meta_agent.orchestrator 任务.yaml --minutes 2 --out runs/x` 试一下能不能读。
如果是现有四类都装不下的新行为，就在 `task.py` 里加一个 `Task` 的子类，至少实现：
`setup`（读任务）、`runs`（几组试探用的输入）、`expect`（应该输出什么）、`env`（所有允许的输入，给穷举用）、`prove`（交给 Z3 的证明），
再在 `Task.of` 里接上。

## 加一个成品

```bash
python scripts/publish.py 任务.yaml results/阶段/名字 布局.json:"怎么找到的"
```

它会重新检查布局、去掉没用的方块、做证明，并写出投影文件和证书。来源那句话要老实写：用过人工骨架、现成布局或指定过盒子的，都要写明。
同一个任务原有的成品会留着；要撤下某一个，加 `--remove 成品名`。然后：

1. 新任务在 `results/catalog.yaml` 的 `designs` 里加一段：名字、做什么、有什么限制；
2. 运行 `python scripts/catalog.py`，README 和 DESIGNS.md 就更新了；
3. 运行 `python scripts/catalog.py --picture` 重画 README 里的图（每个任务画第一个成品）。单独画某几个用 `scripts/render.py`。

`tests/test_published_designs.py` 会自动把新成品包括进去，不用另外写测试。

## 登记一次游戏实测

在 `results/catalog.yaml` 的 `game_tests` 末尾加一条，写明日期、提交号、版本、电路数、检查次数和错误次数。
`designs` 下面的编码用 `python scripts/catalog.py --digest 成品名 ...` 打印。
编码由方块和接口算出来：以后只要动过一格，目录里就会自动变回“还没测”，不会拿旧的实测冒充。

## 放一台另外做的机器

给装不进任务文件的机器用：太大、用了木桶这类方块，或者是基岩版的。

1. 在 `machines/java/` 或 `machines/bedrock/` 里建一个文件夹，放投影或存档、一张图、一份 `README.md`。说明里要有：
   哪个版本、怎么用、有什么限制、测过什么和没测过什么、是不是在别人的设计上改的。先打开文件查一遍，不要带上人名和账号。
2. 在 `machines/machines.yaml` 里登记，每个文件写上编码（`sha256sum 文件` 的前 12 位）。在 `machines/README.md` 的表里加一行。
3. 运行 `python scripts/catalog.py`，README 和成品目录里的表就更新了。

`tests/test_machines.py` 会核对编码、尺寸和方块数。Java 版的机器最好再加一个测试，用本仓库的模拟器从文件里读出来算一遍，像加法器那样：
接法写错了，这样也能发现。

## 加一种堆叠方式

1. `src/lattice/stacking.py`：在 `PAIRS`（两种片交替）里加一行，或在 `copy_at` 里加一种摆法。这个文件规定每一片站在哪里，
   精确求解、退火、隔离检查、体积计算都从这里取。
2. `src/meta_agent/orchestrator.py` 的 `geometries`：告诉搜索什么时候去试它，盒子多大。
3. `src/meta_agent/task.py` 的 `port_cells`：叠起来以后，哪些面还朝外，接口可以放。
4. `scripts/catalog.py` 的 `KINDS` 和 `pareto_archive.py` 的 `stack_text`：它叫什么。
5. `tests/test_stacking.py`：在 `STACKS` 和 `TOWERS` 里各加一例。前者拿它和“把所有片一一列出来”比对，后者让两个求解引擎互相核对。

## 加一道检查

加在 `Task.verify` 里，返回 `Verdict(False, 原因)`。所有搜索、发布和测试都走这里，加一次就处处生效。
现在依次检查：方块自己站得住；所有输入、所有先后顺序下输出都对；输入的线上没有别的信号；相邻片互不影响；叠的两头也对；要接力的堆叠接得起来；
叠好以后每个接口都接得到线。

再加两个测试：一个本来就该通过的，一个专门做坏的，确认它真的会被拦下来（参考 `tests/test_stacking.py` 里被封住接口的和顶层会出错的异或门）。

## 改红石规则，或加一种方块

规则改错了，后面的证明就全是白证，所以这里最严：

1. 先有证据：在官方服务端上测，把用例加进 `tests/data/redstone_cases.json`。
2. 能调的参数在 `configs/physics_java_1_21.yaml`。
3. 规则本身有五处要一起改，它们会互相核对：
   - `src/physics/rules.py`、`simulator.py`：主模拟器
   - `src/physics/vanilla.py`：对照实现，要按游戏代码独立写，不要从主模拟器抄
   - `src/solver/cpsat_physics.py`、`cpsat_route.py`：精确求解器
   - `rust/redstone_search/src/world.rs`、`sim.rs`：快速引擎
   - `src/verifier/z3_closure.py`、`z3_equiv.py`：证明
4. 新方块还要加进 `src/core/types.py` 和 `src/export/litematic_io.py`。
5. 把规则写进 [PHYSICS.md](PHYSICS.md)，再把全部测试（包括慢的）跑一遍。所有成品要重新发布和实测。

## 提交之前

```bash
python -m pyflakes src tests scripts     # 没用到的名字、写错的名字（先 pip install pyflakes）
python scripts/catalog.py                # 成品目录
python -m pytest                         # 快的测试，几分钟
python -m pytest -m slow                 # 动过搜索、求解或证明时再跑，约半小时；别同时跑别的重活，会超时
```

在 [CHANGELOG.md](../CHANGELOG.md) 里写一两句：改了什么，对用成品的人有什么影响。
