# RedstoneOpt-NS

给一份任务说明，电脑自己设计红石电路：找出电路，摆好方块，压到尽量小，证明它不会出错，最后导出 `.litematic` 投影文件。

适用范围：Minecraft **Java 版 1.20–1.21**，只用静态红石元件（红石粉、火把、中继器、比较器、标靶、红石块、
实体块、玻璃）。不含活塞、侦测器、容器和实体。基岩版的规则不同，这里的电路没有在基岩版上验证过。

![八个成品的立体图](docs/img/designs.png)

## 成品

体积是堆叠时每片摊到的格子数；1 gt = 0.05 秒。每一个都过了两道独立检查（穷举和 Z3 证明），证书放在成品旁边。

| 做什么 | 每片格数 | 最慢延迟 | 元件数 | 堆叠 | 位置 |
|---|---|---|---|---|---|
| 半加器 | 48 / 50 / 56 | 6 gt | 9 / 7 / 5 | 每隔 2 格 | [half_adder](results/phase2/half_adder/designs) |
| 双轨半加器（同时给出正反信号） | 36 | 2 gt | 3 | 单个 | [half_adder_dual_rail](results/phase2/half_adder_dual_rail/designs) |
| 异或门 | 32 | 4 gt | 5 | 每隔 2 格 | [xor](results/phase2/xor/designs) |
| T 触发器（按一下翻转一次，4–20 gt 的脉冲都行） | 36 / 45 | 8 gt | 5 | 每隔 4 格 / 3 格 | [t_flip_flop](results/phase3/t_flip_flop/designs) |
| T 触发器，A/B 镜像堆叠 | 36 / 48 | 10 / 8 gt | 5 | 每隔 2 格 / 3 格镜像 | [ab_t_flip_flop](results/phase3/ab_t_flip_flop/designs) |
| 16 档存储（记住 0–15 的信号强度） | 48 | 10 gt | 4 | 单个 | [hex_memory](results/phase3/hex_memory/designs) |
| 加减积分器（按住就每 4 gt 加一或减一，0 到 15） | 60 / 45 | 4 / 6 gt | 4 / 5 | 单个 | [analog_updown_integrator](results/phase4/analog_updown_integrator/designs) |
| 计数器的一位（可串成 n 位） | 48 / 36 | 4 / 8 gt | 5 | 每隔 4 格 | [ripple_counter_slice](results/phase4/ripple_counter_slice/designs) |
| 全加器（一位加法，串起来就是多位加法器，见下面的注意） | 80 / 105 / 180 / 150 | 8 / 8 / 8 / 10 gt | 5 / 5 / 6 / 6 | 每隔 8 / 7 / 6 / 6 格 | [full_adder_slice](results/phase4/full_adder_slice/designs) |

**串多长都行吗？** 计数器可以一直串下去，越往后的位翻得越慢。加法器不行：位数一多，个别输入变化会让进位来回翻很多次，
把远处的火把短暂烧断，之后约 100 gt（5 秒）内结果可能是错的。算过所有输入和所有先后顺序，保证不会烧断的长度是：
**80、105、180 格的那三种最多 7 位，150 格的那种最多 4 位**。再长大多数时候也对，但不保证：
在官方服务端上，150 格的接 5 位、180 格的接 8 位、80 和 105 格的接 9 位时烧断过；其中 150 格（6 位起）和 180 格（8 位）还见过算错的和。
附带的 `_x4` 是 4 位，四种都在保证范围内。

**加法器选哪个？** 先看 80 格的：最小，也不比别的慢。它的弱点是“和”的信号很弱：三个输入全开时强度只有 2，
后面只能再接一格红石粉，要接远就紧挨着放一个中继器（多 2 gt）。105 格的那种“和”至少有 5，180 和 150 格的至少有 11。进位都不弱。

## 拿来就用

1. 从 `results/` 里挑一个 `.litematic`，放进游戏的 `schematics` 文件夹，用 Litematica 加载。
2. 想直接试：选名字带 `_testbench`（一片）或 `_x4`（四片堆在一起）的，输入接好了拉杆，输出接了红石灯，旁边有告示牌。
   计数器的 `_x4` 就是一个完整的 4 位二进制计数器：反复扳动拉杆，36 格的那个从 0 往上数到 15，48 格的那个倒着数。
   全加器的 `_x4` 是一个完整的 4 位加法器：两排拉杆是两个加数，灯显示和。
   例外：异或门的 `_x4` 太挤，接不上拉杆，只有四片裸模块。
   什么后缀都没有的是单个模块，堆叠方式写在同目录的 `summary.json` 里（`every 4 blocks` 就是每隔 4 格放一份）。
3. 文件名里的 `v36_t8_n5` 表示：每片占 36 格，最慢 8 gt（4 红石刻）出结果，用了 5 个元件（火把、中继器、比较器）。

不开游戏也能看摆法，逐层打印：

```bash
python -m src.export show results/phase3/hex_memory/designs/hex_memory_v48_t10_n4.litematic
```

## 安装

需要 Python 3.11 以上和 Rust（`cargo`）。

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
cargo build --release --manifest-path rust/redstone_search/Cargo.toml
```

## 自己跑一次

```bash
python -m src.meta_agent.orchestrator configs/benchmarks/t_flip_flop.yaml --minutes 10 --threads 4 --out runs/tff
```

- 每一轮做了什么会打印出来；最后把互不占优的方案连同证书写进 `runs/tff/designs/`。
- 再跑同一条命令会接着上次继续。换 `--seed` 会走不同的路。
- 任务写在 YAML 文件里：输入输出、真值表或状态机、堆叠方式、尺寸上限。照着 `configs/benchmarks/` 里的改就行。
- 默认不需要联网，也不需要任何 API key。加 `--llm` 可以让 Claude 来决定每一步
  （先 `pip install -e ".[llm]"`，需要自己的 `ANTHROPIC_API_KEY`，会产生费用）。不管谁做决定，检查和证明都一样严格。

## 复核证明

每个方案旁边有 `*.z3.cert.json` 和 `*.smt2.gz`。公式写的都是“存在一种出错的情况”，求解器回答 `unsat` 就是“不存在”。

```bash
python -m src.verifier results/phase3/hex_memory/designs/*.z3.cert.json
```

也可以把 `.smt2.gz` 解压后交给别的 SMT 求解器（例如 cvc5、Bitwuzla）。

## 跑测试

```bash
python -m pytest            # 快的部分
python -m pytest -m slow    # 慢的部分：现场从零综合电路、证明下界
```

## 目录

| 路径 | 内容 |
|---|---|
| `src/core` | 方块、电路、任务说明的数据格式 |
| `src/physics` | 规则与 1 gt 模拟器；`vanilla.py` 是逐方块移植的对照实现；`adversarial.py` 生成刁钻波形 |
| `src/lattice` | 堆叠：平移、镜像 A/B 片、互锁、隔离检查 |
| `src/solver` | CP-SAT 模型、找网络、摆方块、压缩、理论下界 |
| `src/verifier` | 穷举检查、Z3 证明、证书、无解原因分析 |
| `src/meta_agent` | 自动决定下一步的循环、草图语言、方案档案 |
| `src/export` | `.litematic` 读写、测试台、逐层打印 |
| `rust/redstone_search` | 网络搜索和摆放的快速引擎 |
| `configs` | 物理参数、任务文件 |
| `results` | 成品和证书 |
| `docs` | [方法](docs/METHOD.md)、[红石规则](docs/PHYSICS.md)、[和规范逐条对照](docs/COVERAGE.md) |

## 说到做到的边界

- 规则通过了 91 个在官方服务端 1.20.1、1.20.4、1.21.1、1.21.4、1.21.11 上核对过的用例。这不等于“和原版完全一致”。
- 成品本身也在这五个版本的官方服务端上实测过：单片和 4 片堆叠，共 3136 份电路、31 万次输出检查，没有一次错误。
  其中异或门和双轨半加器之后又去掉了多余的火把，现在的版本另外重测过：960 份电路、67200 次检查，也没有错误。
  80 格和 105 格的全加器是之后才找到的，也单独测过：640 份电路、120320 次检查，没有错误；“和”最弱的时候灯也照样亮。
  用命令摆放和切换，没有用 Litematica 粘贴，也没有手拉拉杆。
- 证明只管任务文件里写明的输入：比如触发器保证的是 4–20 gt 的脉冲，更短的不保证。
- “最小”只有写明“已证明”的才是证明过的，其余是目前找到的最小的。
- 来源写 `from scratch` 的方案从空盒子开始搜出来，没有人工骨架或现成布局。用过人工起点的会写明。
