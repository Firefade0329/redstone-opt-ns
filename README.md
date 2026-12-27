# RedstoneOpt-NS

给一份任务说明，电脑自己设计红石电路：找出电路，摆好方块，压到尽量小，证明它不会出错，最后导出能直接放进游戏的 `.litematic` 投影文件。

适用范围：Minecraft **Java 版 1.20–1.21**，只用静态红石元件（红石粉、火把、中继器、比较器、标靶、红石块、实体块、玻璃）。
不含活塞、侦测器、容器和实体。基岩版的规则不同，自动设计的电路没有在基岩版上验证过；
另外有三台除法器是专门给**基岩版**做的，见[另外做的机器](#另外做的机器)。

![每种电路一个成品的立体图](docs/img/designs.png)

## 成品

<!-- 成品表：由 scripts/catalog.py 生成，不要手改 -->
| 做什么 | 每片格数 | 最慢延迟 | 元件数 | 堆叠 | 文件 |
|---|---|---|---|---|---|
| 半加器 | 36 | 4 gt | 3 | 往上叠，每隔 4 格放一份 | [half_adder_v36_t4_n3](results/phase2/half_adder/designs/half_adder_v36_t4_n3.litematic) |
| 〃 | 48 | 6 gt | 9 | 横着排，每隔 2 格放一份 | [half_adder_v48_t6_n9](results/phase2/half_adder/designs/half_adder_v48_t6_n9.litematic) |
| 〃 | 50 | 6 gt | 7 | 横着排，每隔 2 格放一份 | [half_adder_v50_t6_n7](results/phase2/half_adder/designs/half_adder_v50_t6_n7.litematic) |
| 〃 | 56 | 6 gt | 5 | 横着排，每隔 2 格放一份 | [half_adder_v56_t6_n5](results/phase2/half_adder/designs/half_adder_v56_t6_n5.litematic) |
| 双轨半加器 | 18 | 2 gt | 3 | 单个使用 | [half_adder_dual_rail_v18_t2_n3](results/phase2/half_adder_dual_rail/designs/half_adder_dual_rail_v18_t2_n3.litematic) |
| 异或门 | 24 | 4 gt | 2 | 往上叠，转 180° 交替，每隔 2 格 | [xor_v24_t4_n2](results/phase2/xor/designs/xor_v24_t4_n2.litematic) |
| 〃 | 28 | 2 gt | 2 | 往上叠，转 180° 交替，每隔 2 格 | [xor_v28_t2_n2](results/phase2/xor/designs/xor_v28_t2_n2.litematic) |
| T 触发器 | 36 | 4 gt | 4 | 往上叠，转 180° 交替，每隔 2 格 | [t_flip_flop_v36_t4_n4](results/phase3/t_flip_flop/designs/t_flip_flop_v36_t4_n4.litematic) |
| 〃 | 36 | 8 gt | 5 | 横着排，每隔 4 格放一份 | [t_flip_flop_v36_t8_n5](results/phase3/t_flip_flop/designs/t_flip_flop_v36_t8_n5.litematic) |
| 〃 | 45 | 8 gt | 5 | 横着排，每隔 3 格放一份 | [t_flip_flop_v45_t8_n5](results/phase3/t_flip_flop/designs/t_flip_flop_v45_t8_n5.litematic) |
| T 触发器（A/B 镜像堆叠） | 36 | 10 gt | 5 | 横着排，前后镜像交替，每隔 2 格，错开 +3 格（z 方向） | [ab_t_flip_flop_v36_t10_n5](results/phase3/ab_t_flip_flop/designs/ab_t_flip_flop_v36_t10_n5.litematic) |
| 〃 | 48 | 8 gt | 5 | 横着排，前后镜像交替，每隔 3 格 | [ab_t_flip_flop_v48_t8_n5](results/phase3/ab_t_flip_flop/designs/ab_t_flip_flop_v48_t8_n5.litematic) |
| 16 档存储 | 48 | 10 gt | 4 | 单个使用 | [hex_memory_v48_t10_n4](results/phase3/hex_memory/designs/hex_memory_v48_t10_n4.litematic) |
| 加减积分器 | 60 | 4 gt | 4 | 单个使用 | [analog_updown_integrator_v60_t4_n4](results/phase4/analog_updown_integrator/designs/analog_updown_integrator_v60_t4_n4.litematic) |
| 〃 | 45 | 6 gt | 5 | 单个使用 | [analog_updown_integrator_v45_t6_n5](results/phase4/analog_updown_integrator/designs/analog_updown_integrator_v45_t6_n5.litematic) |
| 计数器的一位 | 36 | 8 gt | 5 | 横着排，每隔 4 格放一份 | [ripple_counter_slice_v36_t8_n5](results/phase4/ripple_counter_slice/designs/ripple_counter_slice_v36_t8_n5.litematic) |
| 〃 | 48 | 4 gt | 5 | 横着排，每隔 4 格放一份 | [ripple_counter_slice_v48_t4_n5](results/phase4/ripple_counter_slice/designs/ripple_counter_slice_v48_t4_n5.litematic) |
| 全加器 | 80 | 8 gt | 5 | 横着排，每隔 8 格放一份 | [full_adder_slice_v80_t8_n5](results/phase4/full_adder_slice/designs/full_adder_slice_v80_t8_n5.litematic) |
| 〃 | 105 | 8 gt | 5 | 横着排，每隔 7 格放一份 | [full_adder_slice_v105_t8_n5](results/phase4/full_adder_slice/designs/full_adder_slice_v105_t8_n5.litematic) |
| 〃 | 180 | 8 gt | 6 | 横着排，每隔 6 格放一份 | [full_adder_slice_v180_t8_n6](results/phase4/full_adder_slice/designs/full_adder_slice_v180_t8_n6.litematic) |
| 〃 | 150 | 10 gt | 6 | 横着排，每隔 6 格放一份 | [full_adder_slice_v150_t10_n6](results/phase4/full_adder_slice/designs/full_adder_slice_v150_t10_n6.litematic) |
<!-- 成品表结束 -->

每片格数 = 叠在一起时每片摊到的格子数；1 gt = 0.05 秒。每一个都过了两道互相独立的检查，叠起来以后每个接口也都还接得到线。
**用之前请看一眼[成品目录](docs/DESIGNS.md)**：每个成品是干什么的、有什么限制（例如加法器最多串几位）、在哪些游戏版本里实测过。

## 另外做的机器

下面几台比较大，是单独设计、在官方服务端里实测的，**不是**用这个系统自动设计的，也没有经过那两道证明。
除法器只能用在**基岩版**，其余一切都是 Java 版。数字用红石信号的强度 0–15 表示。

<!-- 机器表：由 scripts/catalog.py 生成，不要手改 -->
| 做什么 | 哪个版本 | 能算什么 | 速度 | 大小 | 说明和文件 |
|---|---|---|---|---|---|
| 十六进制加法器，54 格 | **Java 版** 1.21.1 或更新 | 最多 8 位十六进制数相加 | 每 4 gt（0.2 秒）可换一组输入，延迟 14 gt | 每位 6×9 = 54 格，2 格高 | [java/hex_adder_2high_54](machines/java/hex_adder_2high_54/README.md) |
| 十六进制加法器，60 格（旧版，接法不同） | **Java 版** 1.21.1 或更新 | 最多 8 位十六进制数相加 | 每 4 gt（0.2 秒）可换一组输入，延迟 12 gt | 每位 6×10 = 60 格，2 格高 | [java/hex_adder_2high](machines/java/hex_adder_2high/README.md) |
| 模拟除法器 12rt | **基岩版** 1.26.70 或更新 | 0–7 除以 1–8，给出余数 | 转一圈 1.2 秒 | 整台 56×7×38 格 | [bedrock/divider_12rt_11rt](machines/bedrock/divider_12rt_11rt/README.md) |
| 模拟除法器 11rt | **基岩版** 1.26.70 或更新 | 0–7 除以 1–8，给出余数 | 转一圈 1.1 秒 | 整台 56×7×38 格 | [bedrock/divider_12rt_11rt](machines/bedrock/divider_12rt_11rt/README.md) |
| 模拟除法器 6rt | **基岩版** 1.26.70 或更新 | 0–15 除以 1–15，给出余数 | 转一圈 0.6 秒 | 整台 62×9×32 格 | [bedrock/divider_6rt](machines/bedrock/divider_6rt/README.md) |
<!-- 机器表结束 -->

## 拿来就用

基岩版的除法器：下载 `.mcworld` 存档，双击导入，照里面的告示牌做。下面几步说的是 Java 版的成品。

1. 从上面的表里点开一个 `.litematic` 下载，放进游戏的 `schematics` 文件夹，用 Litematica 加载。
2. 想直接试，就在同一个文件夹里选名字带 `_testbench`（一片）或 `_x4`（四片叠在一起）的：输入接好了拉杆，输出接了红石灯，旁边有告示牌。
   什么后缀都没有的是单个模块。要叠更多片，照 `_x4` 的样子接着往下排。接自己的线之前，先看[成品目录](docs/DESIGNS.md)里的“输入至少”：写着 15 的，接口前要放一个中继器。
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

## 自己设计一个电路

任务写在一个 YAML 文件里：输入输出、真值表或状态机、怎么堆叠、尺寸上限。照着 `configs/benchmarks/` 里的改就行，
每一项的意思见[扩展指南](docs/EXTENDING.md)。然后选一种跑法：

```bash
# 什么任务都能跑：自己决定先找电路还是先摆方块，到点就停，再跑同一条命令会接着上次继续
python -m src.meta_agent.orchestrator configs/benchmarks/t_flip_flop.yaml --minutes 10 --threads 4 --out runs/tff

# 几个元件就够的小电路：把最简单的线路逐个放进每一种小盒子，能放下就留下，放不下就证明放不下
python -m src.meta_agent.sweep configs/benchmarks/xor.yaml --parts 2 --latency 2 --below 41 --out runs/xor
```

结果连同证书写进 `runs/.../designs/`。默认不联网，也不需要 API key。第一种跑法加 `--llm` 可以让 Claude 来决定每一步
（先 `pip install -e ".[llm]"`，需要自己的 `ANTHROPIC_API_KEY`，会产生费用）；不管谁做决定，检查和证明都一样严格。

## 复核

```bash
python -m src.verifier results/phase3/hex_memory/designs/*.z3.cert.json   # 重新核对证明
python -m pytest                                                          # 测试，快的部分
python -m pytest -m slow                                                  # 慢的部分：从零设计电路、证明下界
```

证明的公式写的都是“存在一种出错的情况”，求解器回答 `unsat` 就是“不存在”。
也可以把 `.smt2.gz` 解压后交给别的 SMT 求解器（例如 cvc5、Bitwuzla）。

## 说到做到的边界

- 规则和成品都在官方服务端上实测过，测了什么、测了多少见[成品目录](docs/DESIGNS.md)的最后一节。这不等于“和原版完全一致”。
- 证明只管任务文件里写明的输入：比如触发器保证的是 4–20 gt 的脉冲，更短的不保证。
- “最小”只有写明“已证明”的才是证明过的，其余是目前找到的最小的。
- 用过人工骨架或现成布局的成品会在来源里写明；写着“from scratch”或“from an empty box”的都是从空盒子开始找的。

## 文档

| 想知道 | 看 |
|---|---|
| 有哪些成品、各有什么限制、实测记录 | [docs/DESIGNS.md](docs/DESIGNS.md)（自动生成） |
| 电路是怎么找出来的，凭什么说它是对的 | [docs/METHOD.md](docs/METHOD.md) |
| 用的是哪些红石规则，和原始规范哪里不同 | [docs/PHYSICS.md](docs/PHYSICS.md) |
| 怎么加任务、加成品、加堆叠方式、加检查 | [docs/EXTENDING.md](docs/EXTENDING.md) |
| 最初的工程规范做到了多少，哪些没做到 | [docs/COVERAGE.md](docs/COVERAGE.md) |
| 每次改了什么 | [CHANGELOG.md](CHANGELOG.md) |

## 目录

| 路径 | 内容 |
|---|---|
| `configs` | 物理参数、任务文件 |
| `src/core` | 方块、电路、任务说明的数据格式 |
| `src/physics` | 红石规则与 1 gt 模拟器，另有一份逐方块移植的对照实现 |
| `src/lattice` | 堆叠方式、镜像和旋转、相邻切片的隔离检查 |
| `src/solver` | 找线路、摆方块、压缩、理论下界 |
| `src/verifier` | 穷举检查、Z3 证明、接口检查、证书、无解原因分析 |
| `src/meta_agent` | 两种跑法、任务的统一检查、方案档案 |
| `src/export` | `.litematic` 读写、测试台、逐层打印 |
| `rust/redstone_search` | 找线路和摆方块的快速引擎 |
| `scripts` | 发布成品、生成目录、画图 |
| `machines` | 另外做的机器：Java 版的加法器，基岩版的除法器 |
| `results` | 成品和证书，`catalog.yaml` 是目录里要人写的部分 |
| `tests` | 测试 |
