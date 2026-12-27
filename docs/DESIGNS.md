# 成品目录

<!-- 由 scripts/catalog.py 从 results/ 和 results/catalog.yaml 生成，不要手改 -->

每片格数 = 堆叠时每片摊到的格子数，1 gt = 0.05 秒。文件名里的 `v36_t8_n5` 就是每片 36 格、最慢 8 gt、5 个元件。

- **输入至少**：输入亮着时至少要有多强（红石粉每走一格弱 1）。写着 15 的，接口前一格要放一个中继器，否则可能算错；
  写着 1 的，随便多弱都行。它们没有算进格数。
- **输出至少**：输出亮着时最弱有多强，也就是后面还能直接接多长的红石粉。

这两项是模拟出来的，不在证明里；证明按输入满强度算。

每节里有一条折起来的“接法”：坐标从模块最西、最下、最北的一格 (0, 0, 0) 算起，往东、往上、往南为正，中继器的朝向是信号走的方向。
叠起来的时候，每一片的接法跟着那一片一起转。照这样接，已经查过不会影响电路；换别的接法时，紧挨着模块的红石粉可能改变里面走线的形状，
接完要试一遍。

每个成品旁边有这些文件：

- `名字.litematic`：单个模块；`名字_testbench.litematic`：接好拉杆和红石灯的单个模块；`名字_x4.litematic`：四片叠在一起
- `名字.json`：同一个布局的文本格式，带盒子大小和堆叠方式，给程序读
- `名字.z3.cert.json`、`*.smt2.gz`、`名字.search.cert.json`：两道证明的证书

## 半加器

两个一位数相加，给出“和” S 与“进位” C。

任务文件：[half_adder.yaml](../configs/benchmarks/half_adder.yaml)

| 文件名 | 每片格数 | 外形（宽×高×深） | 最慢延迟 | 元件数 | 堆叠 | 输入至少 | 输出至少 | 证明 | 游戏实测 |
|---|---|---|---|---|---|---|---|---|---|
| [half_adder_v36_t4_n3](../results/phase2/half_adder/designs/half_adder_v36_t4_n3.litematic) | 36 | 3×4×3 | 4 gt | 3 | 往上叠，每隔 4 格放一份 | 15 | S 2，C 13 | 两道都通过 | 第 7 次 |
| [half_adder_v48_t6_n9](../results/phase2/half_adder/designs/half_adder_v48_t6_n9.litematic) | 48 | 2×4×6 | 6 gt | 9 | 横着排，每隔 2 格放一份 | 1 | S 15，C 15 | 两道都通过 | 第 1 次 |
| [half_adder_v50_t6_n7](../results/phase2/half_adder/designs/half_adder_v50_t6_n7.litematic) | 50 | 2×5×5 | 6 gt | 7 | 横着排，每隔 2 格放一份 | 1 | S 12，C 15 | 两道都通过 | 第 1 次 |
| [half_adder_v56_t6_n5](../results/phase2/half_adder/designs/half_adder_v56_t6_n5.litematic) | 56 | 2×4×7 | 6 gt | 5 | 横着排，每隔 2 格放一份 | 4 | S 15，C 14 | 两道都通过 | 第 1 次 |

**选哪个？** 36 格的最小也最快，但两个输入都要满强度，“和”也可能很弱（只有 2，要接远就紧挨着放一个中继器）。
48 格的输入多弱都行，输出总是满强度。

<details><summary>每个接口的位置，和一种查过的接法</summary>

- `half_adder_v36_t4_n3`：A (1, 2, 2)：(1, 2, 3) 放中继器朝北，(1, 1, 3) 放玻璃（垫底）；B (2, 2, 1)：(3, 2, 1) 放中继器朝西，(3, 1, 1) 放玻璃（垫底）；S (0, 3, 0)：(-1, 3, -1) 放中继器朝北，(-1, 3, 0) 放实体方块，(-1, 2, -1) 放玻璃（垫底）；C (0, 1, 0)：(0, 1, -2) 放中继器朝北，(0, 1, -1) 放实体方块，(0, 0, -2) 放玻璃（垫底）
- `half_adder_v48_t6_n9`：A (1, 1, 5)：(1, 1, 6) 放中继器朝北，(1, 0, 6) 放玻璃（垫底）；B (1, 2, 0)：(1, 2, -1) 放中继器朝南，(1, 1, -1) 放玻璃（垫底）；S (0, 3, 5)：(0, 3, 6) 放中继器朝南，(0, 2, 6) 放玻璃（垫底）；C (0, 3, 0)：(0, 3, -1) 放中继器朝北，(0, 2, -1) 放玻璃（垫底）
- `half_adder_v50_t6_n7`：A (0, 1, 0)：(0, 1, -1) 放中继器朝南，(0, 0, -1) 放玻璃（垫底）；B (0, 3, 4)：(0, 3, 5) 放中继器朝北，(0, 2, 5) 放玻璃（垫底）；S (1, 1, 4)：(1, 1, 5) 放中继器朝南，(1, 0, 5) 放玻璃（垫底）；C (1, 3, 0)：(1, 3, -1) 放中继器朝北，(1, 2, -1) 放玻璃（垫底）
- `half_adder_v56_t6_n5`：A (1, 1, 6)：(1, 1, 7) 放中继器朝北，(1, 0, 7) 放玻璃（垫底）；B (1, 2, 0)：(1, 2, -1) 放中继器朝南，(1, 1, -1) 放玻璃（垫底）；S (0, 3, 6)：(0, 3, 7) 放中继器朝南，(0, 2, 7) 放玻璃（垫底）；C (0, 3, 0)：(0, 3, -1) 放中继器朝北，(0, 2, -1) 放玻璃（垫底）

</details>

来源（搜索程序的原始记录）：

- `half_adder_v36_t4_n3`：CP-SAT from an empty box, network from scratch
- `half_adder_v48_t6_n9`：CP-SAT 2x4x7 from an empty box (940 s, 1 worker), then LNS shrink to 2x4x6 and compression (about 10 min, 1 worker)
- `half_adder_v50_t6_n7`：CP-SAT from an empty box (154 s, 1 worker), then LNS
- `half_adder_v56_t6_n5`：CP-SAT from an empty box (940 s, 1 worker), then LNS

## 双轨半加器

每个输入同时给正反两根线（A 和 NA、B 和 NB），所以只要 2 gt 就能出结果。

任务文件：[half_adder_dual_rail.yaml](../configs/benchmarks/half_adder_dual_rail.yaml)

| 文件名 | 每片格数 | 外形（宽×高×深） | 最慢延迟 | 元件数 | 堆叠 | 输入至少 | 输出至少 | 证明 | 游戏实测 |
|---|---|---|---|---|---|---|---|---|---|
| [half_adder_dual_rail_v18_t2_n3](../results/phase2/half_adder_dual_rail/designs/half_adder_dual_rail_v18_t2_n3.litematic) | 18 | 2×3×3 | 2 gt | 3 | 单个使用 | 1 | S 15，C 15 | 两道都通过 | 第 6 次 |

占地没有算上把输入变成正反两根线的那部分电路。

这个电路很挤，接线要照下面的接法来：A 和 B 是用红石粉指着方块，不能把中继器直接怼进方块；NB 要从底下的方块送进来，
红石粉或中继器从侧面直接接都会算错。

<details><summary>每个接口的位置，和一种查过的接法</summary>

- `half_adder_dual_rail_v18_t2_n3`：A (1, 1, 0)：(1, 1, -2) 放中继器朝南，(1, 1, -1) 放红石粉，(1, 0, -2) 放玻璃（垫底），(1, 0, -1) 放玻璃（垫底）；B (1, 2, 1)：(2, 2, 1) 放红石粉，(3, 2, 1) 放中继器朝西，(2, 1, 1) 放玻璃（垫底），(3, 1, 1) 放玻璃（垫底）；NA (1, 2, 2)：(1, 2, 3) 放中继器朝北，(1, 1, 3) 放玻璃（垫底）；NB (1, 1, 1)：(2, 0, 1) 放中继器朝西，(2, -1, 1) 放玻璃（垫底）；S (0, 2, 0)：(0, 2, -1) 放中继器朝北，(0, 1, -1) 放玻璃（垫底）；C (0, 1, 2)：(0, 1, 3) 放中继器朝南，(0, 0, 3) 放玻璃（垫底）

</details>

来源（搜索程序的原始记录）：

- `half_adder_dual_rail_v18_t2_n3`：CP-SAT from an empty box, network from scratch

## 异或门

两个输入不一样时输出亮。

任务文件：[xor.yaml](../configs/benchmarks/xor.yaml)

| 文件名 | 每片格数 | 外形（宽×高×深） | 最慢延迟 | 元件数 | 堆叠 | 输入至少 | 输出至少 | 证明 | 游戏实测 |
|---|---|---|---|---|---|---|---|---|---|
| [xor_v24_t4_n2](../results/phase2/xor/designs/xor_v24_t4_n2.litematic) | 24 | 3×3×4 | 4 gt | 2 | 往上叠，转 180° 交替，每隔 2 格 | 15 | 13 | 两道都通过 | 第 6 次 |
| [xor_v28_t2_n2](../results/phase2/xor/designs/xor_v28_t2_n2.litematic) | 28 | 2×4×5 | 2 gt | 2 | 往上叠，转 180° 交替，每隔 2 格 | 15 | 11 | 两道都通过 | 第 5 次 |

<details><summary>每个接口的位置，和一种查过的接法</summary>

- `xor_v24_t4_n2`：A (0, 1, 1)：(-1, 1, 1) 放中继器朝东，(-1, 0, 1) 放玻璃（垫底）；B (2, 1, 2)：(3, 1, 2) 放中继器朝西，(3, 0, 2) 放玻璃（垫底）；S (2, 2, 0)：(3, 2, -1) 放中继器朝北，(3, 2, 0) 放实体方块，(3, 1, -1) 放玻璃（垫底）
- `xor_v28_t2_n2`：A (0, 3, 3)：(-1, 3, 3) 放中继器朝东，(-1, 2, 3) 放玻璃（垫底）；B (1, 3, 2)：(2, 3, 2) 放中继器朝西，(2, 2, 2) 放玻璃（垫底）；S (0, 2, 1)：(-1, 2, 1) 放中继器朝西，(-1, 1, 1) 放玻璃（垫底）

</details>

来源（搜索程序的原始记录）：

- `xor_v24_t4_n2`：CP-SAT from an empty box, network from scratch
- `xor_v28_t2_n2`：CP-SAT from an empty box, network from scratch

## T 触发器

按一下翻转一次，4–20 gt 的脉冲都行；两次脉冲之间要等输出稳定。

任务文件：[t_flip_flop.yaml](../configs/benchmarks/t_flip_flop.yaml)

| 文件名 | 每片格数 | 外形（宽×高×深） | 最慢延迟 | 元件数 | 堆叠 | 输入至少 | 输出至少 | 证明 | 游戏实测 |
|---|---|---|---|---|---|---|---|---|---|
| [t_flip_flop_v36_t4_n4](../results/phase3/t_flip_flop/designs/t_flip_flop_v36_t4_n4.litematic) | 36 | 3×3×6 | 4 gt | 4 | 往上叠，转 180° 交替，每隔 2 格 | 15 | 14 | 两道都通过 | 第 4 次 |
| [t_flip_flop_v36_t8_n5](../results/phase3/t_flip_flop/designs/t_flip_flop_v36_t8_n5.litematic) | 36 | 4×3×3 | 8 gt | 5 | 横着排，每隔 4 格放一份 | 1 | 15 | 两道都通过 | 第 1 次 |
| [t_flip_flop_v45_t8_n5](../results/phase3/t_flip_flop/designs/t_flip_flop_v45_t8_n5.litematic) | 45 | 3×3×5 | 8 gt | 5 | 横着排，每隔 3 格放一份 | 1 | 15 | 两道都通过 | 第 1 次 |

<details><summary>每个接口的位置，和一种查过的接法</summary>

- `t_flip_flop_v36_t4_n4`：CLK (2, 1, 3)：(3, 1, 3) 放中继器朝西，(3, 0, 3) 放玻璃（垫底）；Q (0, 1, 0)：(0, 1, -1) 放中继器朝北，(0, 0, -1) 放玻璃（垫底）
- `t_flip_flop_v36_t8_n5`：CLK (2, 1, 0)：(2, 1, -2) 放中继器朝南，(2, 1, -1) 放实体方块，(2, 0, -2) 放玻璃（垫底）；Q (0, 2, 2)：(0, 2, 3) 放中继器朝南，(0, 1, 3) 放玻璃（垫底）
- `t_flip_flop_v45_t8_n5`：CLK (1, 2, 4)：(1, 2, 5) 放中继器朝北，(1, 1, 5) 放玻璃（垫底）；Q (2, 2, 0)：(2, 2, -1) 放中继器朝北，(2, 1, -1) 放玻璃（垫底）

</details>

来源（搜索程序的原始记录）：

- `t_flip_flop_v36_t4_n4`：CP-SAT from an empty box, network from scratch
- `t_flip_flop_v36_t8_n5`：from scratch
- `t_flip_flop_v45_t8_n5`：from scratch

## T 触发器（A/B 镜像堆叠）

功能同上，相邻两片互为镜像，规范要求的另一种堆法。

任务文件：[ab_t_flip_flop.yaml](../configs/benchmarks/ab_t_flip_flop.yaml)

| 文件名 | 每片格数 | 外形（宽×高×深） | 最慢延迟 | 元件数 | 堆叠 | 输入至少 | 输出至少 | 证明 | 游戏实测 |
|---|---|---|---|---|---|---|---|---|---|
| [ab_t_flip_flop_v36_t10_n5](../results/phase3/ab_t_flip_flop/designs/ab_t_flip_flop_v36_t10_n5.litematic) | 36 | 4×3×3 | 10 gt | 5 | 横着排，前后镜像交替，每隔 2 格，错开 +3 格（z 方向） | 1 | 15 | 两道都通过 | 第 1 次 |
| [ab_t_flip_flop_v48_t8_n5](../results/phase3/ab_t_flip_flop/designs/ab_t_flip_flop_v48_t8_n5.litematic) | 48 | 3×4×4 | 8 gt | 5 | 横着排，前后镜像交替，每隔 3 格 | 3 | 15 | 两道都通过 | 第 1 次 |

<details><summary>每个接口的位置，和一种查过的接法</summary>

- `ab_t_flip_flop_v36_t10_n5`：CLK (1, 2, 2)：(1, 3, 1) 放中继器朝南，(1, 3, 2) 放实体方块；Q (0, 2, 0)：(0, 2, -1) 放中继器朝北，(0, 1, -1) 放玻璃（垫底）
- `ab_t_flip_flop_v48_t8_n5`：CLK (1, 1, 3)：(1, 1, 4) 放中继器朝北，(1, 0, 4) 放玻璃（垫底）；Q (2, 3, 0)：(2, 3, -1) 放中继器朝北，(2, 2, -1) 放玻璃（垫底）

</details>

来源（搜索程序的原始记录）：

- `ab_t_flip_flop_v36_t10_n5`：from scratch
- `ab_t_flip_flop_v48_t8_n5`：from scratch

## 16 档存储

记住 0–15 的信号强度。WE 来一个 10–20 gt 的脉冲时存下 D，写入期间 D 不能变。

任务文件：[hex_memory.yaml](../configs/benchmarks/hex_memory.yaml)

| 文件名 | 每片格数 | 外形（宽×高×深） | 最慢延迟 | 元件数 | 堆叠 | 输入至少 | 输出至少 | 证明 | 游戏实测 |
|---|---|---|---|---|---|---|---|---|---|
| [hex_memory_v48_t10_n4](../results/phase3/hex_memory/designs/hex_memory_v48_t10_n4.litematic) | 48 | 3×4×4 | 10 gt | 4 | 单个使用 | 1 | 0–15 都有 | 两道都通过 | 第 1 次 |

接线：`hex_memory_v48_t10_n4` 的输入 D 的线上还会有别的信号，直接拿红石粉接，信号会倒流回去。要先各过一个比较器再接进来，它们没有算进格数和延迟。

<details><summary>每个接口的位置，和一种查过的接法</summary>

- `hex_memory_v48_t10_n4`：D (2, 3, 1)：(3, 3, 1) 放比较器朝西，(3, 2, 1) 放玻璃（垫底）；WE (0, 1, 2)：(-1, 0, 2) 放中继器朝东，(-1, -1, 2) 放玻璃（垫底）；Q (2, 2, 3)：(2, 2, 4) 放比较器朝南，(2, 1, 4) 放玻璃（垫底）

</details>

来源（搜索程序的原始记录）：

- `hex_memory_v48_t10_n4`：from scratch

## 加减积分器

按住 UP 就每 4 gt 加一，按住 DN 就每 4 gt 减一，到 0 和 15 封顶，同时按住不变。

任务文件：[analog_updown_integrator.yaml](../configs/benchmarks/analog_updown_integrator.yaml)

| 文件名 | 每片格数 | 外形（宽×高×深） | 最慢延迟 | 元件数 | 堆叠 | 输入至少 | 输出至少 | 证明 | 游戏实测 |
|---|---|---|---|---|---|---|---|---|---|
| [analog_updown_integrator_v60_t4_n4](../results/phase4/analog_updown_integrator/designs/analog_updown_integrator_v60_t4_n4.litematic) | 60 | 3×4×5 | 4 gt | 4 | 单个使用 | 15 | 0–15 都有 | 两道都通过 | 第 1 次 |
| [analog_updown_integrator_v45_t6_n5](../results/phase4/analog_updown_integrator/designs/analog_updown_integrator_v45_t6_n5.litematic) | 45 | 3×3×5 | 6 gt | 5 | 单个使用 | 1 | 0–15 都有 | 两道都通过 | 第 1 次 |

<details><summary>每个接口的位置，和一种查过的接法</summary>

- `analog_updown_integrator_v60_t4_n4`：UP (2, 2, 0)：(2, 2, -1) 放中继器朝南，(2, 1, -1) 放玻璃（垫底）；DN (2, 2, 3)：(3, 2, 3) 放中继器朝西，(3, 1, 3) 放玻璃（垫底）；Q (1, 1, 4)：(1, 1, 5) 放比较器朝南，(1, 0, 5) 放玻璃（垫底）
- `analog_updown_integrator_v45_t6_n5`：UP (0, 2, 4)：(0, 2, 5) 放中继器朝北，(0, 1, 5) 放玻璃（垫底）；DN (0, 2, 0)：(0, 2, -1) 放中继器朝南，(0, 1, -1) 放玻璃（垫底）；Q (2, 2, 0)：(2, 2, -1) 放比较器朝北，(2, 1, -1) 放玻璃（垫底）

</details>

来源（搜索程序的原始记录）：

- `analog_updown_integrator_v60_t4_n4`：from scratch
- `analog_updown_integrator_v45_t6_n5`：from scratch

## 计数器的一位

一片是一位，串成 n 片就是 n 位二进制计数器。

任务文件：[ripple_counter_slice.yaml](../configs/benchmarks/ripple_counter_slice.yaml)

| 文件名 | 每片格数 | 外形（宽×高×深） | 最慢延迟 | 元件数 | 堆叠 | 输入至少 | 输出至少 | 证明 | 游戏实测 |
|---|---|---|---|---|---|---|---|---|---|
| [ripple_counter_slice_v36_t8_n5](../results/phase4/ripple_counter_slice/designs/ripple_counter_slice_v36_t8_n5.litematic) | 36 | 4×3×3 | 8 gt | 5 | 横着排，每隔 4 格放一份 | 3 | 15 | 两道都通过 | 第 1 次 |
| [ripple_counter_slice_v48_t4_n5](../results/phase4/ripple_counter_slice/designs/ripple_counter_slice_v48_t4_n5.litematic) | 48 | 4×3×4 | 4 gt | 5 | 横着排，每隔 4 格放一份 | 4 | 15 | 两道都通过 | 第 1 次 |

可以一直串下去，越往后的位翻得越慢。`_x4` 就是一个完整的 4 位计数器：36 格的往上数，48 格的倒着数。

<details><summary>每个接口的位置，和一种查过的接法</summary>

- `ripple_counter_slice_v36_t8_n5`：CLK (0, 2, 1)：和相邻的片直接连着；Q (3, 2, 1)：和相邻的片直接连着
- `ripple_counter_slice_v48_t4_n5`：CLK (3, 1, 0)：和相邻的片直接连着；Q (0, 1, 0)：和相邻的片直接连着

</details>

来源（搜索程序的原始记录）：

- `ripple_counter_slice_v36_t8_n5`：from scratch
- `ripple_counter_slice_v48_t4_n5`：from scratch

## 全加器

一片加一位，串起来就是多位加法器。`_x4` 是完整的 4 位加法器，两排拉杆是两个加数，灯显示和。

任务文件：[full_adder_slice.yaml](../configs/benchmarks/full_adder_slice.yaml)

| 文件名 | 每片格数 | 外形（宽×高×深） | 最慢延迟 | 元件数 | 堆叠 | 输入至少 | 输出至少 | 证明 | 游戏实测 |
|---|---|---|---|---|---|---|---|---|---|
| [full_adder_slice_v80_t8_n5](../results/phase4/full_adder_slice/designs/full_adder_slice_v80_t8_n5.litematic) | 80 | 8×5×2 | 8 gt | 5 | 横着排，每隔 8 格放一份 | 14 | S 2，CO 14 | 两道都通过 | 第 3 次 |
| [full_adder_slice_v105_t8_n5](../results/phase4/full_adder_slice/designs/full_adder_slice_v105_t8_n5.litematic) | 105 | 7×5×3 | 8 gt | 5 | 横着排，每隔 7 格放一份 | 15 | S 5，CO 11 | 两道都通过 | 第 3 次 |
| [full_adder_slice_v180_t8_n6](../results/phase4/full_adder_slice/designs/full_adder_slice_v180_t8_n6.litematic) | 180 | 6×5×6 | 8 gt | 6 | 横着排，每隔 6 格放一份 | 14 | S 11，CO 15 | 两道都通过 | 第 1 次 |
| [full_adder_slice_v150_t10_n6](../results/phase4/full_adder_slice/designs/full_adder_slice_v150_t10_n6.litematic) | 150 | 6×5×5 | 10 gt | 6 | 横着排，每隔 6 格放一份 | 7 | S 12，CO 11 | 两道都通过 | 第 1 次 |

**能串多长？** 位数一多，个别输入变化会让进位来回翻很多次，把远处的火把短暂烧断，之后约 100 gt（5 秒）内结果可能是错的。
算过所有输入和所有先后顺序，保证不会烧断的长度是：80、105、180 格的三种最多 7 位，150 格的最多 4 位。再长大多数时候也对，
但不保证：在官方服务端上，150 格的接 5 位、180 格的接 8 位、80 和 105 格的接 9 位时烧断过，其中 150 格（6 位起）和
180 格（8 位）还见过算错的和。

**选哪个？** 先看 80 格的：最小，也不比别的慢。它的弱点是“和”的信号很弱：三个输入全开时强度只有 2，后面只能再接一格红石粉，
要接远就紧挨着放一个中继器（多 2 gt）。105 格的那种“和”至少有 5，180 和 150 格的至少有 11。进位都不弱。

<details><summary>每个接口的位置，和一种查过的接法</summary>

- `full_adder_slice_v80_t8_n5`：A (2, 1, 0)：(2, 1, -2) 放中继器朝南，(2, 1, -1) 放实体方块，(2, 0, -2) 放玻璃（垫底）；B (4, 3, 1)：(4, 3, 2) 放中继器朝北，(4, 2, 2) 放玻璃（垫底）；CI (0, 1, 0)：和相邻的片直接连着；S (6, 4, 1)：(6, 4, 2) 放实体方块，(6, 4, 3) 放中继器朝南，(6, 3, 3) 放玻璃（垫底）；CO (7, 1, 0)：和相邻的片直接连着
- `full_adder_slice_v105_t8_n5`：A (5, 3, 2)：(5, 3, 3) 放中继器朝北，(5, 2, 3) 放玻璃（垫底）；B (3, 1, 0)：(3, 1, -2) 放中继器朝南，(3, 1, -1) 放实体方块，(3, 0, -2) 放玻璃（垫底）；CI (6, 2, 1)：和相邻的片直接连着；S (0, 1, 0)：(0, 1, -1) 放中继器朝北，(0, 0, -1) 放玻璃（垫底）；CO (0, 2, 1)：和相邻的片直接连着
- `full_adder_slice_v180_t8_n6`：A (4, 3, 5)：(4, 3, 6) 放中继器朝北，(4, 2, 6) 放玻璃（垫底）；B (4, 2, 0)：(4, 2, -2) 放中继器朝南，(4, 2, -1) 放实体方块，(4, 1, -2) 放玻璃（垫底）；CI (5, 3, 2)：和相邻的片直接连着；S (0, 3, 5)：(0, 3, 6) 放中继器朝南，(0, 2, 6) 放玻璃（垫底）；CO (0, 3, 2)：和相邻的片直接连着
- `full_adder_slice_v150_t10_n6`：A (3, 4, 4)：(3, 4, 5) 放中继器朝北，(3, 3, 5) 放玻璃（垫底）；B (1, 1, 4)：(1, 1, 5) 放中继器朝北，(1, 0, 5) 放玻璃（垫底）；CI (0, 4, 0)：和相邻的片直接连着；S (1, 2, 0)：(1, 2, -2) 放中继器朝北，(1, 2, -1) 放实体方块，(1, 1, -2) 放玻璃（垫底）；CO (5, 4, 0)：和相邻的片直接连着

</details>

来源（搜索程序的原始记录）：

- `full_adder_slice_v80_t8_n5`：CP-SAT from an empty 8x5x2 box (34 s, 1 worker) for a 5-part network of the random search, wiring rules learned automatically; network and box chosen by the developer (Claude)
- `full_adder_slice_v105_t8_n5`：CP-SAT in a 7x5x3 box near an earlier layout of the same network (19 s, 1 worker), with a stronger S asked for; that layout was grown from scratch and squeezed; choices by the developer (Claude)
- `full_adder_slice_v180_t8_n6`：from scratch: random network search, then grown into a 7x5x7 box and squeezed; box sizes and seeds chosen by the developer (Claude)
- `full_adder_slice_v150_t10_n6`：from scratch: random network search, then grown into a 7x5x7 box and squeezed; box sizes and seeds chosen by the developer (Claude)

## 在真实游戏里测过什么

用另外写的测试程序，在没有改动过的官方服务端里用命令摆放和切换，单片和堆叠都测，每种电路换多个位置和朝向。没有用 Litematica 粘贴，
也没有手拉拉杆。方块改过一格，旧的记录就不再算数，上面的表会自动变回“还没测”。

| 次 | 日期 | 版本 | 成品 | 电路数 | 输出检查 | 错误 |
|---|---|---|---|---|---|---|
| 1 | 2026-12-25（提交 `80864e2`） | 1.20.1、1.20.4、1.21.1、1.21.4、1.21.11 | half_adder_v48_t6_n9、half_adder_v50_t6_n7、half_adder_v56_t6_n5、t_flip_flop_v36_t8_n5、t_flip_flop_v45_t8_n5、ab_t_flip_flop_v36_t10_n5、ab_t_flip_flop_v48_t8_n5、hex_memory_v48_t10_n4、analog_updown_integrator_v60_t4_n4、analog_updown_integrator_v45_t6_n5、ripple_counter_slice_v36_t8_n5、ripple_counter_slice_v48_t4_n5、full_adder_slice_v180_t8_n6、full_adder_slice_v150_t10_n6 | 3136 | 310070 | 0 |
| 2 | 2026-12-25（提交 `ae6131d`） | 1.20.1、1.20.4、1.21.1、1.21.4、1.21.11 | xor_v32_t4_n5（已撤下）、half_adder_dual_rail_v36_t2_n3（已撤下） | 960 | 67200 | 0 |
| 3 | 2026-12-25（提交 `6749d42`） | 1.20.1、1.20.4、1.21.1、1.21.4、1.21.11 | full_adder_slice_v80_t8_n5、full_adder_slice_v105_t8_n5 | 640 | 120320 | 0 |
| 4 | 2026-12-26（提交 `de50bfd`） | 1.20.1、1.20.4、1.21.1、1.21.4、1.21.11 | t_flip_flop_v36_t4_n4 | 480 | 48000 | 0 |
| 5 | 2026-12-26（提交 `de50bfd`） | 1.20.1、1.20.4、1.21.1、1.21.4、1.21.11 | xor_v28_t2_n2 | 800 | 65280 | 0 |
| 6 | 2026-12-27（提交 `de50bfd`） | 1.20.1、1.20.4、1.21.1、1.21.4、1.21.11 | xor_v24_t4_n2、half_adder_dual_rail_v18_t2_n3 | 1280 | 103680 | 0 |
| 7 | 2026-12-27（提交 `de50bfd`） | 1.20.1、1.20.4、1.21.1、1.21.4、1.21.11 | half_adder_v36_t4_n3 | 800 | 130560 | 0 |

## 另外做的机器

这些机器比较大，是单独设计、在官方服务端里实测的，不是用这个系统自动设计的，也没有经过上面那两道证明。文件和说明在 `machines/` 里。
**先看清楚版本：** 除法器只能用在基岩版，加法器只能用在 Java 版。

| 做什么 | 哪个版本 | 能算什么 | 速度 | 大小 | 实测 | 说明和文件 |
|---|---|---|---|---|---|---|
| 十六进制加法器，54 格 | **Java 版** 1.21.1 或更新 | 最多 8 位十六进制数相加 | 每 4 gt（0.2 秒）可换一组输入，延迟 14 gt | 每位 6×9 = 54 格，2 格高 | 官方服务端 1.21.1、1.21.11，8 种朝向，共约 5000 次加法，0 次错误 | [java/hex_adder_2high_54](../machines/java/hex_adder_2high_54/README.md) |
| 十六进制加法器，60 格（旧版，接法不同） | **Java 版** 1.21.1 或更新 | 最多 8 位十六进制数相加 | 每 4 gt（0.2 秒）可换一组输入，延迟 12 gt | 每位 6×10 = 60 格，2 格高 | 官方服务端 1.21.1、1.21.11，8 种朝向，共约 3600 次加法，0 次错误 | [java/hex_adder_2high](../machines/java/hex_adder_2high/README.md) |
| 模拟除法器 12rt | **基岩版** 1.26.70 或更新 | 0–7 除以 1–8，给出余数 | 转一圈 1.2 秒 | 整台 56×7×38 格 | 官方基岩版服务端 1.26.71.1，64 种输入全部试过，0 次错误 | [bedrock/divider_12rt_11rt](../machines/bedrock/divider_12rt_11rt/README.md) |
| 模拟除法器 11rt | **基岩版** 1.26.70 或更新 | 0–7 除以 1–8，给出余数 | 转一圈 1.1 秒 | 整台 56×7×38 格 | 官方基岩版服务端 1.26.71.1，64 种输入全部试过，0 次错误 | [bedrock/divider_12rt_11rt](../machines/bedrock/divider_12rt_11rt/README.md) |
| 模拟除法器 6rt | **基岩版** 1.26.70 或更新 | 0–15 除以 1–15，给出余数 | 转一圈 0.6 秒 | 整台 62×9×32 格 | 官方基岩版服务端 1.26.71.1，240 种输入全部试过，0 次错误 | [bedrock/divider_6rt](../machines/bedrock/divider_6rt/README.md) |
