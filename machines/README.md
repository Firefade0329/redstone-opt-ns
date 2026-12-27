# 另外做的机器

这里的机器比较大，不是用本仓库的系统自动设计出来的，是单独设计、在官方服务端里实测的。它们**没有**经过 `results/` 里那些成品的两道证明，
所以单独放一处，不和自动设计的成品混在一起。

**先看清楚是哪个版本的：** Java 版和基岩版的红石规则不一样，换到另一个版本不保证能用。

| 文件夹 | 是什么 | 哪个版本 |
|---|---|---|
| [java/hex_adder_2high_54](java/hex_adder_2high_54/README.md) | 十六进制加法器，2 格高，每位 54 格 | Java 版 |
| [java/hex_adder_2high](java/hex_adder_2high/README.md) | 同上，每位 60 格的旧版，延迟少 2 gt。接法不一样 | Java 版 |
| [bedrock/divider_12rt_11rt](bedrock/divider_12rt_11rt/README.md) | 两台模拟除法器，转一圈 1.2 秒和 1.1 秒 | **基岩版** |
| [bedrock/divider_6rt](bedrock/divider_6rt/README.md) | 模拟除法器，转一圈 0.6 秒，数字范围更大 | **基岩版** |

尺寸、速度和实测记录的汇总在[成品目录](../docs/DESIGNS.md)里。那些数字和每个文件的编码登记在 [machines.yaml](machines.yaml)，
测试会核对文件有没有被改过。要再加一台，见[扩展指南](../docs/EXTENDING.md#放一台另外做的机器)。

“模拟”（也叫模红）是指用红石信号的强度表示数字：强度 0–15 就是数字 0–15。1 rt（红石刻）= 2 gt = 0.1 秒。
