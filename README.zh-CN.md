# moe-serving-sim

> **研究预览。** 本仓库用于记录与复现研究思路与参考机制，供学习与评审使用。它不是可直接接入的库：集成代码、数据集、训练权重与部署工具均不在范围内。详见 [NOTICE.md](NOTICE.md) 与 [docs/LIMITATIONS.md](docs/LIMITATIONS.md)。

**MoE 推理服务调度模拟器：前缀缓存感知路由、分层预填充、增量专家传输、推测稀疏预填充、Prefill/Decode 解耦。**

纯 Python 标准库实现，无需 GPU、无需权重、无第三方依赖。目的是让每一条调度结论都*可证伪*：每项技术都是 `SchedulerConfig` 里的一个开关，单个测试脚本会把基线跟每个消融配置逐一对比，并断言数字。

```bash
python3 tests/test_engine.py
# ... ALL PASS —— 15 项断言组
```

[![verify](https://github.com/chenkekun/moe-serving-sim/actions/workflows/verify.yml/badge.svg)](https://github.com/chenkekun/moe-serving-sim/actions/workflows/verify.yml)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![deps](https://img.shields.io/badge/dependencies-stdlib%20only-green)
![license](https://img.shields.io/badge/license-MIT-blue)

[English](README.md) | **简体中文**

## 模拟什么

引擎把请求的完整生命周期走一遍，每一阶段都有记账（TTFT / TPOT / 传输字节 / 缓存命中 / 时间线）：

| 模块 | 文件 | 建模内容 |
|---|---|---|
| 设备与通道 | `engine/device.py` | 每台设备的计算/内存/网络/磁盘带宽、双通道资源占用、专家驻留 LRU |
| 前缀缓存 | `engine/prefix_cache.py` | radix tree KV 前缀缓存、块对齐匹配、叶子 LRU 淘汰、缓存感知路由打分 |
| 分层预填充 | `engine/layered_prefill.py` | 层组 × 分块二维流水、计算/通信重叠、跨设备层组流水 |
| 增量专家通信 | `engine/inc_moe.py` | 只传 delta 的专家传输 vs 全量重装；中继成本对比 |
| 推测稀疏预填充 | `engine/spec_prefill.py` | U 形层组重要性打分、run/defer/skip 三档分类 |
| PD 解耦 | `engine/pd_disagg.py` | Prefill/Decode 池分离、KV 迁移、连续批处理 |
| 远端 KV | `engine/remote_kv.py` | 可选的节点间共享前缀 KV（HTTP + fetch-through，默认关闭） |
| 资源探测 | `engine/resource_probe.py` | 根据实测可用资源自适应决定缓存预算 |
| 总调度器 | `engine/scheduler.py` | 把上述模块串成请求生命周期；`SchedulerConfig` 逐项开关用于消融 |

## 实测性质（来自 `tests/test_engine.py`）

测试脚本会断言下列每一个数字，回归即失败，而不是悄悄漂移：

- **分层预填充 + 增量专家传输** 胜过基线：TTFT `4216.7 → 400.7 ms`，通信 `4182 → 1416 MB`（单项消融：INC-MoE 单独就把通信砍掉 **−88%**）。
- **计算/通信重叠** 把 TTFT 从 `234.2` 降到 `219.4 ms`。
- **SpecPrefill** 把 2/4 个层组移出关键路径，TTFT `560.8 → 438.1 ms`。
- **PD 解耦** 胜过合一部署：墙钟 `749.0 → 481.4 ms`，批内 TPOT 增幅有界（`max batch = 4`）。
- **前缀缓存**：冷启动 `4368.1 ms` → 命中后 `1947.4 ms`，共享 token 命中 `512`。
- **端到端（12 请求、3 设备、全开）**：平均 TTFT `187.38 ms`，P90 `224.91 ms`，传输 `862.5 MB`，缓存命中 `768` token。
- **消融矩阵（8 请求 × 2 设备，重载）**：基线平均 TTFT `7258.6 ms` → 全开 `198.9 ms`；矩阵同时显示，分层预填充**单独**开启反而比基线慢（`12404.2 ms`）——它必须和配套的增量 MoE 一起开才有收益，这正是模拟器要抓出来的交互效应。

## 模型

`ModelConfig` 默认是一个稀疏 MoE：32 层、层组大小 8、1024 个细粒度专家、top-k 3、共享专家，每 token KV 字节数可配。`DeviceConfig` 模拟异构节点（不同 FLOPs、内存带宽、网络带宽、专家缓存容量）。所有参数都是普通 dataclass，可直接在测试里构造，或从你自己的配置加载。

## 状态

研究与模拟代码。它建模服务调度机理并数值验证调度决策，不执行真实权重、不测真实 kernel。`use_remote_kv` 是给节点间共享 KV 服务预留的接入钩子，默认关闭。

## 许可证

MIT
