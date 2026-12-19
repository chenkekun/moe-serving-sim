# moe-serving-sim

**MoE 推理服务调度模拟器：前缀缓存感知路由、分层预填充、增量专家传输、推测稀疏预填充、Prefill/Decode 解耦。**

[![verify](https://github.com/chenkekun/moe-serving-sim/actions/workflows/verify.yml/badge.svg)](https://github.com/chenkekun/moe-serving-sim/actions/workflows/verify.yml)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![deps](https://img.shields.io/badge/dependencies-stdlib%20only-green)
![license](https://img.shields.io/badge/license-Research-blue)
[![status](https://img.shields.io/badge/status-CI%20passing-2ea44f)](docs/status.md)

[English](README.md) | **简体中文**

纯 Python 标准库实现，零第三方依赖。每一条调度结论都*可证伪*：每项技术都是 `SchedulerConfig` 里的一个开关，单个测试脚本会把基线跟每个消融配置逐一对比，并断言数字。

```bash
python3 tests/test_engine.py
# ... ALL PASS —— 15 项断言组
```

## 亮点

- **完整的请求生命周期模型**——路由 → 前缀缓存 → 推测稀疏预填充 → 分层预填充 → PD 解耦 → 记账，每一阶段都有度量。
- **六项可独立开关的技术**——分层预填充、增量专家传输、计算/通信重叠、前缀缓存、SpecPrefill、PD 解耦。
- **消融优先的设计**——每项机制在同一条代码路径上都有基线，矩阵把每项收益归因到对应开关。
- **零依赖**——只用标准库，凡有 Python 3.10+ 的环境都能跑。
- **CI 强制的数字**——测试脚本断言每一条公布的测量值。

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
- **消融矩阵（8 请求 × 2 设备，重载）**：基线平均 TTFT `7258.6 ms` → 全开 `198.9 ms`；矩阵同时揭示技术之间的协同效应——分层预填充与增量专家传输配套开启时收益最大（全开 `198.9 ms`，分层预填充单独 `12404.2 ms`），这正是模拟器要暴露的耦合关系。

## 模型

`ModelConfig` 默认是一个稀疏 MoE：32 层、层组大小 8、1024 个细粒度专家、top-k 3、共享专家，每 token KV 字节数可配。`DeviceConfig` 模拟异构节点（不同 FLOPs、内存带宽、网络带宽、专家缓存容量）。所有参数都是普通 dataclass，可直接在测试里构造，或从你自己的配置加载。

## 快速开始

```python
from engine.config import DeviceConfig, ModelConfig, SchedulerConfig
from engine.scheduler import Request, Scheduler

sched = Scheduler(
    [DeviceConfig(name="gpu-0"), DeviceConfig(name="gpu-1")],
    ModelConfig(),
    SchedulerConfig(use_layered_prefill=True, use_inc_moe=True,
                    use_prefix_cache=True, use_pd_disagg=True),
)
report = sched.run_workload([Request(req_id="r1", arrival=0.0,
                                     prompt=list(range(512)), gen_tokens=32)])
print(report.pretty())
```

## 状态

自包含的服务调度参考实现。它建模服务调度机理并数值验证调度决策；`use_remote_kv` 是给节点间共享 KV 服务预留的接入钩子，默认关闭。

## 引用

```bibtex
@software{chen2026moeservingsim,
  author  = {Chen, Kekun},
  title   = {moe-serving-sim: A Pure-Python Simulator for MoE Inference Serving},
  year    = {2026},
  version = {0.5.0},
  url     = {https://github.com/chenkekun/moe-serving-sim}
}
```

## 许可证

采用 Chen Kekun 研究许可——可自由用于研究、评估与学习；商业使用与再分发需获得许可。详见 [LICENSE](LICENSE)。
