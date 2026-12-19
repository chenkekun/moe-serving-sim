# -*- coding: utf-8 -*-
"""
MoE 推理服务调度模拟器 · 参考实现

模块一览：
- config          设备/模型/调度参数配置（dataclass）
- device          模拟设备（算力、带宽、驻留专家 LRU、双通道资源占用）
- prefix_cache    radix tree 前缀 KV 缓存 + 缓存感知路由打分
- inc_moe         增量专家通信（delta 计算、全量 vs 增量对比）
- spec_prefill    推测稀疏预填充（层组重要性打分 → run/defer/skip）
- layered_prefill 层组×chunk 二维流水（计算通信重叠、跨设备层组流水）
- pd_disagg       Prefill 池 / Decode 池 + KV 迁移 + 连续批处理
- scheduler       总调度器（把上面全部串成请求生命周期）

纯 Python 3.12 标准库实现，不依赖 GPU；numpy 可选（当前未用到）。
所有时间单位：秒；所有数据量单位：字节。

对外一句话用法：
    from engine.scheduler import Scheduler, Request
"""

from .config import DeviceConfig, ModelConfig, SchedulerConfig  # noqa: F401
from .scheduler import Request, Scheduler, WorkloadReport  # noqa: F401
