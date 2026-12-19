# -*- coding: utf-8 -*-
"""
pd_disagg.py —— PD 解耦：Prefill 池 / Decode 池分离 + KV 迁移 + 连续批处理

机理（为什么快）：
  prefill 和 decode 是两种性格完全不同的负载：
    prefill —— 计算受限（大 GEMM 吃满算力），批内 token 多、时延敏感（TTFT）；
    decode  —— 访存受限（每步 1 token，瓶颈是把权重/KV 从内存读一遍）。
  合在一台设备上跑，decode 步会被插进来的 prefill 大块计算反复打断
  （token 间时延抖动），prefill 又被 decode 占着的 KV 拖累并发。

  PD 解耦：两池设备各司其职。
    Prefill 池：专心吃大 GEMM，做完把 KV Cache 打包，经高速链路
               （link_bandwidth）迁移到 Decode 池；
    Decode 池：连续批处理（continuous batching）—— 多请求的 decode 步
               合成一个大 batch，权重只读一遍服务所有请求，
               访存受限负载的吞吐近似随 batch 线性涨（decode_batch_growth
               刻画边际收益递减：批 +1，步时间只涨一点点）。
  KV 迁移成本 = tokens × kv_bytes_per_token / link_bandwidth，
  这笔钱要小于解耦省下的打断损失，才是净赚 —— 长 prompt、高并发时成立。

对外接口：
  PDEngine —— 管两池 + 迁移队列，decode_request() 返回该请求的
              (每步时延序列, 完成时刻)。基线（use_pd_disagg=False）时
              退化为「同一台设备 prefill+decode 混跑，batch=1」。
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .config import ModelConfig, SchedulerConfig
from .device import Device


@dataclass
class DecodeTrace:
    """一个请求 decode 阶段的账目。"""
    request: str
    n_tokens: int                     # 要生成的 token 数
    kv_bytes: float                   # 迁移的 KV 字节数
    migration: tuple[float, float] | None = None   # KV 迁移 (start, end)
    steps: list[tuple[float, float]] = field(default_factory=list)  # 每步 (start, end)
    finish: float = 0.0

    @property
    def mean_step(self) -> float:
        if not self.steps:
            return 0.0
        return sum(e - s for s, e in self.steps) / len(self.steps)

    @property
    def tpot(self) -> float:
        """time per output token：相邻两步开始的间隔均值（含排队）。"""
        if len(self.steps) < 2:
            return self.mean_step
        gaps = [self.steps[i + 1][0] - self.steps[i][0] for i in range(len(self.steps) - 1)]
        return sum(gaps) / len(gaps)


class PDEngine:
    """Prefill 池 + Decode 池。

    prefill_pool / decode_pool 各是一组 Device；合一模式下两池指向同一组设备。
    decode 的连续批处理用一个简化的「批槽位」模型：
      每步把所有活着请求的 decode 合成一个 batch 在 decode 设备的
      compute 通道上一次跑完 —— 步时间 = 单请求步时间 × (1 + growth×(B−1))。
    """

    def __init__(self, prefill_pool: list[Device], decode_pool: list[Device],
                 model: ModelConfig, scfg: SchedulerConfig) -> None:
        self.prefill_pool = prefill_pool
        self.decode_pool = decode_pool
        self.model = model
        self.scfg = scfg
        self.disagg = scfg.use_pd_disagg
        self.traces: list[DecodeTrace] = []
        self._decode_cursor: dict[str, float] = {}   # 设备名 → decode 通道下次可用时刻

    # ------------------------------------------------------------------
    def pick_decode_device(self, kv_bytes: float) -> Device | None:
        """给迁移后的 KV 挑一台 decode 设备：容量够 + 最早空闲。"""
        best: Device | None = None
        best_key = None
        for dev in self.decode_pool:
            if not dev.try_alloc_kv(kv_bytes):
                continue
            key = dev.compute.free_at
            if best_key is None or key < best_key:
                best, best_key = dev, key
        return best

    # ------------------------------------------------------------------
    def migrate_kv(self, req_tag: str, n_tokens: int, prefill_dev: Device,
                   earliest: float) -> tuple[Device, tuple[float, float]] | None:
        """PD 解耦：把 prefill 算好的 KV 从 Prefill 池迁到 Decode 池。

        合一模式（非解耦）：不迁移，KV 留在原地，返回 None。
        """
        kv_bytes = n_tokens * self.model.kv_bytes_per_token
        if not self.disagg:
            dev = self.decode_pool[0]
            ok = dev.try_alloc_kv(kv_bytes)
            return (dev, None) if ok else None
        dev = self.pick_decode_device(kv_bytes)
        if dev is None or dev is prefill_dev:
            # 目标就是自己（池有交叠）→ 零迁移
            if dev is not None:
                return dev, None
            return None
        # 源端发送 + 目的端接收都占 comm 通道（真实迁移两头都要过链路）
        bw = self.scfg.link_bandwidth
        prefill_dev.run_comm(earliest, kv_bytes, bw, f"{req_tag} kv-out")
        s, e = dev.run_comm(earliest, kv_bytes, bw, f"{req_tag} kv-in")
        return dev, (s, e)

    # ------------------------------------------------------------------
    def decode_request(self, req_tag: str, dev: Device, prompt_tokens: int,
                       gen_tokens: int, earliest: float,
                       batch_size: int = 1) -> DecodeTrace:
        """在 dev 上 decode gen_tokens 步，返回账目。

        步时间机理（访存受限）：
          单请求每步 ≈ 把该读的权重/KV 从内存过一遍：
              读量 ≈ 激活专家权重(topk×expert_bytes×层数) + KV(prompt+已生成)
              步时间 = 读量 / mem_bandwidth
          batch=B 时权重只读一遍、KV 各读各的：
              步时间 = 权重读一遍/B 请求共享 → 近似 ×(1 + growth×(B−1))
          连续批处理允许 B 随时间变化（请求进出）；本实现由调度器按
          scfg.decode_batch_size 上限传入当时的并发数。
        """
        m = self.model
        trace = DecodeTrace(request=req_tag, n_tokens=gen_tokens,
                            kv_bytes=prompt_tokens * m.kv_bytes_per_token)
        weights_read = m.topk * m.expert_bytes * m.num_layers
        cursor = max(earliest, self._decode_cursor.get(dev.cfg.name, 0.0))
        for i in range(gen_tokens):
            kv_read = (prompt_tokens + i) * m.kv_bytes_per_token
            step = (weights_read + kv_read) / dev.cfg.mem_bandwidth
            step *= (1.0 + self.scfg.decode_batch_growth * max(0, batch_size - 1))
            s, e = dev.run_compute(cursor, step, f"{req_tag} decode#{i}",
                                   flops=m.flops_per_token_layer * m.num_layers)
            trace.steps.append((s, e))
            cursor = e
        self._decode_cursor[dev.cfg.name] = cursor
        trace.finish = cursor
        self.traces.append(trace)
        return trace
