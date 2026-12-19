# -*- coding: utf-8 -*-
"""
device.py —— 模拟设备：算力 / 显存 / 带宽 / 驻留专家 / 前缀缓存 / 资源通道时间线

核心抽象：一台设备 = 两条**串行资源通道** + 三份**状态**
  通道（lane）：
    - compute：算（prefill 的 GEMM、decode 的逐 token 前向）
    - comm   ：传（专家权重 delta、激活、KV 迁移）
  两条通道**互相独立**，这正是「计算通信重叠」能成立的物理基础：
    第 i 层组在 compute 上算的同时，第 i+1 层组的专家权重在 comm 上飞。
  状态：
    - resident_experts：驻留专家集合（LRU，容量受限）→ INC-MoE 的 delta 基准
    - prefix_cache    ：radix tree 前缀 KV（跨请求共享）
    - kv_used_bytes   ：本设备上活着的 KV Cache 占用 → 决定并发上限

时间推进方式：不做真实 sleep，用「通道空闲时刻」做列表调度（list scheduling）。
`reserve()` 返回的 (start, end) 就是这件事在时间线上的真实落点；
新任务想早开始也得等通道空 → 排队/头阻塞（head-of-line blocking）自然涌现，
这就是基线 P90 TTFT 爆掉的机理，不需要额外写「排队」逻辑。
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Iterable

from .config import DeviceConfig, ModelConfig


@dataclass
class Event:
    """时间线上的一件事（用于打印每步时间线、也用于断言时序）。"""
    start: float          # 开始时刻（秒）
    end: float            # 结束时刻（秒）
    device: str           # 设备名
    lane: str             # compute / comm
    label: str            # 人类可读标签，如 "req3/g1/c2 compute"
    bytes_moved: float = 0.0   # comm 事件搬运的字节数（compute 事件为 0）
    flops: float = 0.0         # compute 事件的浮点运算量

    @property
    def duration(self) -> float:
        return self.end - self.start

    def __str__(self) -> str:  # pragma: no cover - 仅展示用
        extra = ""
        if self.bytes_moved:
            extra = f" {self.bytes_moved/1e6:.1f}MB"
        elif self.flops:
            extra = f" {self.flops/1e9:.1f}GFLOP"
        return (f"[{self.start*1000:9.2f}ms → {self.end*1000:9.2f}ms "
                f"({self.duration*1000:7.2f}ms)] {self.device:6s} {self.lane:7s} "
                f"{self.label}{extra}")


class Lane:
    """一条串行资源通道：任何时刻只能干一件事，任务按 reserve 顺序排队。"""

    def __init__(self, name: str) -> None:
        self.name = name
        self.free_at = 0.0        # 通道下一次空闲的时刻
        self.busy_total = 0.0     # 累计占用时长（算利用率）

    def reserve(self, earliest: float, duration: float) -> tuple[float, float]:
        """占住通道 duration 秒；earliest 是「最早可以开始」的外部约束。

        返回 (start, end)。start = max(earliest, free_at) —— 排队就发生在这里。
        """
        if duration < 0:
            raise ValueError(f"时长不能为负：{duration}")
        start = max(earliest, self.free_at)
        end = start + duration
        self.free_at = end
        self.busy_total += duration
        return start, end


class Device:
    """一台模拟设备。"""

    def __init__(self, cfg: DeviceConfig, model: ModelConfig, prefix_cache=None) -> None:
        self.cfg = cfg
        self.model = model
        self.compute = Lane("compute")
        self.comm = Lane("comm")
        self.events: list[Event] = []

        # —— 驻留专家：LRU，key=专家 id，容量按字节数换算成槽位 ——
        self._resident: "OrderedDict[int, None]" = OrderedDict()
        self.expert_slots = int(cfg.expert_cache_bytes // model.expert_bytes)
        self.expert_load_count = 0        # 累计「真的从外面搬进来」的专家次数（消融用）
        self.expert_evict_count = 0       # 累计淘汰次数（thrash 指标）

        # —— KV Cache 占用（决定这台设备能同时养多少请求）——
        self.kv_used_bytes = 0.0

        # —— 前缀缓存（radix tree），由调度器注入 ——
        self.prefix_cache = prefix_cache

        # —— 并行策略钩子：EP（专家并行）/ TP（张量并行）——
        # 真实的 TP↔EP 动态切换发生在并行策略层（评估报告：TTFT 6.75 倍），
        # 本参考实现只保留状态位与接口，不做数值模拟（见方案文档 §7）。
        self.parallel_mode: str = "EP"

    # ------------------------------------------------------------------
    # 专家驻留（INC-MoE 的地基）
    # ------------------------------------------------------------------
    @property
    def resident_experts(self) -> frozenset[int]:
        """当前驻留的专家 id 集合（只读快照）。"""
        return frozenset(self._resident.keys())

    def load_experts(self, wanted: Iterable[int]) -> set[int]:
        """把 wanted 装入驻留池，返回**本次真正需要传输的 delta 集合**。

        机理：INC-MoE 只搬「本步新激活、且设备上还没有」的专家。
        已驻留的专家 = 0 字节传输，这是通信量从 GB 级掉到 MB 级的根本原因。
        LRU 淘汰：池子满了就踢最久未用的 —— 若工作集超过池容量，
        就会反复踢反复装（thrash），这正是「整请求 prefill」基线慢的机理：
        整请求的专家工作集 = 所有层组的并集，远超池子。
        """
        delta: set[int] = set()
        for eid in wanted:
            if eid in self._resident:
                self._resident.move_to_end(eid)   # 命中：刷新 LRU，不产生传输
                continue
            delta.add(eid)
            self._resident[eid] = None
            self.expert_load_count += 1
            while len(self._resident) > self.expert_slots:   # 超容量 → 踢最久未用
                self._resident.popitem(last=False)
                self.expert_evict_count += 1
        return delta

    def touch_experts(self, ids: Iterable[int]) -> None:
        """只刷新 LRU 不装载（用于「已驻留、这一步又要用」的情形）。"""
        for eid in ids:
            if eid in self._resident:
                self._resident.move_to_end(eid)

    # ------------------------------------------------------------------
    # KV 容量
    # ------------------------------------------------------------------
    def kv_capacity_bytes(self) -> float:
        """可用于 KV 的容量 = 显存 - 专家驻留池。"""
        return max(0.0, self.cfg.vram_bytes - self.cfg.expert_cache_bytes)

    def try_alloc_kv(self, nbytes: float) -> bool:
        """试着占一块 KV；占不下返回 False（调度器据此让请求排队等待）。"""
        if nbytes > self.kv_capacity_bytes():
            return False
        if self.kv_used_bytes + nbytes > self.kv_capacity_bytes():
            return False
        self.kv_used_bytes += nbytes
        return True

    def free_kv(self, nbytes: float) -> None:
        self.kv_used_bytes = max(0.0, self.kv_used_bytes - nbytes)

    # ------------------------------------------------------------------
    # 通道占用 + 事件记录
    # ------------------------------------------------------------------
    def run_compute(self, earliest: float, duration: float, label: str,
                    flops: float = 0.0) -> tuple[float, float]:
        """在 compute 通道上跑一件事，返回 (start, end) 并记入时间线。"""
        start, end = self.compute.reserve(earliest, duration)
        self.events.append(Event(start, end, self.cfg.name, "compute", label, 0.0, flops))
        return start, end

    def run_comm(self, earliest: float, nbytes: float, bandwidth: float, label: str,
                 fixed_latency: float = 0.0) -> tuple[float, float]:
        """在 comm 通道上搬 nbytes 字节，返回 (start, end) 并记入时间线。

        传输时间 = 固定链路延迟 + 字节数 / 带宽。
        带宽由调用方决定：高速链路（net_bandwidth / link_bandwidth）还是
        冷读（disk_bandwidth）—— 基线的「全量专家传输」走冷读，这是它慢的第二重原因。
        """
        if bandwidth <= 0:
            raise ValueError("带宽必须为正")
        duration = fixed_latency + nbytes / bandwidth
        start, end = self.comm.reserve(earliest, duration)
        self.events.append(Event(start, end, self.cfg.name, "comm", label, nbytes, 0.0))
        return start, end

    # ------------------------------------------------------------------
    # 观测
    # ------------------------------------------------------------------
    def utilization(self, horizon: float) -> dict[str, float]:
        """到 horizon 为止两条通道的利用率（0-1）。"""
        if horizon <= 0:
            return {"compute": 0.0, "comm": 0.0}
        return {
            "compute": min(1.0, self.compute.busy_total / horizon),
            "comm": min(1.0, self.comm.busy_total / horizon),
        }

    def timeline(self, limit: int | None = None) -> list[str]:
        """按开始时刻排序的时间线文本（方案文档里「输出每步时间线」的落点）。"""
        evs = sorted(self.events, key=lambda e: (e.start, e.lane))
        if limit is not None:
            evs = evs[:limit]
        return [str(e) for e in evs]

    def stats(self) -> dict:
        return {
            "name": self.cfg.name,
            "expert_slots": self.expert_slots,
            "resident_experts": len(self._resident),
            "expert_load_count": self.expert_load_count,
            "expert_evict_count": self.expert_evict_count,
            "kv_used_MB": round(self.kv_used_bytes / 1e6, 1),
            "events": len(self.events),
        }
