# -*- coding: utf-8 -*-
"""
layered_prefill.py —— 分层预填充：层组×chunk 二维流水 + 计算通信重叠

机理（为什么快）：
  基线「整请求 prefill」：把整个 prompt 当一个原子任务，每个层组开始前
  先把该层组的**全部专家工作集**从中继/冷存储搬完（全量、过两遍链路），
  再算所有 token —— 通信和计算严格串行，comm 通道忙时 compute 干等，
  长 prompt 的头阻塞就是这么来的。

  分层预填充把调度单元切细成二维流水：
      维度一：层组（layer group，模型纵深方向）
      维度二：chunk（token 序列方向，chunk_size 个 token 一块）
  每个 (层组, chunk) 是一个独立的「传专家 → 算」小任务，于是：
    ① 计算通信重叠：第 i 单元在 compute 上算时，第 i+1 单元的专家 delta
       已经在 comm 上飞 —— 两条通道同时忙，总时间 ≈ max(算, 传) 而不是相加；
    ② chunk 越小，每单元的专家工作集越小，驻留池装得下 → INC-MoE 的
       delta 命中率越高，LRU 不 thrash（与 inc_moe.py 的注释互为印证）；
    ③ 请求间穿插更容易：细粒度单元让别的请求见缝插针，P90 TTFT 收窄。

  与 SpecPrefill 的关系：spec 先砍掉/延后低贡献层组（三维漏斗的第二级），
  本模块只流水 plan.run 里的层组；plan.defer 的层组在 TTFT 之后补算。

  与跨设备流水（cross_device_pipeline）：长 prompt 时把层组轮流放到两台
  设备上，层组切换处传一次激活（act_bytes_per_token × token 数）。
  这是「层组为调度单元」在多设备维度的自然延伸。

对外接口：
  prefill_request(devices, tokens, arrival, model, scfg, activator, ...)
      -> PrefillResult（TTFT 计算结束时刻、传输字节、时间线已写入 device.events）
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from .config import ModelConfig, SchedulerConfig
from .device import Device
from .inc_moe import ExpertActivator
from .spec_prefill import SpecPlan, plan_groups

# 基线全量搬运的中继系数：先读到中心节点再转发，同一份字节过两遍链路。
RELAY_FACTOR = 2.0


@dataclass
class PrefillResult:
    """一次 prefill 的完整账目（消融报表取数用）。"""
    start: float                     # 实际开始时刻（可能晚于 arrival：排队）
    ttft_end: float                  # 最后一个 run 层组算完的时刻（采样开销另加）
    tokens_hit: int                  # 前缀缓存命中的 token 数
    tokens_new: int                  # 真正要算的 token 数
    bytes_transferred: float         # comm 通道搬运的总字节（专家 + 激活）
    groups_run: list[int] = field(default_factory=list)
    groups_defer: list[int] = field(default_factory=list)
    groups_skip: list[int] = field(default_factory=list)
    defer_intervals: list[tuple[float, float]] = field(default_factory=list)
    device_path: list[str] = field(default_factory=list)   # 层组落过的设备（跨设备流水）


def _compute_duration(model: ModelConfig, dev: Device, group_id: int, n_tokens: int) -> float:
    """一个 (层组, n_tokens) 单元的 GEMM 时间 = FLOPs / 算力。"""
    flops = n_tokens * model.group_layers(group_id) * model.flops_per_token_layer
    return flops / dev.cfg.flops


def _transfer_experts(dev: Device, wanted: set[int], model: ModelConfig,
                      scfg: SchedulerConfig, earliest: float,
                      label: str) -> tuple[float, float, float]:
    """把 wanted 专家备齐到 dev 上，返回 (start, end, bytes)。

    两种模式的差别就是评估报告里「通信优化」那条技术点：
      inc（use_inc_moe=True）：只传 delta = wanted − resident，走高速链路，无中继；
      full（基线）：不管驻没驻留，全量重传，还过一遍中心中继（×RELAY_FACTOR），
                    走冷读带宽（disk_bandwidth）—— 慢的第二重、第三重原因。
    两种模式都调 load_experts 维护 LRU 状态（基线也会占驻留池、也会 thrash）。
    """
    delta = dev.load_experts(wanted)
    if scfg.use_inc_moe:
        nbytes = len(delta) * model.expert_bytes
        bw = dev.cfg.net_bandwidth
        factor = 1.0
    else:
        nbytes = len(wanted) * model.expert_bytes * RELAY_FACTOR
        bw = dev.cfg.disk_bandwidth
        factor = RELAY_FACTOR
    if nbytes <= 0:
        return earliest, earliest, 0.0
    start, end = dev.run_comm(earliest, nbytes, bw, label + " experts",
                              fixed_latency=0.0005 * factor)
    return start, end, nbytes


def prefill_request(devices: list[Device], tokens: list[int], arrival: float,
                    model: ModelConfig, scfg: SchedulerConfig,
                    activator: ExpertActivator, hit_tokens: int = 0,
                    spec: SpecPlan | None = None, req_tag: str = "req") -> PrefillResult:
    """在 devices[0]（可选跨设备流水到 devices[1]）上做一次 prefill。

    参数：
      hit_tokens —— 前缀缓存命中的 token 数（调度器先 match 再传进来），
                    命中部分完全不算：这就是「TTFT 与未命中长度成正比」。
      spec       —— SpecPrefill 计划；None 且开关开则现场 plan_groups。
    """
    if not devices:
        raise ValueError("至少需要一台设备")
    dev0 = devices[0]
    n_prompt = len(tokens)
    n_new = max(0, n_prompt - hit_tokens)

    # 层组取舍：spec 开则按计划，否则全 run
    if scfg.use_spec_prefill and spec is None:
        spec = plan_groups(model.num_groups, n_prompt, scfg)
    if spec is not None:
        groups_run, groups_defer, groups_skip = list(spec.run), list(spec.defer), list(spec.skip)
    else:
        groups_run = list(range(model.num_groups))
        groups_defer, groups_skip = [], []

    res = PrefillResult(start=arrival, ttft_end=arrival, tokens_hit=hit_tokens,
                        tokens_new=n_new, bytes_transferred=0.0,
                        groups_run=groups_run, groups_defer=groups_defer,
                        groups_skip=groups_skip)
    if n_new == 0:
        # 全命中：不用算，TTFT 只剩采样开销（调度器加）
        res.start = arrival
        res.ttft_end = arrival
        return res

    def dev_for_group(g: int) -> Device:
        """跨设备流水：长 prompt 时层组在两台设备间轮流放置。"""
        if (scfg.cross_device_pipeline and len(devices) >= 2
                and n_new > 2 * scfg.chunk_size):
            return devices[g % 2]
        return dev0

    # ------------------------------------------------------------------
    # 路径 A：基线「整请求 prefill」（每层组一个大单元，严格串行）
    # ------------------------------------------------------------------
    if not scfg.use_layered_prefill:
        cursor = arrival
        for g in groups_run:
            dev = dev_for_group(g)
            wanted = activator.activate(g, 0, n_new)
            _, te, b = _transfer_experts(dev, wanted, model, scfg, cursor,
                                         f"{req_tag}/g{g}/full")
            res.bytes_transferred += b
            cs, ce = dev.run_compute(te, _compute_duration(model, dev, g, n_new),
                                     f"{req_tag}/g{g} prefill")
            res.device_path.append(dev.cfg.name)
            cursor = ce
        res.start = arrival
        res.ttft_end = cursor
        _run_deferred(res, devices, groups_defer, n_new, model, scfg, activator,
                      cursor, req_tag)
        return res

    # ------------------------------------------------------------------
    # 路径 B：分层预填充（层组×chunk 流水，可选计算通信重叠）
    # ------------------------------------------------------------------
    n_chunks = max(1, math.ceil(n_new / scfg.chunk_size))

    def chunk_tokens(c: int) -> int:
        lo = c * scfg.chunk_size
        return max(0, min(n_new - lo, scfg.chunk_size))

    units = [(g, c) for g in groups_run for c in range(n_chunks)]

    prev_compute_end = arrival      # 上一个单元的 compute 结束时刻
    prev_compute_start = arrival    # 上一个单元的 compute 开始时刻（重叠用）
    last_dev: Device | None = None
    first_start = None

    for (g, c) in units:
        dev = dev_for_group(g)
        tok = chunk_tokens(c)
        if tok <= 0:
            continue

        # 通信最早开始时刻：重叠开 → 上一单元开算就能起传（藏在计算背后）；
        #             重叠关 → 必须等上一单元算完（基线式串行）。
        comm_earliest = prev_compute_start if scfg.overlap_comm else prev_compute_end

        # 跨设备流水：层组换设备处先传激活
        if last_dev is not None and dev is not last_dev:
            act_bytes = model.act_bytes_per_token * n_new
            _, ae = dev.run_comm(comm_earliest, act_bytes, dev.cfg.net_bandwidth,
                                 f"{req_tag}/g{g} activation")
            res.bytes_transferred += act_bytes
            comm_earliest = max(comm_earliest, ae)

        wanted = activator.activate(g, c, tok)
        _, te, b = _transfer_experts(dev, wanted, model, scfg, comm_earliest,
                                     f"{req_tag}/g{g}/c{c}")
        res.bytes_transferred += b

        cs, ce = dev.run_compute(max(te, prev_compute_end),
                                 _compute_duration(model, dev, g, tok),
                                 f"{req_tag}/g{g}/c{c} prefill")
        if first_start is None:
            first_start = cs
            res.start = cs
        res.device_path.append(dev.cfg.name)
        prev_compute_start, prev_compute_end = cs, ce
        last_dev = dev

    res.ttft_end = prev_compute_end
    _run_deferred(res, devices, groups_defer, n_new, model, scfg, activator,
                  prev_compute_end, req_tag)
    return res


def _run_deferred(res: PrefillResult, devices: list[Device], groups_defer: list[int],
                  n_new: int, model: ModelConfig, scfg: SchedulerConfig,
                  activator: ExpertActivator, after: float, req_tag: str) -> None:
    """SpecPrefill 的 defer 层组：首 token 之后在后台补算。

    不占 TTFT（关键路径已经结束），但占后续算力 —— 这笔账记在
    defer_intervals 里，decode 若与它同设备会自然排到它后面（lane 串行），
    这正是「defer 不是免费」的机理。
    """
    if not groups_defer or n_new <= 0:
        return
    dev = devices[0]
    cursor = after
    for g in groups_defer:
        wanted = activator.activate(g, 0, n_new)
        _, te, b = _transfer_experts(dev, wanted, model, scfg, cursor,
                                     f"{req_tag}/g{g}/defer")
        res.bytes_transferred += b
        cs, ce = dev.run_compute(te, _compute_duration(model, dev, g, n_new),
                                 f"{req_tag}/g{g} defer")
        res.defer_intervals.append((cs, ce))
        cursor = ce
