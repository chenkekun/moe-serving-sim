#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

# ===== config.py =====

from dataclasses import dataclass, field


@dataclass
class ModelConfig:
    """模型结构参数（超稀疏 MoE）。

    机理备注：
    - 专家细碎（num_experts 大、expert_bytes 小）→ 单专家可独立驻留/淘汰，
      这是 INC-MoE 增量通信和前缀缓存感知路由能成立的前提；
    - topk 小 → 每 token 实际算得少，prefill 计算量低，瓶颈转移到
      「专家权重装载」和「通信」——这正是调度革新要打的地方。
    """
    num_layers: int = 32                  # 总层数
    layer_group_size: int = 8             # 层组大小：分层预填充的调度单元粒度
    num_experts: int = 1024               # 细专家总数（超稀疏）
    topk: int = 3                         # 每 token 激活的路由专家数（2-4）
    has_shared_expert: bool = True        # 是否有共享专家（内核融合对象）
    expert_bytes: int = 1_500_000         # 单个量化细专家字节数（~1.5MB）
    flops_per_token_layer: float = 30e6   # 单 token 单层 FLOPs（含 attention+路由专家+共享专家）
    kv_bytes_per_token_layer: int = 2048  # KV Cache：每 token 每层字节数
    act_bytes_per_token: int = 4096       # 跨设备流水时每个激活 token 的传输字节（hidden*2B）
    hot_expert_ratio: float = 0.10        # 热点专家占比（激活分布不均匀，模拟真实路由）
    hot_hit_prob: float = 0.80            # 单个激活槽落在热点集合的概率
    sample_overhead: float = 0.002        # 首 token 采样/输出开销（秒）

    @property
    def num_groups(self) -> int:
        """层组数 = ceil(num_layers / layer_group_size)。"""
        return (self.num_layers + self.layer_group_size - 1) // self.layer_group_size

    def group_layers(self, group_id: int) -> int:
        """第 group_id 个层组包含的实际层数（最后一组可能不满）。"""
        lo = group_id * self.layer_group_size
        hi = min(lo + self.layer_group_size, self.num_layers)
        return max(0, hi - lo)

    @property
    def kv_bytes_per_token(self) -> int:
        """每 token 全模型 KV Cache 字节数（PD 解耦迁移量 = tokens * 本值）。"""
        return self.num_layers * self.kv_bytes_per_token_layer


@dataclass
class DeviceConfig:
    """单台模拟设备的硬件参数。

    对应异构节点：Linux 主节点 / Windows 节点 / Android 节点，
    各自算力、内存带宽、联网带宽不同；「基本都是内存去读」→
    mem_bandwidth 是 decode 阶段（访存受限）的决定项。
    """
    name: str = "dev"
    flops: float = 8e12                   # 计算算力 FLOPS（量化推理等效）
    mem_bandwidth: float = 8e9            # 本地内存带宽 B/s（decode 访存受限用它）
    net_bandwidth: float = 4e9            # 设备间高速链路带宽 B/s（专家 delta/KV 迁移）
    disk_bandwidth: float = 1e9           # 冷读带宽 B/s（基线「全量专家传输」走这里，慢）
    vram_bytes: float = 8e9               # 显存/可用内存
    expert_cache_bytes: float = 2.5e9     # 专家驻留池容量（LRU 淘汰，INC-MoE 的 resident 集合）


@dataclass
class SchedulerConfig:
    """调度革新开关与参数。基线 = 全关；全开 = 六大模块全部启用。

    每个开关对应评估报告里的一条技术点，方便做消融（ablation）实验：
    单独开某一项，看 TTFT/吞吐变化，验证收益归因。
    """
    # —— 模块 1：分层预填充 ——
    use_layered_prefill: bool = False     # True=层组为调度单元+分块流水；False=整请求一次 prefill
    chunk_size: int = 128                 # 流水分块大小（token）：层组×块 二维流水
    overlap_comm: bool = False            # 计算通信重叠：第 i 层组算、第 i+1 层组权重在传
    cross_device_pipeline: bool = False   # 层组跨设备流水放置（长 prompt 用；默认关，见文档 §1.4）

    # —— 模块 2：通信优化 ——
    use_inc_moe: bool = False             # True=增量专家通信（只传 delta）；False=每请求全量装载

    # —— 模块 4：PD 解耦 ——
    use_pd_disagg: bool = False           # True=Prefill 池/Decode 池分离 + KV 迁移；False=合一
    link_bandwidth: float = 10e9          # KV 迁移高速链路带宽 B/s
    decode_batch_size: int = 1            # decode 连续批处理上限（PD 解耦时才允许 >1）
    decode_batch_growth: float = 0.08     # 批大小每 +1，步时间的线性增长系数（访存共享权重）

    # —— 模块 5：前缀缓存（自适应，无写死天花板）——
    # 检索制记忆架构下，KV 是「命中即复用」的短生命周期缓存，不是百万 token
    # 长上下文通读：容量/块大小/上限一律由「设备实测可用资源 + 当前相关性命中」
    # 动态决定；None/0 = 交给 resource_probe 自适应，绝不写死 1.5e9 / 32 这类数字。
    # 测试或强制场景仍可显式给正数覆盖（capacity_bytes=...），保持向后兼容。
    use_prefix_cache: bool = False        # radix tree 跨请求共享前缀 KV
    prefix_cache_bytes: float | None = None   # None=按设备实测可用资源自适应（原写死 1.5e9 已废）
    cache_block_size: int = 0                # 0=按实测页大小/资源反推（原写死 32 已废）

    # —— 自适应判据参数（比例/系数，不是容量天花板）——
    # 缓存预算 = 实测可用 × budget_ratio_of_available，再随命中率在
    # [hit_floor, hit_ceiling] 之间伸缩：命中高→多留前缀，命中低→少占资源。
    prefix_budget_ratio_of_available: float = 0.60  # 允许用于前缀 KV 的「可用资源」比例
    prefix_budget_hit_floor: float = 0.50           # 命中率 0 时的预算系数
    prefix_budget_hit_ceiling: float = 1.00         # 命中率 1 时的预算系数
    prefix_free_ratio_floor: float = 0.05           # 实测空闲比例低于此 → 视为「真没资源」，触发回收
    kv_reserve_ratio: float = 0.10                  # 为活 KV/运行时预留的可用资源比例

    # SpecPrefill 长上下文惩罚不再写死 2048 token 饱和点：
    # 基准长度由「当前未命中长度 × 资源余量」推导，见 spec_prefill.dynamic_lc_saturation。
    lc_penalty_max: float = 0.20                   # 惩罚上限（形状常数，可调，非容量）
    lc_saturation_reference_blocks: int = 64      # 以「块」为单位的参考量（由块大小自适应换算）

    # —— 模块 6：SpecPrefill ——
    use_spec_prefill: bool = False        # 推测稀疏预填充：跳过低贡献层组
    spec_skip_threshold: float = 0.38     # 重要性 < 此值 → skip（直接跳过）
    spec_defer_threshold: float = 0.50    # 重要性 < 此值 → defer（延后到首 token 之后补算）

    # —— 路由 ——
    route_queue_weight: float = 1.0       # 缓存感知路由里「排队等待(秒)」的权重（整体最优，非贪心）
    route_cost_weight: float = 1.0        # 路由里「该设备估算耗时(秒)」的权重：异构设备区分项
                                          # （没有它，同命中同队列时全堆到列表第一台 —— 2026-10-30 验证器抓到）

    # —— ⑤网络线：网络级共享 KV cache（KV cache 真接入）——
    # True = 前缀 KV 走节点间共享（cluster 的 /kv/* 面，见 remote_kv.py）；
    # False（默认）= 本地，行为与旧版逐位一致（基线 md5 断言守着）。
    use_remote_kv: bool = False
    remote_kv_url: str | None = None      # 如 http://127.0.0.1:47902（cluster 节点控制面）；开关开时必填
    remote_kv_timeout_s: float = 5.0      # 单次远程往返超时；超时/失败一律按 miss 处理，绝不崩推理

    seed: int = 42                        # 全局随机种子（专家激活采样可复现）

# ===== device.py =====

from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Iterable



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

# ===== inc_moe.py =====

import random
from dataclasses import dataclass



@dataclass
class TransferPlan:
    """一次专家权重搬运的计划与代价。"""
    mode: str                 # "full"（全量）/ "inc"（增量）/ "relay"（经中继的全量）
    bytes_moved: float        # 实际过链路的字节数
    num_experts: int          # 搬运的专家个数
    duration: float           # 耗时（秒）
    reused_experts: int = 0   # 命中驻留、免传的专家个数（增量模式才有）


def expert_delta(wanted: set[int], resident: set[int]) -> set[int]:
    """增量专家集合 = 想要的 − 已驻留的。这就是 INC-MoE 的全部数学。"""
    return wanted - resident


# activate() 是纯函数（派生种子）→ 可全局 memo，路由器试算/prefill 实跑共享。
_ACTIVATION_MEMO: dict[tuple, frozenset] = {}


class ExpertActivator:
    """模拟路由：给 (层组, chunk) 产出激活专家集合。

    真实引擎里这一步由 router GEMM + topk 决定；这里用「热点分布」采样代替，
    关键是要**复现真实路由的两个统计特征**：
      ① topk 稀疏：每 token 只激活 topk 个专家；
      ② 分布倾斜：少数热点专家被反复激活（幂律），
         这正是 INC-MoE 有收益的原因 —— 热点常驻后 delta 只剩冷尾巴。
    同一个 (group, chunk) 每次采样结果一致（用派生种子），保证可复现与可测。
    """

    def __init__(self, model: ModelConfig, seed: int = 42) -> None:
        self.model = model
        self.seed = seed
        rng = random.Random(seed)
        n_hot = max(1, int(model.num_experts * model.hot_expert_ratio))
        self.hot: frozenset[int] = frozenset(rng.sample(range(model.num_experts), n_hot))

    def activate(self, group_id: int, chunk_id: int, num_tokens: int) -> set[int]:
        """该层组该 chunk 需要驻留在计算设备上的专家集合。

        每个 token 选 topk 个：以 hot_hit_prob 落在热点集合，否则均匀抽冷专家。
        集合去重后返回（一个专家服务多个 token 只需驻留一份）。

        结果是 (seed, group, chunk, num_tokens) 的纯函数 → 全局 memo。
        路由器试算和 prefill 实跑都要反复问同一个 (g, c, tok)，
        没有 memo 的话路由一次要重算几万次采样。
        """
        key = (self.seed, group_id, chunk_id, num_tokens)
        got = _ACTIVATION_MEMO.get(key)
        if got is not None:
            return set(got)
        ws = self._activate_uncached(group_id, chunk_id, num_tokens)
        if len(_ACTIVATION_MEMO) < 8192:
            _ACTIVATION_MEMO[key] = frozenset(ws)
        return ws

    def _activate_uncached(self, group_id: int, chunk_id: int, num_tokens: int) -> set[int]:
        m = self.model
        rng = random.Random((self.seed, group_id, chunk_id).__hash__() & 0xFFFFFFFF)
        hot_list = sorted(self.hot)
        wanted: set[int] = set()
        for _ in range(num_tokens * m.topk):
            if rng.random() < m.hot_hit_prob:
                wanted.add(hot_list[rng.randrange(len(hot_list))])
            else:
                wanted.add(rng.randrange(m.num_experts))
        return wanted

    def group_workset(self, group_id: int, num_chunks: int, tokens_per_chunk: int) -> set[int]:
        """整个层组（所有 chunk）的专家工作集并集。

        基线「整请求 prefill」要一次性把这个并集全部驻留 ——
        chunk 越多、并集越大，越容易超过驻留池容量 → LRU thrash。
        """
        ws: set[int] = set()
        for c in range(num_chunks):
            ws |= self.activate(group_id, c, tokens_per_chunk)
        return ws

    def request_workset(self, num_groups: int, num_chunks: int, tokens_per_chunk: int) -> set[int]:
        """整个请求（所有层组 × 所有 chunk）的专家工作集并集。"""
        ws: set[int] = set()
        for g in range(num_groups):
            ws |= self.group_workset(g, num_chunks, tokens_per_chunk)
        return ws


def compare_transfer(wanted: set[int], resident: set[int], expert_bytes: int,
                     bandwidth: float, relay_factor: float = 2.0,
                     fixed_latency: float = 0.0) -> dict[str, TransferPlan]:
    """对比三种搬运策略的通信量与耗时（消融/文档取数用）。

    full ：把 wanted 全部重传一遍（不做驻留判断），高速链路带宽。
    relay：full 再走一趟中心中继拷贝 → 同一份字节过两遍链路，时间 ×relay_factor，
           这就是「无中继缓冲」要消掉的那一半（评估报告：TTFT 降 33% 的组成之一）。
    inc  ：只传 delta = wanted − resident，已驻留免传。
    """
    if bandwidth <= 0:
        raise ValueError("带宽必须为正")
    delta = expert_delta(wanted, resident)

    def plan(mode: str, n: int, bw: float, factor: float = 1.0) -> TransferPlan:
        b = n * expert_bytes
        return TransferPlan(mode, b * factor, n, fixed_latency * factor + b * factor / bw,
                            reused_experts=(len(wanted) - n) if mode == "inc" else 0)

    return {
        "full": plan("full", len(wanted), bandwidth),
        "relay": plan("relay", len(wanted), bandwidth, relay_factor),
        "inc": plan("inc", len(delta), bandwidth),
    }

# ===== spec_prefill.py =====

from dataclasses import dataclass, field


# 打分形状常数（可调）：
#   score = MID_BASE + EDGE_GAIN * 边缘邻近度 - 长上下文惩罚
#   边缘邻近度 = 1（首/末层组）→ 0（正中间层组）
MID_BASE = 0.35      # 正中间层组的基础分
EDGE_GAIN = 0.65     # 越靠边加分越多（首末 → 1.0）
LC_MAX_PENALTY = 0.20  # 长上下文对中间层的最大惩罚
LC_SATURATION = 2048.0  # 惩罚饱和的 prompt 长度（token）


def group_importance(group_id: int, num_groups: int, prompt_tokens: int) -> float:
    """层组重要性分数 ∈ (0, 1]。

    形状：U 型（首末高、中间低）+ 长上下文压低中间层。
    这是「推测」的简化实现；真实引擎里分数可来自：
      ① 离线校准（每层对首 token logits 的扰动敏感度）；
      ② 在线探针（router 置信度 / attention 熵）。
    接口不变，换掉打分函数即可。
    """
    if num_groups <= 0:
        raise ValueError("num_groups 必须为正")
    if num_groups == 1:
        return 1.0
    pos = group_id / (num_groups - 1)          # 0（首）→ 1（末）
    edge_proximity = 1.0 - 2.0 * min(pos, 1.0 - pos)   # 首末=1，正中=0
    lc_penalty = LC_MAX_PENALTY * min(1.0, max(0.0, prompt_tokens) / LC_SATURATION)
    # 长上下文惩罚只作用于「非边缘」部分：边缘分越高扣得越少
    score = MID_BASE + EDGE_GAIN * edge_proximity - lc_penalty * (1.0 - edge_proximity * 0.5)
    return max(0.01, min(1.0, score))


def classify(score: float, scfg: SchedulerConfig) -> str:
    """分数 → 三档决策。阈值来自配置（可消融）。"""
    if score < scfg.spec_skip_threshold:
        return "skip"
    if score < scfg.spec_defer_threshold:
        return "defer"
    return "run"


@dataclass
class SpecPlan:
    """一次请求的层组取舍计划。"""
    run: list[int] = field(default_factory=list)      # TTFT 关键路径上要算的层组（升序）
    defer: list[int] = field(default_factory=list)    # 首 token 后补算的层组
    skip: list[int] = field(default_factory=list)     # 直接跳过的层组
    scores: dict[int, float] = field(default_factory=dict)

    def all_accounted(self, num_groups: int) -> bool:
        """自检：run+defer+skip 恰好覆盖全部层组、无重复（单测用）。"""
        merged = sorted(self.run + self.defer + self.skip)
        return merged == list(range(num_groups))

    @property
    def ttft_compute_ratio(self) -> float:
        """TTFT 关键路径上的层组占比（= prefill 提速比的倒数估计）。"""
        total = len(self.run) + len(self.defer) + len(self.skip)
        return len(self.run) / total if total else 1.0


def plan_groups(num_groups: int, prompt_tokens: int, scfg: SchedulerConfig) -> SpecPlan:
    """给整个请求出层组取舍计划。

    硬约束（正确性护栏，单测覆盖）：
      - 首层组与末层组**永远 run**：首层不做 token 混合后面全错，
        末层不出 logits 就没有首 token —— 无论分数多低都不能动。
      - skip/defer 只可能发生在中间层组。
    """
    plan = SpecPlan()
    for g in range(num_groups):
        s = group_importance(g, num_groups, prompt_tokens)
        plan.scores[g] = round(s, 4)
        verdict = classify(s, scfg)
        # 护栏：首末层组强制 run
        if g == 0 or g == num_groups - 1:
            verdict = "run"
        if verdict == "run":
            plan.run.append(g)
        elif verdict == "defer":
            plan.defer.append(g)
        else:
            plan.skip.append(g)
    return plan

# ===== layered_prefill.py =====

import math
from dataclasses import dataclass, field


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

def _small_model():
    return ModelConfig(num_layers=16, layer_group_size=4)

def main():
    m=_small_model()
    act=ExpertActivator(m, seed=7)
    tokens=list(range(512))
    dev_b=Device(DeviceConfig(name="b", expert_cache_bytes=400*m.expert_bytes), m)
    dev_n=Device(DeviceConfig(name="n", expert_cache_bytes=400*m.expert_bytes), m)
    rb=prefill_request([dev_b], tokens, 0.0, m, SchedulerConfig(), act, req_tag="base")
    rn=prefill_request([dev_n], tokens, 0.0, m, SchedulerConfig(use_layered_prefill=True, chunk_size=64, use_inc_moe=True), act, req_tag="layered")
    print(f"layered+inc: TTFT {rb.ttft_end*1e3:.1f} -> {rn.ttft_end*1e3:.1f} ms, comm {rb.bytes_transferred/1e6:.0f} -> {rn.bytes_transferred/1e6:.0f} MB")
    act2=ExpertActivator(m, seed=7); tokens2=list(range(256))
    common=dict(use_layered_prefill=True, chunk_size=32, use_inc_moe=True)
    ra=prefill_request([Device(DeviceConfig(name="a"), m)], tokens2, 0.0, m, SchedulerConfig(**common, overlap_comm=False), act2, req_tag="ser")
    rb2=prefill_request([Device(DeviceConfig(name="b"), m)], tokens2, 0.0, m, SchedulerConfig(**common, overlap_comm=True), act2, req_tag="ovl")
    print(f"overlap: TTFT {ra.ttft_end*1e3:.1f} -> {rb2.ttft_end*1e3:.1f} ms")
    act3=ExpertActivator(m, seed=7); tokens3=list(range(4096))
    common3=dict(use_layered_prefill=True, chunk_size=128, use_inc_moe=True, overlap_comm=True)
    ra3=prefill_request([Device(DeviceConfig(name="a"), m)], tokens3, 0.0, m, SchedulerConfig(**common3), act3, req_tag="full")
    rb3=prefill_request([Device(DeviceConfig(name="b"), m)], tokens3, 0.0, m, SchedulerConfig(**common3, use_spec_prefill=True), act3, req_tag="spec")
    print(f"specprefill: {m.num_groups-len(rb3.groups_run)}/{m.num_groups} layer groups off critical path, TTFT {ra3.ttft_end*1e3:.1f} -> {rb3.ttft_end*1e3:.1f} ms")

if __name__ == "__main__":
    main()
