# -*- coding: utf-8 -*-
"""
inc_moe.py —— INC-MoE 增量专家通信

机理（为什么快）：
  基线做法：每个请求（甚至每一层组）都把「本次要用到的全部专家权重」
  从存储/中心节点搬一遍 → 搬运量 = |激活专家集合| × expert_bytes，
  而且跨请求之间**大量重复**（热点专家反复被搬）。
  INC-MoE：设备上维护「已驻留专家集合」（LRU），每步只传
      delta = 本步新激活的专家 − 已驻留的专家
  已驻留的部分 0 字节。对超稀疏 MoE（1024 细专家、topk 2-4）尤其有效：
  细专家小（~1.5MB），驻留池能装下上千个，热点专家几乎常驻 →
  稳态下 delta 趋近于「冷专家」那小部分。

配套两项（评估报告同一条技术点）：
  - 无中继缓冲：delta 直接从源设备/存储发到目标设备，
    不经过中心节点中转拷贝。基线的中继路径 = 先读到中心再转发，
    同一份字节过两遍链路 → 时间近似 ×2（本实现用 relay_factor 表达）。
  - 计算通信重叠：delta 传输挂在 comm 通道、层组计算挂在 compute 通道，
    由 layered_prefill.py 负责把第 i+1 层组的传输排到第 i 层组计算的同一时段。

对外接口：
  ExpertActivator   —— 按热点分布采样每个 chunk×层组 的激活专家集合（可复现）
  expert_delta()    —— 给定「想要的专家集合」和「驻留集合」算 delta
  compare_transfer()—— 全量 vs 增量 的通信量与时间线对比（消融实验用）
"""
from __future__ import annotations

import random
from dataclasses import dataclass

from .config import ModelConfig, SchedulerConfig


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
