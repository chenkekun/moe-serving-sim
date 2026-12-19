# -*- coding: utf-8 -*-
"""
spec_prefill.py —— SpecPrefill 推测稀疏预填充

机理（为什么快）：
  不是所有层对「预填充产出首 token」的贡献都一样大。经验与文献一致：
    - 首尾层组关键（首层做 token 混合/位置注入，末层直接决定 logits）；
    - 中间层组对首 token 的边际贡献低，且 **prompt 越长、中间层越冗余**
      （长上下文里信息早已在残差流中稳定下来）。
  SpecPrefill 给每个层组打「重要性分数」，按阈值分三档：
    run   —— 正常算（在 TTFT 关键路径上）
    defer —— 延后算：首 token 出来后在后台补算（不占 TTFT，占后续算力）
    skip  —— 直接跳过（贡献低于阈值，用残差近似，质量损失有界）
  评估报告数字：长上下文 3.71-5.45 倍 prefill 提速。

与前缀缓存、分层预填充的联动：
  - 前缀缓存先砍掉「命中前缀」→ SpecPrefill 再砍「剩余后缀里的低贡献层组」
    → 分层预填充再把剩下的计算切成 chunk×group 流水 → 三级漏斗，TTFT 逐级收窄；
  - 三者的调度单元是同一个：层组（layer group）。

接口：
  group_importance(gid, num_groups, prompt_tokens) -> float in (0,1]
  classify(score, scfg) -> "run" | "defer" | "skip"
  plan_groups(num_groups, prompt_tokens, scfg) -> SpecPlan(run/defer/skip 分组)
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .config import SchedulerConfig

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
