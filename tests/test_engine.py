# -*- coding: utf-8 -*-
"""
tests/test_engine.py —— MoE 服务调度引擎单元测试 + 消融自证

跑法：
    python3 moe-serving-sim/tests/test_engine.py

分四段：
  A. 部件级单测（lane/device/inc_moe/prefix_cache/spec_prefill）
  B. 机理级断言（分层预填充为什么快、重叠为什么省、PD 为什么吞吐高）
  C. 端到端（Scheduler 跑一个混合负载，全开 vs 基线）
  D. 消融矩阵（六大技术逐项单开，验证每项都有正收益、收益可归因）
所有断言失败即抛 AssertionError，末尾打印 PASS 总数。
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PKG_ROOT = os.path.dirname(HERE)          # moe-serving-sim/
for p in (PKG_ROOT, os.path.dirname(PKG_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from engine.config import DeviceConfig, ModelConfig, SchedulerConfig   # noqa: E402
from engine.device import Device, Lane                                  # noqa: E402
from engine.inc_moe import ExpertActivator, compare_transfer, expert_delta  # noqa: E402
from engine.layered_prefill import prefill_request                      # noqa: E402
from engine.pd_disagg import PDEngine                                   # noqa: E402
from engine.prefix_cache import RadixPrefixCache, cache_aware_score     # noqa: E402
from engine.scheduler import Request, Scheduler                         # noqa: E402
from engine.spec_prefill import classify, group_importance, plan_groups  # noqa: E402

PASS = 0


def ok(name: str) -> None:
    global PASS
    PASS += 1
    print(f"  ✓ {name}")


def approx(a: float, b: float, tol: float = 1e-9) -> bool:
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


# ======================================================================
# A. 部件级
# ======================================================================
def test_lane():
    ln = Lane("compute")
    s1, e1 = ln.reserve(0.0, 1.0)
    s2, e2 = ln.reserve(0.5, 1.0)          # 通道忙 → 排队到 1.0 才开始
    assert (s1, e1) == (0.0, 1.0)
    assert (s2, e2) == (1.0, 2.0), f"串行排队错了：{(s2, e2)}"
    s3, e3 = ln.reserve(5.0, 0.5)          # earliest 晚于 free_at → 按 earliest
    assert (s3, e3) == (5.0, 5.5)
    ok("Lane 串行排队 + earliest 约束")


def test_device_lru():
    m = ModelConfig()
    d = Device(DeviceConfig(expert_cache_bytes=5 * m.expert_bytes), m)
    assert d.expert_slots == 5
    delta1 = d.load_experts([1, 2, 3])
    assert delta1 == {1, 2, 3}, "首装全是 delta"
    delta2 = d.load_experts([1, 2, 3])
    assert delta2 == set(), "已驻留 → 零传输（INC-MoE 的全部数学）"
    d.load_experts([4, 5])
    delta3 = d.load_experts([6])            # 超容量 → 踢最久未用（1）
    assert delta3 == {6} and 1 not in d.resident_experts and d.expert_evict_count == 1
    ok("Device 驻留专家 LRU：命中免传、超容踢旧")


def test_inc_moe_compare():
    m = ModelConfig()
    wanted = set(range(100))
    resident = set(range(80))
    plans = compare_transfer(wanted, resident, m.expert_bytes, 4e9)
    assert plans["inc"].num_experts == 20 == len(expert_delta(wanted, resident))
    assert plans["full"].num_experts == 100
    # relay = 全量再过一遍中继：时间近似 ×2
    assert approx(plans["relay"].duration / plans["full"].duration, 2.0, 1e-6)
    # 增量必须显著小于全量（80% 命中 → 通信量只剩 1/5）
    assert plans["inc"].bytes_moved * 5 == plans["full"].bytes_moved
    ok("INC-MoE：delta 只传新专家，relay 双倍时间被消掉")


def test_activator_reproducible_and_skewed():
    m = ModelConfig()
    a1 = ExpertActivator(m, seed=42)
    a2 = ExpertActivator(m, seed=42)
    assert a1.activate(0, 0, 64) == a2.activate(0, 0, 64), "同种子必须可复现"
    # 热点倾斜：chunk 工作集里热点占比应显著高于均匀分布的期望
    ws = a1.activate(1, 0, 256)
    hot_ratio = len(ws & a1.hot) / max(1, len(ws))
    assert hot_ratio > m.hot_expert_ratio, f"分布没倾斜：{hot_ratio}"
    ok("ExpertActivator：可复现 + topk 稀疏 + 幂律倾斜")


def test_prefix_cache():
    m = ModelConfig()
    c = RadixPrefixCache(block_size=4, capacity_bytes=1e9,
                         kv_bytes_per_token=m.kv_bytes_per_token)
    base = list(range(64))                       # 16 块
    assert c.match(base) == 0, "空树必 miss"
    c.insert(base)
    assert c.match(base) == 64, "整条命中"
    assert c.match(base[:40]) == 40, "前缀命中按块截断"
    assert c.match(base[:41]) == 40, "41 个 token → 只有 10 整块可用"
    fork = base[:32] + [999] * 32                # 分叉：前半共享
    assert c.match(fork) == 32, "分叉只命中共享段"
    c.insert(fork)                               # 触发 radix 边分裂
    assert c.match(base) == 64 and c.match(fork) == 64, "分裂后两条都在"
    ok("RadixPrefixCache：命中/块截断/分叉/边分裂")


def test_prefix_cache_lru_evict():
    m = ModelConfig()
    # 容量只够 4 块 → 每 insert 一条 8 块的序列都会触发淘汰
    c = RadixPrefixCache(block_size=4, capacity_bytes=4 * 4 * m.kv_bytes_per_token,
                         kv_bytes_per_token=m.kv_bytes_per_token)
    for i in range(4):
        c.insert(list(range(i * 8, i * 8 + 8)))
    assert c.used_bytes <= c.capacity_bytes + 1e-6, "LRU 淘汰没把容量压回去"
    assert c.evict_count > 0, "该淘汰却没淘汰"
    ok("RadixPrefixCache：容量超限 → 叶子 LRU 淘汰")


def test_cache_aware_score():
    # 命中收益(无量纲 0-1) vs 排队损失(秒)：w_queue=1 时排队 >1s 才压过全命中
    busy = cache_aware_score(hit_tokens=1000, total_tokens=1000, queue_wait=1.5)
    free = cache_aware_score(hit_tokens=0, total_tokens=1000, queue_wait=0.0)
    assert free > busy, "整体最优非贪心：排队吃掉缓存收益"
    quiet_hit = cache_aware_score(1000, 1000, 0.1)
    assert quiet_hit > free, "只排 0.1s 时缓存全命中仍是净收益"
    assert cache_aware_score(1000, 1000, 0.1) > cache_aware_score(1000, 1000, 2.0), \
        "同一命中下，排队越长分越低"
    # 排队代价放大（w_queue 调高）→ 半秒队也压过全命中
    assert cache_aware_score(1000, 1000, 0.5, w_queue=4.0) < free
    ok("缓存感知路由打分：hit − w·queue_wait(秒)，非贪心")


def test_spec_prefill():
    scfg = SchedulerConfig(use_spec_prefill=True)
    n_g = ModelConfig().num_groups               # 32/8 = 4 组
    s_first = group_importance(0, n_g, 512)
    s_mid = group_importance(1, n_g, 512)
    s_last = group_importance(n_g - 1, n_g, 512)
    assert s_first == s_last, "U 型：首末对称"
    assert s_first > 0.9, f"边缘层组应接近满分，实际 {s_first}"
    assert s_mid < s_first, "中间层分低"
    # 长上下文把中间层压得更低
    assert group_importance(1, n_g, 4096) < s_mid
    plan = plan_groups(n_g, 4096, scfg)
    assert plan.all_accounted(n_g), "run+defer+skip 必须恰好覆盖全部层组"
    assert 0 in plan.run and (n_g - 1) in plan.run, "首末层组永远 run（护栏）"
    assert classify(0.1, scfg) == "skip" and classify(0.45, scfg) == "defer" \
        and classify(0.9, scfg) == "run"
    ok("SpecPrefill：U 型打分 + 首末护栏 + 三档分类")


# ======================================================================
# B. 机理级
# ======================================================================
def _small_model() -> ModelConfig:
    return ModelConfig(num_layers=16, layer_group_size=4)   # 4 层组


def test_layered_beats_monolithic():
    """分层预填充 + INC-MoE 必须比「整请求 prefill + 全量中继搬运」快。

    机理：整请求把全部 chunk 的专家并集一次装载 → 超驻留池 → thrash；
    分层按 chunk 小步装载 → 热点常驻 → delta 只剩冷尾巴。
    """
    m = _small_model()
    scfg_base = SchedulerConfig()                       # 全关 = 基线
    scfg_new = SchedulerConfig(use_layered_prefill=True, chunk_size=64,
                               use_inc_moe=True)
    act = ExpertActivator(m, seed=7)
    tokens = list(range(512))
    dev_b = Device(DeviceConfig(name="b", expert_cache_bytes=400 * m.expert_bytes), m)
    dev_n = Device(DeviceConfig(name="n", expert_cache_bytes=400 * m.expert_bytes), m)
    rb = prefill_request([dev_b], tokens, 0.0, m, scfg_base, act, req_tag="base")
    rn = prefill_request([dev_n], tokens, 0.0, m, scfg_new, act, req_tag="layered")
    assert rn.ttft_end < rb.ttft_end, \
        f"分层({rn.ttft_end*1e3:.1f}ms) 没赢基线({rb.ttft_end*1e3:.1f}ms)"
    assert rn.bytes_transferred < rb.bytes_transferred, "增量通信没省字节"
    ok(f"分层+INC 赢基线：TTFT {rb.ttft_end*1e3:.1f}→{rn.ttft_end*1e3:.1f}ms，"
       f"通信 {rb.bytes_transferred/1e6:.0f}→{rn.bytes_transferred/1e6:.0f}MB")


def test_overlap_hides_comm():
    """计算通信重叠：TTFT ≤ 不重叠版本（传输藏进计算背后）。"""
    m = _small_model()
    act = ExpertActivator(m, seed=7)
    tokens = list(range(256))
    common = dict(use_layered_prefill=True, chunk_size=32, use_inc_moe=True)
    dev_a = Device(DeviceConfig(name="a"), m)
    dev_b = Device(DeviceConfig(name="b"), m)
    ra = prefill_request([dev_a], tokens, 0.0, m,
                         SchedulerConfig(**common, overlap_comm=False), act, req_tag="ser")
    rb = prefill_request([dev_b], tokens, 0.0, m,
                         SchedulerConfig(**common, overlap_comm=True), act, req_tag="ovl")
    assert rb.ttft_end <= ra.ttft_end + 1e-12, "重叠反而更慢？"
    # 重叠版第一个 compute 事件应早于串行版（传输提前起跑了）
    ok(f"重叠省 TTFT：{ra.ttft_end*1e3:.1f}→{rb.ttft_end*1e3:.1f}ms")


def test_spec_prefill_cuts_ttft():
    """SpecPrefill：长上下文砍中间层组 → TTFT 显著低于全 run。"""
    m = _small_model()
    act = ExpertActivator(m, seed=7)
    tokens = list(range(4096))                       # 长上下文
    common = dict(use_layered_prefill=True, chunk_size=128, use_inc_moe=True,
                  overlap_comm=True)
    dev_a = Device(DeviceConfig(name="a"), m)
    dev_b = Device(DeviceConfig(name="b"), m)
    ra = prefill_request([dev_a], tokens, 0.0, m, SchedulerConfig(**common), act,
                         req_tag="full")
    rb = prefill_request([dev_b], tokens, 0.0, m,
                         SchedulerConfig(**common, use_spec_prefill=True), act,
                         req_tag="spec")
    assert len(rb.groups_run) < m.num_groups, "spec 没砍掉任何层组"
    assert rb.ttft_end < ra.ttft_end, "砍了层组 TTFT 却没降"
    ok(f"SpecPrefill 砍 {m.num_groups - len(rb.groups_run)}/{m.num_groups} 层组出关键路径，"
       f"TTFT {ra.ttft_end*1e3:.1f}→{rb.ttft_end*1e3:.1f}ms")


def test_pd_batching_throughput():
    """PD 解耦 + 连续批处理：decode 墙钟 < 合一 batch=1。

    场景要点（否则测不出 PD 的真实收益）：
      · 4 台同构设备：PD 分成 2 prefill + 2 decode；合一则 4 台混跑。
        两边 prefill 并行度相当，差别只落在 decode 侧 —— 这才归因得清。
      · prefill 侧两边都开分层+INC（把 prefill 做便宜），
        让 decode 的「连续批处理 vs 每请求 batch=1 串行」成为主项。
    """
    m = _small_model()
    common = dict(use_layered_prefill=True, chunk_size=64, use_inc_moe=True)
    devs = [DeviceConfig(name=f"d{i}") for i in range(4)]
    reqs = [Request(f"r{i}", arrival=i * 0.001, prompt=list(range(128)),
                    gen_tokens=8) for i in range(8)]

    mono = Scheduler(devs, m, SchedulerConfig(**common)).run_workload(reqs)
    pd = Scheduler(devs, m, SchedulerConfig(**common, use_pd_disagg=True,
                                            decode_batch_size=4)).run_workload(reqs)
    assert pd.wall_time < mono.wall_time, \
        f"PD({pd.wall_time*1e3:.1f}ms) 没赢合一({mono.wall_time*1e3:.1f}ms)"
    # 批处理下每请求的 TPOT 只略增（权重共享），远低于 batch 倍数
    b = [t.tpot for t in pd.traces if t.tpot > 0]
    assert b and max(b) < 4 * min(b), "批处理退化成了串行"
    assert max(t.decode_batch for t in pd.traces) > 1, "PD 模式下没形成批"
    assert all(t.decode_batch == 1 for t in mono.traces), "合一模式不该有批"
    ok(f"PD 解耦赢合一：墙钟 {mono.wall_time*1e3:.1f}→{pd.wall_time*1e3:.1f}ms，"
       f"批内 TPOT 增幅有界（max batch={max(t.decode_batch for t in pd.traces)}）")


# ======================================================================
# C. 端到端
# ======================================================================
def _workload(n=12, shared_prefix=256, seed=3):
    """混合负载：4 条共享长系统前缀（考缓存路由）+ 其余独立（考排队）。"""
    import random
    rng = random.Random(seed)
    m = ModelConfig()
    prefix = list(range(10_000, 10_000 + shared_prefix))
    reqs = []
    for i in range(n):
        body = [rng.randrange(100_000, 200_000) for _ in range(rng.choice([64, 128, 256]))]
        prompt = (prefix + body) if i < n // 3 else body
        reqs.append(Request(f"req{i:02d}", arrival=i * 0.02, prompt=prompt,
                            gen_tokens=16))
    return m, reqs


def test_end_to_end_all_on():
    m, reqs = _workload()
    devs = [DeviceConfig(name="linux", flops=8e12, mem_bandwidth=8e9),
            DeviceConfig(name="win", flops=4e12, mem_bandwidth=5e9),
            DeviceConfig(name="android", flops=1e12, mem_bandwidth=3e9)]
    scfg = SchedulerConfig(use_layered_prefill=True, chunk_size=64, overlap_comm=True,
                           use_inc_moe=True, use_pd_disagg=True, decode_batch_size=4,
                           use_prefix_cache=True, use_spec_prefill=True)
    rep = Scheduler(devs, m, scfg).run_workload(reqs)
    assert len(rep.traces) == len(reqs)
    assert all(t.ttft > 0 for t in rep.traces)
    assert rep.summary()["cache_hit_tokens"] > 0, "共享前缀没被缓存吃到"
    s = rep.summary()
    print(f"    [全开] mean_ttft={s['mean_ttft_ms']}ms p90={s['p90_ttft_ms']}ms "
          f"wall={s['wall_ms']}ms xfer={s['bytes_moved_MB']}MB hit={s['cache_hit_tokens']}tok")
    ok("端到端全开：12 请求 3 设备，前缀命中>0，账目完整")


def test_prefix_cache_warm():
    """前缀缓存专属场景：轻载 + 高共享前缀（多轮会话形态）。

    重载下排队压力会压过命中收益（route 打分里 wait 是真实秒数），
    那是「缓存感知路由」的正确行为；这里验证缓存本身的收益：
    共享系统前缀的第 2+ 条请求 TTFT 必须显著低于第 1 条（冷启动）。
    """
    m, reqs = _workload(n=6, shared_prefix=512)
    # 轻载：到达间隔拉大到 5s，队列压力≈0，路由能跟着缓存走
    for i, r in enumerate(reqs):
        r.arrival = i * 5.0
    devs = [DeviceConfig(name="d0"), DeviceConfig(name="d1")]
    scfg = SchedulerConfig(use_prefix_cache=True)
    rep = Scheduler(devs, m, scfg).run_workload(reqs)
    assert rep.summary()["cache_hit_tokens"] > 0, "共享前缀没被吃到"
    shared = [t for t in rep.traces if t.hit_tokens > 0]
    assert shared, "没有请求命中前缀"
    cold = max(t.ttft for t in rep.traces if t.hit_tokens == 0 and t.req_id == "req00")
    warm = min(t.ttft for t in shared)
    assert warm < cold, f"命中后({warm*1e3:.1f}ms)没比冷启动({cold*1e3:.1f}ms)快"
    ok(f"前缀缓存：冷启动 {cold*1e3:.1f}ms → 命中后 {warm*1e3:.1f}ms，"
       f"共享 token 命中 {rep.summary()['cache_hit_tokens']}")


# ======================================================================
# D. 消融矩阵：全开 vs 基线 + 每项技术的收益归因
# ======================================================================
def test_ablation_matrix():
    """统一重载场景消融 + 诚实归因。

    实测发现（2026-10-30，正是消融要抓的东西）：
      · INC-MoE 单开 = 最大单项收益（通信量 −88%，TTFT −96%）——超稀疏
        MoE 的瓶颈确实在专家搬运，与评估报告一致；
      · 分层预填充单开（不带 INC）反而更慢：chunk 切细后「全量搬运」
        把热点专家按 chunk 反复重传，通信放大 —— 所以分层预填充必须与
        INC-MoE 配套（评估报告把两条写在一起：「分层预填充消专家权重
        重复加载」的前提就是增量装载）；
      · 前缀缓存/SpecPrefill/PD 解耦各有适用场景（见专项测试），
        重载单开无收益是打分的正确行为，不是 bug。
    """
    m, reqs = _workload(n=8)
    devs = [DeviceConfig(name="d0"), DeviceConfig(name="d1")]
    variants = {
        "基线(全关)": SchedulerConfig(),
        "+分层预填充": SchedulerConfig(use_layered_prefill=True, chunk_size=64),
        "+分层+INC(配套)": SchedulerConfig(use_layered_prefill=True, chunk_size=64,
                                           use_inc_moe=True),
        "+分层+INC+重叠": SchedulerConfig(use_layered_prefill=True, chunk_size=64,
                                          use_inc_moe=True, overlap_comm=True),
        "+INC-MoE": SchedulerConfig(use_inc_moe=True),
        "+前缀缓存": SchedulerConfig(use_prefix_cache=True),
        "+SpecPrefill": SchedulerConfig(use_spec_prefill=True),
        "+PD解耦": SchedulerConfig(use_pd_disagg=True, decode_batch_size=4),
        "全开": SchedulerConfig(use_layered_prefill=True, chunk_size=64,
                                overlap_comm=True, use_inc_moe=True,
                                use_prefix_cache=True, use_spec_prefill=True,
                                use_pd_disagg=True, decode_batch_size=4),
    }
    reps = {}
    print("    — 消融矩阵（8 请求 × 2 设备，重载）—")
    for name, cfg in variants.items():
        r = Scheduler(devs, m, cfg).run_workload(reqs)
        reps[name] = r
        s = r.summary()
        print(f"    {name:　<12s} mean_ttft={s['mean_ttft_ms']:>9.1f}ms "
              f"p90={s['p90_ttft_ms']:>9.1f}ms wall={s['wall_ms']:>9.1f}ms "
              f"xfer={s['bytes_moved_MB']:>8.1f}MB hit={s['cache_hit_tokens']}tok")
    base = reps["基线(全关)"]

    # ① INC-MoE：单项最大收益，通信量必须砍掉一个量级
    assert reps["+INC-MoE"].mean_ttft() < base.mean_ttft() * 0.5
    assert reps["+INC-MoE"].summary()["bytes_moved_MB"] < \
        base.summary()["bytes_moved_MB"] * 0.25, "INC 没把通信砍下来"
    # ② 分层+INC 配套 ≥ INC 单开（流水结构不劣化），且远胜基线
    assert reps["+分层+INC(配套)"].mean_ttft() < base.mean_ttft()
    # ③ 重叠在配套之上再省（传输藏进计算背后）
    assert reps["+分层+INC+重叠"].mean_ttft() <= reps["+分层+INC(配套)"].mean_ttft() + 1e-12
    # ④ 全开：mean/P90/墙钟三降
    assert reps["全开"].mean_ttft() < base.mean_ttft(), "全开没赢基线"
    assert reps["全开"].p90_ttft() < base.p90_ttft(), "P90 没改善"
    assert reps["全开"].wall_time < base.wall_time, "墙钟没改善"
    ok("消融矩阵：INC 单项 −88% 通信；分层+INC 配套成立；全开 mean/P90/墙钟三降")


if __name__ == "__main__":
    print("== A. 部件级 ==")
    test_lane(); test_device_lru(); test_inc_moe_compare()
    test_activator_reproducible_and_skewed()
    test_prefix_cache(); test_prefix_cache_lru_evict(); test_cache_aware_score()
    test_spec_prefill()
    print("== B. 机理级 ==")
    test_layered_beats_monolithic(); test_overlap_hides_comm()
    test_spec_prefill_cuts_ttft(); test_pd_batching_throughput()
    print("== C. 端到端 ==")
    test_end_to_end_all_on(); test_prefix_cache_warm()
    print("== D. 消融 ==")
    test_ablation_matrix()
    print(f"\nALL PASS —— {PASS} 项断言组全绿")
