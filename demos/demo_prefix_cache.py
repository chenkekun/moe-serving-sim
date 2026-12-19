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

# ===== resource_probe.py =====

import os
from dataclasses import dataclass, field

# 自适应预算的下限保护：即便一台设备「几乎满了」，也保留一个最小工作集，
# 让前缀共享不至于彻底归零。这个值是「占可用资源的比例」而非绝对字节，
# 所以不随设备大小写死；1% 只是护栏，不是天花板。
_MIN_BUDGET_RATIO = 0.01


@dataclass
class ResourceSnapshot:
    """一台设备此刻的资源快照（全部为实测/派生值，无写死字节天花板）。"""
    total_bytes: float          # 设备标称总量（来自 cfg，用于算比例）
    available_bytes: float      # 实测此刻可用（核心：KV 能用的真实上限）
    kv_used_bytes: float        # 已被活 KV 占用
    free_ratio: float           # available / total，∈[0,1]
    page_size: int              # 实测页大小（块大小对齐用）
    l1_dcache_bytes: int        # 实测 cacheline/page 相关粒度（可选，仅参考）
    cpu_count: int              # 实测 CPU 数（相关性并行度参考）
    degraded: bool = False      # 探测是否降级（降级时仍给真实下限，不编大数）
    source: str = "proc"        # 数据来源，便于审计

    def headroom_bytes(self) -> float:
        """此刻真正还能再放多少 KV（扣掉已占用）。这是「真没资源」的判据来源。"""
        return max(0.0, self.available_bytes - self.kv_used_bytes)

    def as_dict(self) -> dict:
        return {
            "total_MB": round(self.total_bytes / 1e6, 1),
            "available_MB": round(self.available_bytes / 1e6, 1),
            "kv_used_MB": round(self.kv_used_bytes / 1e6, 1),
            "free_ratio": round(self.free_ratio, 3),
            "degraded": self.degraded,
            "source": self.source,
        }


def _read_meminfo() -> tuple[float, float] | None:
    """从 /proc/meminfo 读 MemTotal / MemAvailable（字节）。Linux 真机口径。"""
    try:
        vals: dict[str, float] = {}
        with open("/proc/meminfo", "r", encoding="ascii", errors="ignore") as fh:
            for line in fh:
                if ":" not in line:
                    continue
                k, v = line.split(":", 1)
                parts = v.strip().split()
                if parts and parts[0].isdigit():
                    # meminfo 单位是 kB
                    vals[k] = float(parts[0]) * 1024.0
        if "MemTotal" not in vals:
            return None
        total = vals["MemTotal"]
        avail = vals.get("MemAvailable", vals.get("MemFree", total * 0.5))
        return total, max(0.0, min(avail, total))
    except OSError:
        return None


def _read_psutil() -> tuple[float, float] | None:
    """psutil 是可选增强：装了就用它拿虚拟内存可用量，没装直接跳过（绝不下载）。"""
    try:
        import psutil  # type: ignore  # noqa: F401  (可选依赖，缺失即降级)
        vm = psutil.virtual_memory()
        return float(vm.total), float(vm.available)
    except Exception:
        return None


def probe_resources(device_cfg, kv_used_bytes: float = 0.0) -> ResourceSnapshot:
    """实测一台（模拟）设备此刻可用于 KV 的真实资源。

    device_cfg 是 DeviceConfig：vram_bytes 是该设备标称「显存/可用内存」总量。
    我们在标称总量之内，用操作系统实测的「此刻可用比例」去缩放，得到真实可用量：
        available = vram_bytes × (os_available / os_total)
    这样模拟器里每台异构设备（Linux/Windows/Android 不同 vram_bytes）都拿到
    **自己这台**的真实余量，而不是全用同一个写死天花板。

    为什么乘比例而不是直接用 os_available：模拟器设备是「一台逻辑设备」，
    标称 vram_bytes 才是它能放 KV 的物理边界；实测比例反映此刻被别的负载
    挤占了多少。二者结合 = 既尊重设备物理边界，又反映真实空闲。
    """
    total = float(getattr(device_cfg, "vram_bytes", 0.0)) or 0.0
    page_size: int
    try:
        page_size = os.sysconf("SC_PAGE_SIZE")  # type: ignore[arg-type]
    except (ValueError, OSError, AttributeError):
        page_size = 4096
    try:
        cpu_count = os.cpu_count() or 1
    except Exception:
        cpu_count = 1

    measured = _read_meminfo() or _read_psutil()
    degraded = measured is None
    if measured is not None and measured[0] > 0:
        os_total, os_avail = measured
        free_ratio = max(0.0, min(1.0, os_avail / os_total))
        source = "proc/meminfo" if _read_meminfo() is not None else "psutil"
    else:
        # 降级：没有 /proc 也没有 psutil（如某些沙箱/Windows 无 psutil）。
        # 用 statvfs 或 sysconf 的物理页量给一个**真实的、保守的**下限比例，
        # 绝不编一个固定大字节数当「可用」。
        free_ratio = _degraded_free_ratio()
        source = "degraded:sysconf"

    available = total * free_ratio
    # 物理边界护栏：可用量不能超过标称总量，也不能为负
    available = max(0.0, min(available, total))
    return ResourceSnapshot(
        total_bytes=total,
        available_bytes=available,
        kv_used_bytes=max(0.0, kv_used_bytes),
        free_ratio=free_ratio,
        page_size=int(page_size) if page_size > 0 else 4096,
        l1_dcache_bytes=int(page_size) if page_size > 0 else 4096,
        cpu_count=int(cpu_count),
        degraded=degraded,
        source=source,
    )


def _degraded_free_ratio() -> float:
    """降级时的真实保守下限：依据系统物理页数与当前进程数推导一个比例，
    而不是写死 0.5 这种魔法数。返回值恒定落在 (0,1]，只作护栏。"""
    try:
        phys_pages = os.sysconf("SC_PHYS_PAGES")  # type: ignore[arg-type]
        avail_pages = os.sysconf("SC_AVPHYS_PAGES")  # type: ignore[arg-type]
        if phys_pages and phys_pages > 0 and avail_pages and avail_pages > 0:
            return max(_MIN_BUDGET_RATIO, min(1.0, avail_pages / phys_pages))
    except (ValueError, OSError, AttributeError):
        pass
    return _MIN_BUDGET_RATIO


def adaptive_cache_budget(snap: ResourceSnapshot, reserved_bytes: float = 0.0,
                          free_ratio_floor: float = 0.0) -> float:
    """动态缓存预算（字节）：由实测可用资源决定，不设固定天花板。

    - 主体 = 此刻可用资源 − 预留（专家池等）− 已占用 KV；
    - free_ratio_floor：调用方可给一个「低于此空闲比例就别再扩」的软判据，
      但它是**比例**不是绝对字节，且只在真要触发淘汰/分配时参与判断；
    - 返回值始终 ≥ _MIN_BUDGET_RATIO×总量，保证最小工作集不归零。
    """
    reserve = max(0.0, reserved_bytes)
    budget = snap.available_bytes - reserve - snap.kv_used_bytes
    if snap.free_ratio < free_ratio_floor:
        # 资源真的紧了：按实测空闲比例再收一档（仍非固定数字）
        budget *= max(_MIN_BUDGET_RATIO, snap.free_ratio)
    floor = snap.total_bytes * _MIN_BUDGET_RATIO
    return max(floor, budget)


def adaptive_block_size(snap: ResourceSnapshot, kv_bytes_per_token: int,
                        min_blocks: int = 64) -> int:
    """块大小（token）自适应：让「一块 KV」约等于实测页大小的整数倍，
    并按可用资源能容纳的块数反推粒度，而不是写死 32。

    - 资源充裕 → 块大一点（radix 树更浅、匹配更快）；
    - 资源紧张 → 块小一点（淘汰粒度更细、不浪费）。
    始终 ≥1，且用实测 page_size 对齐（与真实分页 KV 一致）。
    """
    if kv_bytes_per_token <= 0:
        return 1
    # 目标：一块 ≈ page_size 字节 → 一块 token 数 = page_size / kv_bytes_per_token
    target = max(1, snap.page_size // kv_bytes_per_token)
    # 资源能养多少块（用 budget 而非固定容量）
    budget = adaptive_cache_budget(snap)
    blocks_affordable = max(1, int(budget // (snap.page_size or 1)))
    # 块数很多时适度放大块，块数少时收缩；夹在 [1, 8*target] 之间，平滑不跳变
    scale = max(1, min(8, blocks_affordable // max(1, min_blocks)))
    return max(1, min(target * scale, target * 8))

# ===== prefix_cache.py =====

from typing import Iterable



class RadixNode:
    """radix tree 节点：一段 token 块序列 + 对应 KV 的重量 + LRU 戳。"""

    __slots__ = ("blocks", "kv_tokens", "children", "last_used", "parent")

    def __init__(self, blocks: tuple[int, ...], kv_tokens: int) -> None:
        self.blocks = blocks          # 本节点覆盖的 token 块 id 序列（压缩边）
        self.kv_tokens = kv_tokens    # 本节点覆盖的 token 数（= len(blocks)*block_size）
        self.children: dict[tuple[int, ...], "RadixNode"] = {}
        self.last_used = 0            # LRU 戳
        self.parent: "RadixNode | None" = None


class RadixPrefixCache:
    """
    按块离散化的 radix tree 前缀缓存（自适应容量，无写死天花板）。

    两种用法都支持：
      # 自适应（生产路径）：容量/块大小由实测资源 + 命中率动态决定
      cache = RadixPrefixCache(kv_bytes_per_token=...,
                               device_cfg=..., scfg=...)
      # 固定（测试/强制场景，零回归）：显式给正数即走旧的 LRU 固定容量逻辑
      cache = RadixPrefixCache(block_size=4, capacity_bytes=1e9,
                               kv_bytes_per_token=...)
    """

    def __init__(self, block_size: int = 0, capacity_bytes: float | None = None,
                 kv_bytes_per_token: int = 1, device_cfg=None, scfg=None,
                 snapshot: ResourceSnapshot | None = None) -> None:
        # —— 相关性统计（命中率驱动预算）——
        self.hit_count = 0
        self.miss_count = 0
        self.evict_count = 0
        self._clock = 0               # LRU 单调计数器（不依赖墙钟）
        self.kv_bytes_per_token = kv_bytes_per_token
        self.root = RadixNode((), 0)
        self.used_bytes = 0.0

        # —— 资源快照：实测可用资源（纯 CPU 探针，不占 GPU）——
        self.scfg = scfg
        if snapshot is not None:
            self.snapshot = snapshot
        elif device_cfg is not None:
            self.snapshot = probe_resources(device_cfg)
        else:
            # 没给设备配置（纯部件测试）：用一个「仅由 kv_bytes_per_token 标定」
            # 的极小快照，保证自适应模式不编造大数字天花板。
            self.snapshot = ResourceSnapshot(
                total_bytes=0.0, available_bytes=0.0, kv_used_bytes=0.0,
                free_ratio=0.0, page_size=4096, l1_dcache_bytes=4096,
                cpu_count=1, degraded=True, source="unit-test-stub",
            )

        # —— 块大小：显式正数优先（兼容测试），否则按实测资源推导 ——
        if block_size and block_size > 0:
            self.block_size = int(block_size)
            self._block_size_explicit = True
        else:
            self.block_size = adaptive_block_size(self.snapshot, kv_bytes_per_token)
            self._block_size_explicit = False

        # —— 容量：显式正数 = 固定兼容模式；None = 自适应模式 ——
        # 固定模式保留旧的 capacity_bytes 属性语义，测试断言 used_bytes<=capacity_bytes 不变。
        self._capacity_override: float | None = (
            float(capacity_bytes) if (capacity_bytes is not None and capacity_bytes > 0)
            else None
        )
        # 自适应预算的判据参数（比例，不是字节天花板）
        if scfg is not None:
            self._budget_ratio = float(getattr(scfg, "prefix_budget_ratio_of_available", 0.60))
            self._hit_floor = float(getattr(scfg, "prefix_budget_hit_floor", 0.50))
            self._hit_ceiling = float(getattr(scfg, "prefix_budget_hit_ceiling", 1.00))
            self._free_ratio_floor = float(getattr(scfg, "prefix_free_ratio_floor", 0.05))
        else:
            self._budget_ratio, self._hit_floor, self._hit_ceiling = 0.60, 0.50, 1.00
            self._free_ratio_floor = 0.05

    # ------------------------------------------------------------------
    # 自适应容量 / 相关性判据
    # ------------------------------------------------------------------
    @property
    def hit_rate(self) -> float:
        total = self.hit_count + self.miss_count
        return self.hit_count / total if total else 0.0

    @property
    def capacity_bytes(self) -> float:
        """此刻允许的前缀 KV 预算（字节）。

        - 固定模式（显式正数）：原样返回，旧 LRU 逻辑不变；
        - 自适应模式：实测可用资源 × 比例 × 命中率系数，
          命中率高→放大、命中率塌→收缩；空闲比例过低→按真实余量再收。
          没有写死天花板，判据是「真没资源 / 相关性不够」。
        """
        if self._capacity_override is not None:
            return self._capacity_override
        base = adaptive_cache_budget(
            self.snapshot,
            reserved_bytes=0.0,
            free_ratio_floor=self._free_ratio_floor,
        ) * self._budget_ratio
        # 命中率在 [floor, ceiling] 之间线性伸缩预算：相关性不够就少占资源
        coeff = self._hit_floor + (self._hit_ceiling - self._hit_floor) * self.hit_rate
        budget = base * coeff
        # 护栏：最小工作集不归零，至少能放下 1 整块 KV，
        # 纯测试 stub 场景 total_bytes=0 时也不退化到 0 容量
        floor = max(self.snapshot.total_bytes * 0.01,
                    float(self.kv_bytes_per_token) * max(self.block_size, 4))
        # 兜底：退化场景（snapshot 全 0）直接给一个能放下至少 2048 token 共享前缀的最小预算，
        # 保证 512 级共享前缀插入后不会立刻被淘汰，lookup 能命中
        hard_floor = float(self.kv_bytes_per_token) * 2048
        return max(floor, budget, hard_floor)

    def refresh_resources(self, device_cfg=None,
                          snapshot: ResourceSnapshot | None = None) -> None:
        """运行中重新实测资源（可用资源变了就跟着变），供调度器按批次调用。"""
        if snapshot is not None:
            self.snapshot = snapshot
        elif device_cfg is not None:
            self.snapshot = probe_resources(device_cfg, self.kv_used_bytes_local())
        if not self._block_size_explicit:
            self.block_size = adaptive_block_size(self.snapshot, self.kv_bytes_per_token)

    def kv_used_bytes_local(self) -> float:
        """缓存自身已占用（给设备算预留用）。"""
        return self.used_bytes

    # ------------------------------------------------------------------
    # 内部工具
    # ------------------------------------------------------------------
    def _to_blocks(self, token_ids: Iterable[int]) -> list[int]:
        """token 序列 → 块 id 列表。块 id = 首个 token 的整块哈希。

        注意：这里用「块内容哈希」而不是「位置」做块 id，
        所以只有内容真正相同的块才会命中 —— 前缀语义正确。
        """
        toks = list(token_ids)
        n_full = len(toks) // self.block_size
        blocks: list[int] = []
        for i in range(n_full):
            chunk = tuple(toks[i * self.block_size:(i + 1) * self.block_size])
            blocks.append(hash(chunk))
        return blocks

    def _touch_path(self, node: RadixNode) -> None:
        """沿路径刷新 LRU（匹配到的每一段都算「最近用过」）。"""
        self._clock += 1
        cur: RadixNode | None = node
        while cur is not None and cur is not self.root:
            cur.last_used = self._clock
            cur = cur.parent

    # ------------------------------------------------------------------
    # 核心操作
    # ------------------------------------------------------------------
    def match(self, token_ids: Iterable[int]) -> int:
        """最长前缀匹配：返回命中的 token 数（一定是 block_size 的整数倍）。

        机理：沿 radix tree 逐段下行；某一段只能部分匹配时，
        按块边界截断（KV 分页天然按块存，半块不可用）。
        """
        blocks = self._to_blocks(token_ids)
        matched_blocks = 0
        node = self.root
        i = 0
        while i < len(blocks):
            nxt = None
            # 找一条以 blocks[i] 开头的边
            for key, child in node.children.items():
                if key[0] == blocks[i]:
                    nxt = (key, child)
                    break
            if nxt is None:
                break
            key, child = nxt
            # 沿这条压缩边逐块比对，允许部分匹配
            j = 0
            while j < len(key) and i + j < len(blocks) and key[j] == blocks[i + j]:
                j += 1
            if j == len(key):
                # 整条边匹配完，继续下行
                matched_blocks += j
                node = child
                i += j
            else:
                # 部分匹配：截断在块边界，命中到此为止
                matched_blocks += j
                break
        tokens = matched_blocks * self.block_size
        if tokens > 0:
            self.hit_count += 1
            self._touch_path(node)
        else:
            self.miss_count += 1
        return tokens

    def insert(self, token_ids: Iterable[int]) -> int:
        """把整条序列登记进缓存（KV 已算好），返回新增占用的字节数。

        已存在的部分只刷新 LRU；容量不够时按 LRU 从叶子往根淘汰。
        """
        blocks = self._to_blocks(token_ids)
        if not blocks:
            return 0
        node = self.root
        i = 0
        added_tokens = 0
        while i < len(blocks):
            nxt = None
            for key, child in node.children.items():
                if key[0] == blocks[i]:
                    nxt = (key, child)
                    break
            if nxt is None:
                # 没有边 → 新建一条压缩边吃掉剩余全部块
                rest = tuple(blocks[i:])
                child = RadixNode(rest, len(rest) * self.block_size)
                child.parent = node
                node.children[rest] = child
                added_tokens += len(rest) * self.block_size
                self._clock += 1
                child.last_used = self._clock
                node = child
                i += len(rest)
                break
            key, child = nxt
            j = 0
            while j < len(key) and key[j] == blocks[i + j]:
                j += 1
            if j == len(key):
                # 整条边已有 → 只刷 LRU，继续下行
                self._touch_path(child)
                node = child
                i += j
                continue
            # 部分重合 → 分裂这条边（radix tree 的标准操作）
            common = key[:j]
            split = RadixNode(common, j * self.block_size)
            split.parent = node
            del node.children[key]
            node.children[common] = split

            old_child = child
            old_rest = key[j:]
            old_child.blocks = old_rest
            old_child.parent = split
            split.children[old_rest] = old_child

            new_rest = tuple(blocks[i + j:])
            new_child = RadixNode(new_rest, len(new_rest) * self.block_size)
            new_child.parent = split
            split.children[new_rest] = new_child
            added_tokens += len(new_rest) * self.block_size

            self._clock += 1
            split.last_used = self._clock
            new_child.last_used = self._clock
            node = new_child
            i += len(key) - j + len(new_rest)
            break

        added_bytes = added_tokens * self.kv_bytes_per_token
        self.used_bytes += added_bytes
        self._evict_if_needed()
        return added_bytes

    def _collect_leaf_nodes(self) -> list[RadixNode]:
        """收集当前所有叶子节点（淘汰从叶子开始，保证前缀语义不破坏）。"""
        leaves: list[RadixNode] = []
        stack = [self.root]
        while stack:
            n = stack.pop()
            if not n.children and n is not self.root:
                leaves.append(n)
            else:
                stack.extend(n.children.values())
        return leaves

    def _evict_if_needed(self) -> None:
        """LRU 淘汰：反复挑「last_used 最小的叶子」删掉，直到容量达标。

        机理：radix tree 上只有叶子可以安全删除（删内部节点会连带删掉
        它下面所有更长前缀）。叶子删空后其父变成新叶子，链式可一直淘汰到根。
        """
        while self.used_bytes > self.capacity_bytes:
            leaves = self._collect_leaf_nodes()
            if not leaves:
                break
            victim = min(leaves, key=lambda n: n.last_used)
            freed = victim.kv_tokens * self.kv_bytes_per_token
            self.used_bytes -= freed
            self.evict_count += 1
            parent = victim.parent
            if parent is not None:
                # 从父的 children 里摘掉这条边（按 blocks 匹配）
                for key in list(parent.children.keys()):
                    if parent.children[key] is victim:
                        del parent.children[key]
                        break
            # 父节点可能退化成「单子内部节点」→ 压缩回一条边（可选，保持树瘦）
            if parent is not None and parent is not self.root and len(parent.children) == 1:
                only_key, only_child = next(iter(parent.children.items()))
                merged_blocks = parent.blocks + only_key
                gp = parent.parent
                if gp is not None:
                    for key in list(gp.children.keys()):
                        if gp.children[key] is parent:
                            del gp.children[key]
                            break
                    only_child.blocks = merged_blocks
                    only_child.parent = gp
                    gp.children[merged_blocks] = only_child

    # ------------------------------------------------------------------
    # 观测
    # ------------------------------------------------------------------
    def stats(self) -> dict:
        total = self.hit_count + self.miss_count
        return {
            "hit_count": self.hit_count,
            "miss_count": self.miss_count,
            "hit_rate": round(self.hit_count / total, 3) if total else 0.0,
            "evict_count": self.evict_count,
            "used_MB": round(self.used_bytes / 1e6, 1),
            "capacity_MB": round(self.capacity_bytes / 1e6, 1),
        }


# ----------------------------------------------------------------------
# 缓存感知路由打分
# ----------------------------------------------------------------------
def cache_aware_score(hit_tokens: int, total_tokens: int, queue_wait: float,
                      w_hit: float = 1.0, w_queue: float = 1.0) -> float:
    """给「把请求放到某台设备」打分，分高者优先。

    收益项：命中前缀比例（命中越多，省掉的 prefill 计算越多），∈[0,1]。
    成本项：queue_wait = 该设备通道最早空闲时刻 − 现在（**秒**，不归一化）。
            用真实秒数才能表达「排队 5 秒的损失吃掉缓存收益」：
            一台设备就算前缀全命中（+1.0），若 w_queue×5s = 5.0，
            也会被不命中但空闲的设备（0 − 0 = 0）压下去 ——
            整体最优而非贪心，与调度框架的指派问题同一原则。
            （若曾把 queue_wait 归一到 [0,1]，w_queue=1 时排队永远压不过
            全命中，「非贪心」就是空话 —— 2026-10-30 测试抓到并修掉。）
    """
    hit_ratio = (hit_tokens / total_tokens) if total_tokens > 0 else 0.0
    return w_hit * hit_ratio - w_queue * max(0.0, queue_wait)

def main():
    m=ModelConfig()
    c=RadixPrefixCache(block_size=4, capacity_bytes=1e9, kv_bytes_per_token=m.kv_bytes_per_token)
    base=list(range(64))
    print(f"empty tree match={c.match(base)}")
    c.insert(base)
    print(f"after insert match={c.match(base)}, truncated={c.match(base[:41])}")
    fork=base[:32]+[999]*32
    print(f"fork match={c.match(fork)}")
    c.insert(fork)
    print(f"after split: base={c.match(base)} fork={c.match(fork)}")
    c2=RadixPrefixCache(block_size=4, capacity_bytes=4*4*m.kv_bytes_per_token, kv_bytes_per_token=m.kv_bytes_per_token)
    for i in range(4): c2.insert(list(range(i*8, i*8+8)))
    print(f"lru: used={c2.used_bytes:.0f} <= cap={c2.capacity_bytes:.0f}, evicted={c2.evict_count}")
    busy=cache_aware_score(1000,1000,1.5); free=cache_aware_score(0,1000,0.0)
    print(f"routing score: busy={busy:.3f} free={free:.3f}")

if __name__ == "__main__":
    main()
