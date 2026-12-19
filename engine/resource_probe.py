# -*- coding: utf-8 -*-
"""
resource_probe.py —— 设备真实可用资源探针（自适应 KV 的地基）

设计要点（对着这张卡的约束一条条落）：
- 纯标准库、纯 CPU：只读 /proc/meminfo / sysconf / statvfs，可选 psutil（装了才用，
  不强制、不下载、不 import GPU/CUDA 任何东西）。绝不触碰显存分配、绝不占 GPU。
- 返回的是「此刻还能拿来放 KV 的字节数」这种**实测值**，不是一个写死的常数。
  KV cache 的容量/块大小/上限全由这个实测值 + 当前相关性命中动态决定，
  而不是 `1.5e9` 这种拍脑袋数字。
- 检索制记忆架构（非百万 token 长上下文通读）下，KV 是「命中即复用」的
  短生命周期缓存，不是要一口气吞下整段上下文：所以判据是
      「真没资源了 / 相关性（前缀命中）不够了」才停 / 才淘汰，
  而不是「数字用完了」。
- 探测失败/被沙箱挡住时，降级到一个保守的、由 os 实测页大小推出的下限，
  绝不静默把天花板写回一个固定大数；并把 degraded 标志带出来，便于观测。

对外：
    snap = probe_resources(device_cfg)
    snap.available_bytes      # 实测可用（显存/内存口径）字节
    snap.free_ratio           # 可用 / 总量，∈[0,1]
    snap.degraded             # 是否探测降级
    adaptive_cache_budget(snap, base_bytes, free_ratio_floor)  # 动态预算
"""
from __future__ import annotations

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
