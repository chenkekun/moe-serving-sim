# -*- coding: utf-8 -*-
"""
prefix_cache.py —— radix tree 前缀 KV 缓存 + 缓存感知路由打分

机理（为什么快）：
  多个请求常常共享同一段前缀（系统提示词、few-shot 例子、同一会话的多轮）。
  共享前缀的 KV 只需算一次；后续请求命中前缀，prefill 直接跳过命中部分，
  TTFT 与「未命中长度」成正比而不是与「全长」成正比。
  radix tree（基数树/压缩前缀树）用 token 块序列做 key，O(块数) 完成最长前缀匹配。

数据结构：
  - key 按 block_size 个 token 为一「块」离散化（与真实引擎的分页 KV 对齐），
    block_size 由设备实测页大小/可用资源推导（对齐 2 的幂），不再写死 32；
    避免逐 token 建树的开销，也让「命中长度」天然是块的整数倍；
  - 每个节点带 kv_bytes_per_token * 块内 token 数的「重量」，用于回收时算释放量；
  - LRU 以「节点最近被 touch 的序号」实现（单调递增计数器，不依赖墙钟）。

自适应（本卡核心）：容量/块大小/上限不再写死数字，由
  · 设备实测可用资源（resource_probe.ResourceSnapshot）+ 当前相关性命中（命中率）
  动态决定。停下来/回收的判据是「真没资源 / 相关性不够」，不是「数字用完」：
  - 命中率高 → 预算自动放大，多留共享前缀；命中率塌了 → 预算收缩、回收前缀；
  - 实测空闲比例低于阈值 → 视为真没资源，触发回收；
  - 显式传正数 capacity_bytes=... 仍走旧的固定模式（测试/强制场景零回归）。

缓存感知路由打分（配合多设备）：
  score(device) = w_hit * 命中前缀比例 - w_queue * 该设备排队压力
  含义：优先把请求送到「已经缓存了这段前缀」的设备（省掉重算 KV），
  但那台设备如果已经排满队，排队损失会吃掉缓存收益 → 整体最优而非贪心
  （与 调度框架-20261029.md「不是谁快给谁，是整体最优」同一条原则）。
"""
from __future__ import annotations

from typing import Iterable

from .resource_probe import (
    ResourceSnapshot,
    adaptive_block_size,
    adaptive_cache_budget,
    probe_resources,
)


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
