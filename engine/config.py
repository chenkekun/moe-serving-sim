# -*- coding: utf-8 -*-
"""
config.py —— 设备 / 模型 / 调度参数配置

设计原则：
- 全部 dataclass，可序列化、可对比、可被测试直接构造；
- 单位约定：时间=秒，数据量=字节，算力=FLOPS，带宽=字节/秒；
- 面向多设备超稀疏 MoE：细粒度专家（1024）、topk 2-4、专家散布在多台设备上，
  每台设备按自身硬件选择量化档。
"""
from __future__ import annotations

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
