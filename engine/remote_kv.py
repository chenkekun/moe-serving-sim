# -*- coding: utf-8 -*-
"""
remote_kv.py —— ⑤网络线「KV cache 真接入」第 3 步：推理路径接节点间 KV cache

机理（为什么接这里、怎么接）：
  engine 的前缀缓存（RadixPrefixCache）每台设备一棵树，KV 只在本机。
  本模块把「树的插入/匹配」扩展成可走网络：
    · put  : 预填充算完的 KV（以 prompt 内容哈希 + 长度为 key）存到远端节点
             （07-网络调度/cluster 的 POST /kv/put，LRU 内存存储）；
    · get  : 本地树 miss 时按同一 key 去远端查 —— 命中 = 这段前缀的 KV
             已经在网内某台设备上算过，prefill 可跳过（hit_tokens 直接计入），
             同时把条目回填进本地树（fetch-through，与 cluster 侧同策略）。

  开关 use_remote_kv=False（默认）时：本模块一行代码都不进执行路径，
  Scheduler 行为与旧版逐位一致（用基线 md5 断言守着）。

  诚实边界（第 4 步实测支撑）：
    走 HTTP + base64 的远端 KV 在小张量上比本地慢（网络/序列化成本），
    价值场景 = KV 大到本地放不下（本地 LRU 已在淘汰）或跨请求复用率高时，
    用「网内别的设备算过的 KV」省掉整段 prefill 重算 —— 省的是计算，付的是传输。
"""
from __future__ import annotations

import base64
import hashlib
import json
import urllib.request
import urllib.error


def kv_key(token_ids: list[int]) -> str:
    """prompt token 序列 → KV cache key（内容哈希，前缀语义正确）。"""
    h = hashlib.sha256()
    h.update(json.dumps(list(token_ids)).encode("utf-8"))
    return "kv-" + h.hexdigest()[:32]


class RemoteKVClient:
    """cluster 节点 /kv/* 面的极薄客户端（标准库，零新依赖）。"""

    def __init__(self, base_url: str, timeout_s: float = 5.0) -> None:
        self.base = base_url.rstrip("/")
        self.timeout_s = timeout_s
        # 记账：每次远程往返的实际耗时（第 4 步对比用，绝不拍脑袋）
        self.put_calls = 0
        self.get_calls = 0
        self.get_hits = 0
        self.get_misses = 0
        self.put_ms = []
        self.get_ms = []
        self.bytes_up = 0
        self.bytes_down = 0

    def put(self, token_ids: list[int], kv_bytes: bytes, meta: dict | None = None) -> bool:
        key = kv_key(token_ids)
        body = json.dumps({
            "key": key,
            "tensor_b64": base64.b64encode(kv_bytes).decode("ascii"),
            "meta": {"n_tokens": len(token_ids), **(meta or {})},
        }).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base}/kv/put", data=body, method="POST",
            headers={"content-type": "application/json"})
        import time
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
                ok = json.loads(r.read().decode("utf-8")).get("ok") is True
        except (urllib.error.URLError, TimeoutError, OSError):
            ok = False
        self.put_calls += 1
        self.put_ms.append((time.perf_counter() - t0) * 1000)
        self.bytes_up += len(body)
        return ok

    def get_hit_tokens(self, token_ids: list[int]) -> int:
        """查远端有没有这条前缀的 KV。命中返回覆盖的 token 数（供 hit_tokens），
        miss 返回 0。远程往返失败 = miss（不假装命中，不崩推理）。"""
        key = kv_key(token_ids)
        import time
        t0 = time.perf_counter()
        self.get_calls += 1
        try:
            with urllib.request.urlopen(
                    f"{self.base}/kv/get?key={key}", timeout=self.timeout_s) as r:
                body = json.loads(r.read().decode("utf-8"))
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError):
            self.get_ms.append((time.perf_counter() - t0) * 1000)
            self.get_misses += 1
            return 0
        self.get_ms.append((time.perf_counter() - t0) * 1000)
        self.bytes_down += body.get("bytes", 0)
        if body.get("ok") is True:
            self.get_hits += 1
            return int((body.get("meta") or {}).get("n_tokens", 0))
        self.get_misses += 1
        return 0

    def stats(self) -> dict:
        med = lambda a: round(sorted(a)[len(a) // 2], 2) if a else None
        return {
            "base": self.base,
            "put_calls": self.put_calls,
            "get_calls": self.get_calls,
            "get_hits": self.get_hits,
            "get_misses": self.get_misses,
            "put_ms_median": med(self.put_ms),
            "get_ms_median": med(self.get_ms),
            "bytes_up": self.bytes_up,
            "bytes_down": self.bytes_down,
        }
