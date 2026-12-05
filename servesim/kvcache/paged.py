"""KV-cache managers.

PagedKVCache      - fixed-size blocks allocated on demand (vLLM's PagedAttention layout),
                    with hash-addressed, ref-counted prefix blocks and an LRU pool of
                    cached-but-unused blocks that can be reclaimed under pressure.
ContiguousKVCache - baseline that reserves prompt + max_new_tokens contiguously at admission
                    (what servers did before paging).

Both expose the same interface so every scheduler runs on either.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from ..request import Request


def _cdiv(a: int, b: int) -> int:
    return -(-a // b)


class KVCacheBase:
    capacity_tokens: int

    def can_admit(self, req: Request, tokens: int) -> bool: ...
    def admit(self, req: Request) -> int: ...          # returns prefix-hit tokens
    def grow(self, req: Request, new_total: int) -> bool: ...
    def free(self, req: Request, finished: bool) -> None: ...
    def used_tokens(self) -> int: ...                  # tokens of real KV data held
    def reserved_tokens(self) -> int: ...              # tokens of memory claimed
    def free_tokens(self) -> int: ...
    def prefix_hit_tokens(self, req: Request) -> int: return 0
    def mark_computed(self, req: Request, tokens: int) -> None: pass


@dataclass
class _Block:
    bid: int
    ref: int = 0
    key: Optional[Tuple] = None   # (prefix_id, block_index) for shareable prefix blocks
    ready: bool = False           # KV computed; only ready blocks can be hit


class PagedKVCache(KVCacheBase):
    def __init__(self, capacity_tokens: int, block_size: int = 16, prefix_caching: bool = True):
        self.block_size = block_size
        self.num_blocks = capacity_tokens // block_size
        self.capacity_tokens = self.num_blocks * block_size
        self.prefix_caching = prefix_caching
        self.free_list: List[int] = list(range(self.num_blocks))
        self.blocks = [_Block(i) for i in range(self.num_blocks)]
        self.by_key: Dict[Tuple, int] = {}
        self.evictable: "OrderedDict[int, None]" = OrderedDict()  # ref==0 cached prefix blocks, LRU order
        self.tables: Dict[int, List[int]] = {}
        self.tokens: Dict[int, int] = {}
        self.hit_tokens_total = 0
        self.lookup_tokens_total = 0

    # -- helpers -------------------------------------------------------------
    def _available(self) -> int:
        return len(self.free_list) + len(self.evictable)

    def _pop_block(self) -> int:
        if self.free_list:
            return self.free_list.pop()
        bid, _ = self.evictable.popitem(last=False)     # evict least-recently-used cached prefix
        b = self.blocks[bid]
        del self.by_key[b.key]
        b.key = None
        b.ready = False
        return bid

    def _prefix_keys(self, req: Request) -> List[Tuple]:
        if not (self.prefix_caching and req.prefix_id is not None):
            return []
        full = req.prefix_len // self.block_size        # only whole blocks are shareable
        return [(req.prefix_id, i) for i in range(full)]

    def _cached_prefix_blocks(self, req: Request) -> int:
        n = 0
        for k in self._prefix_keys(req):
            bid = self.by_key.get(k)
            if bid is None or not self.blocks[bid].ready:
                break
            n += 1
        return n

    # -- interface -------------------------------------------------------------
    def prefix_hit_tokens(self, req: Request) -> int:
        return self._cached_prefix_blocks(req) * self.block_size

    def blocks_needed(self, req: Request, tokens: int) -> int:
        hit = self._cached_prefix_blocks(req)
        return max(_cdiv(tokens, self.block_size) - hit, 0)

    def can_admit(self, req: Request, tokens: int) -> bool:
        hit_evictable = sum(1 for k in self._prefix_keys(req)[: self._cached_prefix_blocks(req)]
                            if self.by_key[k] in self.evictable)
        return self.blocks_needed(req, tokens) <= self._available() - hit_evictable

    def admit(self, req: Request) -> int:
        """Attach cached prefix blocks. Returns tokens whose KV already exists."""
        table = []
        keys = self._prefix_keys(req)
        self.lookup_tokens_total += len(keys) * self.block_size
        for k in keys:
            bid = self.by_key.get(k)
            if bid is None or not self.blocks[bid].ready:
                break
            b = self.blocks[bid]
            if b.ref == 0:
                self.evictable.pop(bid, None)
            b.ref += 1
            table.append(bid)
        self.tables[req.rid] = table
        hit = len(table) * self.block_size
        self.tokens[req.rid] = hit
        self.hit_tokens_total += hit
        return hit

    def grow(self, req: Request, new_total: int) -> bool:
        """Make room for `new_total` tokens of KV for this request. False = out of memory."""
        table = self.tables[req.rid]
        need = _cdiv(new_total, self.block_size) - len(table)
        if need > self._available():
            return False
        keys = self._prefix_keys(req)
        for _ in range(max(need, 0)):
            bid = self._pop_block()
            b = self.blocks[bid]
            b.ref = 1
            b.ready = False
            idx = len(table)
            # a freshly computed full prefix block becomes shareable
            if idx < len(keys) and keys[idx] not in self.by_key:
                b.key = keys[idx]
                self.by_key[b.key] = bid
            table.append(bid)
        self.tokens[req.rid] = max(self.tokens[req.rid], new_total)
        return True

    def free(self, req: Request, finished: bool = True) -> None:
        for bid in self.tables.pop(req.rid, []):
            b = self.blocks[bid]
            b.ref -= 1
            if b.ref == 0:
                if b.key is not None:
                    self.evictable[bid] = None       # keep the prefix around for later hits
                else:
                    self.free_list.append(bid)
        self.tokens.pop(req.rid, None)

    def mark_computed(self, req: Request, tokens: int) -> None:
        """Called after a step: blocks fully covered by computed KV become hittable."""
        table = self.tables.get(req.rid, [])
        for bid in table[: tokens // self.block_size]:
            self.blocks[bid].ready = True

    def used_tokens(self) -> int:
        """Unique tokens of KV held by live requests (shared prefix blocks counted once)."""
        total = sum(self.tokens.values())
        live = {bid for t in self.tables.values() for bid in t}
        dup = sum(self.blocks[b].ref - 1 for b in live if self.blocks[b].ref > 1)
        return total - dup * self.block_size

    def reserved_tokens(self) -> int:
        live = {bid for t in self.tables.values() for bid in t}
        return len(live) * self.block_size

    def free_tokens(self) -> int:
        return self._available() * self.block_size


class ContiguousKVCache(KVCacheBase):
    """Reserve prompt_len + max_new_tokens at admission. No sharing, no growth failures,
    but large internal fragmentation because the real output length is unknown."""

    def __init__(self, capacity_tokens: int, max_new_tokens: int = 1024):
        self.capacity_tokens = capacity_tokens
        self.max_new_tokens = max_new_tokens
        self.reserved: Dict[int, int] = {}
        self.tokens: Dict[int, int] = {}

    def _reservation(self, req: Request) -> int:
        return req.prompt_len + self.max_new_tokens

    def prefix_hit_tokens(self, req: Request) -> int:
        return 0

    def can_admit(self, req: Request, tokens: int) -> bool:
        return self._reservation(req) <= self.free_tokens()

    def admit(self, req: Request) -> int:
        self.reserved[req.rid] = self._reservation(req)
        self.tokens[req.rid] = 0
        return 0

    def grow(self, req: Request, new_total: int) -> bool:
        if new_total > self.reserved[req.rid]:
            return False   # output exceeded max_new_tokens (cannot happen if max_new >= max_output)
        self.tokens[req.rid] = new_total
        return True

    def free(self, req: Request, finished: bool = True) -> None:
        self.reserved.pop(req.rid, None)
        self.tokens.pop(req.rid, None)

    def used_tokens(self) -> int:
        return sum(self.tokens.values())

    def reserved_tokens(self) -> int:
        return sum(self.reserved.values())

    def free_tokens(self) -> int:
        return self.capacity_tokens - self.reserved_tokens()
