"""Scheduling policies.

Every policy answers one question per iteration: given waiting, running and swapped
requests and the KV cache, which (request, tokens) pairs run in the next step?

  static     - HF-generate style: fill a batch, run it to completion, pad everything.
  fcfs       - continuous (iteration-level) batching, vLLM-v0 style: a step is either
               all-prefill (new requests, decodes stall) or all-decode.
"""
from __future__ import annotations

from typing import Callable, Dict, List, Optional

from ..kvcache.paged import KVCacheBase, PagedKVCache
from ..plan import StepItem, StepPlan
from ..request import Request, State


class Scheduler:
    name = "base"

    def __init__(self, kv: KVCacheBase, max_batch: int = 64, token_budget: int = 4096,
                 preempt_mode: str = "recompute",
                 watermark: float = 0.01):
        self.kv = kv
        self.max_batch = max_batch
        self.token_budget = token_budget
        self.preempt_mode = preempt_mode
        self.watermark_tokens = int(watermark * kv.capacity_tokens)
        self.waiting: List[Request] = []
        self.running: List[Request] = []
        self.swapped: List[Request] = []
        self.preemptions = 0
        self.on_release: Optional[Callable[[int], None]] = None   # executor cache hook

    # ---------------------------------------------------------------- queue order
    def _key(self, r: Request, now: float):
        return (r.arrival, r.rid)

    def add(self, r: Request):
        r.state = State.WAITING
        self.waiting.append(r)

    def has_work(self) -> bool:
        return bool(self.waiting or self.running or self.swapped)

    # ---------------------------------------------------------------- memory
    def _release(self, r: Request):
        if self.on_release:
            self.on_release(r.rid)

    def _preempt(self, victim: Request, plan: StepPlan):
        self.running.remove(victim)
        self.preemptions += 1
        if self.preempt_mode == "swap":
            plan.swap_tokens += victim.prefilled
            self.kv.free(victim, finished=False)
            victim.state = State.SWAPPED
            victim.preemptions += 1
            self.swapped.append(victim)
        else:
            self.kv.free(victim, finished=False)
            self._release(victim)
            victim.reset_for_recompute()
            self.waiting.append(victim)

    def _grow_or_preempt(self, r: Request, new_total: int, plan: StepPlan, protected: set) -> bool:
        """Grow r's KV; if memory is short preempt the most recently admitted request."""
        while not self.kv.grow(r, new_total):
            victims = [v for v in reversed(self.running) if v is not r and v.rid not in protected]
            if not victims:
                self._preempt(r, plan)
                return False
            self._preempt(victims[0], plan)
        return True

    def _admit(self, r: Request, now: float):
        hit = self.kv.admit(r)
        r.prefilled = min(hit, r.known_tokens - 1)     # always recompute at least 1 token
        r.prefix_hit_tokens += r.prefilled
        r.state = State.RUNNING
        if r.admitted_time is None:
            r.admitted_time = now

    def _fits(self, r: Request, tokens: int) -> bool:
        return self.kv.can_admit(r, tokens) and \
            self.kv.free_tokens() - tokens >= self.watermark_tokens

    # ---------------------------------------------------------------- main entry
    def schedule(self, now: float) -> StepPlan:
        plan = StepPlan()
        self._swap_in(plan)
        return self._schedule_v0(now, plan)

    def _swap_in(self, plan: StepPlan):
        while self.swapped and len(self.running) < self.max_batch:
            r = self.swapped[0]
            if not self._fits(r, r.prefilled + 1):
                break
            self.swapped.pop(0)
            self.kv.admit(r)
            self.kv.grow(r, r.prefilled)
            plan.swap_tokens += r.prefilled
            r.state = State.RUNNING
            self.running.append(r)

    def _schedule_v0(self, now: float, plan: StepPlan) -> StepPlan:
        # 1) prefill step if anything new fits (decodes stall for this iteration)
        if self.waiting and not self.swapped:
            self.waiting.sort(key=lambda r: self._key(r, now))
            budget = self.token_budget
            admitted = []
            for r in list(self.waiting):
                if len(self.running) + len(admitted) >= self.max_batch:
                    break
                need = r.known_tokens - self.kv.prefix_hit_tokens(r)
                if need > budget and admitted:
                    break
                if not self._fits(r, r.known_tokens):
                    break
                self.waiting.remove(r)
                self._admit(r, now)
                ok = self.kv.grow(r, r.known_tokens)
                assert ok
                plan.items.append(StepItem(r, r.to_feed, r.prefilled))
                budget -= r.to_feed
                admitted.append(r)
            if admitted:
                self.running.extend(admitted)
                return plan
        # 2) decode step
        protected = set()
        for r in list(self.running):
            if r not in self.running:          # preempted earlier in this loop
                continue
            if self._grow_or_preempt(r, r.prefilled + 1, plan, protected):
                protected.add(r.rid)
        plan.items.extend(StepItem(r, 1, r.prefilled) for r in self.running)
        return plan

    # ---------------------------------------------------------------- engine callbacks
    def finish(self, r: Request):
        self.running.remove(r)
        self.kv.free(r, finished=True)
        self._release(r)


class StaticScheduler(Scheduler):
    """Fill a batch, then run it to completion. Prompts are padded to the longest prompt and
    finished rows keep decoding (wasted) until the longest output ends."""
    name = "static"

    def __init__(self, kv: KVCacheBase, max_batch: int = 64, **kw):
        super().__init__(kv, max_batch=max_batch, **kw)
        self.batch: List[Request] = []

    def has_work(self) -> bool:
        return bool(self.waiting or self.batch)

    def schedule(self, now: float) -> StepPlan:
        plan = StepPlan()
        if not self.batch:
            if not self.waiting:
                return plan
            self.waiting.sort(key=lambda r: (r.arrival, r.rid))
            for r in list(self.waiting):
                if len(self.batch) >= self.max_batch:
                    break
                # reserve the whole sequence up front - no preemption in static batching
                if not self._fits(r, r.prompt_len + r.output_len):
                    break
                self.waiting.remove(r)
                self._admit(r, now)
                assert self.kv.grow(r, r.prompt_len + r.output_len)
                self.batch.append(r)
                self.running.append(r)
            if not self.batch:
                return plan
            longest = max(r.to_feed for r in self.batch)
            plan.items = [StepItem(r, r.to_feed, r.prefilled, pad=longest - r.to_feed) for r in self.batch]
            return plan
        for r in self.batch:
            if r.done:
                plan.items.append(StepItem(r, 0, r.prefilled, pad=1))   # padding row
            else:
                plan.items.append(StepItem(r, 1, r.prefilled))
        return plan

    def finish(self, r: Request):
        self.running.remove(r)       # KV is held until the whole batch is done
        if all(x.done for x in self.batch):
            for x in self.batch:
                self.kv.free(x, finished=True)
                self._release(x)
            self.batch = []


POLICIES = ["static", "fcfs"]


def make_scheduler(spec: str, kv: KVCacheBase, **kw) -> Scheduler:
    """spec examples: 'fcfs', 'static'."""
    parts = set(spec.split("+"))
    if "static" in parts:
        s = StaticScheduler(kv, **kw)
        s.name = spec
        return s
    if parts != {"fcfs"}:
        raise ValueError(f"unknown policy {spec}")
    s = Scheduler(kv, **kw)
    s.name = spec
    return s
