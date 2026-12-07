"""Discrete-event loop.

The clock only moves in two ways: by the duration of an engine iteration (from the
executor - a cost model in simulation, a real model in validation) or by jumping to
the next arrival when the server is idle. Every iteration:
  1. enqueue arrivals that happened before `now`
  2. ask the scheduler for a StepPlan
  3. advance the clock by executor(plan)
  4. apply progress: prefill counters, token emissions, completions
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional

import numpy as np

from ..plan import StepPlan
from ..request import Request, State
from ..scheduler.policies import Scheduler


@dataclass
class SimResult:
    requests: List[Request]
    dropped: List[Request]
    timeline: np.ndarray            # columns: t, kv_used, kv_reserved, n_running, n_waiting, step_tokens
    kv_capacity: int
    preemptions: int
    steps: int
    policy: str = ""
    step_log: Optional[List] = None  # (plan features, seconds) when recorded


class Engine:
    def __init__(self, scheduler: Scheduler, executor: Callable[[StepPlan], float],
                 record_steps: bool = False, max_steps: int = 5_000_000):
        self.s = scheduler
        self.exec = executor
        if hasattr(executor, "release"):
            scheduler.on_release = executor.release
        self.record_steps = record_steps
        self.max_steps = max_steps

    def run(self, requests: List[Request]) -> SimResult:
        reqs = sorted(requests, key=lambda r: (r.arrival, r.rid))
        s, kv = self.s, self.s.kv
        n, i, t, steps = len(reqs), 0, 0.0, 0
        timeline, dropped, step_log = [], [], [] if self.record_steps else None

        while i < n or s.has_work():
            while i < n and reqs[i].arrival <= t:
                s.add(reqs[i])
                i += 1
            plan = s.schedule(t)
            if not plan:
                # requests that can never fit in memory are rejected, like a real server would
                too_big = [r for r in s.waiting if r.known_tokens + 1 > kv.capacity_tokens]
                for r in too_big:
                    s.waiting.remove(r)
                    r.state = State.FINISHED
                    dropped.append(r)
                if too_big:
                    continue
                if i < n:
                    t = max(t, reqs[i].arrival)
                    continue
                if s.has_work():
                    raise RuntimeError("scheduler stalled with pending work (KV capacity too small?)")
                break

            dt = self.exec(plan)
            if self.record_steps:
                from ..plan import features
                step_log.append((features(plan), dt))
            t += dt
            steps += 1
            for it in plan.items:
                r = it.req
                if it.n_tokens == 0:
                    continue
                r.prefilled += it.n_tokens
                kv.mark_computed(r, r.prefilled)
                if r.prefilled == r.known_tokens:          # every known token is in KV -> emit one
                    r.generated += 1
                    r.token_times.append(t)
                    if r.first_token_time is None:
                        r.first_token_time = t
                    if r.done:
                        r.finish_time = t
                        r.state = State.FINISHED
                        s.finish(r)
            timeline.append((t, kv.used_tokens(), kv.reserved_tokens(), len(s.running),
                             len(s.waiting), plan.num_tokens))
            if steps > self.max_steps:
                raise RuntimeError("step limit exceeded")

        done = [r for r in reqs if r.finish_time is not None]
        return SimResult(done, dropped, np.asarray(timeline, float).reshape(-1, 6), kv.capacity_tokens,
                         s.preemptions, steps, getattr(s, "name", ""), step_log)


def simulate(requests: List[Request], scheduler: Scheduler, executor, **kw) -> SimResult:
    """Replay fresh copies of `requests` so one trace can be reused across policies."""
    return Engine(scheduler, executor, **kw).run([r.clone_fresh() for r in requests])
