import numpy as np
import pytest

from servesim.costmodel import LinearCostModel
from servesim.engine import simulate
from servesim.eval import SLO, summarize
from servesim.kvcache import ContiguousKVCache, PagedKVCache
from servesim.plan import StepItem, StepPlan
from servesim.scheduler import make_scheduler
from servesim.traces import WorkloadSpec, generate

from conftest import COEF

CM = LinearCostModel(COEF)


def test_single_request_latency_equals_cost_model_exactly(make_req):
    """One request, empty server: TTFT and every token time must match the cost model."""
    r = make_req(prompt=200, out=5, arrival=1.0)
    res = simulate([r], make_scheduler("fcfs", PagedKVCache(4096)), CM)
    done = res.requests[0]
    prefill = CM(StepPlan([StepItem(done, 200, 0)]))
    assert done.first_token_time - 1.0 == pytest.approx(prefill)
    t = 1.0 + prefill
    for k in range(1, 5):
        t += CM(StepPlan([StepItem(done, 1, 200 + k - 1)]))
        assert done.token_times[k] == pytest.approx(t)


@pytest.mark.parametrize("policy", ["static", "fcfs"])
@pytest.mark.parametrize("kv", ["paged", "contiguous"])
def test_every_request_completes(policy, kv):
    reqs = generate(WorkloadSpec(n_requests=120, rate=50, prefix_share_rate=0.5, max_output=300, seed=3))
    cache = PagedKVCache(8192) if kv == "paged" else ContiguousKVCache(8192, max_new_tokens=300)
    res = simulate(reqs, make_scheduler(policy, cache, max_batch=16), CM)
    assert len(res.requests) + len(res.dropped) == len(reqs)
    for r in res.requests:
        assert r.generated == r.output_len == len(r.token_times)
        assert all(np.diff(r.token_times) > 0) and r.first_token_time >= r.arrival
    assert res.timeline[:, 2].max() <= 8192


@pytest.mark.parametrize("mode", ["recompute", "swap"])
def test_memory_pressure_preempts_and_still_finishes(mode):
    reqs = generate(WorkloadSpec(n_requests=80, rate=100, prompt_median=300, output_median=300,
                                 max_output=600, seed=1))
    res = simulate(reqs, make_scheduler("fcfs", PagedKVCache(3000), max_batch=32, preempt_mode=mode), CM)
    assert res.preemptions > 0
    assert all(r.generated == r.output_len for r in res.requests)


def test_oversized_request_is_dropped_not_deadlocked(make_req):
    reqs = [make_req(0, prompt=5000, out=2), make_req(1, prompt=50, out=2)]
    res = simulate(reqs, make_scheduler("fcfs", PagedKVCache(1024)), CM)
    assert [r.rid for r in res.dropped] == [0] and [r.rid for r in res.requests] == [1]


def test_kv_freed_at_end():
    cache = PagedKVCache(8192)
    simulate(generate(WorkloadSpec(n_requests=50, rate=20, prefix_share_rate=0.7, seed=2)),
             make_scheduler("fcfs", cache), CM)
    assert cache.tables == {} and cache.used_tokens() == 0
    assert len(cache.free_list) + len(cache.evictable) == cache.num_blocks


def test_metrics_slo_and_goodput(make_req):
    res = simulate([make_req(0, out=4), make_req(1, arrival=0.5, out=4)],
                   make_scheduler("fcfs", PagedKVCache(4096)), CM)
    m = summarize(res, SLO(ttft=10, tpot=10))
    assert m["slo_attainment"] == 1.0 and m["completed"] == 2
    assert summarize(res, SLO(ttft=0.0, tpot=10))["goodput_req_s"] == 0.0
