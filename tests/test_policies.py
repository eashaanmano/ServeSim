import numpy as np
import pytest

from servesim.costmodel import LinearCostModel
from servesim.engine import simulate
from servesim.kvcache import ContiguousKVCache, PagedKVCache
from servesim.scheduler import make_scheduler
from servesim.traces import WorkloadSpec, generate

from conftest import COEF

CM = LinearCostModel(COEF)
ALL = ["static", "fcfs", "chunked", "sjf", "prefix", "sjf+chunked", "prefix+chunked"]


@pytest.mark.parametrize("policy", ALL)
@pytest.mark.parametrize("kv", ["paged", "contiguous"])
def test_every_policy_completes_with_exact_token_count(policy, kv):
    reqs = generate(WorkloadSpec(n_requests=120, rate=50, prefix_share_rate=0.5, max_output=300, seed=3))
    cache = PagedKVCache(8192) if kv == "paged" else ContiguousKVCache(8192, max_new_tokens=300)
    res = simulate(reqs, make_scheduler(policy, cache, max_batch=16), CM)
    assert len(res.requests) + len(res.dropped) == len(reqs)
    for r in res.requests:
        assert r.generated == r.output_len == len(r.token_times)
        assert all(np.diff(r.token_times) > 0)


def test_sjf_admits_shortest_predicted_first(make_req):
    s = make_scheduler("sjf", PagedKVCache(1 << 16), max_batch=1)
    for rid, pred in enumerate([500, 5, 50]):
        s.add(make_req(rid, prompt=10, out=10, predicted_output_len=pred))
    assert s.schedule(0.0).items[0].req.rid == 1


def test_prefix_order_prefers_cached_prefix(make_req):
    kv = PagedKVCache(1 << 14)
    warm = make_req(0, prompt=64, prefix_id=5, prefix_len=64)
    kv.admit(warm); kv.grow(warm, 64); kv.mark_computed(warm, 64); kv.free(warm)
    s = make_scheduler("prefix", kv, max_batch=1)
    s.add(make_req(1, arrival=0.0, prompt=80))                               # older, no prefix
    s.add(make_req(2, arrival=1.0, prompt=80, prefix_id=5, prefix_len=64))   # newer, cached prefix
    assert s.schedule(1.0).items[0].req.rid == 2
