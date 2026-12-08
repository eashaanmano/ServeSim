import pytest

from servesim.costmodel import LinearCostModel
from servesim.engine import simulate
from servesim.kvcache import PagedKVCache
from servesim.scheduler import make_scheduler
from servesim.traces import WorkloadSpec, generate, preset

from conftest import COEF

CM = LinearCostModel(COEF)


def test_chunked_never_exceeds_token_budget():
    s = make_scheduler("chunked", PagedKVCache(1 << 16), chunk_budget=256)
    for r in generate(WorkloadSpec(n_requests=30, rate=1000, prompt_median=700, seed=4)):
        s.add(r)
    for _ in range(50):
        plan = s.schedule(0.0)
        assert plan.num_tokens <= 256
        for it in plan.items:
            it.req.prefilled += it.n_tokens
            if it.req.prefilled == it.req.known_tokens:
                it.req.generated += 1


@pytest.mark.parametrize("mode", ["recompute", "swap"])
def test_chunked_under_memory_pressure_finishes(mode):
    reqs = generate(WorkloadSpec(n_requests=80, rate=100, prompt_median=300, output_median=300,
                                 max_output=600, seed=1))
    res = simulate(reqs, make_scheduler("chunked", PagedKVCache(3000), max_batch=32, preempt_mode=mode), CM)
    assert all(r.generated == r.output_len for r in res.requests)
