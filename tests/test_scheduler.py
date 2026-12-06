from servesim.kvcache import ContiguousKVCache, PagedKVCache
from servesim.scheduler import make_scheduler


def test_fcfs_prefill_step_then_decode_step(make_req):
    s = make_scheduler("fcfs", PagedKVCache(4096))
    s.add(make_req(0, prompt=50, out=3))
    plan = s.schedule(0.0)
    assert [(it.n_tokens, it.ctx_before) for it in plan.items] == [(50, 0)]
    r = plan.items[0].req
    r.prefilled, r.generated = 50, 1
    plan = s.schedule(0.1)
    assert [(it.n_tokens, it.ctx_before) for it in plan.items] == [(1, 50)]


def test_fcfs_respects_max_batch(make_req):
    s = make_scheduler("fcfs", PagedKVCache(1 << 16), max_batch=3)
    for i in range(10):
        s.add(make_req(i, prompt=10))
    assert len(s.schedule(0.0).items) == 3


def test_static_pads_and_holds_batch(make_req):
    s = make_scheduler("static", ContiguousKVCache(1 << 16), max_batch=4)
    for rid, p in enumerate([10, 40]):
        s.add(make_req(rid, prompt=p, out=3))
    plan = s.schedule(0.0)
    assert [it.work for it in plan.items] == [40, 40]      # padded to longest prompt
