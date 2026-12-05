from servesim.kvcache import ContiguousKVCache, PagedKVCache


def test_prefix_blocks_are_shared_and_refcounted(make_req):
    kv = PagedKVCache(1024, block_size=16)
    a = make_req(0, prompt=100, prefix_id=7, prefix_len=64)
    b = make_req(1, prompt=100, prefix_id=7, prefix_len=64)
    assert kv.admit(a) == 0
    kv.grow(a, 100)
    assert kv.admit(b) == 0                 # not computed yet -> no hit
    kv.free(b)
    kv.mark_computed(a, 100)
    assert kv.admit(b) == 64                # 4 full prefix blocks reused
    kv.grow(b, 100)
    assert kv.reserved_tokens() == (7 + 3) * 16
    kv.free(a)
    kv.free(b)
    assert len(kv.evictable) == 4           # prefix survives for future hits


def test_evictable_prefix_blocks_are_reclaimed_under_pressure(make_req):
    kv = PagedKVCache(160, block_size=16)    # 10 blocks
    a = make_req(0, prompt=64, prefix_id=1, prefix_len=64)
    kv.admit(a); kv.grow(a, 64); kv.mark_computed(a, 64); kv.free(a)
    big = make_req(1, prompt=160)
    kv.admit(big)
    assert kv.grow(big, 160)                 # needs all 10 blocks -> evicts cached prefix
    assert kv.by_key == {}


def test_paged_fragmentation_below_one_block_per_request(make_req):
    kv = PagedKVCache(4096, block_size=16)
    for i, n in enumerate([1, 17, 33, 100]):
        r = make_req(i, prompt=n)
        kv.admit(r); kv.grow(r, n)
    assert kv.reserved_tokens() - kv.used_tokens() < 4 * 16


def test_grow_fails_cleanly_when_full(make_req):
    kv = PagedKVCache(64, block_size=16)
    r = make_req(0, prompt=60)
    kv.admit(r)
    assert kv.grow(r, 64) and not kv.grow(r, 65)


def test_contiguous_reserves_max_length(make_req):
    kv = ContiguousKVCache(4096, max_new_tokens=1000)
    r = make_req(0, prompt=100)
    kv.admit(r); kv.grow(r, 101)
    assert kv.reserved_tokens() == 1100 and kv.used_tokens() == 101
