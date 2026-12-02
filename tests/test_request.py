from servesim.request import Request, State


def test_fresh_request_must_prefill_whole_prompt():
    r = Request(0, 0.0, prompt_len=100, output_len=5)
    assert r.to_feed == 100 and r.in_prefill and r.state == State.WAITING


def test_decode_feeds_one_token():
    r = Request(0, 0.0, 100, 5)
    r.prefilled, r.generated = 100, 1          # prefill done, first token emitted
    assert r.to_feed == 1 and not r.in_prefill


def test_recompute_refeeds_prompt_plus_generated():
    r = Request(0, 0.0, 100, 50)
    r.prefilled, r.generated = 130, 31
    r.reset_for_recompute()
    assert r.to_feed == 131 and r.preemptions == 1 and r.state == State.WAITING


def test_clone_fresh_resets_state():
    r = Request(3, 1.5, 10, 4, prefix_id=2, prefix_len=8, predicted_output_len=6.0)
    r.generated, r.prefilled = 2, 11
    c = r.clone_fresh()
    assert (c.rid, c.arrival, c.prefix_id, c.predicted_output_len) == (3, 1.5, 2, 6.0)
    assert c.generated == 0 and c.prefilled == 0
