import numpy as np

from servesim.traces import WorkloadSpec, generate, preset


def test_poisson_rate_and_lengths():
    reqs = generate(WorkloadSpec(n_requests=4000, rate=5.0, prompt_median=200, seed=0))
    gaps = np.diff([r.arrival for r in reqs])
    assert abs(1 / gaps.mean() - 5.0) < 0.4
    assert abs(np.median([r.prompt_len for r in reqs]) - 200) < 15


def test_bursty_keeps_rate_but_clusters():
    reqs = generate(preset("bursty", rate=4.0, n=4000, seed=0))
    gaps = np.diff([r.arrival for r in reqs])
    assert abs(1 / gaps.mean() - 4.0) < 0.6
    assert gaps.std() / gaps.mean() > 2.0          # Poisson would be ~1


def test_prefix_share_rate():
    reqs = generate(preset("shared_prefix", rate=1.0, n=2000, seed=0))
    assert abs(np.mean([r.prefix_id is not None for r in reqs]) - 0.9) < 0.03
    assert all(r.prompt_len >= r.prefix_len for r in reqs)


def test_deterministic_given_seed():
    a = generate(WorkloadSpec(seed=7))
    b = generate(WorkloadSpec(seed=7))
    assert [(r.arrival, r.prompt_len, r.output_len) for r in a] == [(r.arrival, r.prompt_len, r.output_len) for r in b]
