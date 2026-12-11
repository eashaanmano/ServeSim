import numpy as np

from servesim.backends import MeasuredExecutor, NumpyTransformer, TinyConfig
from servesim.plan import StepItem, StepPlan


def _model():
    return NumpyTransformer(TinyConfig(d_model=64, n_layers=1, n_heads=2, vocab=128))


def test_numpy_backend_runs_mixed_batch(make_req):
    m = _model()
    a, b = make_req(0, prompt=20), make_req(1, prompt=8)
    logits = m.forward(StepPlan([StepItem(a, 20, 0), StepItem(b, 3, 5)]))
    assert logits.shape == (2, 128) and np.isfinite(logits).all()
    assert m.caches[0].n == 20 and m.caches[1].n == 8


def test_measured_executor_returns_positive_time_and_releases(make_req):
    m = _model()
    ex = MeasuredExecutor(m)
    r = make_req(0, prompt=16)
    assert ex(StepPlan([StepItem(r, 16, 0)])) > 0
    ex.release(0)
    assert 0 not in m.caches
