import numpy as np

from servesim.costmodel import LinearCostModel, RooflineCostModel
from servesim.plan import FEATURES, StepItem, StepPlan, features
from servesim.request import Request

from conftest import COEF


def test_linear_fit_recovers_known_coefficients():
    rng = np.random.default_rng(0)
    X = np.column_stack([np.ones(60), rng.integers(1, 32, 60), rng.integers(0, 2000, 60),
                         rng.integers(0, 32, 60), rng.integers(0, 10**6, 60), rng.integers(0, 10**5, 60)])
    y = X @ COEF
    m = LinearCostModel.fit(X, y)
    assert np.allclose(m.predict_features(X), y, rtol=1e-6)


def test_features_and_roofline_monotone():
    small = StepPlan([StepItem(Request(0, 0, 1, 1), 1, 100)])
    big = StepPlan([StepItem(Request(i, 0, 1, 1), 1, 100) for i in range(64)])
    assert features(big)[FEATURES.index("decode_tokens")] == 64
    rl = RooflineCostModel()
    assert rl(big) > rl(small)
    assert rl(big) < 64 * rl(small)        # batching amortises the weight read


def test_json_roundtrip(tmp_path):
    m = LinearCostModel(COEF.copy(), swap_seconds_per_token=1e-6)
    m.to_json(tmp_path / "cm.json")
    m2 = LinearCostModel.from_json(tmp_path / "cm.json")
    assert np.allclose(m.coef, m2.coef) and m2.swap_seconds_per_token == 1e-6
