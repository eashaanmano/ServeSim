import numpy as np
import pytest

from servesim.request import Request


@pytest.fixture
def make_req():
    def _req(rid=0, arrival=0.0, prompt=100, out=10, **kw):
        return Request(rid, arrival, prompt, out, **kw)
    return _req


COEF = np.array([0.002, 0.0, 2e-4, 1e-4, 3e-7, 5e-6])   # a known cost model for tests
