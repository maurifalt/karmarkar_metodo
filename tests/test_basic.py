import numpy as np
from src.karmarkar import karmarkar

def test_basic():
    A = np.array([[1.0, -1.0, 0.0]])
    c = np.array([1.0, 2.0, 3.0])
    x = karmarkar(A, c)
    assert np.isclose(x.sum(), 1.0, atol=1e-6)
