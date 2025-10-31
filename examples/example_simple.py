import numpy as np
from src.karmarkar import karmarkar

A = np.array([[1.0, -1.0, 0.0]])
c = np.array([1.0, 2.0, 3.0])

x = karmarkar(A, c, max_iter=200, alpha=0.3, verbose=True)
print('Solução final:', x)
print('Objetivo final:', c.dot(x))
