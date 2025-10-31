import numpy as np

def _proj_nullspace(A, regularize=1e-10):
    m, n = A.shape
    if m == 0:
        return np.eye(n)
    At = A
    B = At @ At.T + regularize * np.eye(m)
    Binv = np.linalg.pinv(B)
    return np.eye(n) - At.T @ Binv @ At

def karmarkar(A, c, x0=None, max_iter=200, tol=1e-8, alpha=0.4, verbose=False):
    A = np.atleast_2d(A).astype(float)
    c = np.asarray(c, dtype=float)
    m, n = A.shape
    e = np.ones(n)
    P = _proj_nullspace(A)

    if x0 is None:
        x = np.ones(n) / n
        r = A @ x
        if np.linalg.norm(r) > 1e-12:
            z = A.T @ np.linalg.pinv(A @ A.T) @ r
            x -= z
        x = np.maximum(x, 1e-6)
        x /= x.sum()
    else:
        x = np.asarray(x0, dtype=float)
        x = np.maximum(x, 1e-12)
        x /= x.sum()

    for k in range(max_iter):
        D = np.diag(x)
        grad_proj = P @ (D @ c)
        gnorm = np.linalg.norm(grad_proj)
        if verbose:
            print(f"iter {k:3d}: obj={c.dot(x):.6e}, ||grad_proj||={gnorm:.3e}")
        if gnorm < tol:
            break
        y = -grad_proj
        delta = D @ y
        x_new = x + alpha * delta
        x_new = np.maximum(x_new, 1e-12)
        x_new /= x_new.sum()
        res = A @ x_new
        if np.linalg.norm(res) > 1e-12:
            z = A.T @ np.linalg.pinv(A @ A.T) @ res
            x_new -= z
            x_new = np.maximum(x_new, 1e-12)
            x_new /= x_new.sum()
        x = x_new
    return x

if __name__ == "__main__":
    A = np.array([[1, -1, 0]])
    c = np.array([1.0, 2.0, 3.0])
    x = karmarkar(A, c, verbose=True)
    print("\nSolução:", x)
    print("Objetivo:", c.dot(x))
