import numpy as np
def solve_jacobi(A: np.ndarray, b: np.ndarray, n: int) -> list:
    x = np.zeros(A.shape[0])

    diag = np.diag(A)
    A1 = A - np.diagflat(diag)

    for _ in range(n):
        x = (b - A1 @ x) / diag

    return np.round(x, 4).tolist()