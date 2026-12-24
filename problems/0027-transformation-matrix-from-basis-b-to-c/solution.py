import numpy as np

def transform_basis(B: list[list[int]], C: list[list[int]]) -> list[list[float]]:
    
    B = np.asarray(B)
    C = np.asarray(C)

    P = np.linalg.inv(C) @ B

    return P.round(decimals = 4).tolist()