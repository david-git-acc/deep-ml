import numpy as np
from itertools import combinations_with_replacement

def polynomial_features(X, degree):
    
    applier = lambda x : pfeatures_row(x, degree = degree)
    applied = np.apply_along_axis(applier, 1, X)

    return applied


def pfeatures_row(x, degree):

    allcombs = []
    for d in range(degree + 1):

        combs = [np.prod(c, dtype = float) for c in combinations_with_replacement(x, d)]

        allcombs.append(combs)

    allcombs = [c for comb in allcombs for c in comb]
    allcombs.sort()

    return np.array(allcombs)
