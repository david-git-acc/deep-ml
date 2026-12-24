import numpy as np
from itertools import combinations_with_replacement

def polynomial_features(X, degree):
    n_samples, n_features = X.shape
    X = np.asarray(X, dtype=float)
    
    # Start with the degree-0 bias term (a column of 1s)
    features = [np.ones((n_samples, 1), dtype=float)]
    
    for d in range(1, degree + 1):
        # Generate column index combinations once, shape: (n_combos, d)
        combos = np.array(
            list(combinations_with_replacement(range(n_features), d)),
            dtype=int
        )
        # Fancy-index all rows at once -> shape: (n_samples, n_combos, d)
        # Multiply along the last axis -> shape: (n_samples, n_combos)
        features.append(X[:, combos].prod(axis=2))
    
    # Combine all degrees horizontally and sort each row in C-speed
    result = np.hstack(features)
    return np.sort(result, axis=1)
