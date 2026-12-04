import numpy as np

def feature_scaling(data: np.ndarray) -> (np.ndarray, np.ndarray):
    # Your code here

    mins = data.min(axis = 0).reshape(1, -1) # (1, d)
    maxs = data.max(axis = 0).reshape(1, -1)

    means = data.mean(axis = 0).reshape(1, -1)
    stds = data.std(axis = 0, ddof = 0).reshape(1, -1)

    standardised_data = ((data - means) / stds).round(4)
    normalised_data = ((data - mins) / (maxs - mins)).round(4)

    return standardised_data, normalised_data