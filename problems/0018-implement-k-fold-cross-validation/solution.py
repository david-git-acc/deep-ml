import numpy as np
from typing import List, Tuple

def k_fold_cross_validation(n_samples: int, k: int = 5, shuffle: bool = True) -> List[Tuple[List[int], List[int]]]:
    n_per_fold = n_samples // k
    left_over = n_samples % k
    
    all_indices = np.arange(0, n_samples)
    if shuffle:
        np.random.shuffle(all_indices)

    # Keep your exact (k, n_per_fold + 1) NaN-padded matrix, filled with contiguous slices
    total_indices = np.full((k, n_per_fold + 1), np.nan)
    start = 0
    for i in range(k):
        fold_size = n_per_fold + (1 if i < left_over else 0)
        total_indices[i, :fold_size] = all_indices[start : start + fold_size]
        start += fold_size

    all_finished_indices = []
    for i in range(k):
        train_indices = np.vstack((total_indices[:i, :], total_indices[i+1:, :])).ravel()
        test_indices = total_indices[i, :].ravel()

        train_indices_list = list(train_indices[~np.isnan(train_indices)].astype(int))
        test_indices_list = list(test_indices[~np.isnan(test_indices)].astype(int))
        
        all_finished_indices.append((train_indices_list, test_indices_list))
    
    return all_finished_indices