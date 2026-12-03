import numpy as np

def pca(data: np.ndarray, k: int) -> np.ndarray:
    """
    Perform PCA and return the top k principal components.
    
    Args:
        data: Input array of shape (n_samples, n_features)
        k: Number of principal components to return
    
    Returns:
        Principal components of shape (n_features, k), rounded to 4 decimals.
        Each eigenvector's sign is fixed so its first non-zero element is positive.
    """
    
    thresh = 1e-10

    n, d = data.shape
    means = data.mean(axis = 0).reshape(1, d) # (1, d)
    var = data.var(axis = 0).reshape(1, d) # (1, d)

    X = (data - means) / np.sqrt(var + thresh)
    covX = X.T @ X / (n-1) # (d, d)
    eigenvalues, eigenvectors = np.linalg.eigh(covX)
    # eigenvalues = (d, ) and eigenvectors = (d, d)

    eigen_magcheck = (np.abs(eigenvectors) > thresh).argmax(axis = 0) # (d, )
    cols = np.arange(d)
    leq0 = eigenvectors[eigen_magcheck, cols] < 0
    eigenvectors[:, leq0] *= -1
    
    sorted_eigenvalue_indices = np.argsort(eigenvalues)[::-1]
    sorted_eigenvalues = eigenvalues[sorted_eigenvalue_indices]
    sorted_eigenvectors = eigenvectors[:, sorted_eigenvalue_indices]

    return np.round( sorted_eigenvectors[:, :k], 4)









