import numpy as np

def k_means_clustering(points: list[tuple[float, ...]], k: int, initial_centroids: list[tuple[float, ...]], max_iterations: int) -> list[tuple[float, ...]]:

    points = np.array([list(p) for p in points])
    initial_centroids = np.array([list(p) for p in initial_centroids])

    n_points = len(points)
    n_centroids = len(initial_centroids)
    d = len(points[0])

    for i in range(max_iterations):

        compare_points = np.repeat( points[np.newaxis, :, :], n_centroids, axis = 0) # (n_centroids, n_points, d)
        
        compare_centroids = np.repeat( initial_centroids[np.newaxis, :, :], n_points, axis = 0) # (n_points, n_centroids, d)

        compare_centroids = compare_centroids.transpose(1, 0, 2) # (n_centroids, n_points, d)

        dists = ((compare_points - compare_centroids)**2).sum(axis = 2) # (n_centroids, n_points) , this is euclidean distance

        bestdists = np.argmin(dists, axis = 0 ) # (n_points, )
        centroid_counts = np.bincount(bestdists) # (n_centroids, )

        corresponding_centroids = np.eye(n_centroids)[bestdists] # (n_points, n_centroids)

        centroid_sums = corresponding_centroids.T @ points # (n_centroids, d)
        
        new_centroids = centroid_sums / centroid_counts[:, None]
        initial_centroids = new_centroids # Explicit assignment for clarity

    return [tuple(x) for x in list(initial_centroids)]





