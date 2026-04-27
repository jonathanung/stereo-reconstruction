import numpy as np
from scipy.linalg import svd

def estimate_pose(x, X):
    """
    Estimate the 3×4 camera projection matrix P from 2D↔3D correspondences via DLT.

    Args:
        x: 2×N array of 2D image coordinates
        X: 3×N array of 3D world coordinates

    Returns:
        P: 3×4 camera projection matrix
    """
    N = X.shape[1]
    A = np.zeros((2 * N, 12))

    for i in range(N):
        Xi, Yi, Zi = X[0, i], X[1, i], X[2, i]
        ui, vi = x[0, i], x[1, i]
        A[2 * i] = [Xi, Yi, Zi, 1, 0, 0, 0, 0, -ui * Xi, -ui * Yi, -ui * Zi, -ui]
        A[2 * i + 1] = [0, 0, 0, 0, Xi, Yi, Zi, 1, -vi * Xi, -vi * Yi, -vi * Zi, -vi]

    _, _, Vt = svd(A)
    return Vt[-1, :].reshape(3, 4)
