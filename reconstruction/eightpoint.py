import numpy as np
from numpy.linalg import svd

from .refine_F import refine_F


def eightpoint(pts1, pts2, M):
    """
    Estimate the fundamental matrix from point correspondences using the
    normalized eight-point algorithm with rank-2 enforcement and L-BFGS refinement.

    Args:
        pts1: Nx2 array of (x, y) coordinates in image 1
        pts2: Nx2 array of (x, y) coordinates in image 2
        M:    normalization scale (typically max(image width, image height))

    Returns:
        F: 3x3 fundamental matrix such that pts2.T @ F @ pts1 ≈ 0
    """
    T = np.array([[1.0 / M, 0, 0], [0, 1.0 / M, 0], [0, 0, 1]])
    pts1_n = pts1 / M
    pts2_n = pts2 / M

    N = pts1.shape[0]
    A = np.zeros((N, 9))
    for i in range(N):
        x1, y1 = pts1_n[i, 0], pts1_n[i, 1]
        x2, y2 = pts2_n[i, 0], pts2_n[i, 1]
        A[i] = [x2 * x1, x2 * y1, x2,
                y2 * x1, y2 * y1, y2,
                x1, y1, 1]

    _, _, Vt = svd(A)
    F = Vt[-1, :].reshape(3, 3)

    U, S, Vt = svd(F)
    S[2] = 0
    F = U @ np.diag(S) @ Vt

    F = refine_F(F, pts1_n, pts2_n)
    F = T.T @ F @ T

    return F
