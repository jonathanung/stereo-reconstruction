import numpy as np


def triangulate(P1, pts1, P2, pts2):
    """
    Triangulate N 2D point correspondences into 3D points via DLT.

    Args:
        P1:   3×4 projection matrix for image 1
        pts1: Nx2 array of (x, y) coordinates in image 1
        P2:   3×4 projection matrix for image 2
        pts2: Nx2 array of (x, y) coordinates in image 2

    Returns:
        pts3d: Nx3 array of triangulated 3D points
    """

    num_points = pts1.shape[0]
    pts3d = np.zeros((num_points, 3))

    for i in range(num_points):
        x1, y1 = pts1[i, 0], pts1[i, 1]
        x2, y2 = pts2[i, 0], pts2[i, 1]

        A = np.zeros((4, 4))
        A[0] = x1 * P1[2, :] - P1[0, :]
        A[1] = y1 * P1[2, :] - P1[1, :]
        A[2] = x2 * P2[2, :] - P2[0, :]
        A[3] = y2 * P2[2, :] - P2[1, :]

        _, _, Vt = np.linalg.svd(A)
        X = Vt[-1, :]
        pts3d[i] = X[:3] / X[3]

    return pts3d
