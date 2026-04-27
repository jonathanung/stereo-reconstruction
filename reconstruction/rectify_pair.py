import numpy as np


def rectify_pair(K1, K2, R1, R2, t1, t2):
    """
    Compute rectification homographies so that the epipolar lines of both cameras
    become horizontal (co-planar scanlines).

    Args:
        K1, K2: 3×3 intrinsic matrices
        R1, R2: 3×3 rotation matrices
        t1, t2: 3-vectors of translations

    Returns:
        M1, M2:             3×3 rectification homographies for left and right images
        K1n, K2n:           updated intrinsics (both set to K1)
        R1n, R2n:           shared rectified rotation matrix
        t1n, t2n:           updated translation vectors
    """
    c1 = -R1.T @ t1
    c2 = -R2.T @ t2

    r1 = (c1 - c2) / np.linalg.norm(c1 - c2)
    r2 = np.cross(R1[2, :], r1)
    r2 = r2 / np.linalg.norm(r2)
    r3 = np.cross(r2, r1)
    r3 = r3 / np.linalg.norm(r3)
    Rn = np.vstack([r1, r2, r3])

    Kn = K1

    t1n = -Rn @ c1
    t2n = -Rn @ c2

    M1 = (Kn @ Rn) @ np.linalg.inv(K1 @ R1)
    M2 = (Kn @ Rn) @ np.linalg.inv(K2 @ R2)

    K1n = Kn
    K2n = Kn
    R1n = Rn
    R2n = Rn

    return M1, M2, K1n, K2n, R1n, R2n, t1n, t2n
