import numpy as np

def get_depth(dispM, K1, K2, R1, R2, t1, t2):
    """
    Convert a disparity map to a metric depth map using depth = (b * f) / disparity.

    Args:
        dispM:      H×W disparity map
        K1, K2:     3×3 intrinsic matrices
        R1, R2:     3×3 rotation matrices
        t1, t2:     3-vectors of translations

    Returns:
        depthM: H×W depth map in the same units as the baseline
    """
    depthM = np.zeros_like(dispM, dtype=float)

    c1 = -R1.T @ t1
    c2 = -R2.T @ t2
    b = np.linalg.norm(c1 - c2)
    f = K1[0, 0]

    valid = dispM > 0
    depthM[valid] = b * f / dispM[valid]

    return depthM
