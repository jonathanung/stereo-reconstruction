def essential_matrix(F, K1, K2):
    """
    Compute the essential matrix from the fundamental matrix and camera intrinsics.

    Args:
        F:  3×3 fundamental matrix
        K1: 3×3 intrinsic matrix for camera 1
        K2: 3×3 intrinsic matrix for camera 2

    Returns:
        E: 3×3 essential matrix
    """
    return K2.T @ F @ K1
