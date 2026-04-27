import numpy as np
def estimate_params(P):
    """
    Decompose a 3×4 camera matrix into intrinsics K, rotation R, and translation t
    using SVD (for camera center) and RQ decomposition (for K and R).

    Args:
        P: 3×4 camera projection matrix

    Returns:
        K: 3×3 upper-triangular intrinsic matrix
        R: 3×3 rotation matrix
        t: 3×1 translation vector
    """
    _, _, Vt = np.linalg.svd(P)
    c_h = Vt[-1, :]
    c = c_h[:3] / c_h[3]

    M = P[:, :3]
    M_flip = M[::-1, ::-1]
    Q, R_qr = np.linalg.qr(M_flip.T)
    K = R_qr.T[::-1, ::-1]
    R = Q.T[::-1, ::-1]

    D = np.diag(np.sign(np.diag(K)))
    K = K @ D
    R = D @ R

    if np.linalg.det(R) < 0:
        K = -K
        R = -R

    t = (-R @ c).reshape(3, 1)

    return K, R, t
