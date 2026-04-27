import numpy as np
from scipy.ndimage import uniform_filter


def get_disparity(im1, im2, maxDisp, windowSize):
    """
    Compute a disparity map from a rectified stereo pair using SSD block matching.

    Args:
        im1:        left rectified image (H×W grayscale)
        im2:        right rectified image (H×W grayscale)
        maxDisp:    maximum horizontal disparity to search
        windowSize: side length of the SSD matching window

    Returns:
        dispM: H×W disparity map (float)
    """
    dispM = np.zeros_like(im1, dtype=float)

    im1 = im1.astype(float)
    im2 = im2.astype(float)
    h, w = im1.shape[:2]

    best_ssd = np.full((h, w), np.inf)

    for d in range(maxDisp + 1):
        diff_sq = np.zeros((h, w))
        if d == 0:
            diff_sq = (im1 - im2) ** 2
        else:
            diff_sq[:, d:] = (im1[:, d:] - im2[:, :w - d]) ** 2

        ssd = uniform_filter(diff_sq, size=windowSize, mode='constant') * windowSize ** 2

        mask = ssd < best_ssd
        if d > 0:
            mask[:, :d] = False
        best_ssd[mask] = ssd[mask]
        dispM[mask] = d

    return dispM
