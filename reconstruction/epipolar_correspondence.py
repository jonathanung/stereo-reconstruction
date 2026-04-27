import numpy as np
import cv2


def epipolar_correspondence(im1, im2, F, pts1):
    """
    Find corresponding points in im2 for each point in pts1 by searching along
    epipolar lines using Gaussian-weighted SSD patch matching.

    Args:
        im1:  H×W(×3) image 1
        im2:  H×W(×3) image 2
        F:    3×3 fundamental matrix mapping points in im1 to lines in im2
        pts1: Nx2 array of (x, y) query points in im1

    Returns:
        pts2: Nx2 array of matched (x, y) points in im2
    """
    pts2 = np.zeros_like(pts1)

    if len(im1.shape) == 3:
        gray1 = cv2.cvtColor(im1, cv2.COLOR_BGR2GRAY).astype(float)
        gray2 = cv2.cvtColor(im2, cv2.COLOR_BGR2GRAY).astype(float)
    else:
        gray1 = im1.astype(float)
        gray2 = im2.astype(float)

    h, w = gray2.shape
    win = 5

    gauss = cv2.getGaussianKernel(2 * win + 1, win / 2)
    window = gauss @ gauss.T

    for i in range(pts1.shape[0]):
        x1 = int(round(pts1[i, 0]))
        y1 = int(round(pts1[i, 1]))

        if y1 - win < 0 or y1 + win >= h or x1 - win < 0 or x1 + win >= w:
            pts2[i] = pts1[i]
            continue

        patch1 = gray1[y1 - win:y1 + win + 1, x1 - win:x1 + win + 1]

        p1_h = np.array([pts1[i, 0], pts1[i, 1], 1.0])
        l = F @ p1_h

        best_dist = np.inf
        best_x2, best_y2 = x1, y1

        if abs(l[1]) >= abs(l[0]):
            for x2 in range(win, w - win):
                y2 = int(round(-(l[0] * x2 + l[2]) / l[1]))
                if y2 - win < 0 or y2 + win >= h:
                    continue
                patch2 = gray2[y2 - win:y2 + win + 1, x2 - win:x2 + win + 1]
                if patch2.shape != patch1.shape:
                    continue
                dist = np.sum(window * (patch1 - patch2) ** 2)
                if dist < best_dist:
                    best_dist = dist
                    best_x2 = x2
                    best_y2 = y2
        else:
            for y2 in range(win, h - win):
                x2 = int(round(-(l[1] * y2 + l[2]) / l[0]))
                if x2 - win < 0 or x2 + win >= w:
                    continue
                patch2 = gray2[y2 - win:y2 + win + 1, x2 - win:x2 + win + 1]
                if patch2.shape != patch1.shape:
                    continue
                dist = np.sum(window * (patch1 - patch2) ** 2)
                if dist < best_dist:
                    best_dist = dist
                    best_x2 = x2
                    best_y2 = y2

        pts2[i] = [best_x2, best_y2]

    return pts2
