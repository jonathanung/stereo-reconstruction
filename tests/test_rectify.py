import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np
import matplotlib.pyplot as plt
from reconstruction.rectify_pair import rectify_pair
from reconstruction.warp_stereo import warp_stereo, p2t

im1 = cv2.imread("data/im1.png", cv2.IMREAD_GRAYSCALE)
im2 = cv2.imread("data/im2.png", cv2.IMREAD_GRAYSCALE)

K = np.load("data/intrinsics.npy", allow_pickle=True).tolist()
K1, K2 = K["K1"], K["K2"]
P = np.load("results/extrinsics.npy", allow_pickle=True).tolist()
R1, R2 = P["R1"], P["R2"]
t1, t2 = P["t1"], P["t2"]
M1, M2, K1n, K2n, R1n, R2n, t1n, t2n = rectify_pair(K1, K2, R1, R2, t1, t2)

rectIL, rectIR, bbL, bbR = warp_stereo(im1, im2, M1, M2)

np.save(
    "results/rectify",
    {
        "M1": M1,
        "M2": M2,
        "K1n": K1n,
        "K2n": K2n,
        "R1n": R1n,
        "R2n": R2n,
        "t1n": t1n,
        "t2n": t2n,
    },
)

rectified_images = np.hstack((rectIL, rectIR))
plt.imshow(rectified_images, cmap="gray")
plt.title("Rectified Stereo Images")
plt.savefig("results/rectified.png", dpi=300)
plt.show()

pts = np.load("data/someCorresp.npy", allow_pickle=True).tolist()
pts1, pts2 = pts["pts1"], pts["pts2"]

gtL = pts1[::20].T
gtR = pts2[::20].T
mlx = p2t(M1, gtL)
mrx = p2t(M2, gtR)
mrx[0, :] += rectIL.shape[1]

plt.imshow(rectified_images, cmap="gray")
plt.plot(mlx[0, :] - bbL[0], mlx[1, :] - bbL[1], "r*", markersize=10)
plt.plot(mrx[0, :] - bbR[0], mrx[1, :] - bbR[1], "b*", markersize=10)
for i in range(mlx.shape[1]):
    plt.plot(
        [0, rectified_images.shape[1] - 1],
        [mlx[1, i] - bbL[1], mrx[1, i] - bbR[1]],
        "g",
    )
plt.title("Rectified Stereo Images with Ground Truth Points")
plt.savefig("results/rectified_points.png", dpi=300)
plt.show()
