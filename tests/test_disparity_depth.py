import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib.pyplot as plt
import cv2
from reconstruction.get_depth import get_depth
from reconstruction.get_disparity import get_disparity

im1 = cv2.imread("data/im1.png", cv2.IMREAD_GRAYSCALE)
im2 = cv2.imread("data/im2.png", cv2.IMREAD_GRAYSCALE)

rectify_params = np.load("results/rectify.npy", allow_pickle=True).tolist()
M1 = rectify_params["M1"]
M2 = rectify_params["M2"]
K1n = rectify_params["K1n"]
K2n = rectify_params["K2n"]
R1n = rectify_params["R1n"]
R2n = rectify_params["R2n"]
t1n = rectify_params["t1n"]
t2n = rectify_params["t2n"]

maxDisp = 20
windowSize = 3
dispM = get_disparity(im1, im2, maxDisp, windowSize)
depthM = get_depth(dispM, K1n, K2n, R1n, R2n, t1n, t2n)

plt.figure()
plt.imshow(dispM * (im1 > 40), cmap="gray")
plt.axis("off")
plt.title("Disparity Map")
plt.savefig("results/disparity.png", dpi=300)
plt.close()

plt.figure()
plt.imshow(depthM * (im1 > 40), cmap="gray")
plt.axis("off")
plt.title("Depth Map")
plt.savefig("results/depth.png", dpi=300)
