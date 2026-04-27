import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib.pyplot as plt
import cv2
from reconstruction.eightpoint import eightpoint
from reconstruction.epipolar_correspondence import epipolar_correspondence
from reconstruction.essential_matrix import essential_matrix
from reconstruction.camera2 import camera2
from reconstruction.triangulate import triangulate
from reconstruction.visualize_F import visualize_F
from reconstruction.visualize_correspondence import visualize_correspondence

img1 = cv2.imread("data/im1.png")
img2 = cv2.imread("data/im2.png")
pts = np.load("data/someCorresp.npy", allow_pickle=True).tolist()
pts1 = pts["pts1"]
pts2 = pts["pts2"]
M = pts["M"]

F = eightpoint(np.array(pts1), np.array(pts2), M)
print("Fundamental Matrix:\n", F)

try:
    visualize_F(img1, img2, F)
except KeyboardInterrupt:
    plt.close("all")

try:
    visualize_correspondence(img1, img2, F)
except KeyboardInterrupt:
    plt.close("all")

K = np.load("data/intrinsics.npy", allow_pickle=True).tolist()
K1 = K["K1"]
K2 = K["K2"]
E = essential_matrix(F, K1, K2)
print("Essential Matrix:\n", E)

given_pts = np.load("data/templeCoords.npy", allow_pickle=True).tolist()
pts1 = given_pts["pts1"]
pts2 = epipolar_correspondence(img1, img2, F, pts1)

R1, t1 = np.eye(3), np.zeros((3))
R2, t2 = np.eye(3), np.zeros((3))
best_pts3d = np.zeros((pts1.shape[0], 3))

M2s = camera2(E)

P1 = K1 @ np.hstack([R1, t1.reshape(3, 1)])
best_count = -1
best_P2 = None

for i in range(4):
    M2_cand = M2s[:, :, i]
    P2_cand = K2 @ M2_cand

    pts3d_cand = triangulate(P1, pts1, P2_cand, pts2)

    R2_cand = M2_cand[:, :3]
    t2_cand = M2_cand[:, 3]
    pts3d_cam2 = (R2_cand @ pts3d_cand.T).T + t2_cand

    count = np.sum((pts3d_cand[:, 2] > 0) & (pts3d_cam2[:, 2] > 0))

    if count > best_count:
        best_count = count
        best_pts3d = pts3d_cand
        R2 = R2_cand
        t2 = t2_cand
        best_P2 = P2_cand

pts3d_h = np.hstack([best_pts3d, np.ones((best_pts3d.shape[0], 1))])
proj1 = (P1 @ pts3d_h.T).T
proj1 = proj1[:, :2] / proj1[:, 2:3]
proj2 = (best_P2 @ pts3d_h.T).T
proj2 = proj2[:, :2] / proj2[:, 2:3]

err = np.mean(np.sqrt(np.sum((proj1 - pts1) ** 2, axis=1)) +
              np.sqrt(np.sum((proj2 - pts2) ** 2, axis=1)))
print(f"Best P2:\n{best_P2}")
print(f"Reprojection error: {err:.4f}")

fig = plt.figure()
ax = fig.add_subplot(111, projection="3d")
ax.scatter(best_pts3d[:, 0], best_pts3d[:, 1], best_pts3d[:, 2])

x_limits, y_limits, z_limits = ax.get_xlim3d(), ax.get_ylim3d(), ax.get_zlim3d()
x_range = abs(x_limits[1] - x_limits[0])
x_middle = np.mean(x_limits)
y_range = abs(y_limits[1] - y_limits[0])
y_middle = np.mean(y_limits)
z_range = abs(z_limits[1] - z_limits[0])
z_middle = np.mean(z_limits)

plot_radius = 0.5 * max([x_range, y_range, z_range])
ax.set_xlim3d([x_middle - plot_radius, x_middle + plot_radius])
ax.set_ylim3d([y_middle - plot_radius, y_middle + plot_radius])
ax.set_zlim3d([z_middle - plot_radius, z_middle + plot_radius])

ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_zlabel("Z")

np.save("results/extrinsics", {"R1": R1, "t1": t1, "R2": R2, "t2": t2})

plt.savefig("results/triangulation.png", dpi=300)
plt.show()
plt.close("all")
