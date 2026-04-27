import numpy as np
import matplotlib.pyplot as plt
import cv2
import os
from matplotlib.colors import LinearSegmentedColormap

os.makedirs('results', exist_ok=True)

cameras = []
with open('data/templeR_par.txt', 'r') as f:
    for line in f:
        parts = line.strip().split()
        if len(parts) < 22:
            continue
        name = parts[0]
        vals = [float(v) for v in parts[1:]]
        K = np.array(vals[0:9]).reshape(3, 3)
        R = np.array(vals[9:18]).reshape(3, 3)
        t = np.array(vals[18:21])
        P = K @ np.hstack([R, t.reshape(3, 1)])
        cameras.append({'name': name, 'K': K, 'R': R, 't': t, 'P': P})

images = {}
for cam in cameras:
    images[cam['name']] = cv2.imread('data/' + cam['name'])

ref_name = cameras[0]['name']
I0 = images[ref_name]
I0_float = I0.astype(float)
P0 = cameras[0]['P']
h, w = I0.shape[:2]

bbox_min = np.array([-0.023121, -0.038009, -0.091940])
bbox_max = np.array([0.078626, 0.121636, -0.017395])

corners = np.array([
    [bbox_min[0], bbox_min[1], bbox_min[2]],
    [bbox_min[0], bbox_min[1], bbox_max[2]],
    [bbox_min[0], bbox_max[1], bbox_min[2]],
    [bbox_min[0], bbox_max[1], bbox_max[2]],
    [bbox_max[0], bbox_min[1], bbox_min[2]],
    [bbox_max[0], bbox_min[1], bbox_max[2]],
    [bbox_max[0], bbox_max[1], bbox_min[2]],
    [bbox_max[0], bbox_max[1], bbox_max[2]],
])
corners_h = np.hstack([corners, np.ones((8, 1))])

fig, axes = plt.subplots(1, len(cameras), figsize=(20, 4))
for idx, cam in enumerate(cameras):
    proj = (cam['P'] @ corners_h.T).T
    proj_2d = proj[:, :2] / proj[:, 2:3]
    axes[idx].imshow(images[cam['name']][..., ::-1])
    axes[idx].plot(proj_2d[:, 0], proj_2d[:, 1], '.', color='#40E0D0', markersize=10)
    axes[idx].set_title(cam['name'].replace('.png', ''))
    axes[idx].axis('off')
plt.tight_layout()
plt.savefig('results/corners_projected.png', dpi=300)
plt.close()

proj0 = (P0 @ corners_h.T).T
depths = proj0[:, 2]
min_depth = np.min(depths)
max_depth = np.max(depths)

num_depths = 128
depth_step = (max_depth - min_depth) / num_depths

P0_33_inv = np.linalg.inv(P0[:, :3])
p0_4 = P0[:, 3]

gray0 = cv2.cvtColor(I0, cv2.COLOR_BGR2GRAY)
fg_mask = gray0 > 20

yy, xx = np.mgrid[0:h, 0:w]
xx_flat = xx.flatten().astype(float)
yy_flat = yy.flatten().astype(float)

other_cams = [cameras[i] for i in range(1, len(cameras))]
other_imgs = [images[cam['name']].astype(float) for cam in other_cams]

S = 5
kernel = np.ones((S, S))
n_total = S * S * 3

sum_a = np.zeros((h, w))
sum_a2 = np.zeros((h, w))
for c in range(3):
    a_c = I0_float[:, :, c]
    sum_a += cv2.filter2D(a_c, -1, kernel, borderType=cv2.BORDER_CONSTANT)
    sum_a2 += cv2.filter2D(a_c ** 2, -1, kernel, borderType=cv2.BORDER_CONSTANT)

best_scores = -np.ones((h, w))
depthM = np.zeros((h, w))

print(f"Depth range: [{min_depth:.6f}, {max_depth:.6f}], step: {depth_step:.6f}")

for di in range(num_depths):
    d = min_depth + di * depth_step
    if di % 10 == 0:
        print(f"  Depth step {di}/{num_depths}")

    rhs = np.vstack([
        d * xx_flat - p0_4[0],
        d * yy_flat - p0_4[1],
        d * np.ones_like(xx_flat) - p0_4[2]
    ])
    xyz = P0_33_inv @ rhs
    xyz_h = np.vstack([xyz, np.ones((1, xyz.shape[1]))])

    ncc_sum = np.zeros((h, w))
    ncc_count = np.zeros((h, w))

    for oi in range(len(other_cams)):
        P_other = other_cams[oi]['P']
        I_other = other_imgs[oi]
        h_o, w_o = I_other.shape[:2]

        proj = P_other @ xyz_h
        px = (proj[0, :] / proj[2, :]).reshape(h, w).astype(np.float32)
        py = (proj[1, :] / proj[2, :]).reshape(h, w).astype(np.float32)
        px = np.nan_to_num(px, nan=-1.0, posinf=-1.0, neginf=-1.0)
        py = np.nan_to_num(py, nan=-1.0, posinf=-1.0, neginf=-1.0)

        warped = cv2.remap(I_other.astype(np.float32), px, py,
                           cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

        valid_map = cv2.remap(np.ones((h_o, w_o), dtype=np.float32), px, py,
                              cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        valid = valid_map > 0.5

        warped = warped.astype(float)
        sum_b = np.zeros((h, w))
        sum_b2 = np.zeros((h, w))
        sum_ab = np.zeros((h, w))
        for c in range(3):
            b_c = warped[:, :, c]
            sum_b += cv2.filter2D(b_c, -1, kernel, borderType=cv2.BORDER_CONSTANT)
            sum_b2 += cv2.filter2D(b_c ** 2, -1, kernel, borderType=cv2.BORDER_CONSTANT)
            sum_ab += cv2.filter2D(I0_float[:, :, c] * b_c, -1, kernel, borderType=cv2.BORDER_CONSTANT)

        mean_a = sum_a / n_total
        mean_b = sum_b / n_total

        numerator = sum_ab - n_total * mean_a * mean_b
        var_a = np.maximum(sum_a2 - n_total * mean_a ** 2, 0)
        var_b = np.maximum(sum_b2 - n_total * mean_b ** 2, 0)
        denom = np.sqrt(var_a) * np.sqrt(var_b)

        ncc_map = np.zeros((h, w))
        good = (denom > 1e-6) & valid & fg_mask
        ncc_map[good] = numerator[good] / denom[good]

        ncc_sum += ncc_map
        ncc_count += good.astype(float)

    avg_ncc = np.zeros((h, w))
    has_data = ncc_count > 0
    avg_ncc[has_data] = ncc_sum[has_data] / ncc_count[has_data]

    better = (avg_ncc > best_scores) & (avg_ncc > 0.5) & fg_mask
    best_scores[better] = avg_ncc[better]
    depthM[better] = d

aqua_cmap = LinearSegmentedColormap.from_list('aqua', ['#000000', '#0D4F4F', '#40E0D0', '#7FFFD4', '#FFFFFF'])

plt.figure()
plt.imshow(depthM, cmap=aqua_cmap)
plt.colorbar()
plt.title('Multi-view Stereo Depth Map')
plt.axis('off')
plt.savefig('results/mvs_depthmap.png', dpi=300)
plt.close()

with open('results/pointcloud.obj', 'w') as f:
    for y in range(h):
        for x in range(w):
            if depthM[y, x] > 0:
                d = depthM[y, x]
                rhs = np.array([d * x - p0_4[0], d * y - p0_4[1], d - p0_4[2]])
                pt3d = P0_33_inv @ rhs
                color = I0[y, x] / 255.0
                f.write(f'v {pt3d[0]:.6f} {pt3d[1]:.6f} {pt3d[2]:.6f} {color[2]:.4f} {color[1]:.4f} {color[0]:.4f}\n')

print("Point cloud saved to results/pointcloud.obj")
