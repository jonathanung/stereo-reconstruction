# 3D Reconstruction

Python implementation of sparse and dense 3D reconstruction from stereo and multi-view images, covering fundamental matrix estimation, triangulation, stereo rectification, disparity/depth maps, and multi-view stereo plane sweeping.

## Setup

```bash
pip install -r requirements.txt
```

## Modules

### `reconstruction/`

| Module | Description |
|--------|-------------|
| `eightpoint` | Estimates the fundamental matrix **F** from N≥8 point correspondences using the normalized eight-point algorithm. Enforces the rank-2 constraint via SVD and refines the result with L-BFGS-B minimization of the symmetric epipolar distance. |
| `essential_matrix` | Derives the essential matrix **E** = K₂ᵀ F K₁ from the fundamental matrix and camera intrinsics. |
| `camera2` | Decomposes an essential matrix into the four candidate [R\|t] extrinsic solutions. |
| `triangulate` | Lifts N pairs of 2D correspondences to 3D points via DLT (one 4×4 SVD per point). |
| `epipolar_correspondence` | For each query point in image 1, finds the best match in image 2 by searching along the epipolar line with a Gaussian-weighted SSD patch window. |
| `rectify_pair` | Computes 3×3 rectification homographies so that the stereo image pair shares co-planar scanlines, making disparity search strictly horizontal. |
| `warp_stereo` | Applies rectification homographies to a stereo pair and returns the warped images in a common bounding box. |
| `get_disparity` | Builds a disparity map from a rectified pair using sliding-window SSD block matching over a configurable disparity range. |
| `get_depth` | Converts a disparity map to metric depth using `depth = (baseline × focal_length) / disparity`. |
| `estimate_pose` | Estimates a 3×4 camera projection matrix **P** from 2D↔3D correspondences via DLT. |
| `estimate_params` | Recovers intrinsics **K**, rotation **R**, and translation **t** from a projection matrix using SVD (camera centre) and RQ decomposition. |
| `refine_F` | Refines a fundamental matrix by non-linearly minimizing the symmetric epipolar distance (L-BFGS-B). |
| `visualize_F` | Interactive tool — click a point in image 1 to see the corresponding epipolar line in image 2. |
| `visualize_correspondence` | Interactive tool — click a point in image 1 to see the epipolar line and matched point in image 2. |

## Scripts

**`multi_view_stereo.py`** — Full multi-view stereo pipeline on the temple dataset:
1. Loads camera parameters from `data/templeR_par.txt`
2. Projects bounding-box corners to determine the depth search range
3. For each depth hypothesis, reprojects every foreground pixel into the neighbouring cameras and computes NCC image consistency
4. Keeps the depth with the best average NCC score per pixel
5. Saves a depth map (`results/mvs_depthmap.png`) and a coloured point cloud (`results/pointcloud.obj`)

## Tests

Run each script from the repo root. Scripts depend on earlier outputs as noted.

| Script | What it tests | Prerequisites |
|--------|---------------|---------------|
| `tests/test_triangulate.py` | F estimation → epipolar correspondence → essential matrix → triangulation → 3D scatter plot | — |
| `tests/test_rectify.py` | Stereo rectification and image warping | `results/extrinsics.npy` (from `test_triangulate`) |
| `tests/test_disparity_depth.py` | Disparity and depth maps from a rectified pair | `results/rectify.npy` (from `test_rectify`) |
| `tests/test_pose.py` | Camera pose estimation from synthetic 2D↔3D correspondences | — |
| `tests/test_camera_params.py` | Intrinsic/extrinsic decomposition from a synthetic pose matrix | — |

```bash
python tests/test_triangulate.py
python tests/test_rectify.py
python tests/test_disparity_depth.py
python tests/test_pose.py
python tests/test_camera_params.py
```

## Data

| File | Contents |
|------|----------|
| `data/im1.png`, `data/im2.png` | Stereo image pair |
| `data/intrinsics.npy` | Camera intrinsic matrices K1, K2 |
| `data/someCorresp.npy` | Ground-truth point correspondences |
| `data/templeCoords.npy` | Temple keypoints for sparse reconstruction |
| `data/templeR00*.png` | Multi-view temple images |
| `data/templeR_par.txt` | Camera parameters for each temple image (K, R, t) |
