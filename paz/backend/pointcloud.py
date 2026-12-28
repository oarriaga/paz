from collections import namedtuple

import jax
import jax.numpy as jp
import paz

FScoreMetrics = namedtuple("FScoreMetrics", ["precision", "recall", "f_score"])


def split(pointcloud):
    x = pointcloud[:, 0]
    y = pointcloud[:, 1]
    z = pointcloud[:, 2]
    return x, y, z


def bound(pointcloud, max_depth):
    z = pointcloud[:, 2]
    is_close_by = z < max_depth
    is_not_zero = jp.logical_not(jp.isclose(z, 0.0))
    mask = jp.logical_and(is_close_by, is_not_zero)
    return pointcloud[mask.flatten().astype(bool)]


def merge(list_of_pointclouds):
    return jp.concatenate(list_of_pointclouds, axis=0)


def transform(pointcloud, affine_transform):
    return paz.algebra.transform_points(affine_transform, pointcloud)


def color(pointcloud, color=[0, 255, 0]):
    return jp.repeat(jp.array([color]), len(pointcloud), axis=0)


def mean(pointcloud):
    return jp.mean(pointcloud, axis=0)


def stdv(pointcloud):
    return jp.std(pointcloud, axis=0)


def compute_pairwise_squared_distances(points_a, points_b):
    diffs = points_a[:, None, :] - points_b[None, :, :]
    return jp.sum(diffs * diffs, axis=-1)


def compute_nearest_squared_distances(points_a, points_b):
    squared_distances = compute_pairwise_squared_distances(points_a, points_b)
    return jp.min(squared_distances, axis=1)


def compute_centroid(pointcloud):
    return jp.mean(pointcloud, axis=0)


def centroid_distance(points_a, points_b):
    centroid_a = compute_centroid(points_a)
    centroid_b = compute_centroid(points_b)
    return jp.linalg.norm(centroid_a - centroid_b)


def mean_nearest_neighbor_distance(points_a, points_b):
    nearest_squared = compute_nearest_squared_distances(points_a, points_b)
    is_zero = nearest_squared == 0.0
    safe_squared = jp.where(is_zero, 1.0, nearest_squared)
    return jp.mean(jp.where(is_zero, 0.0, jp.sqrt(safe_squared)))


def chamfer_distance(points_a, points_b):
    a_to_b = mean_nearest_neighbor_distance(points_a, points_b)
    b_to_a = mean_nearest_neighbor_distance(points_b, points_a)
    return a_to_b + b_to_a


def chamfer_squared_distance(points_a, points_b):
    a_to_b = compute_nearest_squared_distances(points_a, points_b)
    b_to_a = compute_nearest_squared_distances(points_b, points_a)
    return jp.mean(a_to_b) + jp.mean(b_to_a)


def voxel_downsample(pointcloud, voxel_size=0.01):
    voxels = jp.floor(pointcloud / voxel_size).astype(jp.int32)
    keys, inverse = jp.unique(voxels, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    counts = jp.zeros(keys.shape[0]).at[inverse].add(1.0)
    sums = jp.zeros((keys.shape[0], 3)).at[inverse].add(pointcloud)
    return sums / counts[:, None]


def hausdorff_distance(points_a, points_b):
    a_to_b = compute_nearest_squared_distances(points_a, points_b)
    b_to_a = compute_nearest_squared_distances(points_b, points_a)
    return jp.sqrt(jp.maximum(jp.max(a_to_b), jp.max(b_to_a)))


def compute_precision_recall_fscore(points_a, points_b, threshold):
    threshold_squared = threshold * threshold
    a_to_b = compute_nearest_squared_distances(points_a, points_b)
    b_to_a = compute_nearest_squared_distances(points_b, points_a)
    recall = jp.mean(a_to_b <= threshold_squared)
    precision = jp.mean(b_to_a <= threshold_squared)
    f_score = 2.0 * precision * recall / (precision + recall + 1e-8)
    return FScoreMetrics(precision=precision, recall=recall, f_score=f_score)


def compute_fscore(points_a, points_b, threshold):
    metrics = compute_precision_recall_fscore(points_a, points_b, threshold)
    return metrics.f_score


def compute_approx_emd(points_a, points_b):
    num_points = min(points_a.shape[0], points_b.shape[0])
    norms_a = jp.linalg.norm(points_a, axis=1)
    norms_b = jp.linalg.norm(points_b, axis=1)
    order_a = jp.argsort(norms_a)[:num_points]
    order_b = jp.argsort(norms_b)[:num_points]
    points_a_sorted = points_a[order_a]
    points_b_sorted = points_b[order_b]
    distances = jp.linalg.norm(points_a_sorted - points_b_sorted, axis=1)
    return jp.mean(distances)


def mask(pointcloud, mask, max_depth):
    z = pointcloud[:, 2]
    is_close_by = z < max_depth
    is_not_zero = jp.logical_not(jp.isclose(z, 0.0))
    is_shape = mask.flatten().astype(bool)
    mask = jp.logical_and(is_shape, jp.logical_and(is_close_by, is_not_zero))
    return pointcloud[mask.flatten().astype(bool)]


def from_depth(depth, camera_intrinsics):
    fx = camera_intrinsics[0, 0]
    fy = camera_intrinsics[1, 1]
    u_center = camera_intrinsics[0, 2]
    v_center = camera_intrinsics[1, 2]
    H, W = depth.shape[:2]
    u_options = jp.arange(0, W)
    v_options = jp.arange(0, H)
    u_grid, v_grid = jp.meshgrid(u_options, v_options)
    u_indices = u_grid.flatten()
    v_indices = v_grid.flatten()
    depths = depth.flatten()
    x = depths * (u_indices - u_center) / fx
    y = depths * (v_indices - v_center) / fy
    z = depths
    return jp.vstack([x, y, z]).T


def to_depth(pointcloud, camera_intrinsics, H, W, min_depth=0.0):
    x, y, z = split(pointcloud)
    # Filter out points behind the camera
    valid_mask = z > 0
    x = x[valid_mask]
    y = y[valid_mask]
    z = z[valid_mask]
    # project points to 2D image coordinates
    fx, fy = camera_intrinsics[0, 0], camera_intrinsics[1, 1]
    cx = camera_intrinsics[0, 2]
    cy = camera_intrinsics[1, 2]
    u = jp.round((fx * x / z) + cx).astype(int)
    v = jp.round((fy * y / z) + cy).astype(int)
    # initialize depth image
    depth_image = jp.full((H, W), jp.inf)
    # Keep points within image bounds
    valid_u = jp.logical_and(u >= 0, u < W)
    valid_v = jp.logical_and(v >= 0, v < H)
    valid_pixels = jp.logical_and(valid_u, valid_v)
    u, v, z = u[valid_pixels], v[valid_pixels], z[valid_pixels]
    z = jp.where(z > min_depth, z, jp.inf)
    depth_image = depth_image.at[v, u].min(z)
    depth_image = jp.where(depth_image == jp.inf, 0, depth_image)
    return depth_image


def sample(key, pointcloud, num_points):
    point_args = jax.random.choice(
        key, len(pointcloud), shape=(num_points,), replace=False
    )
    return pointcloud[point_args]


def resize(pointcloud, size, fill):
    """Fit the first axis to exactly `size` entries.

        size = 3:  [p0 p1 p2 p3 p4 p5] -> [p0 p2 p4]    is_valid = [1 1 1]
        size = 3:  [p0 p1]             -> [p0 p1 f]     is_valid = [1 1 0]

    A longer pointcloud is thinned with `thin` and a shorter one is padded
    with `fill` by `pad`. One compiled program then serves pointclouds of
    any length. Returns `(resized, is_valid)`.
    """
    return pad(thin(pointcloud, size), size, fill)


def thin(pointcloud, size):
    """Keep `size` entries spread evenly over the pointcloud.

        size = 3:  [p0 p1 p2 p3 p4 p5 p6] -> [p0 p2 p4]

    Unlike the random `sample`, it needs no key and keeps the order. A
    pointcloud with `size` entries or fewer is returned whole; `resize`
    also pads it.
    """
    num_points = len(pointcloud)
    if num_points > size:
        thinned = pointcloud[select_evenly(num_points, size)]
    else:
        thinned = pointcloud
    return thinned


def select_evenly(num_points, size):
    # Python integers: `row * num_points` overflows int32 for large clouds
    rows = [(row * num_points) // size for row in range(size)]
    return jp.array(rows)


def pad(pointcloud, size, fill):
    """Pad the first axis to `size` with `fill`.

        size = 5:  [p0 p1 p2] -> [p0 p1 p2 f f]
                     is_valid =  [ 1  1  1 0 0]

    One compiled program then serves pointclouds of any length up to `size`.
    Call it before that program: inside `jax.jit` it compiles once per
    input length. `fill` is a scalar or one entry, cast to the dtype of
    `pointcloud`: 0.5 becomes 0 in an integer array. Returns
    `(padded, is_valid)`, and raises `ValueError` when there are more than
    `size` entries.
    """
    num_points = len(pointcloud)
    if num_points > size:
        raise ValueError(f"{num_points} values do not fit in size {size}")
    pointcloud = jp.asarray(pointcloud)
    fill_shape = (size - num_points, *pointcloud.shape[1:])
    filling = jp.broadcast_to(jp.asarray(fill, pointcloud.dtype), fill_shape)
    is_valid = jp.arange(size) < num_points
    return jp.concatenate([pointcloud, filling]), is_valid


def to_camera_coordinates(pointcloud, camera_intrinsics):
    x, y, z = split(pointcloud)
    fx = camera_intrinsics[0, 0]
    fy = camera_intrinsics[1, 1]
    u_center = camera_intrinsics[0, 2]
    v_center = camera_intrinsics[1, 2]
    u = (fx * x / z) + u_center
    v = (fy * y / z) + v_center
    return jp.vstack([u, v]).T


def compute_bounding_box(pointcloud):
    bbox_min = jp.min(pointcloud, axis=0)
    bbox_max = jp.max(pointcloud, axis=0)
    x_min, y_min, z_min = bbox_min[0], bbox_min[1], bbox_min[2]
    x_max, y_max, z_max = bbox_max[0], bbox_max[1], bbox_max[2]
    return x_min, y_min, z_min, x_max, y_max, z_max


def remove_outliers(pointcloud, num_stdvs=3.0):
    data_mean = jp.mean(pointcloud, axis=0)
    data_stdv = jp.std(pointcloud, axis=0)
    cut_off = data_stdv * num_stdvs
    lower_cutoff = data_mean - cut_off
    upper_cutoff = data_mean + cut_off
    is_above_lower_cutoff = jp.all(pointcloud >= lower_cutoff, axis=1)
    is_below_upper_cutoff = jp.all(pointcloud <= upper_cutoff, axis=1)
    mask = jp.logical_and(is_above_lower_cutoff, is_below_upper_cutoff)
    return pointcloud[mask]


def compute_bounding_volume(pointcloud):
    min_coords = jp.min(pointcloud, axis=0)
    max_coords = jp.max(pointcloud, axis=0)
    volume = jp.prod(max_coords - min_coords)
    return volume


def move_along_normals(pointcloud, normals, distance):
    return pointcloud + (distance * normals)


def filter_above_plane(pointcloud, plane_to_world, min_height=0.01):
    world_to_plane = paz.SE3.invert(plane_to_world)
    pointcloud_plane = paz.algebra.transform_points(world_to_plane, pointcloud)
    mask = pointcloud_plane[:, 1] > min_height
    return pointcloud[mask]


def filter_above_height(pointcloud, min_height=0.01, up_axis=1):
    return pointcloud[pointcloud[:, up_axis] > min_height]


def to_ground_frame(pointcloud, plane_to_world=None):
    if plane_to_world is None:
        _, _, plane_to_world = paz.plane.fit_ground_plane(pointcloud)
    world_to_plane = paz.SE3.invert(plane_to_world)
    return transform(pointcloud, world_to_plane), plane_to_world


def compute_extents(pointcloud):
    centroid = jp.mean(pointcloud, axis=0)
    box_min = jp.min(pointcloud, axis=0)
    box_max = jp.max(pointcloud, axis=0)
    box_size = box_max - box_min
    return centroid, box_min, box_max, box_size


def compute_valid_bounds(depth, max_depth):
    """Compute pixel bounding box of valid depth measurements.

    Returns (u_min, u_max, v_min, v_max) pixel coordinates, or None if no
    valid depth. Valid depth is defined as: 0 < depth < max_depth.
    """
    if len(depth.shape) == 3:
        depth = depth.squeeze()
    is_close_by = depth < max_depth
    is_not_zero = jp.logical_not(jp.isclose(depth, 0.0))
    valid_mask = jp.logical_and(is_close_by, is_not_zero)
    v_indices, u_indices = jp.where(valid_mask)
    if len(u_indices) == 0:
        return None
    u_min, u_max = float(u_indices.min()), float(u_indices.max())
    v_min, v_max = float(v_indices.min()), float(v_indices.max())
    return u_min, u_max, v_min, v_max
