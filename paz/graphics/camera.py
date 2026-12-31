import jax.numpy as jp
import numpy as np
import paz


def build_rays(size, intrinsics, world_to_camera=None):
    """Build one world-space ray per pixel of an `(H, W)` image.

    `intrinsics` is a 3x3 OpenCV matrix: the center of pixel (column i,
    row j) is at (i, j), as in `paz.pointcloud.from_depth`. Returns
    `(origins, directions)` with unit directions, in row-major pixel order.
    """
    if world_to_camera is None:
        world_to_camera = jp.eye(4)
    H, W = size[:2]
    pixels = build_pixel_grid(H, W)
    return build_pixel_rays(intrinsics, pixels, world_to_camera)


def build_pixel_grid(H, W):
    u_grid, v_grid = jp.meshgrid(jp.arange(W), jp.arange(H))
    return jp.stack([u_grid.ravel(), v_grid.ravel()], axis=-1)


def build_pixel_rays(intrinsics, pixels, world_to_camera):
    """Build unit world-space rays through `pixels`, an `(N, 2)` `(u, v)`.

    The camera looks along -z with y up, so the OpenCV image axes are
    flipped here; `paz.graphics.mesh.silhouette.project_to_pixels` undoes
    the same flip when it projects points back to pixels.
    """
    x = (pixels[:, 0] - intrinsics[0, 2]) / intrinsics[0, 0]
    y = (pixels[:, 1] - intrinsics[1, 2]) / intrinsics[1, 1]
    directions = from_opencv(jp.stack([x, y, jp.ones_like(x)], axis=-1))
    origins = jp.zeros_like(directions)
    camera_to_world = jp.linalg.inv(world_to_camera)
    args = camera_to_world, origins, directions
    origins, directions = paz.algebra.transform_rays(*args)
    return origins, paz.algebra.normalize(directions)


def build_depth_rays(size, intrinsics):
    """Directions that turn a depth reading into a 3D point.

    For every pixel this returns `depth_direction`, such that

        point = depth * depth_direction

    where `depth` is what a depth sensor reads at the pixel: how far
    `point` is along the optical axis (-z).

    `build_rays` returns `unit_direction` instead, of length 1, which
    needs `distance`, how far `point` is along the ray:

        point = distance * unit_direction

    Seen from above, for the point (0.5, 0, -1):

        camera -------- depth = 1 --------+---> optical axis (-z)
               ` .                        |
                    ` .                   | 0.5 to the right (x)
           distance = 1.118  ` .          |
                                  ` .   point

        unit_direction  = (0.447, 0, -0.894)    length 1
        depth_direction = (0.5,   0, -1)        z = -1
        depth_direction = unit_direction / -unit_direction.z

    # Arguments
        size: `(H, W)` of the image.
        intrinsics: 3x3 camera matrix, as in `build_rays`.

    # Returns
        Array `(H, W, 3)` with the `depth_direction` of every pixel.
    """
    _, unit_directions = build_rays(size, intrinsics)
    forward = jp.expand_dims(-unit_directions[:, 2], axis=1)
    depth_directions = unit_directions / forward
    return depth_directions.reshape(*size[:2], 3)


def from_opencv(points3D):
    """Convert OpenCV camera points to the `paz.graphics` camera frame.

      OpenCV (paz.pointcloud, paz.pinhole)    paz.graphics

            z forward (into the scene)          y up
           /                                    |
          o---- x right                         o---- x right
          |                                    /
          y down                              z backward (to the viewer)

    Both frames are right-handed. The `paz.graphics` camera looks along -z.

    `points3D` are points or vectors of shape `(..., 3)`. NumPy arrays stay
    NumPy arrays and JAX arrays stay JAX arrays. `to_opencv` is the inverse.
    """
    return points3D * np.array([1.0, -1.0, -1.0], np.float32)


def to_opencv(points3D):
    """Convert `paz.graphics` camera points to the OpenCV camera frame.

      OpenCV (paz.pointcloud, paz.pinhole)    paz.graphics

            z forward (into the scene)          y up
           /                                    |
          o---- x right                         o---- x right
          |                                    /
          y down                              z backward (to the viewer)

    Both frames are right-handed. The `paz.graphics` camera looks along -z.

    `points3D` are points or vectors of shape `(..., 3)`. The flip is its own
    inverse, so this is the same operation as `from_opencv`.
    """
    return from_opencv(points3D)


def compute_intrinsics(y_FOV, H, W):
    """Build the 3x3 OpenCV intrinsics of a centered square-pixel camera.

    The principal point is `((W - 1) / 2, (H - 1) / 2)` because pixel
    centers sit on integer coordinates.
    """
    focal_length = compute_focal_length(y_FOV) * H / 2.0
    x_center = (W - 1) / 2.0
    y_center = (H - 1) / 2.0
    rows = [[focal_length, 0.0, x_center], [0.0, focal_length, y_center]]
    return jp.array(rows + [[0.0, 0.0, 1.0]])


def compute_focal_length(y_field_of_view):
    return 1 / jp.tan(y_field_of_view / 2.0)
