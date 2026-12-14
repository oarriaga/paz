import colorsys
import math
from functools import lru_cache

import jax
import jax.numpy as jp
import numpy as np
import cv2
import paz

GREEN = (0, 255, 0)
RED = (255, 0, 0)
WHITE = (255, 255, 255)
ORANGE = (255, 165, 0)


@lru_cache(maxsize=None)
def _lincolors(num_colors):
    if num_colors == 0:
        return ()
    return tuple(lincolor(num_colors))


def square(image, point, size, color):
    """Draw a square in an image

    # Arguments
        image: Array `(H, W, 3)`
        point: List `(2)` with `(x, y)` values in openCV coordinates.
        size: Float. Length of square size.
        color: List `(3)` indicating RGB colors.

    # Returns
        Image array `(H, W, 3)` with square.
    """
    center_x, center_y = point
    x_min = center_x - size
    y_min = center_y - size
    x_max = center_x + size
    y_max = center_y + size
    color = tuple(color)
    cv2.rectangle(image, (x_min, y_min), (x_max, y_max), color, cv2.FILLED)
    return image


def rectangle(image, top_left_point, bottom_right_point, color, thickness):
    cv2.rectangle(image, top_left_point, bottom_right_point, color, thickness)
    return image


def box(image, box, color=GREEN, thickness=2):
    """Draws a box on an image.

    # Arguments
    - `image`: Numpy array of shape `(H, W, 3)`. It is modified in place.
    - `box`: List with the integer pixel coordinates
      `[x_min, y_min, x_max, y_max]` in its first four elements.
    - `color`: RGB color as three integers.
    - `thickness`: Integer. Line thickness in pixels.

    # Returns
    The numpy array `image` with the box drawn.
    """
    x_min, y_min, x_max, y_max = box[:4]
    return rectangle(image, (x_min, y_min), (x_max, y_max), color, thickness)


def boxes(image, boxes, colors=GREEN, thickness=2):
    """Draws boxes on a copy of an image.

    # Arguments
    - `image`: Array of shape `(H, W, 3)`.
    - `boxes`: Integer array of shape `(num_boxes, 4)` in corner form
      `[x_min, y_min, x_max, y_max]` in pixel coordinates.
    - `colors`: A single RGB color, or a list with one RGB color per box.
    - `thickness`: Integer. Line thickness in pixels.

    # Returns
    Numpy array of shape `(H, W, 3)` with the boxes drawn.
    """
    image = np.ascontiguousarray(np.array(image, dtype=image.dtype))
    if np.ndim(colors) == 1:
        colors = [colors] * len(boxes)
    for box, color in zip(boxes, colors):
        image = paz.draw.box(image, box.tolist(), color, thickness)
    return image


def circle(image, point, radius, color):
    """Draw a circle in an image

    # Arguments
        image: Array `(H, W, 3)`
        point: List `(2)` with `(x, y)` values in openCV coordinates.
        radius: Float. Radius of circle.
        color: Tuple `(3)` indicating the RGB colors.

    # Returns
        Array `(H, W, 3)` with circle.
    """
    cv2.circle(image, tuple(point), radius, tuple(color), cv2.FILLED)
    return image


def triangle(image, center, size, color):
    """Draw a triangle in an image

    # Arguments
        image: Array `(H, W, 3)`
        center: List `(2)` containing `(x_center, y_center)`.
        size: Float. Length of square size.
        color: Tuple `(3)` indicating the RGB colors.

    # Returns
        Array `(H, W, 3)` with triangle.
    """
    center_x, center_y = center
    vertex_A = (center_x, center_y - size)
    vertex_B = (center_x - size, center_y + size)
    vertex_C = (center_x + size, center_y + size)
    points = np.array([[vertex_A, vertex_B, vertex_C]], dtype=np.int32)
    cv2.fillPoly(image, points, tuple(color))
    return image


def mosaic(images, shape=None, border=0, background=255):
    """Arranges images of equal size in a grid.

    # Arguments
    - `images`: Array of shape `(num_images, H, W, C)`.
    - `shape`: Tuple `(num_rows, num_columns)`. One of the two can be -1 and
      is then computed from the number of images. If `None` a grid close to
      a square is used. A grid with fewer cells than images raises a
      `ValueError`.
    - `border`: Integer. Number of pixels between images.
    - `background`: Value used for the borders and the empty cells.

    # Returns
    Numpy array with the dtype of `images` and shape
    `(num_rows * H + (num_rows - 1) * border,
    num_columns * W + (num_columns - 1) * border, C)`.
    """
    # TODO add dtype check for images. Images should be uint8
    images = np.asarray(images)
    if shape is None:
        large_size = math.ceil(math.sqrt(len(images)))
        small_size = round(math.sqrt(len(images)))
        shape = (large_size, small_size)
    num_rows, num_cols = shape
    if num_rows == num_cols == -1:
        raise ValueError(f"Value shape cannot be all -1")
    if num_rows == -1:
        num_rows = math.ceil(len(images) / num_cols)
    if num_cols == -1:
        num_cols = math.ceil(len(images) / num_rows)

    if len(images) > (num_rows * num_cols):
        raise ValueError(
            f"Number of images {len(images)} bigger than mosaic shape {(num_rows, num_cols)}"
        )
    if len(images) < (num_rows * num_cols):
        num_images, H, W, num_channels = images.shape
        pad_size = (num_rows * num_cols) - num_images
        pad_shape = (pad_size, H, W, num_channels)
        pad = np.full(pad_shape, background, dtype=images.dtype)
        images = np.concatenate([images, pad], axis=0)
    num_images, H, W, num_channels = images.shape
    total_rows = (num_rows * H) + ((num_rows - 1) * border)
    total_cols = (num_cols * W) + ((num_cols - 1) * border)
    mosaic = np.full(
        (total_rows, total_cols, num_channels), background, dtype=images.dtype
    )

    padded_H = H + border
    padded_W = W + border

    for image_arg, image in enumerate(images):
        row = int(np.floor(image_arg / num_cols))
        col = image_arg % num_cols
        mosaic[
            row * padded_H : row * padded_H + H,
            col * padded_W : col * padded_W + W,
            :,
        ] = image
    return mosaic


def lincolor(num_colors, saturation=0.75, value=1.0, normalize=False):
    """Linearly spaced colors in HSV space"""
    colors = []
    hues = [value / num_colors for value in range(0, num_colors)]
    for hue in hues:
        rgb_color = colorsys.hsv_to_rgb(hue, saturation, value)
        if normalize:
            colors.append(rgb_color)
        else:
            r, g, b = rgb_color
            R = int(255 * r)
            G = int(255 * g)
            B = int(255 * b)
            colors.append((R, G, B))
    return colors


def boxes2D(
    image,
    boxes,
    class_args,
    scores,
    names,
    colors,
    thickness=3,
    font_scale=0.7,
    label_color=WHITE,
    font=cv2.FONT_HERSHEY_DUPLEX,
):
    """Draws boxes with a class name and score label on a copy of an image.

    # Arguments
    - `image`: Array of shape `(H, W, 3)`.
    - `boxes`: Integer array of shape `(num_boxes, 4)` in corner form
      `[x_min, y_min, x_max, y_max]` in pixel coordinates.
    - `class_args`: Integer class argument of each box. If `None` all boxes
      use the class argument 0.
    - `scores`: Score of each box in `[0, 1]`. It is shown as a percentage.
    - `names`: Class names indexed by class argument.
    - `colors`: RGB colors indexed by class argument.
    - `thickness`: Integer. Line thickness in pixels.
    - `font_scale`: Float. Scale of the label text.
    - `label_color`: RGB color of the label text.
    - `font`: OpenCV font of the label text.

    # Returns
    Numpy array of shape `(H, W, 3)` with the boxes and labels drawn.
    """

    def draw_box2D(image, box, class_arg, score):
        color = colors[class_arg]
        image = paz.draw.box(image, box.tolist(), color, thickness)
        label = f"{names[class_arg]} {score * 100:.0f}%"
        draw_label_box(image, box, label, color)

    def draw_label_box(image, box, label, color):
        text_args = label, font, font_scale, thickness
        (W_text, H_text), baseline = cv2.getTextSize(*text_args)
        offset = round(thickness / 2)
        x_min, y_min, x_max, y_max = box = box.tolist()
        top_left = (x_min - offset, y_min - H_text - baseline - thickness)
        bottom_right = (x_min + W_text, y_min)
        image = rectangle(image, top_left, bottom_right, color, -1)
        bottom_left = (x_min, y_min - baseline)
        cv2.putText(image, label, bottom_left, font, font_scale, label_color)

    image = np.ascontiguousarray(np.array(image, dtype=image.dtype))
    if class_args is None:
        class_args = [0] * len(boxes)
    for box, class_arg, score in zip(boxes, class_args, scores):
        draw_box2D(image, box, class_arg, score)
    return image


def keypoint(image, point, color=GREEN, radius=5):
    """Draws a filled circle with a black outline on an image.

    # Arguments
    - `image`: Numpy array of shape `(H, W, 3)`. It is modified in place.
    - `point`: Two integers with the `(x, y)` pixel coordinates.
    - `color`: RGB color as three integers.
    - `radius`: Integer. Radius of the circle in pixels.

    # Returns
    The numpy array `image` with the circle drawn.
    """
    cv2.circle(image, tuple(point), radius, (0, 0, 0), cv2.FILLED)
    inner_radius = int(0.8 * radius)
    cv2.circle(image, tuple(point), inner_radius, tuple(color), cv2.FILLED)
    return image


def keypoints(image, points, colors, radius):
    """Draws keypoints on a copy of an image.

    # Arguments
    - `image`: Array of shape `(H, W, 3)`.
    - `points`: Integer array of shape `(num_points, 2)` with `(x, y)`
      pixel coordinates.
    - `colors`: List with one RGB color per point.
    - `radius`: Integer. Radius of each keypoint in pixels.

    # Returns
    Numpy array of shape `(H, W, 3)` with the keypoints drawn.
    """
    image = np.ascontiguousarray(np.array(image, dtype=image.dtype))
    points = np.array(points, dtype=points.dtype)
    for point, color in zip(points, colors):
        paz.draw.keypoint(image, point, color, radius)
    return image


def boxes_and_points(image, boxes, all_points, box_color, points_colors):
    image = paz.draw.boxes(image, boxes, box_color, thickness=3)
    for points in all_points:
        image = paz.draw.keypoints(image, points, points_colors, 8)
    return image


def axis(image, camera_intrinsics, object_to_camera):

    def to_tuple(x):
        return tuple(x.astype(int).tolist())

    image = paz.to_numpy(image)
    camera_matrix = camera_intrinsics @ object_to_camera
    center = paz.pinhole.project_to_2D(camera_matrix, np.array([0.0, 0.0, 0.0]))
    x_axis = paz.pinhole.project_to_2D(camera_matrix, np.array([0.1, 0.0, 0.0]))
    y_axis = paz.pinhole.project_to_2D(camera_matrix, np.array([0.0, 0.1, 0.0]))
    z_axis = paz.pinhole.project_to_2D(camera_matrix, np.array([0.0, 0.0, 0.1]))
    center = to_tuple(center)
    image = cv2.line(image, center, to_tuple(x_axis), (255, 0, 0), 3)
    image = cv2.line(image, center, to_tuple(y_axis), (0, 255, 0), 3)
    image = cv2.line(image, center, to_tuple(z_axis), (0, 0, 255), 3)
    image = paz.to_jax(image)
    return image


def line(image, point_A, point_B, color=GREEN, thickness=5):
    """Draws a line in image from ``point_A`` to ``point_B``.

    # Arguments
        image: Numpy array of shape ``[H, W, 3]``.
        point_A: List of length two indicating ``(y, x)`` openCV coordinates.
        point_B: List of length two indicating ``(y, x)`` openCV coordinates.
        color: List of length three indicating RGB color of point.
        thickness: Integer indicating the thickness of the line to be drawn.

    # Returns
        Numpy array with shape ``[H, W, 3]``. Image with line.
    """
    cv2.line(image, tuple(point_A), tuple(point_B), tuple(color), thickness)
    return image


def dot(image, point, color=GREEN, radius=5, filled=cv2.FILLED):
    """Draws a dot (small rectangle) in image.

    # Arguments
        image: Numpy array of shape ``[H, W, 3]``.
        point: List of length two indicating ``(y, x)`` openCV coordinates.
        color: List of length three indicating RGB color of point.
        radius: Integer indicating the radius of the point to be drawn.
        filled: Boolean. If `True` rectangle is filled with `color`.

    # Returns
        Numpy array with shape ``[H, W, 3]``. Image with dot.
    """
    # drawing outer black rectangle
    point_A = (int(point[0] - radius), int(point[1] - radius))
    point_B = (int(point[0] + radius), int(point[1] + radius))
    rectangle(image, tuple(point_A), tuple(point_B), color, filled)

    # drawing innner rectangle with given `color`
    inner_radius = int(0.8 * radius)
    point_A = (int(point[0] - inner_radius), int(point[1] - inner_radius))
    point_B = (int(point[0] + inner_radius), int(point[1] + inner_radius))
    rectangle(image, tuple(point_A), tuple(point_B), color, filled)
    return image


def cube(image, points, color=GREEN, thickness=2, radius=5):
    """Draws a cube in image.

    # Arguments
        image: Numpy array of shape (H, W, 3).
        points: List of length 8  having each element a list
            of length two indicating (U, V) openCV coordinates.
        color: List of length three indicating RGB color of point.
        thickness: Integer indicating the thickness of the line to be drawn.
        radius: Integer indicating the radius of corner points to be drawn.

    # Returns
        Numpy array with shape (H, W, 3). Image with cube.
    """
    # if points.shape != (8, 2):
    #     raise ValueError("Cube points 2D must be of shape (8, 2)")

    # draw bottom
    line(image, points[0], points[1], color, thickness)
    line(image, points[1], points[2], color, thickness)
    line(image, points[3], points[2], color, thickness)
    line(image, points[3], points[0], color, thickness)

    # draw top
    line(image, points[4], points[5], color, thickness)
    line(image, points[6], points[5], color, thickness)
    line(image, points[6], points[7], color, thickness)
    line(image, points[4], points[7], color, thickness)

    # draw sides
    line(image, points[0], points[4], color, thickness)
    line(image, points[7], points[3], color, thickness)
    line(image, points[5], points[1], color, thickness)
    line(image, points[2], points[6], color, thickness)

    # draw X mark on top
    line(image, points[4], points[6], color, thickness)
    line(image, points[5], points[7], color, thickness)

    # draw dots
    [dot(image, np.squeeze(point), color, radius) for point in points]
    return image


def mesh2D(
    image, vertices2D, edges, color, thickness=2, radius=4, edge_scale=0.6
):
    image = np.ascontiguousarray(np.array(image, dtype=image.dtype))
    vertices2D = np.array(vertices2D)
    edge_color = tuple(edge_scale * np.array(color))
    for edge in edges:
        point_A = np.squeeze(vertices2D[edge[0]]).astype(int)
        point_B = np.squeeze(vertices2D[edge[1]]).astype(int)
        image = paz.draw.line(image, point_A, point_B, edge_color, thickness)
    for point in vertices2D:
        point = np.squeeze(point).astype(int)
        image = paz.draw.circle(image, point, radius, color)
    return image


def mesh_poses(
    image,
    meshes,
    camera_matrix,
    thickness=2,
    radius=4,
    colors=None,
    edge_scale=0.6,
):
    def project_points(camera_matrix, points3D):
        project = jax.vmap(paz.pinhole.project_to_2D, (None, 0))
        points2D = project(camera_matrix, points3D)
        return paz.to_numpy(points2D).astype(int)

    image = np.ascontiguousarray(paz.to_numpy(image))
    if colors is None:
        colors = _lincolors(len(meshes.vertices))
    for color, vertices, edges, transform in zip(
        colors, meshes.vertices, meshes.edges, meshes.transform
    ):
        world_vertices = paz.algebra.transform_points(transform, vertices)
        vertices2D = project_points(camera_matrix, world_vertices)
        draw_args = image, vertices2D, edges, color, thickness, radius
        image = paz.draw.mesh2D(*draw_args, edge_scale=edge_scale)
    return image


def poses(image, transforms, camera_matrix, thickness=2, radius=4, colors=None):
    def project_points(camera_matrix, points3D):
        project = jax.vmap(paz.pinhole.project_to_2D, (None, 0))
        points2D = project(camera_matrix, points3D)
        return paz.to_numpy(points2D).astype(int)

    image = np.ascontiguousarray(paz.to_numpy(image))
    transforms = paz.to_numpy(transforms)
    bounds = np.ones(3)
    cube_points3D = paz.pinhole.build_cube_corners(-bounds, bounds)
    cube_points3D = paz.to_numpy(cube_points3D)
    if colors is None:
        colors = _lincolors(len(transforms))
    for color, transform in zip(colors, transforms):
        points3D = paz.algebra.transform_points(transform, cube_points3D)
        points2D = project_points(camera_matrix, points3D)
        image = paz.draw.cube(image, points2D, color, thickness, radius)
    return image


def masks_to_colors(class_map, colors):
    """Map a (H, W) class-index image to an (H, W, 3) uint8 color image."""
    class_map = np.asarray(class_map)
    image = np.zeros((*class_map.shape, 3), "uint8")
    for class_arg, color in enumerate(colors):
        image[class_map == class_arg] = color
    return image


def overlay_masks(image, class_map, colors, alpha=0.5):
    """Blend a class-index map over an image using per-class colors."""
    image = np.asarray(image).astype("float32")
    masks = masks_to_colors(class_map, colors).astype("float32")
    blended = (1.0 - alpha) * image + alpha * masks
    return blended.astype("uint8")


def mask_outline(image, mask, color, thickness):
    """Draws the outer contour of a boolean mask on a copy of an image.

    # Arguments
    - `image`: Array of shape `(H, W, 3)`.
    - `mask`: Boolean array of shape `(H, W)`.
    - `color`: RGB color as three integers.
    - `thickness`: Integer. Line thickness in pixels.

    # Returns
    Numpy array of shape `(H, W, 3)` with the contour drawn.
    """
    image = np.ascontiguousarray(np.array(image))
    mask = np.asarray(mask, "uint8")
    args = cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    contours, _ = cv2.findContours(mask, *args)
    cv2.drawContours(image, contours, -1, tuple(color), thickness)
    return image


def text(image, message, point, scale=0.7, color=WHITE, thickness=2):
    """Draws a text message on a copy of an image.

    # Arguments
    - `image`: Array of shape `(H, W, 3)`.
    - `message`: String to draw.
    - `point`: Two integers with the `(x, y)` pixel coordinates of the
      bottom-left corner of the text.
    - `scale`: Float. Font scale.
    - `color`: RGB color as three integers.
    - `thickness`: Integer. Thickness of the text lines in pixels.

    # Returns
    Numpy array of shape `(H, W, 3)` with the text drawn.
    """
    image = np.array(image)
    font = cv2.FONT_HERSHEY_DUPLEX
    cv2.putText(image, message, point, font, scale, color, thickness)
    return image


def blend_background(image, background, mask):
    """Composites a foreground over a background using a foreground mask."""
    mask = jp.asarray(mask, jp.float32)
    if mask.ndim == 2:
        mask = mask[..., jp.newaxis]
    foreground = paz.cast(image, jp.float32)
    background = paz.cast(background, jp.float32)
    blended = mask * foreground + (1.0 - mask) * background
    return paz.cast(blended, jp.uint8)


def points_in_polygon(grid_x, grid_y, polygon):
    """Even-odd point-in-polygon test for a grid of pixel coordinates."""
    vertex_x, vertex_y = polygon[:, 0], polygon[:, 1]
    next_x, next_y = jp.roll(vertex_x, -1), jp.roll(vertex_y, -1)
    x = grid_x[..., jp.newaxis]
    y = grid_y[..., jp.newaxis]
    straddles = (vertex_y > y) != (next_y > y)
    slope = (next_x - vertex_x) * (y - vertex_y) / (next_y - vertex_y + 1e-9)
    crosses = straddles & (x < slope + vertex_x)
    return (jp.sum(crosses, axis=-1) % 2) == 1


def fill_polygon(image, polygon, color):
    """Fills a polygon in an image (JAX replacement for cv2.fillPoly)."""
    grid_y, grid_x = jp.meshgrid(jp.arange(image.shape[0]),
                                 jp.arange(image.shape[1]), indexing="ij")
    inside = points_in_polygon(grid_x, grid_y, polygon)
    color = paz.cast(color, image.dtype)
    return jp.where(inside[..., jp.newaxis], color, image)


def add_occlusion(key, image, num_vertices=6, max_radius_scale=0.5):
    """Draws one random filled polygon over the image (jittable)."""
    key_center, key_radii, key_angle, key_color = jax.random.split(key, 4)
    H, W = image.shape[0], image.shape[1]
    center = jax.random.uniform(key_center, (2,)) * jp.array([W, H])
    max_radius = max_radius_scale * max(H, W)
    radii = jax.random.uniform(key_radii, (num_vertices,)) * max_radius
    angles = jp.sort(jax.random.uniform(key_angle, (num_vertices,))) * 2 * jp.pi
    offsets = jp.stack([jp.cos(angles), jp.sin(angles)], axis=1)
    polygon = center + radii[:, jp.newaxis] * offsets
    color = jax.random.randint(key_color, (3,), 0, 256)
    return fill_polygon(image, polygon, color)


def matches(image_A, image_B, points_A, points_B, color=GREEN, thickness=1):
    canvas, shift = stack_side_by_side(image_A, image_B)
    points_A = paz.to_numpy(points_A).astype(int)
    points_B = paz.to_numpy(points_B).astype(int)
    for point_A, point_B in zip(points_A, points_B):
        end = [point_B[0] + shift, point_B[1]]
        line(canvas, list(point_A), end, color, thickness)
    return canvas


def stack_side_by_side(image_A, image_B):
    image_A, image_B = paz.to_numpy(image_A), paz.to_numpy(image_B)
    height = max(image_A.shape[0], image_B.shape[0])
    width = image_A.shape[1] + image_B.shape[1]
    canvas = np.zeros((height, width, 3), np.uint8)
    canvas[:image_A.shape[0], :image_A.shape[1]] = image_A
    canvas[:image_B.shape[0], image_A.shape[1]:] = image_B
    return canvas, image_A.shape[1]


def pixelate_ellipses(image, boxes, num_blocks):
    """Replaces the ellipse inscribed in each box with a mosaic.

    Each box is split into `num_blocks` by `num_blocks` blocks, and every
    pixel of its ellipse takes the color of its block, averaged over a grid
    of samples. Blocks grow with the box, so large faces are hidden as much
    as small ones. Where ellipses overlap, the later box wins.

    # Arguments
    - `image`: Array of shape `(H, W, 3)`.
    - `boxes`: Array of shape `(num_boxes, 4)` in corner form and pixel
      coordinates. Boxes may reach beyond the image. Rows without width or
      height are skipped, so boxes padded with `paz.boxes.pad` reuse one
      compiled function.
    - `num_blocks`: Integer. Number of blocks along each side of a box.

    # Returns
    Array of shape `(H, W, 3)` with the dtype of `image`.
    """
    boxes = boxes.astype("float32")
    y = jp.arange(image.shape[0])[:, None]
    x = jp.arange(image.shape[1])[None, :]
    offsets = jp.arange(len(boxes)) * num_blocks**2

    def assign_blocks(blocks, box_and_offset):
        box, offset = box_and_offset
        mask = compute_ellipse_mask(x, y, box)
        box_blocks = compute_block_index(x, y, box, num_blocks) + offset
        return jp.where(mask, box_blocks, blocks), None

    no_blocks = jp.full(image.shape[:2], -1)
    blocks = jax.lax.scan(assign_blocks, no_blocks, (boxes, offsets))[0]
    sample = jax.vmap(compute_block_colors, (None, 0, None))
    colors = sample(image, boxes, num_blocks).reshape(-1, image.shape[-1])
    colors = colors[jp.maximum(blocks, 0)]
    is_integer = jp.issubdtype(image.dtype, jp.integer)
    mosaic = (jp.round(colors) if is_integer else colors).astype(image.dtype)
    return jp.where((blocks >= 0)[..., None], mosaic, image)


def compute_ellipse_mask(x, y, box):
    x_min, y_min, x_max, y_max = box
    x_radius, y_radius = (x_max - x_min) / 2, (y_max - y_min) / 2
    x_distance = (x - (x_min + x_radius)) / jp.maximum(x_radius, 0.5)
    y_distance = (y - (y_min + y_radius)) / jp.maximum(y_radius, 0.5)
    is_valid = (x_radius > 0) & (y_radius > 0)
    return is_valid & (x_distance**2 + y_distance**2 <= 1.0)


def compute_block_index(x, y, box, num_blocks):
    x_min, y_min, x_max, y_max = box
    column = compute_block(x, x_min, x_max, num_blocks)
    row = compute_block(y, y_min, y_max, num_blocks)
    return row * num_blocks + column


def compute_block(coordinate, start, stop, num_blocks):
    fraction = (coordinate - start) / jp.maximum(stop - start, 1.0)
    block = jp.floor(fraction * num_blocks).astype("int32")
    return jp.clip(block, 0, num_blocks - 1)


def compute_block_colors(image, box, num_blocks):
    """Averages a four by four grid of pixels inside every block."""
    x_min, y_min, x_max, y_max = box
    num_samples = 4
    num_points = num_blocks * num_samples
    steps = (jp.arange(num_points) + 0.5) / num_points
    columns = jp.clip(x_min + steps * (x_max - x_min), 0, image.shape[1] - 1)
    rows = jp.clip(y_min + steps * (y_max - y_min), 0, image.shape[0] - 1)
    rows, columns = rows.astype("int32"), columns.astype("int32")
    pixels = image[rows[:, None], columns[None, :]].astype("float32")
    shape = (num_blocks, num_samples, num_blocks, num_samples, -1)
    return jp.mean(pixels.reshape(shape), axis=(1, 3))
