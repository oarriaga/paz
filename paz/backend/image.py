from pathlib import Path

import cv2
import numpy as np
import jax
from jax import lax
from jax.scipy.ndimage import map_coordinates
import jax.numpy as jp
from keras import ops

import paz


B_IMAGENET_MEAN, G_IMAGENET_MEAN, R_IMAGENET_MEAN = 104, 117, 123
BGR_IMAGENET_MEAN = (B_IMAGENET_MEAN, G_IMAGENET_MEAN, R_IMAGENET_MEAN)
RGB_IMAGENET_MEAN = (R_IMAGENET_MEAN, G_IMAGENET_MEAN, B_IMAGENET_MEAN)
rgb_IMAGENET_MEAN = np.array(
    [
        R_IMAGENET_MEAN / 255,
        G_IMAGENET_MEAN / 255,
        B_IMAGENET_MEAN / 255,
    ]
)
B_IMAGENET_STDV, G_IMAGENET_STDV, R_IMAGENET_STDV = 57.3, 57.1, 58.4
RGB_IMAGENET_STDV = (R_IMAGENET_STDV, G_IMAGENET_STDV, B_IMAGENET_STDV)
rgb_IMAGENET_STDV = np.array(
    [
        R_IMAGENET_STDV / 255,
        G_IMAGENET_STDV / 255,
        B_IMAGENET_STDV / 255,
    ]
)

GRAY = cv2.IMREAD_GRAYSCALE
COLOR = cv2.IMREAD_COLOR
DEPTH = cv2.IMREAD_ANYDEPTH


def flip_left_right(image):
    """Flips an image left and right.

    # Arguments
    - `image`: Array of shape `(H, W, C)`.

    # Returns
    Flipped image array of shape `(H, W, C)`.
    """
    return image[:, ::-1]


def BGR_to_RGB(image_BGR):
    """Converts a BGR image to RGB by reversing the last axis.

    # Arguments
    - `image_BGR`: Array of shape `(..., 3)`.

    # Returns
    Array with the same shape and dtype as `image_BGR`.
    """
    return image_BGR[..., ::-1]


def RGB_to_BGR(image_RGB):
    """Converts an RGB image to BGR by reversing the last axis.

    # Arguments
    - `image_RGB`: Array of shape `(..., 3)`.

    # Returns
    Array with the same shape and dtype as `image_RGB`.
    """
    return image_RGB[..., ::-1]


def load(filepath, flag=COLOR):
    """Loads an image from a file.

    # Arguments
    - `filepath`: String or `Path` of the image file.
    - `flag`: One of `paz.image.COLOR`, `paz.image.GRAY` or
      `paz.image.DEPTH`. Any other value raises a `ValueError`.

    # Returns
    JAX array of shape `(H, W, 3)` in RGB order for `COLOR`, and of shape
    `(H, W, 1)` for `GRAY` and `DEPTH`.
    """
    filepath = str(Path(filepath))
    image = jp.array(cv2.imread(filepath, flag))
    if flag == COLOR:
        image = BGR_to_RGB(image)
    elif flag == GRAY:
        image = jp.expand_dims(image, axis=-1)
    elif flag == DEPTH:
        image = jp.expand_dims(image, axis=-1)
    else:
        raise ValueError("Invalid flag")
    return image


def write(filepath, image):
    """Writes an RGB image to a file.

    # Arguments
    - `filepath`: String or `Path` of the output file. The extension sets
      the image format.
    - `image`: RGB array of shape `(H, W, 3)`.

    # Returns
    The value returned by `cv2.imwrite`: `True` if the image was written.
    """
    filepath = str(Path(filepath))
    image = RGB_to_BGR(image)
    image = np.ascontiguousarray(paz.to_numpy(image))
    return cv2.imwrite(filepath, image)


def encode_JPEG(image, quality=90):
    image = np.ascontiguousarray(paz.to_numpy(RGB_to_BGR(image)))
    return cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])[1]


def decode_JPEG(encoded_image):
    return jp.array(BGR_to_RGB(cv2.imdecode(encoded_image, COLOR)))


def resize(image, size, method="linear", antialias=False):
    """Resizes an image to the given size.

    # Arguments
    - `image`: Array of shape `(H, W, C)`.
    - `size`: Tuple `(H_new, W_new)`.
    - `method`: Interpolation method passed to `jax.image.resize`.
    - `antialias`: Boolean passed to `jax.image.resize`.

    # Returns
    Array of shape `(H_new, W_new, C)`.
    """
    # TODO change to split size into H, W
    return jax.image.resize(image, (*size, image.shape[-1]), method, antialias)


def resize_bilinear_align_corners(image, size):
    """Bilinear resize matching torch F.interpolate(align_corners=True).

    Operates on channels-last ``(batch, height, width, channels)`` tensors and
    uses ``keras.ops`` so it traces inside functional models and runs eagerly.
    Separable: interpolate rows, then columns.
    """
    rows = interpolate_bilinear_axis(image, 1, size[0], ops)
    return interpolate_bilinear_axis(rows, 2, size[1], ops)


def interpolate_bilinear_axis(image, axis, target, ops):
    source = image.shape[axis]
    lower, upper, weight = bilinear_sample_positions(source, target, ops)
    low = ops.take(image, lower, axis=axis)
    high = ops.take(image, upper, axis=axis)
    shape = [1] * len(image.shape)
    shape[axis] = target
    weight = ops.reshape(weight, shape)
    return low * (1.0 - weight) + high * weight


def bilinear_sample_positions(source, target, ops):
    if target == 1 or source == 1:
        positions = ops.zeros((target,))
    else:
        positions = ops.arange(target) * ((source - 1) / (target - 1))
    lower = ops.cast(ops.floor(positions), "int32")
    upper = ops.minimum(lower + 1, source - 1)
    return lower, upper, positions - lower


def sample_bilinear(images, positions):
    """Samples images at (x, y) positions given in ``[-1, 1]``.

    Matches ``torch.grid_sample(align_corners=False, padding_mode="zeros")``:
    positions outside the image contribute zero. Images are channels-last
    ``(batch, height, width, channels)`` and positions are ``(batch, ..., 2)``,
    so the result is ``(batch, ..., channels)``. Uses ``keras.ops`` so it
    traces inside functional models.
    """
    num_points = int(np.prod(positions.shape[1:-1]))
    flat_positions = ops.reshape(positions, (-1, num_points, 2))
    column = to_pixel_coordinate(flat_positions[..., 0], images.shape[2])
    row = to_pixel_coordinate(flat_positions[..., 1], images.shape[1])
    sampled = interpolate_pixels(images, column, row)
    shape = (-1, *positions.shape[1:-1], images.shape[-1])
    return ops.reshape(sampled, shape)


def to_pixel_coordinate(coordinate, num_pixels):
    """Rescales one axis of a position from ``[-1, 1]`` to pixel units.

    Pixel centers sit at whole numbers, so the axis spans ``-0.5`` to
    ``num_pixels - 0.5``. The result is fractional: it lands between pixels.
    """
    return ((coordinate + 1) * num_pixels - 1) / 2


def interpolate_pixels(images, column, row):
    """Blends the four pixels surrounding each fractional column and row.

    Each neighbor contributes in proportion to how close it is, and neighbors
    that fall outside the image contribute nothing.
    """

    def take_pixels(column, row):
        # Clamped, so a neighbor outside the image still reads a pixel;
        # its weight is zero. `keras.ops` keeps it traceable in models.
        height, width = images.shape[1], images.shape[2]
        columns = ops.cast(ops.clip(column, 0, width - 1), "int32")
        rows = ops.cast(ops.clip(row, 0, height - 1), "int32")
        indices = ops.expand_dims(rows * width + columns, axis=-1)
        pixels = ops.reshape(images, (-1, height * width, images.shape[-1]))
        return ops.take_along_axis(pixels, indices, axis=1)

    left, top = ops.floor(column), ops.floor(row)
    neighbors = build_neighbors(left, top)
    weights = compute_neighbor_weights(column - left, row - top)
    sampled = 0.0
    for neighbor, weight in zip(neighbors, weights):
        inside = compute_inside_mask(images, *neighbor)
        pixels = take_pixels(*neighbor)
        sampled = sampled + pixels * ops.expand_dims(weight * inside, -1)
    return sampled


def build_neighbors(left, top):
    """The four whole-pixel corners surrounding a fractional position."""
    return (left, top), (left + 1, top), (left, top + 1), (left + 1, top + 1)


def compute_neighbor_weights(column_fraction, row_fraction):
    """Weights the four surrounding pixels by their distance.

    Returns them in the neighbor order ``interpolate_pixels`` walks: top left,
    top right, bottom left, bottom right. A pixel counts for more the closer
    the sampled position sits to it, and the four weights sum to one.
    """
    left, top = 1.0 - column_fraction, 1.0 - row_fraction
    right, bottom = column_fraction, row_fraction
    return left * top, right * top, left * bottom, right * bottom


def compute_inside_mask(images, column, row):
    """Marks with one the pixels that lie inside the image, zero outside.

    Multiplying a sampled pixel by this is what makes positions beyond the
    border contribute zero instead of repeating the edge.
    """
    inside_column = ops.logical_and(column >= 0, column <= images.shape[2] - 1)
    inside_row = ops.logical_and(row >= 0, row <= images.shape[1] - 1)
    return ops.cast(ops.logical_and(inside_column, inside_row), images.dtype)


def read_pixels(image, pixels):
    """Reads the values of one image at whole pixels.

        pixels = [[u0, v0], [u1, v1]]  ->  [image[v0, u0], image[v1, u1]]

    The image keeps its dtype, and the pixels are not clamped to the image.

    # Arguments
    - `image`: Array of shape `(H, W)` or `(H, W, num_channels)`.
    - `pixels`: Integer array of shape `(num_pixels, 2)` with the column
      `u` and the row `v` of each pixel.

    # Returns
    Array of shape `(num_pixels,)` or `(num_pixels, num_channels)`.
    """
    columns, rows = pixels[:, 0], pixels[:, 1]
    return image[rows, columns]


def resize_opencv(image: jax.Array, size: tuple[int, int]) -> jax.Array:
    # TODO change to split size into H, W
    data = jax.ShapeDtypeStruct((size[0], size[1], image.shape[2]), image.dtype)

    def resize(image, shape):
        image = paz.to_numpy(image)
        image = cv2.resize(image, size[::-1], interpolation=cv2.INTER_LINEAR)
        return image

    return jax.pure_callback(resize, data, image, size)


def scale(image, scale_factor, method="linear", antialias=False):
    H, W = get_size(image)
    H_scaled = round(H * scale_factor)
    W_scaled = round(W * scale_factor)
    return resize(image, (H_scaled, W_scaled), method, antialias)


def scale_with_aspect_ratio(image, scale, method="linear", antialias=False):
    H, W = get_size(image)
    H_scaled = int(H * scale[0])
    W_scaled = int(W * scale[1])
    return resize(image, (H_scaled, W_scaled), method, antialias)


def show(image, name="image", wait=True):
    """Shows an RGB image in an external window.

    # Arguments
    - `image`: RGB array of dtype `uint8`. Any other dtype raises a
      `ValueError`.
    - `name`: String with the window name.
    - `wait`: Boolean. If `True` the window stays open until the user
      presses `q`. If `False` the function returns immediately.
    """
    image = paz.to_numpy(image)
    if image.dtype != np.uint8:
        raise ValueError(f"``image`` is type {image.dtype}. Must be ``uint8``")
    image = RGB_to_BGR(image)  # openCV default color space is BGR
    cv2.imshow(name, image)
    if wait:
        while True:
            if cv2.waitKey(0) & 0xFF == ord("q"):
                break
        cv2.destroyAllWindows()


def normalize(image):
    """Divides an image by 255.

    # Arguments
    - `image`: Array with values in `[0, 255]`.

    # Returns
    Array with values in `[0, 1]`.
    """
    return image / 255.0


def denormalize(image):
    """Multiplies an image by 255, rounds it and casts it to `uint8`.

    # Arguments
    - `image`: Array with values in `[0, 1]`.

    # Returns
    Array of dtype `uint8` with the same shape as `image`.
    """
    return paz.cast(jp.round(image * 255.0), jp.uint8)


def rgb_to_gray(image):
    """Converts an RGB image to grayscale with a weighted channel sum.

    # Arguments
    - `image`: RGB array of shape `(..., 3)`.

    # Returns
    Array of shape `(..., 1)` in the value range of `image`.
    """
    rgb_weights = jp.array([0.2989, 0.5870, 0.1140])
    grayscale = jp.tensordot(image, rgb_weights, axes=(-1, -1))
    grayscale = jp.expand_dims(grayscale, axis=-1)
    return grayscale


def RGB_to_GRAY(image):
    """Converts an RGB image with values in `[0, 255]` to grayscale.

    # Arguments
    - `image`: RGB array of shape `(..., 3)` with values in `[0, 255]`.

    # Returns
    Array of shape `(..., 1)` and dtype `uint8`.
    """
    image = normalize(image)
    image = rgb_to_gray(image)
    image = denormalize(image)
    return image


def compute_channel_norm(values, axis=-1):
    return jp.sqrt(jp.sum(values * values, axis=axis))


def compute_sobel_edges(rgb_image):
    normalized = normalize(rgb_image)
    luminance = rgb_to_gray(normalized)
    gradients = apply_sobel(luminance)
    return compute_channel_norm(gradients)


def forward_differences(image):
    """Shapes: image is (H, W, C) or (B, H, W, C)."""
    image = jp.array(image)
    if image.ndim == 3:
        H, W, C = image.shape
        dy = image[1:, :, :] - image[:-1, :, :]
        dx = image[:, 1:, :] - image[:, :-1, :]
        dy_pad = jp.zeros((1, W, C), dtype=image.dtype)
        dx_pad = jp.zeros((H, 1, C), dtype=image.dtype)
        dy = jp.concatenate((dy, dy_pad), axis=0)
        dx = jp.concatenate((dx, dx_pad), axis=1)
        return dy, dx
    B, H, W, C = image.shape
    dy = image[:, 1:, :, :] - image[:, :-1, :, :]
    dx = image[:, :, 1:, :] - image[:, :, :-1, :]
    dy_pad = jp.zeros((B, 1, W, C), dtype=image.dtype)
    dx_pad = jp.zeros((B, H, 1, C), dtype=image.dtype)
    dy = jp.concatenate((dy, dy_pad), axis=1)
    dx = jp.concatenate((dx, dx_pad), axis=2)
    return dy, dx


def apply_sobel(image):
    """Compute Sobel x/y gradients for a 2D or single-channel image."""
    if image.ndim == 2:
        image = image[..., jp.newaxis]
    kernel_x = jp.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=jp.float32)
    kernel_y = jp.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=jp.float32)
    kernel = jp.stack([kernel_x, kernel_y], axis=-1)
    kernel = kernel[:, :, jp.newaxis, :]

    image = image.astype(jp.float32)
    image_4d = image[jp.newaxis, ...]

    dimension_numbers = lax.conv_dimension_numbers(
        image_4d.shape, kernel.shape, ("NHWC", "HWIO", "NHWC")
    )
    output = lax.conv_general_dilated(
        image_4d,
        kernel,
        (1, 1),
        "SAME",
        (1, 1),
        (1, 1),
        dimension_numbers,
    )
    gradients = output[0]
    return gradients


def apply_gaussian_blur(image, kernel_size=9, sigma=2.0):
    """Apply Gaussian blur to a 2D or multi-channel image (depthwise)."""
    if image.ndim == 2:
        image = image[..., jp.newaxis]
    num_channels = image.shape[-1]
    image_4d = image.astype(jp.float32)[jp.newaxis, ...]

    radius = kernel_size // 2
    coords = jp.arange(-radius, radius + 1)
    x_grid, y_grid = jp.meshgrid(coords, coords)
    kernel = jp.exp(-(x_grid**2 + y_grid**2) / (2.0 * sigma**2))
    kernel = kernel / jp.sum(kernel)
    kernel = jp.reshape(kernel, (kernel_size, kernel_size, 1, 1))
    kernel = jp.tile(kernel, (1, 1, 1, num_channels))

    dimension_numbers = lax.conv_dimension_numbers(
        image_4d.shape, kernel.shape, ("NHWC", "HWIO", "NHWC")
    )
    output = lax.conv_general_dilated(
        image_4d, kernel, (1, 1), "SAME", (1, 1), (1, 1),
        dimension_numbers, feature_group_count=num_channels,
    )
    return output[0]


def preprocess(image, shape):
    return normalize(resize(image, shape))


def get_size(image):
    H, W = image.shape[:2]
    return H, W


def get_input_size(model):
    return model.input_shape[1:3]


def get_num_channels(image):
    return image.shape[-1]


def crop(image, box):
    x_min, y_min, x_max, y_max = box
    return image[y_min:y_max, x_min:x_max, :]


def place_in_canvas(image, out_size, scale, translation, fill):
    """Resamples `image` by `scale` and pastes it at pixel `translation`
    onto a fixed `out_size` canvas; uncovered pixels take the `fill` color.
    Fixed output shape makes it jit/vmap-friendly for detection augmentation.
    """
    dims = (0, 1)
    image = paz.cast(image, jp.float32)
    shape = (out_size[0], out_size[1], image.shape[-1])
    args = shape, dims, scale, translation, "linear"
    placed = jax.image.scale_and_translate(image, *args, antialias=False)
    ones = jp.ones((image.shape[0], image.shape[1], 1), jp.float32)
    mask_shape = (out_size[0], out_size[1], 1)
    mask_args = mask_shape, dims, scale, translation, "linear"
    covered = jax.image.scale_and_translate(ones, *mask_args, antialias=False)
    return placed + fill * (1.0 - covered)


def crop_center(image, H_crop, W_crop):
    H_now, W_now = get_size(image)
    center_x = W_now // 2
    center_y = H_now // 2
    x_min = center_x - (W_crop // 2)
    y_min = center_y - (H_crop // 2)
    x_max = x_min + W_crop
    y_max = y_min + H_crop
    cropped_image = image[y_min:y_max, x_min:x_max]
    return cropped_image


def standardize(image, mean, stdv):
    return (image - mean) / stdv


def normalize_min_max(x, axis=-1):
    x_min = x.min(axis=axis, keepdims=True)
    x_max = x.max(axis=axis, keepdims=True)
    return (x - x_min) / (x_max - x_min)


def random_brightness(key, image, delta=32):
    """Applies random brightness to an RGB image.

    # Arguments
        image: Numpy array representing an image RGB format.
        delta: Int.
    """
    image = paz.cast(image, jp.float32)
    random_brightness = jax.random.uniform(key, (), jp.float32, -delta, delta)
    image = image + random_brightness
    image = jp.clip(image, 0, 255)
    image = paz.cast(image, jp.uint8)
    return image


def random_contrast(key, image, lower=0.5, upper=1.5):
    """Applies random contrast to an RGB image.

    # Arguments
        image: Numpy array representing an image RGB format.
        lower: Float.
        upper: Float.
    """
    alpha = jax.random.uniform(key, (1,), jp.float32, lower, upper)
    image = paz.cast(image, jp.float32)
    image = image * alpha
    image = jp.clip(image, 0, 255)
    image = paz.cast(image, jp.uint8)
    return image


def split_channels(image, num_channels=3):
    channels = jp.split(image, num_channels, axis=-1)
    return tuple(jp.squeeze(channel, axis=-1) for channel in channels)


def merge_channels(channel_0, channel_1, channel_2):
    channel_0 = jp.expand_dims(channel_0, axis=-1)
    channel_1 = jp.expand_dims(channel_1, axis=-1)
    channel_2 = jp.expand_dims(channel_2, axis=-1)
    return jp.concatenate([channel_0, channel_1, channel_2], axis=-1)


def rgb_to_hsv(image):
    """Convert image from RGB to HSV."""
    r, g, b = split_channels(image)
    channels_max = jp.max(image, axis=-1)  # value = channels_max
    channels_min = jp.min(image, axis=-1)
    delta = channels_max - channels_min
    safe_value = jp.where(channels_max > 0, channels_max, 1.0)
    safe_delta = jp.where(delta > 0, delta, 1.0)
    saturation = jp.where(channels_max > 0, delta / safe_value, 0.0)
    norm = 1.0 / (6.0 * safe_delta)
    hue = jp.where(
        channels_max == g,
        norm * (b - r) + 2.0 / 6.0,
        norm * (r - g) + 4.0 / 6.0,
    )
    hue = jp.where(channels_max == r, norm * (g - b), hue)
    hue = jp.where(delta > 0, hue, 0.0) + (hue < 0.0)
    return merge_channels(hue, saturation, channels_max)


def hsv_to_rgb(image):
    """Converts hue, saturation, value planes to r, g, b color planes."""
    hue, saturation, value = split_channels(image)
    dh = (hue % 1.0) * 6.0  # Wrap when hue >= 360°.
    dr = jp.clip(jp.abs(dh - 3.0) - 1.0, 0.0, 1.0)
    dg = jp.clip(2.0 - jp.abs(dh - 2.0), 0.0, 1.0)
    db = jp.clip(2.0 - jp.abs(dh - 4.0), 0.0, 1.0)
    one_minus_saturation = 1.0 - saturation
    r = value * (one_minus_saturation + saturation * dr)
    g = value * (one_minus_saturation + saturation * dg)
    b = value * (one_minus_saturation + saturation * db)
    return merge_channels(r, g, b)


def random_saturation(key, image, lower=0.3, upper=1.5):
    """Applies random saturation to an RGB image."""
    image = normalize(image)
    image = rgb_to_hsv(image)
    h, s, v = split_channels(image)
    random_scale = jax.random.uniform(key, (), jp.float32, lower, upper)
    s = s * random_scale
    s = jp.clip(s, 0.0, 1.0)
    image = merge_channels(h, s, v)
    image = hsv_to_rgb(image)
    image = denormalize(image)
    return paz.cast(image, jp.uint8)


def random_hue(key, image, max_delta=0.1):
    """Applies random hue adjustment to an RGB image.

    Returns:
        Image array with adjusted hue, dtype uint8.
    """
    # max_delta must be in the interval [0, 0.5]
    image = normalize(image)
    image = rgb_to_hsv(image)
    h, s, v = split_channels(image)
    delta = jax.random.uniform(key, (), minval=-max_delta, maxval=max_delta)
    h = (h + delta) % 1.0
    image = merge_channels(h, s, v)
    image = hsv_to_rgb(image)
    image = denormalize(image)
    image = jp.clip(image, 0, 255)
    return image.astype(jp.uint8)


def random_color_transform(key, image):
    key_1, key_2, key_3, key_4 = jax.random.split(key, 4)
    image = random_saturation(key_1, image)
    image = random_brightness(key_2, image)
    image = random_contrast(key_3, image)
    image = random_hue(key_4, image)
    return image


def random_photometric(key, image):
    """Contrast, brightness, saturation and hue, each with probability 0.5."""
    keys = jax.random.split(key, 4)
    image = paz.maybe_apply(keys[0], random_contrast, image)
    image = paz.maybe_apply(keys[1], random_brightness, image)
    saturation = paz.partial(random_saturation, lower=0.7)
    image = paz.maybe_apply(keys[2], saturation, image)
    hue = paz.partial(random_hue, max_delta=0.05)
    image = paz.maybe_apply(keys[3], hue, image)
    return image


def make_random_plain_image(key, shape):
    """Plain image of a single random RGB color."""
    color = jax.random.randint(key, (shape[-1],), 0, 256)
    return jp.broadcast_to(color, shape).astype(jp.uint8)


def random_blur(key, image, kernel_size=9):
    """Applies Gaussian blur with probability one half (jittable)."""
    apply = jax.random.uniform(key, ()) < 0.5
    blurred = apply_gaussian_blur(image, kernel_size).reshape(image.shape)
    blurred = paz.cast(blurred, image.dtype)
    return jp.where(apply, blurred, image)


def randomize_rendered_image(key, image, mask, backgrounds=None,
                             num_occlusions=2, max_radius_scale=0.5):
    """Domain-randomizes a rendered object view: background blending, random
    occlusions, blur and color jitter. Mirrors the legacy pipeline."""
    keys = jax.random.split(key, 3 + num_occlusions)
    background = sample_background(keys[0], image.shape, backgrounds)
    image = paz.draw.blend_background(image, background, mask)
    for occlusion_arg in range(num_occlusions):
        image = paz.draw.add_occlusion(keys[1 + occlusion_arg], image,
                                       max_radius_scale=max_radius_scale)
    image = random_blur(keys[1 + num_occlusions], image)
    return random_color_transform(keys[2 + num_occlusions], image)


def sample_background(key, shape, backgrounds):
    if backgrounds is None:
        return make_random_plain_image(key, shape)
    index = jax.random.randint(key, (), 0, len(backgrounds))
    return backgrounds[index]


def affine_transform(image, matrix, order=1, mode="nearest", cval=0.0):

    def build_image_indices(image):
        dimension_indices = [jp.arange(size) for size in image.shape]
        meshgrid = jp.meshgrid(*dimension_indices, indexing="ij")
        meshgrid = [jp.expand_dims(x, axis=-1) for x in meshgrid]
        indices = jp.concatenate(meshgrid, axis=-1)
        return indices

    offset = matrix[: image.ndim, image.ndim]
    matrix = matrix[: image.ndim, : image.ndim]
    coordinates = build_image_indices(image) @ matrix.T
    coordinates = jp.moveaxis(coordinates, source=-1, destination=0)
    offset = jp.full((3,), fill_value=offset)
    coordinates += jp.reshape(offset, (*offset.shape, 1, 1, 1))
    return map_coordinates(image, coordinates, order, mode, cval)


def rotate(image, angle, order=1, mode="nearest", cval=0.0):
    """Rotates an image around its center using interpolation."""
    rotation = paz.SO3.rotation_z(angle)
    image_center = (jp.asarray(image.shape) - 1.0) / 2.0
    translation = image_center - rotation @ image_center
    matrix = paz.SE3.to_affine_matrix(rotation, translation)
    return affine_transform(image, matrix, order=order, mode=mode, cval=cval)


def random_rotation(
    key, image, min_angle, max_angle, order=1, mode="nearest", cval=0.0
):
    angle = jax.random.uniform(key, (), minval=min_angle, maxval=max_angle)
    return rotate(image, angle, order, mode, cval)


def random_flip_left_right(key, image):
    do_flip = jax.random.bernoulli(key)
    return jax.lax.cond(do_flip, flip_left_right, lambda x: x, image)


def pyramid(image, scales=[1.0, 0.8, 0.64, 0.512, 0.4096, 0.3277, 0.2621]):
    H, W = paz.image.get_size(image)

    pyramid = []
    for scale in sorted(scales, reverse=True):
        pyramid_H = int(round(H * scale))
        pyramid_W = int(round(W * scale))
        scaled_image = paz.image.resize(image, (pyramid_H, pyramid_W))
        pyramid.append(scaled_image)
    return pyramid


def pad(image, top, bottom, left, right, mode="reflect", pad_value=0):
    pad_widths = ((top, bottom), (left, right), (0, 0))
    if mode == "constant":
        image = jp.pad(image, pad_widths, mode=mode, constant_values=pad_value)
    else:
        image = jp.pad(image, pad_widths, mode=mode)
    return image


def get_patch_shape(H, W, patch_size, strides, padding="valid"):
    H_patch, W_patch = patch_size
    y_stride, x_stride = strides
    if padding == "same":
        num_patch_rows = (H + y_stride - 1) // y_stride
        num_patch_cols = (W + x_stride - 1) // x_stride
    elif padding == "valid":
        num_patch_rows = (H - H_patch) // y_stride + 1
        num_patch_cols = (W - W_patch) // x_stride + 1
    else:
        raise ValueError(f"Unknown padding type: {padding}")
    return num_patch_rows, num_patch_cols


def pad_same(image, patch_size, strides):

    def get_patch_span(num_patches, stride_size, patch_size):
        num_stride_steps = num_patches - 1
        stride_distance = num_stride_steps * stride_size
        total_covered_distance = stride_distance + patch_size
        return total_covered_distance

    def compute_cover(H, W, patch_size, strides):
        patch_shape = get_patch_shape(H, W, patch_size, strides, "same")
        H_covered = get_patch_span(patch_shape[0], strides[0], patch_size[0])
        W_covered = get_patch_span(patch_shape[1], strides[1], patch_size[1])
        return H_covered, W_covered

    def compute_needed_pad(covered_size, original_size):
        total_residue = covered_size - original_size
        minor_half_residue = total_residue // 2
        major_half_residue = total_residue - minor_half_residue
        return minor_half_residue, major_half_residue

    H, W = paz.image.get_size(image)
    H_covered, W_covered = compute_cover(H, W, patch_size, strides)
    y_minor_pad, y_major_pad = compute_needed_pad(H_covered, H)
    x_minor_pad, x_major_pad = compute_needed_pad(W_covered, W)
    pad_sizes = (y_minor_pad, y_major_pad, x_minor_pad, x_major_pad)
    return paz.image.pad(image, *pad_sizes)


def patch(image, patch_size, strides, padding="valid"):

    def build_min_args(H, W, patch_size, strides):
        H_patch, W_patch = patch_size
        y_stride, x_stride = strides
        y_min_args = jp.arange(H) * y_stride
        x_min_args = jp.arange(W) * x_stride
        return y_min_args, x_min_args

    def vectorized_patch(image, y_min_args, x_min_args, patch_size):
        H_patch, W_patch = patch_size

        def patch_one(y_min_args, x_min_args):
            start_args = (y_min_args, x_min_args, 0)
            slice_args = (H_patch, W_patch, get_num_channels(image))
            return jax.lax.dynamic_slice(image, start_args, slice_args)

        def patch_rows(y_min_args):
            return jax.vmap(patch_one, (None, 0))(y_min_args, x_min_args)

        return jax.vmap(patch_rows)(y_min_args)

    H, W = paz.image.get_size(image)
    H_out, W_out = get_patch_shape(H, W, patch_size, strides, padding)
    y_min_args, x_min_args = build_min_args(H_out, W_out, patch_size, strides)
    if padding == "same":
        image = paz.image.pad_same(image, patch_size, strides)
    return vectorized_patch(image, y_min_args, x_min_args, patch_size)


def augment_color(key, image):
    keys = jax.random.split(key, 4)
    image = paz.image.random_saturation(keys[0], image)
    image = paz.image.random_brightness(keys[1], image)
    image = paz.image.random_contrast(keys[2], image)
    image = paz.image.random_hue(keys[3], image)
    return image


def subtract_mean(image, mean):
    return image - mean


def divide_by_std(image, stdv):
    return image / stdv


def comput_aspect_ratio(image):
    H, W = paz.image.get_size(image)
    return W / H


def resize_with_aspect_ratio(image, H, W, method="linear", antialias=False):
    """Resizes an image to fit a target size and pads it to that size.

    The image is scaled by a single factor so that it fits within `(H, W)`
    without changing its aspect ratio. The remaining rows at the bottom and
    columns at the right are filled with zeros.

    # Arguments
    - `image`: Array of shape `(H_image, W_image, C)`.
    - `H`: Integer. Height of the output.
    - `W`: Integer. Width of the output.
    - `method`: Interpolation method passed to `jax.image.resize`.
    - `antialias`: Boolean passed to `jax.image.resize`.

    # Returns
    Array of shape `(H, W, C)`.
    """

    def _resize_with_aspect_ratio(image, H, W, method, antialias):
        """Resize to fit within a given size while maintaining aspect ratio."""
        H_now, W_now = get_size(image)
        # Calculate scaling factor to fit the image within the target dimensions
        scale_factor = min(H / H_now, W / W_now)
        return scale(image, scale_factor, method, antialias)

    resized_image = _resize_with_aspect_ratio(image, H, W, method, antialias)
    H_now, W_now = get_size(resized_image)
    pad_bottom = H - H_now
    pad_right = W - W_now
    return pad(resized_image, 0, pad_bottom, 0, pad_right, "constant", 0)


def compute_PSNR(image_0, image_1, max_value=1.0):
    """PSNR in decibels of `(..., H, W, C)` images in `[0, max_value]`."""
    squared_error = compute_squared_error(image_0, image_1)
    return to_decibels(jp.mean(squared_error, axis=(-2, -1)), max_value)


def compute_masked_PSNR(image_0, image_1, mask, max_value=1.0):
    """PSNR over the pixels of a non-empty `(..., H, W)` mask."""
    squared_error = compute_squared_error(image_0, image_1)
    return to_decibels(masked_mean(squared_error, mask), max_value)


def compute_squared_error(image_0, image_1):
    difference = to_float(image_0) - to_float(image_1)
    return jp.mean(difference**2, axis=-1)


def to_float(image):
    return paz.cast(image, jp.result_type(image, jp.float32))


def to_decibels(mean_squared_error, max_value):
    return 10.0 * jp.log10(max_value**2 / mean_squared_error)


def compute_SSIM(image_0, image_1, max_value=1.0):
    """Mean structural similarity of `(..., H, W, C)` images.

    Images lie in `[0, max_value]`, so uint8 images need `max_value=255`.
    Uses the 11 pixel Gaussian window of Wang et al. 2004 without padding,
    so the images need at least 11 pixels per side.
    """
    SSIM_map = compute_SSIM_map(image_0, image_1, max_value)
    return jp.mean(SSIM_map, axis=(-3, -2, -1))


def compute_masked_SSIM(image_0, image_1, mask, max_value=1.0):
    """Mean SSIM over the windows centered on a `(..., H, W)` mask.

    Windows are not centered on the 5 border pixels, so a mask that only
    covers the border gives `nan`.
    """
    SSIM_map = compute_SSIM_map(image_0, image_1, max_value)
    centers = mask[..., 5:-5, 5:-5]
    return masked_mean(jp.mean(SSIM_map, axis=-1), centers)


def compute_SSIM_map(image_0, image_1, max_value=1.0):
    """SSIM of every 11 pixel window, shape `(..., H - 10, W - 10, C)`."""
    image_0, image_1 = to_float(image_0), to_float(image_1)
    # Variances of centered images lose fewer float32 digits.
    center_0, center_1 = compute_center(image_0), compute_center(image_1)
    image_0, image_1 = image_0 - center_0, image_1 - center_1
    mean_0, mean_1 = blur_valid(image_0), blur_valid(image_1)
    c_1, c_2 = (0.01 * max_value) ** 2, (0.03 * max_value) ** 2
    structure = compute_structure(image_0, image_1, mean_0, mean_1, c_2)
    mean_0, mean_1 = mean_0 + center_0, mean_1 + center_1
    luminance = (2 * mean_0 * mean_1 + c_1) / (mean_0**2 + mean_1**2 + c_1)
    return luminance * structure


def compute_center(image):
    # SSIM does not depend on the center, so its gradient is zero.
    center = jp.mean(image, axis=(-3, -2), keepdims=True)
    return lax.stop_gradient(center)


def compute_structure(image_0, image_1, mean_0, mean_1, c_2):
    variance_0 = blur_valid(image_0**2) - mean_0**2
    variance_1 = blur_valid(image_1**2) - mean_1**2
    covariance = blur_valid(image_0 * image_1) - mean_0 * mean_1
    # Rounding can break this bound and give an SSIM above one.
    covariance = jp.minimum(covariance, (variance_0 + variance_1) / 2)
    return (2 * covariance + c_2) / (variance_0 + variance_1 + c_2)


def blur_valid(image, size=11, sigma=1.5):
    # Python float weights compile ten times faster on GPU than traced ones.
    offsets = np.arange(size) - size // 2
    kernel = np.exp(-0.5 * (offsets / sigma) ** 2)
    kernel = (kernel / np.sum(kernel)).tolist()
    return filter_valid(filter_valid(image, kernel, -3), kernel, -2)


def filter_valid(x, kernel, axis):
    size = x.shape[axis] - len(kernel) + 1
    if size < 1:
        raise ValueError(f"Image has fewer than {len(kernel)} pixels per side")
    filtered = 0.0
    for arg, weight in enumerate(kernel):
        shifted = lax.slice_in_dim(x, arg, arg + size, axis=axis)
        filtered = filtered + weight * shifted
    return filtered


def masked_mean(values, mask):
    return jp.sum(values * mask, axis=(-2, -1)) / jp.sum(mask, axis=(-2, -1))
