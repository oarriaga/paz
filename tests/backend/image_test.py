import tempfile
from pathlib import Path

import cv2
import numpy as np
import pytest
import jax
import jax.numpy as jp

import paz


def test_write_accepts_path_object():
    image = jp.full((4, 4, 3), 128, dtype=jp.uint8)
    with tempfile.TemporaryDirectory() as tmpdir:
        filepath = Path(tmpdir) / "image.png"
        paz.image.write(filepath, image)
        assert filepath.is_file()


def test_load_accepts_path_object():
    image = jp.full((4, 4, 3), 200, dtype=jp.uint8)
    with tempfile.TemporaryDirectory() as tmpdir:
        filepath = Path(tmpdir) / "image.png"
        paz.image.write(str(filepath), image)
        loaded = paz.image.load(filepath)
        assert np.array_equal(loaded, image)


def test_decode_JPEG_recovers_encoded_image():
    image = jp.full((8, 8, 3), jp.array([200, 100, 50]), dtype=jp.uint8)
    decoded = paz.image.decode_JPEG(paz.image.encode_JPEG(image))
    assert decoded.shape == image.shape
    assert jp.abs(decoded.astype(int) - image.astype(int)).max() <= 3


def test_forward_differences_pads_last_row_and_column_with_zeros():
    image = jp.array([[[1.0], [2.0]], [[4.0], [8.0]]])
    dy, dx = paz.image.forward_differences(image)
    assert jp.allclose(dy, jp.array([[[3.0], [6.0]], [[0.0], [0.0]]]))
    assert jp.allclose(dx, jp.array([[[1.0], [0.0]], [[4.0], [0.0]]]))


def test_forward_differences_batches_images():
    image = jp.array([[[1.0], [2.0]], [[4.0], [8.0]]])
    batch = jp.stack((image, image * 2.0))
    dy, dx = paz.image.forward_differences(batch)
    expected_dy, expected_dx = paz.image.forward_differences(image)
    assert jp.allclose(dy, jp.stack((expected_dy, expected_dy * 2.0)))
    assert jp.allclose(dx, jp.stack((expected_dx, expected_dx * 2.0)))


def test_make_random_plain_image_is_uniform_color():
    image = paz.image.make_random_plain_image(jax.random.PRNGKey(0), (8, 8, 3))
    assert image.shape == (8, 8, 3)
    assert jp.all(image[0, 0] == image[5, 4])


def test_apply_gaussian_blur_matches_cv2_interior():
    image = np.random.default_rng(0).integers(0, 255, (64, 64, 3), np.uint8)
    blurred = paz.image.apply_gaussian_blur(jp.array(image), 9, 2.0)
    blurred = np.asarray(blurred).astype(np.int16)
    reference = cv2.GaussianBlur(image, (9, 9), 2.0).astype(np.int16)
    interior = np.abs(blurred[8:-8, 8:-8] - reference[8:-8, 8:-8]).mean()
    assert interior < 2.0


def test_randomize_rendered_image_jits_without_recompilation():
    randomize = jax.jit(paz.image.randomize_rendered_image)
    image = jp.full((32, 32, 3), 128, jp.uint8)
    mask = jp.ones((32, 32))
    randomize(jax.random.PRNGKey(0), image, mask).block_until_ready()
    randomize(jax.random.PRNGKey(1), image, mask).block_until_ready()
    assert randomize._cache_size() == 1


def test_random_photometric_changes_image_and_keeps_uint8():
    key = jax.random.PRNGKey(1)
    image = jax.random.randint(key, (64, 64, 3), 0, 256).astype(jp.uint8)
    changed = [image]
    for seed in range(4):
        key = jax.random.PRNGKey(seed)
        changed.append(paz.image.random_photometric(key, image))
    assert all(output.dtype == jp.uint8 for output in changed)
    assert all(output.shape == image.shape for output in changed)
    assert any(not np.array_equal(output, image) for output in changed)


def test_scale_with_aspect_ratio_returns_scaled_image():
    image = jp.ones((10, 20, 3))
    scaled = paz.image.scale_with_aspect_ratio(image, (2.0, 0.5))
    assert scaled.shape == (20, 10, 3)


def test_denormalize_rounds_instead_of_truncating():
    image = jax.random.randint(jax.random.PRNGKey(0), (16, 16, 3), 0, 256)
    image = image.astype(jp.uint8)
    same = paz.image.random_hue(jax.random.PRNGKey(0), image, max_delta=0.0)
    assert np.array_equal(same, image)
    white = jp.full((2, 2, 3), 255, jp.uint8)
    assert np.all(np.asarray(paz.image.RGB_to_GRAY(white)) == 255)


def test_resize_with_aspect_ratio_fills_a_square_target():
    image = jp.ones((49, 49, 3))
    resized = paz.image.resize_with_aspect_ratio(image, 512, 512)
    assert resized.shape == (512, 512, 3)
    assert np.all(np.asarray(resized) > 0)


def test_random_blur_keeps_shape_of_2D_image():
    image = jax.random.randint(jax.random.PRNGKey(0), (20, 20), 0, 256)
    image = image.astype(jp.uint8)
    blurred = paz.image.apply_gaussian_blur(image)[..., 0].astype(jp.uint8)
    for seed in range(4):
        output = paz.image.random_blur(jax.random.PRNGKey(seed), image)
        assert output.shape == image.shape
        is_blurred = np.array_equal(output, blurred)
        assert is_blurred or np.array_equal(output, image)


def test_place_in_canvas_identity():
    image = jax.random.randint(jax.random.PRNGKey(0), (32, 32, 3), 0, 256)
    scale, translation = jp.array([1.0, 1.0]), jp.array([0.0, 0.0])
    args = image, (32, 32), scale, translation, jp.zeros(3)
    same = paz.image.place_in_canvas(*args)
    assert jp.allclose(same, image.astype(jp.float32), atol=1e-4)


def test_place_in_canvas_fills_uncovered():
    image = jp.full((32, 32, 3), 200.0)
    scale, translation = jp.array([0.5, 0.5]), jp.array([0.0, 0.0])
    fill = jp.array([10.0, 20.0, 30.0])
    args = image, (32, 32), scale, translation, fill
    canvas = paz.image.place_in_canvas(*args)
    assert jp.allclose(canvas[-1, -1], fill, atol=1e-4)
    assert jp.allclose(canvas[0, 0], jp.full(3, 200.0), atol=1e-4)


def make_image_pair(shape, seed=0):
    random = np.random.RandomState(seed)
    image_0 = random.uniform(0, 1, shape).astype("float32")
    noise = random.normal(0, 1, shape).astype("float32")
    return image_0, np.clip(image_0 + 0.1 * noise, 0, 1)


def test_PSNR_of_identical_images_is_infinite():
    image, _ = make_image_pair((2, 32, 32, 3))
    assert np.all(np.isposinf(paz.image.compute_PSNR(image, image)))


def test_PSNR_of_constant_offset():
    image = jp.full((32, 32, 3), 0.25)
    PSNR = paz.image.compute_PSNR(image, image + 0.1)
    assert np.isclose(PSNR, -20 * np.log10(0.1), atol=1e-3)


def test_SSIM_of_identical_images_is_one():
    image, _ = make_image_pair((2, 32, 32, 3))
    assert np.allclose(paz.image.compute_SSIM(image, image), 1.0, atol=1e-6)


# Reference values from `dm_pix.ssim(image_0, image_1)`, dm_pix 0.4.4.
SSIM_REFERENCES = [
    ((2, 64, 64, 3), [0.9451060891151428, 0.9467833638191223]),
    ((2, 100, 77, 3), [0.9461135268211365, 0.9461507797241211]),
]


@pytest.mark.parametrize("shape, reference", SSIM_REFERENCES)
def test_SSIM_matches_dm_pix(shape, reference):
    SSIM = paz.image.compute_SSIM(*make_image_pair(shape))
    assert np.allclose(SSIM, reference, atol=1e-5)


def test_metrics_of_single_image_match_batch():
    image_0, image_1 = make_image_pair((2, 64, 48, 3))
    for compute in (paz.image.compute_PSNR, paz.image.compute_SSIM):
        batch = compute(image_0, image_1)
        single = compute(image_0[0], image_1[0])
        assert np.isclose(batch[0], single, rtol=1e-5)


def test_masked_metrics_with_full_mask_match_unmasked():
    image_0, image_1 = make_image_pair((2, 64, 48, 3))
    mask = np.ones((2, 64, 48), dtype=bool)
    PSNR = paz.image.compute_masked_PSNR(image_0, image_1, mask)
    SSIM = paz.image.compute_masked_SSIM(image_0, image_1, mask)
    assert np.allclose(PSNR, paz.image.compute_PSNR(image_0, image_1))
    assert np.allclose(SSIM, paz.image.compute_SSIM(image_0, image_1))


def test_masked_metrics_ignore_pixels_outside_mask():
    image_0, image_1 = make_image_pair((64, 64, 3))
    mask = np.zeros((64, 64), "float32")
    mask[:, :20] = 1.0
    changed = image_1.copy()
    changed[:, 40:] = 0.0
    metrics = (paz.image.compute_masked_PSNR, paz.image.compute_masked_SSIM)
    for compute in metrics:
        value = compute(image_0, image_1, mask)
        assert np.isclose(value, compute(image_0, changed, mask))


def test_PSNR_and_SSIM_gradients_are_finite():
    image_0, image_1 = make_image_pair((32, 32, 3))
    for compute in (paz.image.compute_PSNR, paz.image.compute_SSIM):
        gradient = jax.grad(compute, argnums=1)(image_0, image_1)
        assert np.all(np.isfinite(gradient))


def test_PSNR_and_SSIM_of_uint8_images_match_float():
    image_0, image_1 = make_image_pair((64, 48, 3))
    image_0, image_1 = np.round(255 * image_0), np.round(255 * image_1)
    args = (image_0.astype("uint8"), image_1.astype("uint8"), 255)
    for compute in (paz.image.compute_PSNR, paz.image.compute_SSIM):
        assert np.isclose(compute(*args), compute(image_0, image_1, 255))


def test_SSIM_map_of_near_identical_images_is_at_most_one():
    image_0, _ = make_image_pair((64, 64, 3))
    SSIM_map = paz.image.compute_SSIM_map(image_0, image_0 + 1e-4)
    assert np.max(SSIM_map) <= 1.0 + 5e-7


def test_SSIM_gradient_of_flat_images_is_finite():
    image_0, image_1 = jp.full((16, 16, 3), 0.5), jp.full((16, 16, 3), 0.25)
    gradient = jax.grad(paz.image.compute_SSIM, argnums=1)(image_0, image_1)
    assert np.all(np.isfinite(gradient))


def test_SSIM_gradient_matches_finite_difference():
    image_0, image_1 = make_image_pair((32, 32, 3))
    gradient = jax.grad(paz.image.compute_SSIM, argnums=1)(image_0, image_1)
    # A random direction is almost orthogonal to the gradient, which leaves
    # a slope too small to measure by differences in float32.
    direction = np.sign(gradient)
    upper = paz.image.compute_SSIM(image_0, image_1 + 0.01 * direction)
    lower = paz.image.compute_SSIM(image_0, image_1 - 0.01 * direction)
    slope = (upper - lower) / 0.02
    assert np.isclose(np.sum(gradient * direction), slope, rtol=1e-2)


def test_SSIM_of_small_image_raises():
    image = jp.zeros((10, 32, 3))
    with pytest.raises(ValueError):
        paz.image.compute_SSIM(image, image)


def test_PSNR_and_SSIM_compile_once():
    image_0, image_1 = make_image_pair((2, 32, 32, 3))
    for compute in (paz.image.compute_PSNR, paz.image.compute_SSIM):
        jitted = jax.jit(compute)
        jitted(image_0, image_1)
        jitted(image_1, image_0)
        assert jitted._cache_size() == 1


def translate_image(image, translation):
    matrix = paz.SE3.translation(jp.append(translation, 0.0))
    return paz.image.affine_transform(image, matrix)


def test_affine_transform_translates_impulse():
    image = jp.zeros((9, 9, 3)).at[4, 4].set(jp.array([1.0, 2.0, 3.0]))
    translated = translate_image(image, jp.array([2.0, -1.0]))
    expected = jp.zeros((9, 9, 3)).at[2, 5].set(jp.array([1.0, 2.0, 3.0]))
    assert jp.allclose(translated, expected)


def test_affine_transform_translation_gradient_matches_finite_difference():
    image = jp.zeros((9, 9, 1)).at[4, 4].set(1.0)
    weights = jp.arange(81.0).reshape(9, 9, 1)

    def loss(translation):
        return jp.sum(translate_image(image, translation) * weights)

    translation = jp.array([0.3, 0.2])
    step = jp.array([[1e-2, 0.0], [0.0, 1e-2]])
    gradient = jax.grad(loss)(translation)
    forward = jax.vmap(loss)(translation + step)
    backward = jax.vmap(loss)(translation - step)
    finite_difference = (forward - backward) / 2e-2
    assert jp.all(gradient != 0.0)
    assert jp.allclose(gradient, finite_difference, atol=1e-2)


def test_read_pixels_reads_rows_and_columns():
    image = jp.arange(12.0).reshape(3, 4)
    pixels = jp.array([[0, 0], [3, 0], [1, 2]])
    assert paz.image.read_pixels(image, pixels).tolist() == [0.0, 3.0, 9.0]


def test_read_pixels_keeps_channels_and_dtype():
    image = jp.arange(24).reshape(2, 4, 3) % 2 == 0
    values = paz.image.read_pixels(image, jp.array([[3, 1], [0, 0]]))
    assert values.dtype == bool
    assert values.shape == (2, 3)
    assert jp.array_equal(values, jp.stack([image[1, 3], image[0, 0]]))
