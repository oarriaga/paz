import jax
import jax.numpy as jp
import numpy as np

import paz


def test_ssim_is_zero_for_identical_images():
    image = jax.random.uniform(jax.random.key(0), (2, 32, 32, 3))
    assert np.isclose(paz.losses.ssim(image, image), 0.0, atol=1e-6)


def test_ssim_is_one_minus_mean_SSIM():
    keys = jax.random.split(jax.random.key(0))
    y_true = jax.random.uniform(keys[0], (2, 32, 32, 3))
    y_pred = jax.random.uniform(keys[1], (2, 32, 32, 3))
    expected = 1.0 - jp.mean(paz.image.compute_SSIM(y_true, y_pred))
    assert np.isclose(paz.losses.ssim(y_true, y_pred), expected)
