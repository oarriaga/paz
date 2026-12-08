import jax.numpy as jp

import paz


def ssim(y_true, y_pred, max_value=1.0):
    """Structural dissimilarity `1 - SSIM`, averaged over the batch."""
    return 1.0 - jp.mean(paz.image.compute_SSIM(y_true, y_pred, max_value))
