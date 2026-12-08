"""LPIPS checks against `lpips==0.1.4` (torch 2.9.0, torchvision 0.24.0).

The reference distances were computed once with `normalize=True` on the
pairs of `make_pair`. To recompute them live, install `lpips` and run

    LPIPS_REFERENCE=1 PAZ_WEIGHTS_TEST=1 pytest tests/models/perceptual
"""
import os

os.environ.setdefault("KERAS_BACKEND", "jax")

import jax
import jax.numpy as jp
import numpy as np
import pytest

from paz.models import LPIPS, MaskedLPIPS, LPIPSAlexNet, LPIPSVGG16

# Reduced-precision float32 matmuls on GPU drift past the tolerances below.
jax.config.update("jax_default_matmul_precision", "highest")

NO_REFERENCE = os.environ.get("LPIPS_REFERENCE") != "1"
BUILDERS = {"alex": LPIPSAlexNet, "vgg": LPIPSVGG16}
REFERENCES = [
    ("alex", (64, 64), [0.016261104494333267, 0.018174991011619568]),
    ("alex", (100, 77), [0.02558259107172489, 0.020608171820640564]),
    ("alex", (224, 224), [0.04262343421578407, 0.035935550928115845]),
    ("vgg", (64, 64), [0.04557729884982109, 0.0481003075838089]),
    ("vgg", (100, 77), [0.057204727083444595, 0.05568583682179451]),
    ("vgg", (224, 224), [0.0640709176659584, 0.06782202422618866]),
]


def make_pair(size, seed=0):
    random = np.random.RandomState(seed)
    shape = (2, *size, 3)
    image_0 = random.uniform(0, 1, shape).astype("float32")
    noise = random.normal(0, 1, shape).astype("float32")
    return image_0, np.clip(image_0 + 0.1 * noise, 0, 1)


@pytest.fixture(scope="module", params=["alex", "vgg"])
def untrained(request):
    return BUILDERS[request.param](weights=None)


@pytest.fixture(scope="module")
def pretrained():
    return LPIPSAlexNet()


@pytest.mark.weights
@pytest.mark.parametrize("network, size, reference", REFERENCES)
def test_matches_reference_values(network, size, reference):
    compute = LPIPS(BUILDERS[network]())
    distances = compute(*make_pair(size))
    assert np.allclose(distances, reference, rtol=1e-4, atol=1e-5)


@pytest.mark.weights
@pytest.mark.skipif(NO_REFERENCE, reason="set LPIPS_REFERENCE=1")
@pytest.mark.parametrize("network", ["alex", "vgg"])
def test_matches_live_reference(network):
    import lpips
    import torch

    image_0, image_1 = make_pair((100, 77), seed=1)
    reference = lpips.LPIPS(net=network, verbose=False).eval()
    tensors = [torch.tensor(x).permute(0, 3, 1, 2) for x in (image_0, image_1)]
    with torch.no_grad():
        expected = reference(*tensors, normalize=True).numpy().ravel()
    distances = LPIPS(BUILDERS[network]())(image_0, image_1)
    assert np.allclose(distances, expected, rtol=1e-4, atol=1e-5)


def test_identical_images_have_zero_distance(untrained):
    image_0, _ = make_pair((64, 64))
    assert np.all(LPIPS(untrained)(image_0, image_0) == 0.0)


def test_distance_is_symmetric(untrained):
    image_0, image_1 = make_pair((64, 64))
    compute = LPIPS(untrained)
    forward, backward = compute(image_0, image_1), compute(image_1, image_0)
    assert np.allclose(forward, backward, atol=1e-7)


def test_full_mask_equals_unmasked(untrained):
    image_0, image_1 = make_pair((100, 77))
    mask = np.ones((2, 100, 77), dtype=bool)
    masked = MaskedLPIPS(untrained)(image_0, image_1, mask)
    assert np.allclose(masked, LPIPS(untrained)(image_0, image_1), atol=1e-7)


@pytest.mark.weights
def test_mask_weights_changes_inside_over_outside(pretrained):
    image_0, image_1 = make_pair((224, 224))
    mask = np.zeros((2, 224, 224), "float32")
    mask[:, :, :112] = 1.0
    changed_inside, changed_outside = image_1.copy(), image_1.copy()
    changed_inside[:, :, :56] = 1.0 - image_1[:, :, :56]
    changed_outside[:, :, 168:] = 1.0 - image_1[:, :, 168:]
    compute = MaskedLPIPS(pretrained)
    base = compute(image_0, image_1, mask)
    inside = compute(image_0, changed_inside, mask) - base
    outside = compute(image_0, changed_outside, mask) - base
    assert np.all(inside > 10 * np.abs(outside))


def test_too_small_images_raise(untrained):
    image_0, image_1 = make_pair((12, 12))
    with pytest.raises(ValueError):
        LPIPS(untrained)(image_0, image_1)


def test_same_shape_does_not_recompile(untrained):
    image_0, image_1 = make_pair((64, 64))
    compute = LPIPS(untrained)
    compute(image_0, image_1)
    compute(image_1, image_0)
    assert compute._cache_size() == 1


def test_gradient_is_finite(untrained):
    image_0, image_1 = make_pair((64, 64))
    compute = LPIPS(untrained)
    gradient = jax.grad(lambda x: jp.sum(compute(image_0, x)))(image_1)
    assert np.all(np.isfinite(gradient))
    assert np.any(gradient != 0.0)
