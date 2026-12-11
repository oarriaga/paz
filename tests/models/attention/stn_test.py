import jax
import jax.numpy as jp
import paz
from paz.models.attention.stn import batch_transform


def test_STN_builds_and_runs_with_defaults():
    model = paz.models.STN()
    images = jax.random.uniform(jax.random.PRNGKey(0), (2, 40, 40, 1))
    scores = jax.jit(model)(images)
    assert scores.shape == (2, 10)
    assert jp.all(jp.isfinite(scores))
    assert jp.allclose(jp.sum(scores, axis=1), 1.0, atol=1e-5)


def translate_images(images, translations):
    rotations = jp.tile(jp.eye(2), (len(translations), 1, 1))
    matrices = jax.vmap(paz.SE2.to_affine_matrix)(rotations, translations)
    return batch_transform(images, matrices)


def test_batch_transform_translates_with_SE2_matrices():
    values = jp.array([1.0, 2.0, 3.0])
    images = jp.zeros((1, 9, 9, 3)).at[0, 4, 4].set(values)
    translated = translate_images(images, jp.array([[2.0, -1.0]]))
    expected = jp.zeros((1, 9, 9, 3)).at[0, 2, 5].set(values)
    assert jp.allclose(translated, expected)


def test_batch_transform_translation_gradient_is_nonzero():
    images = jp.zeros((1, 9, 9, 1)).at[0, 4, 4].set(1.0)
    weights = jp.arange(81.0).reshape(1, 9, 9, 1)

    def loss(translations):
        return jp.sum(translate_images(images, translations) * weights)

    gradient = jax.grad(loss)(jp.array([[0.3, 0.2]]))
    assert jp.all(gradient != 0.0)
