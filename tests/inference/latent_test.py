import jax
import jax.numpy as jp
import pytest

import paz
from paz.inference.latent import Latent


def test_latent_invalid_callable_raises():
    with pytest.raises(ValueError):
        Latent("not-callable")


def test_latent_log_prob_matches_distribution():
    def distribution_fn(mu):
        return paz.distributions.Normal(mu, 1.0)

    latent = Latent(distribution_fn, name="x")()
    forward_sample = jp.array(0.5)
    mu = jp.array(0.1)
    log_prob = latent.log_prob(forward_sample, mu)
    expected = paz.distributions.Normal(mu, 1.0).log_prob(forward_sample)
    assert jp.isclose(log_prob, expected)


def test_latent_log_prob_inverse_adds_jacobian():
    def distribution_fn(mu):
        return paz.distributions.Normal(mu, 1.0)

    bijector = paz.bijectors.Exp()
    latent = Latent(distribution_fn, bijector=bijector, name="x")()
    inverse_sample = jp.array(0.2)
    mu = jp.array(0.1)
    forward_sample = bijector(inverse_sample)
    expected = paz.distributions.Normal(mu, 1.0).log_prob(forward_sample)
    expected = expected + bijector.forward_log_det_jacobian(inverse_sample)
    log_prob = latent.log_prob_inverse(inverse_sample, mu)
    assert jp.isclose(log_prob, expected)


def test_latent_log_det_covers_vector_event():
    def distribution_fn(mu):
        normal = paz.distributions.Normal(mu * jp.ones(5), 1.0)
        return paz.distributions.Independent(normal, 1)

    latent = Latent(distribution_fn, bijector=paz.bijectors.Exp(), name="x")()
    inverse_sample, mu = jp.linspace(-1.0, 1.0, 5), jp.array(0.1)
    forward_sample = jp.exp(inverse_sample)
    expected = distribution_fn(mu).log_prob(forward_sample)
    expected = expected + inverse_sample.sum()
    trace = latent.trace_inverse(inverse_sample, mu)
    assert trace.log_probs.shape == ()
    assert jp.isclose(trace.log_prob, expected)


def test_latent_sample_inverse_batch_shape():
    def distribution_fn(mu):
        return paz.distributions.Normal(mu, 1.0)

    latent = Latent(distribution_fn, name="x")()
    sample = latent.sample_inverse(jax.random.PRNGKey(0), 3, jp.array(0.0))
    assert sample.shape == (3,)


def test_latent_sample_single_shape():
    def distribution_fn(mu):
        return paz.distributions.Normal(mu, 1.0)

    latent = Latent(distribution_fn, name="x")()
    sample = latent.sample(jax.random.PRNGKey(1), 1, jp.array(0.0))
    assert sample.shape == ()


def test_latent_builder_called_twice_keeps_separate_edges():
    def distribution_fn(mu):
        return paz.distributions.Normal(mu, 1.0)

    parent_a = Latent(lambda: paz.distributions.Normal(0.0, 1.0), name="a")()
    parent_b = Latent(lambda: paz.distributions.Normal(0.0, 1.0), name="b")()
    build_latent = Latent(distribution_fn, name="z")
    latent_a, latent_b = build_latent(parent_a), build_latent(parent_b)
    assert [edge.name for edge in latent_a.edges] == ["a"]
    assert [edge.name for edge in latent_b.edges] == ["b"]


def test_latent_log_prob_is_total_of_trace():
    def distribution_fn(mu):
        return paz.distributions.Normal(mu, 1.0)

    latent = Latent(distribution_fn, paz.bijectors.Exp(), "x")()
    args = (jp.array([0.1, 0.2, 0.3]), jp.array(0.1))
    assert latent.trace(*args).log_probs.shape == (3,)
    assert latent.log_prob(*args).shape == ()
    assert latent.log_prob(*args) == latent.trace(*args).log_prob
    log_prob_inverse = latent.log_prob_inverse(*args)
    assert log_prob_inverse == latent.trace_inverse(*args).log_prob


def test_latent_log_prob_matches_closed_form():
    # With mu = 1: log N(x; mu, 1) = -(x - mu)^2/2 - log(2 pi)/2. The affine
    # bijector x = 2 u adds log(2) for each of the two elements.
    def distribution_fn(mu):
        return paz.distributions.Normal(mu, 1.0)

    latent = Latent(distribution_fn, paz.bijectors.Scale(2.0), "x")()
    values, mu = jp.array([0.5, 1.5]), jp.array(1.0)
    expected = -jp.log(2.0 * jp.pi) - 0.5 * (0.25 + 0.25)
    assert jp.isclose(latent.log_prob(values, mu), expected)
    expected = -jp.log(2.0 * jp.pi) - 0.5 * (0.0 + 4.0) + 2.0 * jp.log(2.0)
    assert jp.isclose(latent.log_prob_inverse(values, mu), expected)
