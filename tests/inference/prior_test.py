import inspect

import jax
import jax.numpy as jp
import pytest

import paz
from paz.inference.prior import Prior


def test_prior_invalid_distribution_raises():
    with pytest.raises(ValueError):
        Prior("not-a-distribution")


def test_prior_log_prob_matches_distribution():
    distribution = paz.distributions.Normal(0.0, 1.0)
    prior = Prior(distribution, name="x")
    forward_sample = jp.array(0.5)
    log_prob = prior.log_prob(forward_sample)
    expected = distribution.log_prob(forward_sample)
    assert jp.isclose(log_prob, expected)


def test_prior_log_prob_inverse_adds_jacobian():
    distribution = paz.distributions.Normal(0.0, 1.0)
    bijector = paz.bijectors.Exp()
    prior = Prior(distribution, bijector=bijector, name="x")
    inverse_sample = jp.array(0.2)
    forward_sample = bijector(inverse_sample)
    expected = distribution.log_prob(forward_sample)
    expected = expected + bijector.forward_log_det_jacobian(inverse_sample)
    log_prob = prior.log_prob_inverse(inverse_sample)
    assert jp.isclose(log_prob, expected)


def test_prior_sample_inverse_single_shape():
    prior = Prior(paz.distributions.Normal(0.0, 1.0), name="x")
    sample = prior.sample_inverse(jax.random.PRNGKey(0), num_samples=1)
    assert sample.shape == ()


def test_prior_sample_batch_shape():
    prior = Prior(paz.distributions.Normal(0.0, 1.0), name="x")
    sample = prior.sample(jax.random.PRNGKey(1), num_samples=3)
    assert sample.shape == (3,)


def test_prior_fit_bijector_returns_prior():
    bijector = paz.bijectors.Chain(
        [paz.bijectors.Shift(0.0), paz.bijectors.Scale(1.0)]
    )
    normal = paz.distributions.Normal(0.0, 1.0)
    prior = Prior(normal, bijector=bijector, name="x")
    target = paz.distributions.Normal(5.0, 0.2)
    before_value = prior.bijector.inverse(jp.array(1.0))
    new_prior, losses = prior.fit_bijector(
        jax.random.PRNGKey(2),
        target,
        num_samples=256,
        num_steps=50,
        print=False,
        return_losses=True,
    )
    assert len(losses) == 50
    after_value = new_prior.bijector.inverse(jp.array(1.0))
    assert not jp.allclose(before_value, after_value)


def test_prior_fit_bijector_updates_distribution():
    bijector = paz.bijectors.Chain(
        [paz.bijectors.Shift(0.0), paz.bijectors.Scale(1.0)]
    )
    normal = paz.distributions.Normal(0.0, 1.0)
    prior = Prior(normal, bijector=bijector, name="x")
    target = paz.distributions.Normal(5.0, 0.2)
    fitted_prior = prior.fit_bijector(
        jax.random.PRNGKey(1),
        target,
        num_samples=128,
        num_steps=10,
        print=False,
    )
    assert fitted_prior.distribution is target


def test_prior_log_det_covers_vector_event():
    # Scaling 5 coordinates by 2 changes the volume by 2**5.
    normal = paz.distributions.Normal(jp.zeros(5), 1.0)
    independent = paz.distributions.Independent(normal, 1)
    prior = Prior(independent, bijector=paz.bijectors.Scale(2.0), name="x")
    trace = prior.trace_inverse(jp.zeros(5))
    expected = independent.log_prob(jp.zeros(5)) + 5.0 * jp.log(2.0)
    assert trace.log_probs.shape == ()
    assert jp.isclose(trace.log_prob, expected)
    broadcast = paz.bijectors.Scale(jp.array([2.0]))
    prior = Prior(independent, bijector=broadcast, name="x")
    trace = prior.trace_inverse(jp.zeros(5))
    assert jp.isclose(trace.log_prob, expected)


def test_prior_vector_bijector_on_scalar_events_raises():
    normal = paz.distributions.Normal(jp.zeros(3), 1.0)
    bijector = paz.bijectors.Invert(paz.bijectors.SoftmaxCentered())
    prior = Prior(normal, bijector=bijector, name="x")
    with pytest.raises(ValueError, match="vector events"):
        prior.log_prob_inverse(jp.array([0.2, 0.3, 0.5]))


def test_prior_log_prob_is_total_of_trace():
    normal = paz.distributions.Normal(jp.zeros(3), 1.0)
    prior = Prior(normal, bijector=paz.bijectors.Exp(), name="x")
    values = jp.array([0.1, 0.2, 0.3])
    trace, trace_inverse = prior.trace(values), prior.trace_inverse(values)
    assert trace._fields == ("sample", "log_probs", "log_prob")
    assert trace.log_probs.shape == (3,)
    assert jp.array_equal(trace.sample.x, values)
    assert jp.array_equal(trace_inverse.sample.x, jp.exp(values))
    assert prior.log_prob(values).shape == ()
    assert prior.log_prob(values) == trace.log_prob
    assert prior.log_prob_inverse(values) == trace_inverse.log_prob


def test_prior_log_prob_matches_closed_form():
    # log N(x; 0, 1) = -x^2/2 - log(2 pi)/2, and log|d exp(u)/du| = u.
    normal = paz.distributions.Normal(0.0, 1.0)
    prior = Prior(normal, bijector=paz.bijectors.Exp(), name="x")
    constant = -0.5 * jp.log(2.0 * jp.pi)
    values = jp.array([0.5, 1.0])
    expected = 2.0 * constant - 0.5 * (0.25 + 1.0)
    assert jp.isclose(prior.log_prob(values), expected)
    expected = 2.0 * constant - 0.5 * (jp.exp(1.0) + jp.exp(2.0)) + 1.5
    assert jp.isclose(prior.log_prob_inverse(values), expected)


def test_prior_log_prob_shows_its_arguments():
    prior = Prior(paz.distributions.Normal(0.0, 1.0), name="x")
    log_prob, log_prob_inverse = prior.log_prob, prior.log_prob_inverse
    assert log_prob.__name__ == "log_prob"
    assert log_prob_inverse.__name__ == "log_prob_inverse"
    assert str(inspect.signature(log_prob)) == "(forward_sample)"
    assert str(inspect.signature(log_prob_inverse)) == "(inverse_sample)"
