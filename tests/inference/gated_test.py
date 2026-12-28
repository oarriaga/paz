import jax
import jax.numpy as jp
import pytest

import paz
from paz.inference.gated import Gated


PROBS = jp.array([0.25, 0.5, 0.25])


def build_choice():
    return paz.distributions.Categorical(probs=PROBS, dtype=jp.float32)


def test_gated_invalid_callable_raises():
    with pytest.raises(ValueError):
        Gated("not-callable")


def test_gated_off_samples_zero_with_zero_log_prob():
    gated = Gated(build_choice, name="x")()
    sample = gated.sample(jax.random.PRNGKey(0), 1, jp.array(0.0))
    log_prob = gated.log_prob(sample, jp.array(0.0))
    assert sample == 0.0
    assert jp.isclose(log_prob, 0.0)


def test_gated_on_matches_inner_distribution():
    gated = Gated(build_choice, name="x")()
    log_prob = gated.log_prob(jp.array(2.0), jp.array(1.0))
    expected = build_choice().log_prob(jp.array(2.0))
    assert jp.isclose(log_prob, expected)


def test_gated_inside_pgm_scores_both_branches():
    bernoulli = paz.distributions.Bernoulli(probs=0.5, dtype=jp.float32)
    include = paz.Prior(bernoulli, name="include")
    choice = Gated(build_choice, name="choice")(include)
    model = paz.PGM([include], [include, choice], "gated")
    for seed in range(4):
        values = model.sample(jax.random.PRNGKey(seed))
        expected = jp.log(0.5)
        if values.include == 1.0:
            expected = expected + build_choice().log_prob(values.choice)
        log_prob = model.prior.log_prob(values)
        assert jp.isclose(log_prob, expected)


def test_gated_log_prob_is_total_of_trace():
    gated = Gated(build_choice, name="x")()
    args = (jp.array(2.0), jp.array(1.0))
    assert gated.log_prob(*args) == gated.trace(*args).log_prob
    log_prob_inverse = gated.log_prob_inverse(*args)
    assert log_prob_inverse == gated.trace_inverse(*args).log_prob


def test_gated_log_prob_matches_closed_form():
    # Off, all mass is at 0. On, the value 1 has probability 0.5. The gate
    # has no bijector, so both spaces agree.
    gated = Gated(build_choice, name="x")()
    off, on = jp.array(0.0), jp.array(1.0)
    assert jp.isclose(gated.log_prob(jp.array(0.0), off), 0.0)
    assert jp.isclose(gated.log_prob(jp.array(1.0), on), jp.log(0.5))
    assert jp.isclose(gated.log_prob_inverse(jp.array(1.0), on), jp.log(0.5))
