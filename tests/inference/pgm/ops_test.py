import jax
import jax.numpy as jp
import paz
import pytest

from paz.inference.latent_space import to_forward_samples
from paz.inference.observable import Observable
from paz.inference.pgm import PGM
from paz.inference.prior import Prior


def test_sample_inverse_no_double_sampling():
    num_groups = 3

    def group_prior(mu, sigma):
        return paz.distributions.Independent(
            paz.distributions.Normal(jp.full(num_groups, mu), jp.abs(sigma)),
            reinterpreted_batch_ndims=1,
        )

    mu = paz.Prior(paz.distributions.Normal(0.0, 1.0), name="mu")
    sigma = paz.Prior(paz.distributions.Normal(0.0, 1.0), name="sigma")
    groups = paz.Latent(group_prior, name="groups")(mu, sigma)

    def likelihood(group_params):
        return paz.distributions.Normal(group_params, 0.1)

    y_obs = paz.Observable(likelihood, name="y_obs")(groups)
    model = paz.PGM([mu, sigma], [y_obs], "test")

    key = jax.random.PRNGKey(0)
    inverse_sample = model.sample_inverse(key, num_samples=1)

    assert hasattr(inverse_sample, "mu")
    assert hasattr(inverse_sample, "sigma")
    assert hasattr(inverse_sample, "groups")
    assert not hasattr(inverse_sample, "y_obs")

    assert inverse_sample.mu.shape == ()
    assert inverse_sample.sigma.shape == ()
    assert inverse_sample.groups.shape == (num_groups,)


def test_sample_forward_all_nodes():
    num_groups = 3

    def group_prior(mu, sigma):
        return paz.distributions.Independent(
            paz.distributions.Normal(jp.full(num_groups, mu), jp.abs(sigma)),
            reinterpreted_batch_ndims=1,
        )

    mu = paz.Prior(paz.distributions.Normal(0.0, 1.0), name="mu")
    sigma = paz.Prior(paz.distributions.Normal(0.0, 1.0), name="sigma")
    groups = paz.Latent(group_prior, name="groups")(mu, sigma)

    def likelihood(group_params):
        return paz.distributions.Normal(group_params, 0.1)

    y_obs = paz.Observable(likelihood, name="y_obs")(groups)
    model = paz.PGM([mu, sigma], [y_obs], "test")

    key = jax.random.PRNGKey(0)
    forward_sample = model.sample(key, num_samples=1)

    assert hasattr(forward_sample, "mu")
    assert hasattr(forward_sample, "sigma")
    assert hasattr(forward_sample, "groups")
    assert hasattr(forward_sample, "y_obs")

    assert forward_sample.mu.shape == ()
    assert forward_sample.sigma.shape == ()
    assert forward_sample.groups.shape == (num_groups,)
    assert forward_sample.y_obs.shape == (num_groups,)


def test_filtering_consistency_batched():
    num_groups = 3
    num_samples = 10

    def group_prior(mu, sigma):
        return paz.distributions.Independent(
            paz.distributions.Normal(jp.full(num_groups, mu), jp.abs(sigma)),
            reinterpreted_batch_ndims=1,
        )

    mu = paz.Prior(paz.distributions.Normal(0.0, 1.0), name="mu")
    sigma = paz.Prior(paz.distributions.Normal(0.0, 1.0), name="sigma")
    groups = paz.Latent(group_prior, name="groups")(mu, sigma)

    def likelihood(group_params):
        return paz.distributions.Normal(group_params, 0.1)

    y_obs = paz.Observable(likelihood, name="y_obs")(groups)
    model = paz.PGM([mu, sigma], [y_obs], "test")

    key = jax.random.PRNGKey(0)

    inverse_samples = model.sample_inverse(key, num_samples=num_samples)
    assert inverse_samples.mu.shape == (num_samples,)
    assert inverse_samples.sigma.shape == (num_samples,)
    assert inverse_samples.groups.shape == (num_samples, num_groups)

    key, subkey = jax.random.split(key)
    forward_samples = model.sample(subkey, num_samples=num_samples)
    assert forward_samples.mu.shape == (num_samples,)
    assert forward_samples.sigma.shape == (num_samples,)
    assert forward_samples.groups.shape == (num_samples, num_groups)
    assert forward_samples.y_obs.shape == (num_samples, num_groups)


def test_sample_forward_simple_model():
    mean = paz.Prior(paz.distributions.Normal(0.0, 1.0), name="mean")
    stdv = paz.Prior(paz.distributions.Normal(0.0, 1.0), name="stdv")

    def likelihood(mu, sigma):
        return paz.distributions.Normal(mu, jp.abs(sigma))

    y_obs = paz.Observable(likelihood, name="y_obs")(mean, stdv)
    model = paz.PGM([mean, stdv], [y_obs], "simple")

    key = jax.random.PRNGKey(0)
    sample = model.sample(key, num_samples=1)

    assert hasattr(sample, "mean")
    assert hasattr(sample, "stdv")
    assert hasattr(sample, "y_obs")
    assert sample.mean.shape == ()
    assert sample.stdv.shape == ()
    assert sample.y_obs.shape == ()


def test_sample_forward_simple_model_batched():
    mean = paz.Prior(paz.distributions.Normal(0.0, 1.0), name="mean")
    stdv = paz.Prior(paz.distributions.Normal(0.0, 1.0), name="stdv")

    def likelihood(mu, sigma):
        return paz.distributions.Normal(mu, jp.abs(sigma))

    y_obs = paz.Observable(likelihood, name="y_obs")(mean, stdv)
    model = paz.PGM([mean, stdv], [y_obs], "simple")

    key = jax.random.PRNGKey(0)
    num_samples = 10
    sample = model.sample(key, num_samples=num_samples)

    assert sample.mean.shape == (num_samples,)
    assert sample.stdv.shape == (num_samples,)
    assert sample.y_obs.shape == (num_samples,)


def test_sample_forward_hierarchical_regression():
    num_groups = 5
    num_samples = 10

    def slope_prior(mu_slope, sigma_slope):
        loc = jp.full(num_groups, mu_slope)
        normal = paz.distributions.Normal(loc, sigma_slope)
        return paz.distributions.Independent(normal, 1)

    def intercept_prior(mu_intercept, sigma_intercept):
        loc = jp.full(num_groups, mu_intercept)
        normal = paz.distributions.Normal(loc, sigma_intercept)
        return paz.distributions.Independent(normal, 1)

    mu_slope = paz.Prior(paz.distributions.Normal(0.0, 1.0), name="mu_slope")
    standard = paz.distributions.Normal(0.0, 1.0)
    mu_intercept = paz.Prior(standard, name="mu_intercept")
    sigma_slope = paz.Prior(standard, name="sigma_slope")
    sigma_intercept = paz.Prior(standard, name="sigma_intercept")

    slopes = paz.Latent(slope_prior, name="slopes")(mu_slope, sigma_slope)
    intercepts = paz.Latent(intercept_prior, name="intercepts")(
        mu_intercept, sigma_intercept
    )

    X = jp.linspace(0, 1, 50)
    group_idx = jp.repeat(jp.arange(num_groups), 10)

    def likelihood(slopes, intercepts):
        means = slopes[group_idx] * X + intercepts[group_idx]
        return paz.distributions.Normal(means, 0.1)

    y_obs = paz.Observable(likelihood, name="y_obs")(slopes, intercepts)
    priors = [mu_slope, mu_intercept, sigma_slope, sigma_intercept]
    model = paz.PGM(priors, [y_obs], "hierarchical_regression")

    key = jax.random.PRNGKey(42)
    sample = model.sample(key, num_samples=num_samples)

    assert sample.mu_slope.shape == (num_samples,)
    assert sample.mu_intercept.shape == (num_samples,)
    assert sample.slopes.shape == (num_samples, num_groups)
    assert sample.intercepts.shape == (num_samples, num_groups)
    assert sample.y_obs.shape == (num_samples, 50)


def build_bijected_prior_model():
    low, high = 0.1, 1.0
    affine = [paz.bijectors.Shift(low), paz.bijectors.Scale(high - low)]
    bijector = paz.bijectors.Chain(affine + [paz.bijectors.Sigmoid()])
    x = Prior(paz.distributions.Uniform(low, high), bijector=bijector, name="x")
    return PGM([x], [x], "single_prior"), bijector, (low, high)


def build_two_observables_model():
    obs1 = jp.array([0.5, 0.6, 0.7])
    obs2 = jp.array([1.5, 1.6, 1.7])

    low, high = 0.1, 1.0
    affine = [paz.bijectors.Shift(low), paz.bijectors.Scale(high - low)]
    bijector = paz.bijectors.Chain(affine + [paz.bijectors.Sigmoid()])

    mean = Prior(paz.distributions.Normal(0.0, 1.0), name="mean")
    uniform = paz.distributions.Uniform(low, high)
    stdv = Prior(uniform, bijector=bijector, name="stdv")

    def likelihood1(mean, stdv):
        return paz.distributions.Normal(mean, stdv)

    def likelihood2(mean, stdv):
        return paz.distributions.Normal(mean + 1, stdv)

    y1 = Observable(likelihood1, name="y1")(mean, stdv)
    y2 = Observable(likelihood2, name="y2")(mean, stdv)
    data = {"y1": obs1, "y2": obs2}
    return PGM([mean, stdv], [y1, y2], "two_observables"), data


def build_single_observable_model():
    observations = jp.array([0.5, 0.6, 0.7])
    mean = Prior(paz.distributions.Normal(0.0, 1.0), name="mean")

    def likelihood(mean):
        return paz.distributions.Normal(mean, 1.0)

    y = Observable(likelihood, name="y")(mean)
    return PGM([mean], [y], "single_observable"), observations


def test_prior_log_prob_fwd_matches_distribution():
    model, bijector, (low, high) = build_bijected_prior_model()
    key = jax.random.PRNGKey(1)
    theta_inv = model.prior.sample_inverse(key)
    theta_fwd = to_forward_samples(model.prior.latent_space, theta_inv)
    expected_fwd = paz.distributions.Uniform(low, high).log_prob(theta_fwd.x)
    actual_fwd = model.prior.log_prob(theta_fwd)
    actual_inv = model.prior.log_prob_inverse(theta_inv)
    expected_inv = expected_fwd + bijector.forward_log_det_jacobian(theta_inv.x)
    assert jp.isclose(actual_fwd, expected_fwd)
    assert jp.isclose(actual_inv, expected_inv)


def test_prior_sample_forward_respects_bounds():
    model, _, (low, high) = build_bijected_prior_model()
    key = jax.random.PRNGKey(2)
    samples = model.prior.sample(key, num_samples=1000)
    assert samples.x.min() >= low
    assert samples.x.max() <= high


def test_likelihood_log_prob_matches_observables():
    model, data = build_two_observables_model()
    key = jax.random.PRNGKey(3)
    theta_inv = model.sample_inverse(key)
    theta = to_forward_samples(model.prior.latent_space, theta_inv)
    y1 = paz.distributions.Normal(theta.mean, theta.stdv)
    y2 = paz.distributions.Normal(theta.mean + 1, theta.stdv)
    expected = y1.log_prob(data["y1"]).sum() + y2.log_prob(data["y2"]).sum()
    actual = model.likelihood.log_prob_inverse(theta_inv, data)
    assert jp.isclose(actual, expected)


def test_likelihood_accepts_forward_samples_and_list_data():
    model, data = build_two_observables_model()
    key = jax.random.PRNGKey(4)
    theta_inv = model.prior.sample_inverse(key)
    theta_fwd = to_forward_samples(model.prior.latent_space, theta_inv)
    data_list = [data["y1"], data["y2"]]
    inv_log_prob = model.likelihood.log_prob_inverse(theta_inv, data)
    fwd_log_prob = model.likelihood.log_prob(theta_fwd, data_list)
    assert jp.isclose(inv_log_prob, fwd_log_prob)


def test_likelihood_accepts_single_output_value():
    model, observations = build_single_observable_model()
    key = jax.random.PRNGKey(5)
    theta_inv = model.sample_inverse(key)
    expected = model.likelihood.log_prob_inverse(theta_inv, {"y": observations})
    actual = model.likelihood.log_prob_inverse(theta_inv, observations)
    assert jp.isclose(actual, expected)


def test_likelihood_rejects_single_value_for_multi_output():
    model, data = build_two_observables_model()
    key = jax.random.PRNGKey(6)
    theta_inv = model.sample_inverse(key)
    with pytest.raises(TypeError):
        model.likelihood.log_prob_inverse(theta_inv, data["y1"])


def test_likelihood_scores_observable_without_parents():
    normal = paz.distributions.Normal(0.0, 1.0)
    mu = Prior(normal, name="mu")
    y = Observable(lambda mu: paz.distributions.Normal(mu, 1.0), name="y")(mu)
    z = Observable(lambda: normal, name="z")()
    likelihood = PGM([mu], [y, z], "parentless_observable").likelihood
    trace = likelihood.trace({"mu": 0.0}, {"y": 0.0, "z": 3.0})
    assert jp.isclose(trace.log_probs["z"], normal.log_prob(3.0))
    expected = normal.log_prob(jp.array([0.0, 3.0])).sum()
    assert jp.isclose(trace.log_prob, expected)


def test_sample_inverse_draws_children_from_forward_parents():
    def x_distribution(scale):
        return paz.distributions.Normal(0.0, scale)

    uniform = paz.distributions.Uniform(100.0, 101.0)
    scale = Prior(uniform, paz.bijectors.Exp(), "scale")
    x = paz.Latent(x_distribution, name="x")(scale)
    y = Observable(lambda x: paz.distributions.Normal(x, 1.0), name="y")(x)
    model = PGM([scale], [y], "scaled_child")
    key = jax.random.PRNGKey(0)
    inverse_samples = model.sample_inverse(key, 20_000)
    assert jp.isclose(inverse_samples.x.std(), 100.5, rtol=0.05)
    forward_scale = model.sample(key, 20_000).scale
    assert jp.allclose(inverse_samples.scale, jp.log(forward_scale))


def test_prior_sample_inverse_applies_child_bijector():
    def x_distribution(high):
        return paz.distributions.Uniform(0.0, high)

    high = Prior(paz.distributions.Uniform(1.0, 2.0), name="high")
    x = paz.Latent(x_distribution, paz.bijectors.Exp(), "x")(high)
    y = Observable(lambda x: paz.distributions.Normal(x, 1.0), name="y")(x)
    prior = PGM([high], [y], "bijected_child").prior
    key = jax.random.PRNGKey(0)
    forward_samples = prior.sample(key, 100)
    inverse_samples = prior.sample_inverse(key, 100)
    assert jp.allclose(inverse_samples.x, jp.log(forward_samples.x))
    assert jp.all(forward_samples.x < forward_samples.high)


def test_sample_inverse_draws_root_latent_missing_from_inputs():
    normal = paz.distributions.Normal(0.0, 1.0)
    mu = Prior(normal, name="mu")
    sigma = Prior(paz.distributions.Uniform(1.0, 2.0), name="sigma")
    y = Observable(paz.distributions.Normal, name="y")(mu, sigma)
    model = PGM([mu], [y], "missing_input")
    inverse_samples = model.sample_inverse(jax.random.PRNGKey(0), 50)
    assert inverse_samples.sigma.shape == (50,)


def build_equal_length_vectors_model():
    normal = paz.distributions.Normal(jp.zeros(3), 1.0)
    a = Prior(normal, name="a")
    b = Prior(normal, name="b")
    y = Observable(lambda a, b: paz.distributions.Normal(a + b, 1.0), name="y")
    return PGM([a, b], [y(a, b)], "equal_length_vectors")


def test_log_prob_rejects_many_samples_and_names_the_latent():
    model = build_equal_length_vectors_model()
    data = {"y": jp.zeros(3)}
    samples = model.prior.sample_inverse(jax.random.PRNGKey(0), 5)
    with pytest.raises(ValueError, match="'a' has shape \\(5, 3\\)"):
        model.prior.log_prob_inverse(samples)
    with pytest.raises(ValueError, match="jax.vmap"):
        model.prior.log_prob(samples)
    with pytest.raises(ValueError, match="jax.vmap"):
        model.likelihood.log_prob_inverse(samples, data)
    with pytest.raises(ValueError, match="jax.vmap"):
        model.log_prob(samples, data)


def test_log_prob_accepts_one_sample_of_equal_length_vectors():
    model = build_equal_length_vectors_model()
    data = {"y": jp.zeros(3)}
    sample = model.prior.sample_inverse(jax.random.PRNGKey(0))
    assert model.log_prob_inverse(sample, data).shape == ()


def test_log_prob_vmaps_and_jits_over_many_samples():
    model = build_equal_length_vectors_model()
    data = {"y": jp.zeros(3)}
    samples = model.prior.sample_inverse(jax.random.PRNGKey(0), 5)
    log_prob_inverse = jax.jit(jax.vmap(model.log_prob_inverse, (0, None)))
    log_probs = log_prob_inverse(samples, data)
    first = jax.tree.map(lambda leaf: leaf[0], samples)
    assert log_probs.shape == (5,)
    assert jp.isclose(log_probs[0], model.log_prob_inverse(first, data))


def build_bijected_observable_model():
    normal = paz.distributions.Normal(0.0, 1.0)
    x = Prior(normal, bijector=paz.bijectors.Exp(), name="x")
    y = Observable(lambda x: paz.distributions.Normal(x, 1.0), name="y")(x)
    return PGM([x], [y], "bijected_observable")


def test_prior_and_likelihood_log_prob_are_totals_of_trace():
    model = build_bijected_observable_model()
    sample, data = {"x": jp.array(0.5)}, {"y": jp.array([1.0, 2.0])}
    prior, likelihood = model.prior, model.likelihood
    trace = prior.trace(sample)
    assert prior.log_prob(sample) == trace.log_prob
    trace = prior.trace_inverse(sample)
    assert prior.log_prob_inverse(sample) == trace.log_prob
    trace = likelihood.trace(sample, data)
    assert likelihood.log_prob(sample, data) == trace.log_prob
    trace = likelihood.trace_inverse(sample, data)
    assert likelihood.log_prob_inverse(sample, data) == trace.log_prob
    assert trace.log_probs["y"].shape == ()


def test_model_trace_joins_prior_and_likelihood():
    model = build_bijected_observable_model()
    sample, data = {"x": jp.array(0.5)}, {"y": jp.array([1.0, 2.0])}
    assert model.log_prob(sample, data) == model.trace(sample, data).log_prob
    trace = model.trace_inverse(sample, data)
    assert model.log_prob_inverse(sample, data) == trace.log_prob
    log_prior = model.prior.log_prob_inverse(sample)
    log_likelihood = model.likelihood.log_prob_inverse(sample, data)
    assert trace.log_probs == {"x": log_prior, "y": log_likelihood}
    assert jp.isclose(trace.sample.x, jp.exp(0.5))
    assert jp.array_equal(trace.sample.y, data["y"])


def test_trace_jits_and_differentiates():
    model = build_bijected_observable_model()
    sample, data = {"x": jp.array(0.5)}, {"y": jp.array([1.0, 2.0])}

    def compute_log_prob(sample):
        return model.trace_inverse(sample, data).log_prob

    trace = jax.jit(model.trace_inverse)(sample, data)
    assert jp.isclose(trace.log_prob, compute_log_prob(sample))
    gradient = jax.grad(compute_log_prob)(sample)["x"]
    # d/du of -x^2/2 + u - sum((y - x)^2)/2 with x = exp(u), y = (1, 2)
    x = jp.exp(0.5)
    expected = -(x**2) + 1.0 + (3.0 - 2.0 * x) * x
    assert jp.isclose(gradient, expected)


def test_prior_likelihood_and_model_match_closed_form():
    # x ~ N(0, 1) with x = exp(u), and y_0, y_1 ~ N(x, 1).
    model = build_bijected_observable_model()
    data = {"y": jp.array([1.0, 2.0])}
    constant = -0.5 * jp.log(2.0 * jp.pi)
    sample = {"x": jp.array(2.0)}
    log_prior = constant - 2.0
    log_likelihood = 2.0 * constant - 0.5
    assert jp.isclose(model.prior.log_prob(sample), log_prior)
    assert jp.isclose(model.likelihood.log_prob(sample, data), log_likelihood)
    assert jp.isclose(model.log_prob(sample, data), log_prior + log_likelihood)
    # The likelihood is a density over y, so it has no log-determinant.
    sample = {"x": jp.log(2.0)}
    log_prior = log_prior + jp.log(2.0)
    actual = model.likelihood.log_prob_inverse(sample, data)
    assert jp.isclose(actual, log_likelihood)
    assert jp.isclose(model.prior.log_prob_inverse(sample), log_prior)
    actual = model.log_prob_inverse(sample, data)
    assert jp.isclose(actual, log_prior + log_likelihood)
