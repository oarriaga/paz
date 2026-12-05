"""
Bayesian linear regression: the ridge prior against the invariant prior
Minka (1998), https://tminka.github.io/papers/minka-linear.pdf

1. The task
   Find weights A such that y = A x + noise. The noise is Gaussian with a
   known variance V. Data points are columns: X holds the inputs, Y the
   outputs. A polynomial of order k is the same task with the inputs
   1, x, x^2, ..., x^k.

2. Bayes with Gaussians
   Before seeing data we state which weights we find plausible. This is
   the prior. Here it says: A is around zero, and a matrix K sets how
   strongly we believe that. A large K means "A is very close to zero".
       prior:           A ~ Normal(0, V / K)                    (eq. 8)
       posterior mean:  Y X^T inv(X X^T + K)                    (eq. 26)
   With K = 0 this is ordinary least squares. Any K > 0 pulls the weights
   towards zero, which protects against fitting the noise.

3. The two priors only differ in K
       ridge (the textbook choice):  K = lambda I
       invariant (the paper):        K = alpha X X^T            (eq. 16)
   Ridge believes the same thing about every weight, whatever the inputs
   look like. The invariant prior measures its belief with the inputs
   themselves. Its posterior mean is least squares divided by 1 + alpha
   (eq. 27).

4. Why this matters: units
   Measure x in centimetres instead of metres and every x is 100 times
   larger. The same curve now needs weights that are 100 times smaller for
   x, 100^2 times smaller for x^2 and 100^3 times smaller for x^3. Ridge
   still says "every weight is about 1 / sqrt(lambda)", so its belief now
   describes a different curve, and no single lambda suits all the weights.
   The invariant prior changes K together with the inputs, so the unit
   cancels and nothing changes.

5. The evidence scores a model
   The evidence p(Y | X) is the probability of the data averaged over all
   weights the prior allows (eq. 30). A model that is too simple cannot
   produce the data. A model that is too flexible spreads its probability
   over many data sets and gives little to ours. We use the evidence to
   pick the polynomial order, lambda and alpha. The best alpha is one
   formula (eq. 35). The best lambda has to be searched.

The script runs five steps:
   1. evidence picks the polynomial order, the likelihood cannot
   2. the same data in several units: which order does each prior pick?
   3. the same test on many data sets
   4. how sure the model is about new outputs (eq. 40-41)
   5. samples from paz agree with the formula of the posterior (eq. 27)
"""

import argparse
from collections import namedtuple
from functools import partial

import jax
import jax.numpy as jp

import paz
import paz.utils.plot as plot

# X X^T of a degree 6 polynomial has entries near 1e9
jax.config.update("jax_enable_x64", True)

PriorChoice = namedtuple("PriorChoice", ["name", "build_precision", "color"])
Selection = namedtuple("Selection", ["order", "log_evidences", "curve"])
Posterior = namedtuple("Posterior", ["mean", "precision", "residual"])


def sample_data(key, coefficients, num_points, noise_variance, input_range):
    key_inputs, key_noise = jax.random.split(key)
    low, high = input_range
    x = jax.random.uniform(key_inputs, (num_points,), minval=low, maxval=high)
    X = build_polynomial_inputs(x, coefficients.shape[1] - 1)
    noise = jax.random.normal(key_noise, (1, num_points))
    return x, coefficients @ X + jp.sqrt(noise_variance) * noise


def build_polynomial_inputs(x, order):
    return jp.stack([x**power for power in range(order + 1)])


def build_best_invariant_precision(X, Y, V):
    return build_invariant_precision(X, compute_optimal_alpha(X, Y, V))


def compute_optimal_alpha(X, Y, V):
    size = len(X) * len(Y)
    explained = jp.trace(jp.linalg.solve(V, compute_projected_outer(X, Y)))
    # When the fit explains no more than noise would, the best alpha is
    # infinite: all weights go to zero. A large alpha stands in for it.
    return size / jp.maximum(explained - size, 1e-12)


def compute_projected_outer(X, Y):
    S_yx = Y @ X.T
    return S_yx @ jp.linalg.solve(X @ X.T, S_yx.T)


def build_invariant_precision(X, alpha):
    return alpha * X @ X.T


def fit_curve(X, Y, K, X_grid):
    return compute_posterior(X, Y, K).mean @ X_grid


def compute_posterior(X, Y, K):
    S_xx = X @ X.T + K
    S_yx = Y @ X.T
    mean = jp.linalg.solve(S_xx, S_yx.T).T
    residual = Y @ Y.T - mean @ S_yx.T
    return Posterior(mean, S_xx, residual)


def compute_log_likelihood(X, Y, V):
    least_squares = compute_posterior(X, Y, build_invariant_precision(X, 0.0))
    return compute_log_fit(Y, V, least_squares.residual)


def compute_log_fit(Y, V, residual):
    log_noise_volume = compute_log_determinant(2 * jp.pi * V)
    misfit = jp.trace(jp.linalg.solve(V, residual))
    return -(Y.shape[1] * log_noise_volume + misfit) / 2


def compute_log_determinant(matrix):
    return jp.linalg.slogdet(matrix)[1]


def compute_log_evidence(X, Y, V, K):
    posterior = compute_posterior(X, Y, K)
    log_prior_volume = compute_log_determinant(K)
    log_posterior_volume = compute_log_determinant(posterior.precision)
    log_shrinkage = len(Y) * (log_prior_volume - log_posterior_volume) / 2
    return log_shrinkage + compute_log_fit(Y, V, posterior.residual)


def draw_fit(axis, x, Y, grid, truth, curve, color):
    plot.scatter(x, Y[0], axis, color="0.6")
    plot.line(grid, truth, axis, color="black", linestyle=":", label="truth")
    plot.line(grid, curve[0], axis, color=color, label="fit")


def build_best_ridge_precision(ridge_precisions, X, Y, V):
    build_precision = partial(build_ridge_precision, len(X))
    candidates = jax.vmap(build_precision)(ridge_precisions)
    score = partial(compute_log_evidence, X, Y, V)
    return candidates[jp.argmax(jax.vmap(score)(candidates))]


def build_ridge_precision(num_inputs, ridge_precision):
    return ridge_precision * jp.eye(num_inputs)


def select_order(build_precision, x, Y, V, max_order, grid):
    log_evidences, curves = [], []
    for order in range(1, max_order + 1):
        X = build_polynomial_inputs(x, order)
        K = build_precision(X, Y, V)
        log_evidences.append(compute_log_evidence(X, Y, V, K))
        curves.append(fit_curve(X, Y, K, build_polynomial_inputs(grid, order)))
    log_evidences = jp.array(log_evidences)
    best = int(jp.argmax(log_evidences))
    return Selection(best + 1, log_evidences, curves[best])


def compute_curve_error(curve, truth):
    return jp.sqrt(jp.mean((curve[0] - truth) ** 2))


def compute_predictive(posterior, V, X_new):
    mean = posterior.mean @ X_new
    solved = jp.linalg.solve(posterior.precision, X_new)
    inverse_c = 1 + jp.sum(X_new * solved, axis=0)
    return mean, inverse_c[:, None, None] * V


def build_model(X, V, K):
    covariance = V[0, 0] * jp.linalg.inv(K)
    args = (jp.zeros(len(X)), covariance)
    normal = paz.distributions.MultivariateNormalFullCovariance(*args)
    coefficients = paz.Prior(normal, name="coefficients")
    likelihood = Likelihood(X, jp.sqrt(V[0, 0]))
    y = paz.Observable(likelihood, name="y")(coefficients)
    return paz.PGM([coefficients], [y], "bayesian_linear_regression")


def Likelihood(X, stdv):
    def apply(coefficients):
        return paz.distributions.Normal(coefficients @ X, stdv)

    return apply


def compute_relative_error(estimate, reference):
    return abs(estimate - reference) / abs(reference)


def describe_check(error, tolerance):
    return f"{error:.2%} {'[OK]' if error < tolerance else '[FAIL]'}"


if __name__ == "__main__":
    description = "Ridge prior against invariant prior in linear regression"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num_points", type=int, default=50)
    parser.add_argument("--noise_variance", type=float, default=10.0)
    parser.add_argument("--max_order", type=int, default=6)
    parser.add_argument("--input_scales", type=float, nargs="+")
    parser.add_argument("--ridge_exponents", type=int, nargs=2)
    parser.add_argument("--num_trials", type=int, default=20)
    parser.add_argument("--line_slope", type=float, default=1.2)
    parser.add_argument("--line_noise_variance", type=float, default=1.0)
    parser.add_argument("--line_alpha", type=float, default=0.1)
    parser.add_argument("--num_samples", type=int, default=5000)
    parser.add_argument("--num_chains", type=int, default=4)
    parser.add_argument("--warmup", type=float, default=0.2)
    parser.add_argument("--sigma", type=float, default=1.0)
    parser.add_argument("--mean_tolerance", type=float, default=0.05)
    parser.add_argument("--stdv_tolerance", type=float, default=0.1)
    parser.add_argument("--input_range", type=float, nargs=2)
    parser.set_defaults(input_scales=[0.01, 1.0, 100.0])
    parser.set_defaults(input_range=[-4.0, 4.0])
    parser.set_defaults(ridge_exponents=[-14, 14])
    args = parser.parse_args()
    print(__doc__)

    keys = jax.random.split(jax.random.PRNGKey(args.seed), 4)
    true_coefficients = jp.array([[1.0, 5.0, -1.0, 0.2]])
    true_order = true_coefficients.shape[1] - 1
    data_args = (true_coefficients, args.num_points, args.noise_variance)
    data_args = data_args + (args.input_range,)
    x, Y = sample_data(keys[0], *data_args)
    V = args.noise_variance * jp.eye(1)
    grid = jp.linspace(*args.input_range, 200)
    truth = (true_coefficients @ build_polynomial_inputs(grid, true_order))[0]
    orders = range(1, args.max_order + 1)
    plot.configure(fontsize=12)

    print(f"Step 1. Pick the order with the evidence. True order {true_order}.")
    print("order  log likelihood  log evidence")
    figsize = (3 * args.max_order, 3.5)
    kwargs = {"sharey": True, "squeeze": False}
    figure, axes = plot.subplots(1, args.max_order, figsize, **kwargs)
    axes = axes[0]
    log_likelihoods, log_evidences = [], []
    for order, axis in zip(orders, axes):
        X = build_polynomial_inputs(x, order)
        K = build_best_invariant_precision(X, Y, V)
        curve = fit_curve(X, Y, K, build_polynomial_inputs(grid, order))
        log_likelihoods.append(compute_log_likelihood(X, Y, V))
        log_evidences.append(compute_log_evidence(X, Y, V, K))
        row = f"{order:5d}  {log_likelihoods[-1]:14.3f}"
        print(f"{row}  {log_evidences[-1]:12.3f}")
        draw_fit(axis, x, Y, grid, truth, curve, plot.BLUE_GREY.primary)
        plot.set_labels(axis, x="x")
        axis.set_title(f"order {order}")
    plot.legend(axes[0])
    figure.suptitle("Step 1. Fits of every order, invariant prior")
    figure.tight_layout()
    plot.show()
    print("The likelihood grows with every order: it cannot say stop.")
    print("The evidence is largest at the order that made the data.\n")

    figure, axes = plot.subplots(1, 2, figsize=(10, 4))
    curves = (log_likelihoods, log_evidences)
    titles = ("Likelihood: more is always better", "Evidence: has a best")
    for curve, title, axis in zip(curves, titles, axes):
        axis.plot(orders, curve, marker="o", color=plot.BLUE_GREY.primary)
        axis.axvline(true_order, color="black", linestyle=":")
        plot.set_labels(axis, x="polynomial order", y="log probability")
        axis.set_title(title)
    figure.suptitle("Step 1. The dotted line is the true order")
    figure.tight_layout()
    plot.show()

    exponents = jp.arange(args.ridge_exponents[0], args.ridge_exponents[1] + 1)
    build_ridge = partial(build_best_ridge_precision, 10.0**exponents)
    invariant_args = ("invariant", build_best_invariant_precision)
    invariant = PriorChoice(*invariant_args, plot.BLUE_GREY.primary)
    ridge = PriorChoice("ridge", build_ridge, plot.EARTH.primary)
    priors = (invariant, ridge)
    num_scales = len(args.input_scales)

    print(f"Step 2. Same data, x written in {num_scales} units.")
    print("prior      x times  picked order  error of the fit")
    figsize = (4.5 * num_scales, 10)
    height_ratios = [3, 1.3] * len(priors)
    kwargs = {"figsize": figsize, "height_ratios": height_ratios}
    shape = (2 * len(priors), num_scales)
    figure, axes = plot.subplots(*shape, squeeze=False, **kwargs)
    for row, prior in enumerate(priors):
        for column, scale in enumerate(args.input_scales):
            select_args = (scale * x, Y, V, args.max_order, scale * grid)
            selection = select_order(prior.build_precision, *select_args)
            error = compute_curve_error(selection.curve, truth)
            line = f"{prior.name:9s}  {scale:7g}  {selection.order:12d}"
            print(f"{line}  {error:16.3f}")
            axis = axes[2 * row, column]
            draw_args = (scale * x, Y, scale * grid, truth, selection.curve)
            draw_fit(axis, *draw_args, prior.color)
            plot.set_labels(axis, x=f"x times {scale:g}", y="y")
            title = f"{prior.name} prior picks order {selection.order}"
            axis.set_title(title)
            axis = axes[2 * row + 1, column]
            probabilities = jax.nn.softmax(selection.log_evidences)
            axis.bar(orders, probabilities, color=prior.color)
            axis.axvline(true_order, color="black", linestyle=":")
            axis.set_ylim(0, 1)
            plot.set_labels(axis, x="polynomial order", y="probability")
    plot.legend(axes[0, 0])
    title = f"Step 2. One data set, {num_scales} units for x. True order"
    figure.suptitle(f"{title} {true_order} (dotted)")
    figure.tight_layout()
    plot.show()
    print("The invariant prior gives the same answer in every unit.")
    print("The ridge prior changes its answer with the unit.\n")

    print(f"Step 3. The same test on {args.num_trials} new data sets.")
    print("prior      x times  true order picked  error of the fit")
    trial_keys = jax.random.split(keys[1], args.num_trials)
    trials = [sample_data(key, *data_args) for key in trial_keys]
    figure, (axis_hits, axis_errors) = plot.subplots(1, 2, figsize=(11, 4))
    positions = jp.arange(num_scales)
    scale_labels = [f"{scale:g}" for scale in args.input_scales]
    for index, prior in enumerate(priors):
        hit_rates, errors = [], []
        for scale in args.input_scales:
            num_hits, trial_errors = 0, []
            for x_trial, Y_trial in trials:
                select_args = (scale * x_trial, Y_trial, V, args.max_order)
                select_args = (prior.build_precision, *select_args)
                selection = select_order(*select_args, scale * grid)
                num_hits = num_hits + (selection.order == true_order)
                error = compute_curve_error(selection.curve, truth)
                trial_errors.append(error)
            hit_rates.append(num_hits / args.num_trials)
            errors.append(jp.mean(jp.array(trial_errors)))
            line = f"{prior.name:9s}  {scale:7g}  {num_hits:8d}"
            print(f"{line} of {len(trials)}  {errors[-1]:16.3f}")
        bar_args = (positions + 0.4 * index - 0.2, hit_rates)
        bar_kwargs = {"width": 0.4, "color": prior.color, "label": prior.name}
        axis_hits.bar(*bar_args, **bar_kwargs)
        bar_args = (positions + 0.4 * index - 0.2, errors)
        axis_errors.bar(*bar_args, **bar_kwargs)
    for axis in (axis_hits, axis_errors):
        axis.set_xticks(positions, scale_labels)
    plot.set_labels(axis_hits, x="x times", y="share of data sets")
    axis_hits.set_title("Picked the true order")
    plot.set_labels(axis_errors, x="x times", y="distance to the true curve")
    axis_errors.set_title("Error of the picked fit (lower is better)")
    plot.legend(axis_errors, loc="upper center")
    figure.suptitle(f"Step 3. {args.num_trials} data sets")
    figure.tight_layout()
    plot.show()
    print("Ridge is as good only in the unit where the weights are near 1.\n")

    print("Step 4. How sure is the model about a new output?")
    X_line = jp.array([[-1.5, -0.7, 0.5]])
    V_line = args.line_noise_variance * jp.eye(1)
    noise = jax.random.normal(keys[2], X_line.shape)
    Y_line = args.line_slope * X_line + jp.sqrt(V_line[0, 0]) * noise
    K_line = build_invariant_precision(X_line, args.line_alpha)
    posterior_line = compute_posterior(X_line, Y_line, K_line)
    line_grid = jp.linspace(-5, 5, 201)
    predictive_args = (posterior_line, V_line, line_grid[None])
    mean, covariances = compute_predictive(*predictive_args)
    stdv = jp.sqrt(covariances[:, 0, 0])
    figure, axis = plot.subplots(figsize=(6, 4.5))
    for num_stdvs in (1, 2, 3):
        band_args = (line_grid, mean[0], num_stdvs * stdv, axis)
        plot.line_with_band(*band_args, plot.BLUE_GREY.primary, alpha=0.15)
    plot.scatter(X_line[0], Y_line[0], axis, alpha=1.0, s=40, color="black")
    plot.set_labels(axis, x="x", y="y")
    axis.set_title("Step 4. Prediction of y = a x with 1, 2, 3 stdv bands")
    figure.tight_layout()
    plot.show()
    print(f"stdv of the prediction at x = 0: {stdv[len(stdv) // 2]:.3f}")
    print(f"stdv of the prediction at x = 5: {stdv[-1]:.3f}")
    print("The bands widen away from the data: the slope is uncertain.\n")

    print("Step 5. Samples from paz against the formula of the posterior.")
    exact_mean = posterior_line.mean[0, 0]
    exact_stdv = jp.sqrt(V_line[0, 0] / posterior_line.precision[0, 0])
    print(f"Formula: slope ~ Normal({exact_mean:.4f}, {exact_stdv:.4f})")
    model = build_model(X_line, V_line, K_line)
    tuner = paz.AdaptiveStepTuner(args.sigma)
    kwargs = {"warmup": args.warmup, "sigma": args.sigma, "tuner": tuner}
    model.configure(num_chains=args.num_chains, **kwargs)
    infer_args = (keys[3], Y_line[0])
    posterior = model.infer(*infer_args, num_samples=args.num_samples)
    draws = posterior.samples.coefficients.flatten()
    mean_error = compute_relative_error(draws.mean(), exact_mean)
    stdv_error = compute_relative_error(draws.std(), exact_stdv)
    print(f"Samples: slope ~ Normal({draws.mean():.4f}, {draws.std():.4f})")
    print(f"Mean error: {describe_check(mean_error, args.mean_tolerance)}")
    print(f"Stdv error: {describe_check(stdv_error, args.stdv_tolerance)}")
