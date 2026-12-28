from collections import namedtuple

from paz.backend import distributions

Distribution = distributions.Distribution
Trace = namedtuple("Trace", ["sample", "log_probs", "log_prob"])
Trace.__doc__ = """Record of sampled values and their log probabilities.

"Trace" is the probabilistic-programming word for this record. It is
unrelated to the tracing JAX does when it transforms a function.

# Fields
- `sample`: Namedtuple with the forward sample of each variable.
- `log_probs`: Log probability of each element for a variable, or
  dictionary with the log probability of each node for a model, its
  prior and its likelihood.
- `log_prob`: Total of `log_probs`, the number that `log_prob` or
  `log_prob_inverse` returns.
"""
Variable = namedtuple(
    "Variable",
    [
        "log_prob",
        "log_prob_inverse",
        "sample",
        "sample_inverse",
        "name",
        "edges",
        "distribution",
        "distribution_fn",
        "bijector",
        "fit",
        "fit_bijector",
        "trace",
        "trace_inverse",
    ],
    defaults=[None] * 13,
)
PGM = namedtuple(
    "PGM",
    [
        "sample",
        "sample_inverse",
        "name",
        "nodes",
        "inputs",
        "non_priors",
        "latent_nodes",
        "output_nodes",
        "observable_nodes",
        "latent_space",
        "prior",
        "likelihood",
        "configure",
        "infer",
        "fit",
        "inference_defaults",
        "log_prob",
        "log_prob_inverse",
        "trace",
        "trace_inverse",
    ],
    defaults=[None] * 20,
)
# A fitted density scores all variables jointly, so it has no log probability
# per node and its `trace` fields are None. The prior of a model has them.
Density = namedtuple(
    "Density",
    [
        "sample",
        "sample_inverse",
        "log_prob",
        "log_prob_inverse",
        "prob",
        "prob_inverse",
        "latent_space",
        "metadata",
        "trace",
        "trace_inverse",
    ],
    defaults=[None] * 2,
)
Likelihood = namedtuple(
    "Likelihood",
    [
        "log_prob",
        "log_prob_inverse",
        "latent_space",
        "metadata",
        "trace",
        "trace_inverse",
    ],
    defaults=[None] * 2,
)
DiscretePosterior = namedtuple(
    "DiscretePosterior",
    ["support", "log_posterior", "posterior", "z_map", "z_map_value"],
)
MCMCPosteriorType = namedtuple(
    "MCMCPosterior",
    [
        "sample",
        "sample_inverse",
        "diagnostics",
        "as_density",
        "to_empirical",
        "update",
        "samples",
        "inverse_samples",
        "inverse_log_probs",
        "infos",
        "config",
        "latent_space",
    ],
)


def SampleType(node_names):
    if isinstance(node_names, list):
        Sample = namedtuple("Sample", [name for name in node_names])
    else:
        raise ValueError("'node_names' must be a list of strings")
    return Sample
