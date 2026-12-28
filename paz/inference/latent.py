import jax.numpy as jp

from paz.backend import bijectors
from paz.inference.naming import build_latent_name
from paz.inference.types import SampleType, Trace, Variable
from paz.inference.utils import build_log_prob, compute_inverse_trace


def Latent(distribution_fn, bijector=None, name=None):
    """Builds an unobserved variable whose distribution depends on parents.

    # Arguments
    - `distribution_fn`: Function from the parent values to a distribution.
    - `bijector`: Bijector between forward and inverse samples. `None`
      uses the identity.
    - `name`: String or `None`. `None` builds a name from
      `distribution_fn`.

    # Returns
    Function that takes the parent variables and returns a `Variable`. Its
    `log_prob` and `log_prob_inverse` return the total log probability, a
    scalar; its `trace` and `trace_inverse` take the same arguments and
    return a `Trace`.
    """
    if not callable(distribution_fn):
        raise ValueError(f"Input {distribution_fn} must be a callable")
    node_name = name if name is not None else build_latent_name(distribution_fn)

    Sample = SampleType([node_name])
    bijector = bijectors.Identity() if bijector is None else bijector

    def trace(forward_sample, *args):
        distribution = distribution_fn(*args)
        log_probs = distribution.log_prob(forward_sample)
        return Trace(Sample(forward_sample), log_probs, log_probs.sum())

    def trace_inverse(inverse_sample, *args):
        distribution = distribution_fn(*args)
        trace_args = (Sample, distribution, bijector, inverse_sample)
        return compute_inverse_trace(*trace_args)

    def sample_inverse(key, num_samples, *args):
        distribution = distribution_fn(*args)
        sample = distribution.sample(num_samples, seed=key)
        sample = bijector.inverse(sample)
        sample = jp.squeeze(sample, axis=0) if num_samples == 1 else sample
        return sample

    def sample(key, num_samples, *args):
        distribution = distribution_fn(*args)
        sample = distribution.sample(num_samples, seed=key)
        sample = jp.squeeze(sample, axis=0) if num_samples == 1 else sample
        return sample

    def call(*args):
        edges = list(args)
        return Variable(
            build_log_prob(trace),
            build_log_prob(trace_inverse),
            sample,
            sample_inverse,
            node_name,
            edges,
            None,
            distribution_fn,
            bijector,
            trace=trace,
            trace_inverse=trace_inverse,
        )

    return call
