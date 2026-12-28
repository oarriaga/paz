import jax.numpy as jp

from paz.inference.naming import build_observation_name as build_name
from paz.inference.types import SampleType, Trace, Variable
from paz.inference.utils import build_log_prob


def Observable(distribution_fn, name=None):
    """Builds an observed variable whose distribution depends on parents.

    # Arguments
    - `distribution_fn`: Function from the parent values to a distribution.
    - `name`: String or `None`. `None` builds a name from
      `distribution_fn`.

    # Returns
    Function that takes the parent variables and returns a `Variable`. Its
    `log_prob` returns the total log probability, a scalar; its `trace`
    takes the same arguments and returns a `Trace`. It has no
    inverse-space versions.
    """
    if not callable(distribution_fn):
        raise ValueError(f"Input {distribution_fn} must be a callable")

    node_name = name if name is not None else build_name(distribution_fn)
    Sample = SampleType([node_name])

    def trace(observation, *args):
        distribution = distribution_fn(*args)
        log_probs = distribution.log_prob(observation)
        return Trace(Sample(observation), log_probs, log_probs.sum())

    def sample(key, num_samples, *args):
        distribution = distribution_fn(*args)
        sample = distribution.sample(num_samples, seed=key)
        sample = jp.squeeze(sample, axis=0) if num_samples == 1 else sample
        return sample

    def call(*args):
        edges = list(args)
        log_prob = build_log_prob(trace)
        fields = (log_prob, None, sample, None, node_name, edges, None)
        return Variable(*fields, distribution_fn, None, trace=trace)

    return call
