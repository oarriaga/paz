from functools import wraps

import jax

from paz.inference.types import Trace


def validate_space(space):
    if space not in ("inv", "fwd"):
        raise ValueError("space must be 'inv' or 'fwd'")


def squeeze_pytree(pytree):
    def squeeze_leaf(leaf):
        if hasattr(leaf, "shape") and len(leaf.shape) > 0 and leaf.shape[0] == 1:
            return jax.numpy.squeeze(leaf, axis=0)
        return leaf

    return jax.tree.map(squeeze_leaf, pytree)


def build_log_prob(trace):
    # Without names to copy, `wraps` only makes `help` show the arguments.
    @wraps(trace, assigned=())
    def log_prob(*args, **kwargs):
        """Returns the total log probability, `trace(...).log_prob`."""
        return trace(*args, **kwargs).log_prob

    log_prob.__name__ = trace.__name__.replace("trace", "log_prob")
    return log_prob


# The log-determinant is summed over the event of the distribution, so a
# vector-event distribution gets one correction per sample.
def compute_inverse_trace(Sample, distribution, bijector, inverse_sample):
    event_ndims = len(distribution.event_shape)
    if bijector.min_event_ndims() > event_ndims:
        message = "Bijector needs vector events but the distribution has "
        message += "scalar events; wrap it in Independent(distribution, 1)."
        raise ValueError(message)
    forward_sample = bijector(inverse_sample)
    log_probs = distribution.log_prob(forward_sample)
    log_det_args = (inverse_sample, event_ndims)
    log_probs = log_probs + bijector.forward_log_det_jacobian(*log_det_args)
    return Trace(Sample(forward_sample), log_probs, log_probs.sum())
