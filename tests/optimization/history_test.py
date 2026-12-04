import jax.numpy as jp
import optax

from paz.optimization import LineSearch
from paz.optimization import STOP_FN_MET
from paz.optimization import grad_norm_stop
from paz.optimization import minimize
from paz.optimization import trim_trace


def quadratic_loss(parameters):
    return jp.sum((parameters - 3.0) ** 2)


def build_lbfgs():
    linesearch = LineSearch(10, "wolfe")
    return optax.lbfgs(1.0, 5, True, linesearch)


def test_trim_trace_trims_sparse_metrics_to_optimization_length():
    parameters = jp.array([8.0, -2.0])
    optimizer = build_lbfgs()
    metrics = lambda value: {"distance": jp.linalg.norm(value - 3.0)}
    status, _, history = minimize(
        parameters,
        quadratic_loss,
        optimizer,
        max_steps=20,
        stop_fn=grad_norm_stop(1e-4),
        metrics=metrics,
        metrics_every=2,
    )
    trimmed = trim_trace(history)
    stop_step = int(history.stop_step)
    distances = trimmed.metrics.trace["distance"]
    expected_steps = jp.arange(1, stop_step + 1, 2)
    assert status == STOP_FN_MET
    assert len(history.losses) == 20
    assert len(history.metrics.steps) == 10
    assert len(trimmed.losses) == stop_step
    assert jp.array_equal(trimmed.losses, history.losses[:stop_step])
    assert jp.array_equal(trimmed.metrics.steps, expected_steps)
    assert len(distances) == len(expected_steps)
    assert distances[-1] < distances[0]
