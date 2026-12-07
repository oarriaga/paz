import jax.numpy as jp
import optax
import pytest

from paz.optimization import LineSearch
from paz.optimization import minimize


def quadratic_loss(parameters):
    return jp.sum((parameters - 3.0) ** 2)


@pytest.mark.parametrize("criterion", ["wolfe", "armijo"])
def test_LineSearch_lets_LBFGS_reach_the_minimum(criterion):
    optimizer = optax.lbfgs(1.0, 5, True, LineSearch(10, criterion))
    args = (jp.array([8.0, -2.0]), quadratic_loss, optimizer, 20)
    _, fitted, _ = minimize(*args)
    assert jp.allclose(fitted, jp.array([3.0, 3.0]), atol=1e-3)


def test_LineSearch_rejects_invalid_criterion():
    with pytest.raises(ValueError, match="armijo"):
        LineSearch(5, "invalid")
