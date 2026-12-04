import optax
import pytest

from paz.optimization import LineSearch


def test_LineSearch_returns_wolfe_linesearch():
    transform = LineSearch(5, "wolfe")
    assert isinstance(transform, optax.GradientTransformationExtraArgs)


def test_LineSearch_returns_armijo_linesearch():
    transform = LineSearch(5, "armijo")
    assert isinstance(transform, optax.GradientTransformationExtraArgs)


def test_LineSearch_rejects_invalid_criterion():
    with pytest.raises(ValueError, match="armijo"):
        LineSearch(5, "invalid")
