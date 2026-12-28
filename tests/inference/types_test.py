import pytest

from paz.inference import types


def test_sample_type_fields():
    Sample = types.SampleType(["x", "y"])
    assert Sample._fields == ("x", "y")


def test_sample_type_invalid_raises():
    with pytest.raises(ValueError):
        types.SampleType("x")


def test_likelihood_and_density_build_without_trace():
    likelihood = types.Likelihood(None, None, None, None)
    density = types.Density(*[None] * 8)
    assert likelihood.trace is None and likelihood.trace_inverse is None
    assert density.trace is None and density.trace_inverse is None
