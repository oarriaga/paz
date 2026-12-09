import numpy as np
from keras import ops

from paz.backend.audio import to_float, to_mono, resample
from paz.backend.audio import build_mel_filters, log_mel_spectrogram


def test_to_float_int16_full_scale():
    waveform = np.array([-32768, 0, 32767], dtype="int16")
    result = to_float(waveform)
    assert result.dtype == np.float32
    np.testing.assert_allclose(result, [-1.0, 0.0, 1.0], atol=1e-4)


def test_to_float_passes_through_floating():
    waveform = np.array([-0.5, 0.0, 0.5], dtype="float64")
    result = to_float(waveform)
    assert result.dtype == np.float32
    np.testing.assert_allclose(result, [-0.5, 0.0, 0.5])


def test_to_mono_averages_stereo():
    waveform = np.array([[1.0, 3.0], [2.0, 4.0]], dtype="float32")
    np.testing.assert_allclose(to_mono(waveform), [2.0, 3.0])


def test_to_mono_keeps_single_channel():
    waveform = np.arange(4, dtype="float32")
    np.testing.assert_allclose(to_mono(waveform), waveform)


def test_resample_halves_a_constant_waveform():
    waveform = np.ones(16000, dtype="float32")
    result = resample(waveform, 16000, 8000)
    assert result.dtype == np.float32
    assert result.shape == (8000,)
    np.testing.assert_allclose(result[100:-100], 1.0, atol=1e-3)


def test_resample_keeps_rate_when_equal():
    waveform = np.linspace(-1.0, 1.0, 100, dtype="float32")
    result = resample(waveform, 16000, 16000)
    np.testing.assert_allclose(result, waveform)


def test_log_mel_spectrogram_of_silence_is_constant():
    mel_filters = build_mel_filters(80, 400, 16000, 45.245640471924965)
    mel_filters = ops.convert_to_tensor(mel_filters)
    waveform = ops.zeros((1, 16000), dtype="float32")
    features = log_mel_spectrogram(waveform, mel_filters, 16000 * 30, 400, 160)
    assert features.shape == (1, 3000, 80)
    np.testing.assert_allclose(features, -1.5, rtol=1e-6)
