"""Parity of the ported YuNet against the OpenCV model zoo ONNX model."""
import jax
import numpy as np
import pytest
from keras.utils import get_file

onnxruntime = pytest.importorskip("onnxruntime")
pytest.importorskip("onnx")

URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"  # fmt: skip
FILENAME = "face_detection_yunet_2023mar.onnx"


def test_matches_onnx():
    from paz.models.detection.yunet import YuNet
    from paz.models.detection.yunet.port_weights import port_weights
    onnx_path = get_file(FILENAME, URL + FILENAME, cache_subdir="paz/models")
    model = port_weights(YuNet(), onnx_path)
    images = np.random.default_rng(0).uniform(0, 255, (1, 640, 640, 3))
    images = images.astype("float32")
    session = onnxruntime.InferenceSession(onnx_path)
    feed = {"input": np.transpose(images, (0, 3, 1, 2))}
    levels = session.run(None, feed)
    with jax.default_matmul_precision("highest"):
        outputs = jax.jit(lambda x: model(x))(images)
    for kind, output in enumerate(outputs):
        expected = np.concatenate(levels[3 * kind:3 * kind + 3], axis=1)
        assert np.allclose(output, expected, atol=1e-5)
