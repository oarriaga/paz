"""Download YuNet weights from the paz data release.

The asset is converted from ``face_detection_yunet_2023mar.onnx`` published
in the OpenCV model zoo (MIT) at
https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet
"""
from keras.utils import get_file

WEIGHTS_URL = "https://github.com/oarriaga/altamira-data/releases/download/v0.39/"  # fmt: skip


def download_weights(model):
    asset = f"{model.name}_paz_jax.weights.h5"
    return get_file(asset, WEIGHTS_URL + asset, cache_subdir="paz/models")
