"""YuNet: a millisecond face detector with five facial landmarks.

Ported from ``face_detection_yunet_2023mar.onnx`` of the OpenCV model zoo
(MIT). The model takes a BGR image with values in ``[0, 255]`` and returns,
for every cell of its stride 8, 16 and 32 grids, in that order:

- ``classes``: face probability, ``(cells, 1)``
- ``objects``: objectness probability, ``(cells, 1)``
- ``boxes``: center offset and log size in strides, ``(cells, 4)``
- ``landmarks``: five ``(x, y)`` offsets in strides, ``(cells, 10)``

Layers are named after the ONNX module they load, with dots written as
underscores.
"""
from keras import Input, Model
from keras.layers import Activation, Add, Concatenate, Conv2D
from keras.layers import DepthwiseConv2D, MaxPooling2D, ReLU, Reshape
from keras.layers import UpSampling2D, ZeroPadding2D


def YuNet(image_shape=(640, 640, 3), name="yunet"):
    if image_shape[0] % 32 or image_shape[1] % 32:
        raise ValueError(f"Image sides must be multiples of 32: {image_shape}")
    images = Input(image_shape)
    features = build_neck(*build_backbone(images))
    return Model(images, build_heads(features), name=name)


def build_backbone(x):
    x = ZeroPadding2D(1)(x)
    x = ReLU()(Conv2D(16, 3, 2, name="backbone_model0_conv1")(x))
    x = MaxPooling2D(2)(build_block(x, 16, "backbone_model0_conv2"))
    x = build_stage(x, (16, 32), "backbone_model1")
    x = build_stage(x, (32, 64), "backbone_model2")
    features = []
    for stage in range(3, 6):
        x = build_stage(MaxPooling2D(2)(x), (64, 64), f"backbone_model{stage}")
        features.append(x)
    return features


def build_stage(x, filters, name):
    x = build_block(x, filters[0], f"{name}_conv1")
    return build_block(x, filters[1], f"{name}_conv2")


def build_block(x, filters, name):
    return ReLU()(build_separable(x, filters, name))


def build_separable(x, filters, name):
    """Pointwise then depthwise convolution, the unit of every YuNet layer."""
    x = Conv2D(filters, 1, name=f"{name}_conv1")(x)
    return DepthwiseConv2D(3, padding="same", name=f"{name}_conv2")(x)


def build_neck(stride_8, stride_16, stride_32):
    stride_32 = build_block(stride_32, 64, "neck_lateral_convs_2")
    stride_16 = build_lateral(stride_16, stride_32, "neck_lateral_convs_1")
    stride_8 = build_lateral(stride_8, stride_16, "neck_lateral_convs_0")
    return stride_8, stride_16, stride_32


def build_lateral(x, coarser, name):
    x = Add()([x, UpSampling2D(2)(coarser)])
    return build_block(x, 64, name)


def build_heads(features):
    outputs = {}
    for kind, size in (("cls", 1), ("bbox", 4), ("obj", 1), ("kps", 10)):
        outputs[kind] = build_head(features, kind, size)
    classes = Activation("sigmoid", name="classes")(outputs["cls"])
    objects = Activation("sigmoid", name="objects")(outputs["obj"])
    return classes, objects, outputs["bbox"], outputs["kps"]


def build_head(features, kind, size):
    levels = []
    for level, x in enumerate(features):
        name = f"bbox_head_multi_level_{kind}_{level}"
        x = build_separable(x, size, name)
        levels.append(Reshape((-1, size))(x))
    return Concatenate(axis=1)(levels)
