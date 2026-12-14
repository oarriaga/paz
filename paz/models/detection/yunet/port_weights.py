"""Ports the OpenCV model zoo YuNet ONNX weights onto the paz model.

Batch norms are already folded into the ONNX convolutions. The depthwise
convolution of each unit carries an anonymous weight name, so it is named
after the pointwise convolution that feeds it. The first convolution is
anonymous too, and is the only one that reads the image.

Needs ``onnx``, so this module is imported by the converter and the parity
test, never by the model itself.

    python -m paz.models.detection.yunet.port_weights yunet.onnx
"""
from argparse import ArgumentParser

import numpy as np
import onnx
from keras.layers import DepthwiseConv2D
from onnx import numpy_helper

from paz.models.detection.yunet import YuNet


def port_weights(model, onnx_path):
    graph = onnx.load(onnx_path).graph
    weights = read_initializers(graph)
    for name, (kernel, bias) in name_convolutions(graph, weights).items():
        layer = model.get_layer(name)
        layer.set_weights([orient(layer, kernel), bias])
    return model


def read_initializers(graph):
    weights = {}
    for tensor in graph.initializer:
        weights[tensor.name] = numpy_helper.to_array(tensor)
    return weights


def name_convolutions(graph, weights):
    names, convolutions = {}, {}
    for node in graph.node:
        if node.op_type == "Conv":
            name = name_convolution(node, names)
            names[node.output[0]] = name
            convolutions[name] = [weights[key] for key in node.input[1:]]
    return convolutions


def name_convolution(node, names):
    weight_name = node.input[1]
    if weight_name.endswith(".weight"):
        name = weight_name.removesuffix(".weight").replace(".", "_")
    elif node.input[0] in names:
        name = names[node.input[0]].removesuffix("_conv1") + "_conv2"
    else:
        name = "backbone_model0_conv1"
    return name


def orient(layer, kernel):
    """Moves the ONNX output axis to where Keras keeps it."""
    is_depthwise = isinstance(layer, DepthwiseConv2D)
    axes = (2, 3, 0, 1) if is_depthwise else (2, 3, 1, 0)
    return np.transpose(kernel, axes)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("onnx_path")
    parser.add_argument("--output", default="yunet_paz_jax.weights.h5")
    args = parser.parse_args()
    port_weights(YuNet(), args.onnx_path).save_weights(args.output)
