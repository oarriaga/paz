"""Converts the `lpips` v0.1 PyTorch weights to Keras weight files.

Needs `torch`, `torchvision` and `lpips==0.1.4`:

    python -m paz.models.perceptual.port_weights alex output_directory
    python -m paz.models.perceptual.port_weights vgg output_directory
"""
import lpips
import numpy as np

from paz.models.perceptual.lpips import LPIPSAlexNetModel, LPIPSVGG16Model

def port_weights(network):
    state = lpips.LPIPS(net=network).state_dict()
    builders = {"alex": LPIPSAlexNetModel, "vgg": LPIPSVGG16Model}
    model = builders[network](weights=None)
    kernels = [to_keras(state[key]) for key in find_keys(state, ".weight")]
    biases = [state[key].numpy() for key in find_keys(state, ".bias")]
    for arg, (kernel, bias) in enumerate(zip(kernels, biases), 1):
        model.get_layer(f"conv_{arg}").set_weights([kernel, bias])
    for arg in range(1, 6):
        kernel = to_keras(state[f"lin{arg - 1}.model.1.weight"])
        model.get_layer(f"linear_{arg}").set_weights([kernel])
    return model


def find_keys(state, suffix):
    # The state keeps the convolutions in network order.
    return [key for key in state if key.startswith("net.") and suffix in key]


def to_keras(kernel):
    return np.transpose(kernel.numpy(), (2, 3, 1, 0))


if __name__ == "__main__":
    import sys

    network, directory = sys.argv[1], sys.argv[2]
    path = f"{directory}/lpips_{network}_v0.1_paz_jax.weights.h5"
    port_weights(network).save_weights(path)
    print("saved", path)
