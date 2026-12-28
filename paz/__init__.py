__version__ = "0.3.0"

import os

# PAZ is JAX-only and Keras would otherwise pick its own default backend.
# An explicit user setting is still respected.
os.environ.setdefault("KERAS_BACKEND", "jax")

from paz import datasets
from paz.backend import draw
from paz.backend import boxes
from paz.backend import image
from paz.backend import audio
from paz.backend import classes
from paz.backend import pinhole
from paz.backend import mask
from paz.backend import pointcloud
from paz.backend import detection
from paz.backend import evaluation
from paz.backend import standard
from paz.backend import depth
from paz.backend import logger  # DEPRECATED - use directory, file, message
from paz.backend import directory
from paz.backend import file
from paz.backend import video
from paz.backend import remote
from paz.backend import message
from paz.backend import log
from paz.backend.camera import Camera, VideoPlayer
from paz.backend.lie import SE3
from paz.backend.lie import SO3
from paz.backend.lie import SE2
from paz.backend.lie import quaternion
from paz.backend import angles
from paz.backend import distributions
from paz.backend import bijectors

from paz import graphics
from paz.backend import points2D
from paz.backend import features
from paz.backend import gaussian_mixture
from paz.backend import poses
from paz.backend import algebra
from paz.backend import scene
from paz.backend import plane
from paz.backend import mesh
from paz.backend import cage
from paz.backend.standard import (
    lock,
    partial,
    maybe_apply,
    merge_dicts,
    cast,
    to_jax,
    to_numpy,
    NamedTuple,
    snapshot_variables,
    call_stateless,
    model_device,
    place_on_model_device,
)
from paz import losses
from paz.abstract import Model, Node, Input, Sequential, Tree
from paz.models.decomposition import pca as PCA
from paz.models.clustering import KMeans
from paz.models import transformers
from paz.models.foundation import dinov2
from paz.models.foundation import depth_anything3
from paz.models.foundation import sam2
from paz import applications
from paz import utils
from paz.utils import pytree
from paz.utils import assert_snapshot
from paz.utils.caching import cache, clear_cache, precompile
from paz.abstract import tree
from paz import callbacks
from paz import layers
import sys
from paz import optimization
from paz import optimizers
from paz.optimization import minimization
from paz.optimization import minimize
sys.modules["paz.minimization"] = minimization

from paz import inference
from paz.inference import metropolis_hastings
from paz.inference.prior import Prior
from paz.inference.observable import Observable
from paz.inference.latent import Latent
from paz.inference.gated import Gated
from paz.inference.pgm import PGM
from paz.inference.tuner import AdaptiveStepTuner, Tuner
from paz.inference.tuner import AdaptiveDiagonalTuner
from paz.inference.tuner import AdaptiveCovarianceTuner
from paz.inference.pgm import marginalize, recover_discrete_posterior
from paz.inference.posterior import MCMCPosterior


def __getattr__(name):
    if name == "time":
        return utils.time
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
