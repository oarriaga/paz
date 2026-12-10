import keras.ops as ops
import numpy as np
from paz.models.foundation.dinov2.models import DINOv2LargeFeatures
from paz.models.foundation.depth_anything3.pretrained import download_weights


def build_DINOv2(crop_shape):
    model = DINOv2LargeFeatures((*crop_shape, 3), out_layers=(23,))
    # The DINOv2-L encoder of Depth Anything 3 is the hosted DINOv2 weight
    # set in paz; the depth head of the file is skipped.
    model.load_weights(download_weights("da3_mono_large"), skip_mismatch=True)
    return model


def compute_DINOv2_features(model, image):
    features = model.predict_on_batch(np.asarray(image)[None])[0]
    return features.reshape(-1, features.shape[-1])


def compute_DINOv3_features(model, image):
    # The DINOv3 call returns the head output, so read the patch tokens.
    image = ops.expand_dims(image, axis=0)
    features = model.forward_features(image, training=False)
    features = ops.squeeze(features["x_norm_patchtokens"], axis=0)
    return ops.convert_to_numpy(features)
