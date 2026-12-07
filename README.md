# PAZ

PAZ is a perception library written in JAX on Keras 3: differentiable rendering, probabilistic programming, computer vision, foundation models, and robotics and control.

[![Tests](https://github.com/oarriaga/paz/actions/workflows/python-package.yml/badge.svg?branch=master)](https://github.com/oarriaga/paz/actions/workflows/python-package.yml)
[![PyPI](https://img.shields.io/pypi/v/pypaz.svg)](https://pypi.org/project/pypaz/)
[![Documentation](https://img.shields.io/badge/docs-oarriaga.github.io%2Fpaz-blue.svg)](https://oarriaga.github.io/paz)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

<p align="center">
  <img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/hero.png" alt="Shapes rendered with paz.graphics" width="100%">
</p>

## Selected examples

Click a title or an image to open the example or application that produced it.

### Differentiable rendering · `paz.graphics`

| [Scene optimization](examples/differentiable_shape_rendering/optimize_scene.py) | [Image gradients](examples/differentiable_shape_rendering/visualize_scene_gradients.py) | [Textured primitives](examples/differentiable_rendering/prototypes.py) |
|---|---|---|
| <a href="examples/differentiable_shape_rendering/optimize_scene.py"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/gallery_scene_optimization.png" alt="A target render and three steps of fitting a sphere's color and the light position to it" width="280"></a> | <a href="examples/differentiable_shape_rendering/visualize_scene_gradients.py"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/gallery_gradients.png" alt="A render and the gradient of every pixel with respect to the sphere's x, y and z position" width="280"></a> | <a href="examples/differentiable_rendering/prototypes.py"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/gallery_patterns.png" alt="A sphere, cylinder and cube with spherical and cylindrical checker patterns" width="280"></a> |

### Probabilistic programming · `paz.inference`

| [Bayesian linear regression](examples/probabilistic_programming/linear_regression.py) | [Gaussian mixtures](examples/probabilistic_programming/gaussian_mixture_model.py) |
|---|---|
| <a href="examples/probabilistic_programming/linear_regression.py"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/gallery_regression.png" alt="Prior lines in coral and posterior lines in teal over noisy observations" width="280"></a> | <a href="examples/probabilistic_programming/gaussian_mixture_model.py"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/gallery_mixture.png" alt="Gaussian mixtures fitted with EM to two clusters and to a ring" width="280"></a> |

### Detection, segmentation and pose · `paz.applications`

| [Object detection (RF-DETR)](examples/rf_detr) | [Promptable segmentation (SAM 2)](examples/sam2) | [2D human pose (HigherHRNet)](examples/human_pose_estimation_2D) |
|---|---|---|
| <a href="examples/rf_detr"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/gallery_detection.png" alt="RF-DETR boxes and class names on a dinner photo" width="280"></a> | <a href="examples/sam2"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/gallery_segmentation.png" alt="SAM 2 masks of a cat, a desk and a dresser, each from one clicked point" width="280"></a> | <a href="examples/human_pose_estimation_2D"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/gallery_human_pose.png" alt="HigherHRNet skeletons of two skiers" width="280"></a> |

### Foundation models and matching · `paz.models.foundation`, `paz.models.feature`

| [Depth (Depth Anything 3)](examples/depth_anything3) | [Video tracking (SAM 2)](examples/sam2/track_video.py) | [Feature matching (XFeat + LighterGlue)](paz/applications/feature_matchers.py) |
|---|---|---|
| <a href="examples/depth_anything3"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/gallery_depth.png" alt="A kitchen photo and its Depth Anything 3 depth map" width="280"></a> | <a href="examples/sam2/track_video.py"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/gallery_tracking.png" alt="SAM 2 tracking three objects through a rendered camera orbit" width="280"></a> | <a href="paz/applications/feature_matchers.py"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/gallery_matching.png" alt="XFeat and LighterGlue matches between a photo and a warped copy" width="280"></a> |

### Robotics and control · `paz.models.foundation`

| [Humanoid control (SONIC)](examples/sonic) | [Vision-language-action (FLOWER)](examples/flower) |
|---|---|
| <a href="examples/sonic"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/gallery_sonic.png" alt="Three frames of a Unitree G1 kicking in MuJoCo, driven by SONIC" width="280"></a> | <a href="examples/flower"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/gallery_flower.png" alt="FLOWER picking up a can and placing it in a basket in LIBERO" width="280"></a> |

### Classic applications · `paz.applications`

| [Emotion classifier](examples/emotion_classifier) | [Face keypoints](examples/keypoint_estimation) | [6D head pose](examples/head_pose_estimation_6D) |
|---|---|---|
| <a href="examples/emotion_classifier"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/emotion.gif" alt="Face box with the predicted emotion" width="280"></a> | <a href="examples/keypoint_estimation"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/keypoints.png" alt="Facial keypoints on three faces" width="280"></a> | <a href="examples/head_pose_estimation_6D"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/head_pose.png" alt="Head pose axes and keypoints on a group of faces" width="280"></a> |

| [Eigenfaces](examples/eigenfaces) | [Spatial transformer networks](examples/spatial_transformer_networks) | [Hand pose](examples/hand_pose_estimation) |
|---|---|---|
| <a href="examples/eigenfaces"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/eigenfaces.png" alt="Grid of eigenfaces" width="280"></a> | <a href="examples/spatial_transformer_networks"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/attention.png" alt="Cluttered MNIST digits, the attended box and the resampled digit" width="280"></a> | <a href="examples/hand_pose_estimation"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/minimal_hand_example.jpg" alt="Hand keypoints and skeleton" width="280"></a> |

<sub>New images made with paz by [scripts/readme](scripts/readme); the classic applications show images from earlier PAZ releases. Photos from COCO val2017, [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/): [MollySVH](https://www.flickr.com/photos/18472724@N00/4252543190) (detection), [tachyondecay](https://www.flickr.com/photos/tachyondecay/4340091694) (segmentation), [Nick J Webb](https://www.flickr.com/photos/nickwebb/3404640306) (human pose), [phandcp](https://www.flickr.com/photos/conradpeter/6924897347) (depth), [angusgr](https://www.flickr.com/photos/angusgr/5987177856) (matching).</sub>

## Installation

```bash
pip install pypaz
```

PAZ requires Python >= 3.10. `import paz` sets the Keras backend to JAX unless the `KERAS_BACKEND` environment variable is already set.

Optional extras, installed with `pip install "pypaz[name]"`:

| Extra | Adds | Used by |
|---|---|---|
| `weights` | `safetensors`, `huggingface_hub`, `keras_hub` | converting upstream checkpoints |
| `datasets` | `gdown`, `kaggle`, `cityscapesscripts` | dataset download helpers |
| `sonic` | `mujoco`, `onnx` | [examples/sonic](examples/sonic) |
| `gear_wbc` | `mujoco`, `onnx`, `pygame` | [examples/gear_wbc](examples/gear_wbc) |
| `learning_to_walk` | `mujoco`, `pygame`, `pyyaml`, `torch` | [examples/learning_to_walk](examples/learning_to_walk) |

## Quickstart

Pretrained weights are downloaded on first use and cached under `~/.keras/paz`.

### Object detection

```python
import paz
from paz.applications import DetectRFDETRNano

detect = DetectRFDETRNano(0.5)
image = paz.image.load("image.jpg")
(boxes, labels, scores), drawn = detect(image)
names = ["0"] + paz.datasets.labels("COCO_EFFICIENTDET")
for label, score in zip(labels, scores):
    print(names[label], float(score))
paz.image.write("detections.png", drawn)
```

### Differentiable rendering

The gradient of a pixel loss with respect to a material color:

```python
import jax
import jax.numpy as jp
import paz
from paz.graphics import Material, PointLight, Scene, Sphere

shape = (32, 32)
intrinsics = paz.graphics.camera.compute_intrinsics(jp.pi / 3.0, *shape)
eye, up = jp.array([0.0, 0.0, 5.0]), jp.array([0.0, 1.0, 0.0])
pose = paz.SE3.view_transform(eye, jp.zeros(3), up)
lights = [PointLight(jp.ones(3), jp.array([0.0, 5.0, 5.0]))]

def compute_loss(color):
    scene = Scene([Sphere(jp.eye(4), Material(color=color))])
    args = shape, intrinsics, pose, scene, None, lights, (1, 1), 1024
    image, depth = paz.graphics.render(*args)
    return jp.mean((image - 0.5) ** 2)

gradient = jax.jit(jax.grad(compute_loss))(jp.array([0.8, 0.2, 0.1]))
print(gradient)
```

### Probabilistic programming

A normal prior over a mean, 20 observations, and four Metropolis-Hastings chains:

```python
import jax
import jax.numpy as jp
import paz

def likelihood(mu):
    return paz.distributions.Normal(jp.full(20, mu), 1.0)

mu = paz.Prior(paz.distributions.Normal(0.0, 2.0), name="mu")
x = paz.Observable(likelihood, name="x")(mu)
model = paz.PGM([mu], [x], "normal_normal")
key_data, key_infer = jax.random.split(jax.random.PRNGKey(0))
observations = 3.0 + jax.random.normal(key_data, (20,))
model.configure(num_chains=4, warmup=0.2, sigma=0.2)
posterior = model.infer(key_infer, observations, num_samples=2000)
print(posterior.samples.mu.mean(), posterior.samples.mu.std())
```

### Foundation models

Depth from one or more views with Depth Anything 3:

```python
import paz
from paz.applications import EstimateDepthAnything3Small

estimate = EstimateDepthAnything3Small()
image = paz.image.load("image.jpg")
outputs = estimate([image])
depth, confidence, extrinsics, intrinsics, rays, ray_confidence = outputs
print(depth.shape, float(depth.min()), float(depth.max()))
```

## Models

Application factories are listed in [paz/applications/\_\_init\_\_.py](paz/applications/__init__.py).

| Model | Task | Module | Example |
|---|---|---|---|
| SSD300, SSD512 | Object detection | [paz/models/detection/single_shot_detector](paz/models/detection/single_shot_detector) | [object_detection](examples/object_detection) |
| EfficientDet D0-D7 | Object detection | [paz/models/detection/efficientdet](paz/models/detection/efficientdet) | [efficientdet](examples/efficientdet) |
| RF-DETR Nano, Small, Medium, Base, Large | Object detection | [paz/models/detection/rf_detr](paz/models/detection/rf_detr) | [rf_detr](examples/rf_detr) |
| PF-RPN | Class-agnostic object proposals | [paz/models/detection/pf_rpn](paz/models/detection/pf_rpn) | [pf_rpn](examples/pf_rpn) |
| Haar cascades | Face and eye detection | [paz/models/detection/haar_cascade.py](paz/models/detection/haar_cascade.py) | [face_detection](examples/face_detection) |
| MiniXception | Emotion and gender classification | [paz/models/classification/xception.py](paz/models/classification/xception.py) | [emotion_classifier](examples/emotion_classifier) |
| Prototypical networks | Few-shot classification | [paz/models/classification/protonet.py](paz/models/classification/protonet.py) | [prototypical_networks](examples/prototypical_networks) |
| KeypointNet2D | Face keypoints | [paz/models/keypoint/keypointnet.py](paz/models/keypoint/keypointnet.py) | [keypoint_estimation](examples/keypoint_estimation) |
| Gaussian mixture keypoints | Keypoints with uncertainty | [paz/models/keypoint/gaussian_mixture.py](paz/models/keypoint/gaussian_mixture.py) | [probabilistic_keypoint_estimation](examples/probabilistic_keypoint_estimation) |
| DetNet, IKNet | Hand keypoints and joint angles | [paz/models/keypoint/detnet.py](paz/models/keypoint/detnet.py), [iknet.py](paz/models/keypoint/iknet.py) | [hand_pose_estimation](examples/hand_pose_estimation) |
| HigherHRNet | 2D human pose | [paz/models/pose_estimation/higher_hrnet.py](paz/models/pose_estimation/higher_hrnet.py) | [human_pose_estimation_2D](examples/human_pose_estimation_2D) |
| SimpleBaselines | 3D human pose from 2D keypoints | [paz/models/keypoint/simplebaselines.py](paz/models/keypoint/simplebaselines.py) | [human_pose_estimation_3D](examples/human_pose_estimation_3D) |
| UNet | Semantic segmentation | [paz/models/segmentation/unet.py](paz/models/segmentation/unet.py) | [semantic_segmentation](examples/semantic_segmentation) |
| Spatial transformer network | Attention | [paz/models/attention/stn.py](paz/models/attention/stn.py) | [spatial_transformer_networks](examples/spatial_transformer_networks) |
| Autoencoder | Representation learning | [paz/models/autoencoder/autoencoder.py](paz/models/autoencoder/autoencoder.py) | [implicit_orientation_learning](examples/implicit_orientation_learning) |
| XFeat, LightGlue | Local features and matching | [paz/models/feature/xfeat](paz/models/feature/xfeat), [lightglue](paz/models/feature/lightglue) | |
| PCA | Decomposition | [paz/models/decomposition/pca.py](paz/models/decomposition/pca.py) | [eigenfaces](examples/eigenfaces) |
| K-means, DBSCAN | Clustering | [paz/models/clustering](paz/models/clustering) | |
| Depth Anything 3 | Depth, rays and cameras from one or more views | [paz/models/foundation/depth_anything3](paz/models/foundation/depth_anything3) | [depth_anything3](examples/depth_anything3) |
| DINOv2 | Image features | [paz/models/foundation/dinov2](paz/models/foundation/dinov2) | |
| DINOv3 (weights not hosted yet) | Image features | [paz/models/foundation/dinov3](paz/models/foundation/dinov3) | |
| Florence-2 | Multimodal encoder used by FLOWER | [paz/models/foundation/florence2](paz/models/foundation/florence2) | [flower](examples/flower) |
| FLOWER | Vision-language-action policy | [paz/models/foundation/flower](paz/models/foundation/flower) | [flower](examples/flower) |
| Gemma 4 | Text generation and image description | [paz/models/foundation/gemma4](paz/models/foundation/gemma4) | [gemma4](examples/gemma4) |
| SAM 2 | Image segmentation and video tracking | [paz/models/foundation/sam2](paz/models/foundation/sam2) | [sam2](examples/sam2) |
| Whisper (English variants) | Speech to text | [paz/models/foundation/whisper](paz/models/foundation/whisper) | [speech_to_text](examples/speech_to_text) |
| SONIC | Humanoid whole-body control | [paz/models/foundation/sonic](paz/models/foundation/sonic) | [sonic](examples/sonic) |
| GEAR-WBC | Humanoid lower-body control | [paz/models/foundation/gear_wbc](paz/models/foundation/gear_wbc) | [gear_wbc](examples/gear_wbc) |

## Examples

The gallery above is a selection. Every folder in [examples](examples) is a standalone script or demo, most with a README.

## Documentation

Full documentation is at [https://oarriaga.github.io/paz](https://oarriaga.github.io/paz).

## Tests

Tests live in `tests/`, which mirrors `paz/` (the tests of `paz/backend/boxes.py` are in `tests/backend/boxes_test.py`).

```bash
pytest tests/
```

Tests that download pretrained weights are opt-in: they are skipped unless their environment variable is set, for example `GEMMA4_WEIGHTS_TEST=1`.

## Contributing

See `CONTRIBUTING.md`.

## Migrating from 0.2

PAZ 1.0 is a rewrite on JAX and Keras 3 and is not backward compatible with the TensorFlow-based 0.2 releases. See `CHANGELOG.md` for what changed.

## Citation
If you use PAZ please consider citating it. You can also find our paper here [https://arxiv.org/abs/2010.14541](https://arxiv.org/abs/2010.14541).

```BibTeX
@misc{arriaga2020perception,
      title={Perception for Autonomous Systems (PAZ)},
      author={Octavio Arriaga and Matias Valdenegro-Toro and Mohandass Muthuraja and Sushma Devaramani and Frank Kirchner},
      year={2020},
      eprint={2010.14541},
      archivePrefix={arXiv},
      primaryClass={cs.CV}
}
```

## Funding
PAZ is currently developed in the [Robotics Group](https://robotik.dfki-bremen.de/de/ueber-uns/universitaet-bremen-arbeitsgruppe-robotik.html) of the [University of Bremen](https://www.uni-bremen.de/), together with the [Robotics Innovation Center](https://robotik.dfki-bremen.de/en/startpage.html) of the **German Research Center for Artificial Intelligence** (DFKI) in **Bremen**.
PAZ has been funded by the German Federal Ministry for Economic Affairs and Energy and the [German Aerospace Center](https://www.dlr.de/DE/Home/home_node.html) (DLR).
PAZ been used and/or developed in the projects [TransFIT](https://robotik.dfki-bremen.de/en/research/projects/transfit.html) and [KiMMI-SF](https://robotik.dfki-bremen.de/en/research/projects/kimmi-sf/).

<p align="center">
<img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/funding_partners.png" width="1200">
</p>
