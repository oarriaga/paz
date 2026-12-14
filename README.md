<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/logo_2b_beauty_dark.png">
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/logo_2b_beauty_light.png">
    <img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/logo_2b_beauty.png" alt="PAZ" width="420">
  </picture>
</p>

<p align="center">
A JAX library for perception: differentiable graphics, probabilistic programming, and pretrained vision, language and robot models.
</p>

<p align="center">
<a href="https://github.com/oarriaga/paz/actions/workflows/python-package.yml"><img src="https://github.com/oarriaga/paz/actions/workflows/python-package.yml/badge.svg?branch=master" alt="Tests"></a>
<a href="https://pypi.org/project/pypaz/"><img src="https://img.shields.io/pypi/v/pypaz.svg" alt="PyPI"></a>
<a href="https://oarriaga.github.io/paz"><img src="https://img.shields.io/badge/docs-oarriaga.github.io%2Fpaz-blue.svg" alt="Documentation"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green.svg" alt="License: MIT"></a>
</p>

<p align="center">
  <img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/hero.jpg" alt="Shapes rendered with paz.graphics" width="100%">
</p>

PAZ is written in JAX on Keras 3. It covers differentiable rendering, probabilistic programming, computer vision, foundation models, and robotics and control. Click any image below to open the example that produced it.

## Highlights

<table>
<tr>
<td align="center"><a href="examples/differentiable_shape_rendering/optimize_scene.py"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/scene_optimization.gif" alt="Scene optimization: colours, materials and light" width="410"></a><br><sub><a href="examples/differentiable_shape_rendering/optimize_scene.py">Scene optimization: colours, materials and light</a></sub></td>
<td align="center"><a href="examples/multi_view_mesh_optimization"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/mesh_optimization.gif" alt="Mesh optimization from multi-view images" width="410"></a><br><sub><a href="examples/multi_view_mesh_optimization">Mesh optimization from multi-view images</a></sub></td>
</tr>
<tr>
<td align="center"><a href="examples/zero_shot_scene_reconstruction"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/zero_shot_reconstruction.gif" alt="Zero-shot scene reconstruction" width="410"></a><br><sub><a href="examples/zero_shot_scene_reconstruction">Zero-shot scene reconstruction</a></sub></td>
<td align="center"><a href="examples/bayesian_inverse_graphics"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/bayesian_inverse_graphics.gif" alt="Bayesian inverse graphics: posterior samples" width="410"></a><br><sub><a href="examples/bayesian_inverse_graphics">Bayesian inverse graphics: posterior samples</a></sub></td>
</tr>
<tr>
<td align="center"><a href="examples/probabilistic_programming/linear_regression.py"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/posterior.gif" alt="Posterior sampling" width="410"></a><br><sub><a href="examples/probabilistic_programming/linear_regression.py">Posterior sampling</a></sub></td>
<td align="center"><a href="examples/sam2/track_video.py"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/tracking.gif" alt="SAM 2 video tracking" width="410"></a><br><sub><a href="examples/sam2/track_video.py">SAM 2 video tracking</a></sub></td>
</tr>
<tr>
<td align="center"><a href="examples/sonic"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/sonic.gif" alt="SONIC humanoid control" width="410"></a><br><sub><a href="examples/sonic">SONIC humanoid control</a></sub></td>
<td align="center"><a href="examples/flower"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/flower.gif" alt="FLOWER manipulation policy" width="410"></a><br><sub><a href="examples/flower">FLOWER manipulation policy</a></sub></td>
</tr>
<tr>
<td align="center"><a href="examples/differentiable_shape_rendering/phong_realism_levels.py"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/phong_realism.webp" alt="Phong realism levels" width="410"></a><br><sub><a href="examples/differentiable_shape_rendering/phong_realism_levels.py">Phong realism levels</a></sub></td>
<td align="center"><a href="examples/differentiable_shape_rendering"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/orbit.webp" alt="Camera orbit" width="410"></a><br><sub><a href="examples/differentiable_shape_rendering">Camera orbit</a></sub></td>
</tr>
<tr>
<td align="center"><a href="examples/zero_shot_scene_reconstruction"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/cage_twist.webp" alt="Cage deformation" width="410"></a><br><sub><a href="examples/zero_shot_scene_reconstruction">Cage deformation</a></sub></td>
</tr>
</table>

### Rendering meshes

<p align="center">
  <a href="examples/differentiable_mesh_rendering"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/bunny_render.png" alt="The Stanford bunny rendered with soft shadows" width="560"></a>
</p>

## Research built with PAZ

<table>
<tr>
<td width="380"><a href="examples/bayesian_inverse_graphics"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/bayesian_inverse_graphics.gif" alt="Bayesian inverse graphics" width="360"></a></td>
<td>

**Bayesian Inverse Graphics for Few-Shot Concept Learning** (NeSy 2024). Few-shot concept learning as Bayesian inference over the parameters of a rendered scene. The example fits the lights and floor of a scene with differentiable rendering, learns priors over object pose, scale, colour and material with bijectors, and samples the posterior of a new image with MCMC.

</td>
</tr>
<tr>
<td width="380"><a href="examples/zero_shot_scene_reconstruction"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/zero_shot_reconstruction.gif" alt="Zero-shot scene reconstruction" width="360"></a></td>
<td>

**Differentiable Inverse Graphics for Zero-Shot Scene Reconstruction and Robot Grasping** (IEEE RA-L 2026). Reconstructs the objects of a scene from one RGB-D image and its object masks, with no training on those objects. The example fits ellipsoids to the colours, depth and masks with L-BFGS and then refines them into meshes by optimizing deformation cages.

</td>
</tr>
<tr>
<td width="380"><a href="examples/action_scores"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/action_scores.jpg" alt="Difficulty estimation with action scores" width="360"></a></td>
<td>

**Difficulty Estimation with Action Scores for Computer Vision Tasks** (CVPR Workshops 2023). The action of a sample is its loss summed over training, which ranks samples by difficulty with no change to the model. The example trains MiniXception on CIFAR-10 and shows the hardest and easiest test images.

</td>
</tr>
<tr>
<td width="380"><a href="examples/emotion_classifier"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/research_emotion.jpg" alt="Real-time emotion classification" width="360"></a></td>
<td>

**Real-time Convolutional Neural Networks for Emotion and Gender Classification** (arXiv:1710.07557). Small Xception-style networks that classify the emotion or gender of detected faces in real time. The examples [emotion_classifier](examples/emotion_classifier) and [imdb_classifier](examples/imdb_classifier) train and run them.

</td>
</tr>
</table>

The BibTeX entries are in the [Citation](#citation) section.

## Examples

Every folder in [examples](examples) is a standalone script or demo, most with a README.

### Differentiable rendering · shapes · `paz.graphics`

<table>
<tr>
<td align="center"><a href="examples/differentiable_shape_rendering/cornell_box.py"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/gallery_cornell_box.png" alt="Cornell box" width="270"></a><br><sub><a href="examples/differentiable_shape_rendering/cornell_box.py">Cornell box</a></sub></td>
<td align="center"><a href="examples/differentiable_shape_rendering/phong_realism_levels.py"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/gallery_phong_realism.png" alt="Phong realism levels" width="270"></a><br><sub><a href="examples/differentiable_shape_rendering/phong_realism_levels.py">Phong realism levels</a></sub></td>
</tr>
</table>

<details><summary>8 more</summary>

<table>
<tr>
<td align="center"><a href="examples/differentiable_shape_rendering/optimize_scene.py"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/gallery_scene_optimization.png" alt="Scene optimization" width="270"></a><br><sub><a href="examples/differentiable_shape_rendering/optimize_scene.py">Scene optimization</a></sub></td>
<td align="center"><a href="examples/differentiable_shape_rendering/visualize_scene_gradients.py"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/gallery_gradients.png" alt="Scene gradients" width="270"></a><br><sub><a href="examples/differentiable_shape_rendering/visualize_scene_gradients.py">Scene gradients</a></sub></td>
<td align="center"><a href="examples/differentiable_rendering/prototypes.py"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/gallery_patterns.png" alt="Patterns" width="270"></a><br><sub><a href="examples/differentiable_rendering/prototypes.py">Patterns</a></sub></td>
</tr>
<tr>
<td align="center"><a href="examples/differentiable_shape_rendering/realistic_primitives.py"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/gallery_primitives.png" alt="Primitives" width="270"></a><br><sub><a href="examples/differentiable_shape_rendering/realistic_primitives.py">Primitives</a></sub></td>
<td align="center"><a href="examples/differentiable_rendering/globe.py"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/gallery_globe.png" alt="Textured globe" width="270"></a><br><sub><a href="examples/differentiable_rendering/globe.py">Textured globe</a></sub></td>
<td align="center"><a href="examples/differentiable_shape_rendering/shininess_vs_specular.py"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/gallery_shininess.png" alt="Shininess × specular" width="270"></a><br><sub><a href="examples/differentiable_shape_rendering/shininess_vs_specular.py">Shininess × specular</a></sub></td>
</tr>
<tr>
<td align="center"><a href="examples/differentiable_shape_rendering/phong_vs_cook_torrance.py"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/gallery_cook_torrance.png" alt="Phong vs Cook–Torrance" width="270"></a><br><sub><a href="examples/differentiable_shape_rendering/phong_vs_cook_torrance.py">Phong vs Cook–Torrance</a></sub></td>
<td align="center"><a href="examples/differentiable_shape_rendering/mask_boxes.py"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/gallery_masks.png" alt="Shape masks" width="270"></a><br><sub><a href="examples/differentiable_shape_rendering/mask_boxes.py">Shape masks</a></sub></td>
</tr>
</table>

</details>

### Differentiable rendering · meshes · `paz.graphics.mesh`

<table>
<tr>
<td align="center"><a href="examples/multi_view_mesh_optimization"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/mesh_optimization.gif" alt="Multi-view mesh fit" width="270"></a><br><sub><a href="examples/multi_view_mesh_optimization">Multi-view mesh fit</a></sub></td>
<td align="center"><a href="examples/differentiable_mesh_rendering"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/gallery_mesh_gradients.png" alt="Vertex gradients" width="270"></a><br><sub><a href="examples/differentiable_mesh_rendering">Vertex gradients</a></sub></td>
<td align="center"><a href="examples/zero_shot_scene_reconstruction"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/gallery_cage.png" alt="Cage deformation" width="270"></a><br><sub><a href="examples/zero_shot_scene_reconstruction">Cage deformation</a></sub></td>
</tr>
</table>

### 6D pose from synthetic data · `paz.graphics`, `paz.image`

<table>
<tr>
<td align="center"><a href="examples/pix2pose"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/gallery_pix2pose_pipeline.png" alt="Pix2Pose pipeline" width="270"></a><br><sub><a href="examples/pix2pose">Pix2Pose pipeline</a></sub></td>
<td align="center"><a href="examples/pix2pose/visualize_domain_randomization.py"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/gallery_pix2pose_randomization.jpg" alt="Domain randomization" width="270"></a><br><sub><a href="examples/pix2pose/visualize_domain_randomization.py">Domain randomization</a></sub></td>
<td align="center"><a href="examples/pix2pose"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/gallery_pix2pose_pose.png" alt="Pix2Pose pose" width="270"></a><br><sub><a href="examples/pix2pose">Pix2Pose pose</a></sub></td>
</tr>
</table>

<details><summary>1 more</summary>

<table>
<tr>
<td align="center"><a href="examples/implicit_orientation_learning"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/gallery_implicit_orientation.png" alt="Implicit orientation codebook" width="270"></a><br><sub><a href="examples/implicit_orientation_learning">Implicit orientation codebook</a></sub></td>
</tr>
</table>

</details>

### Probabilistic programming · `paz.inference`

<table>
<tr>
<td align="center"><a href="examples/probabilistic_programming/linear_regression.py"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/gallery_regression.png" alt="Linear regression" width="270"></a><br><sub><a href="examples/probabilistic_programming/linear_regression.py">Linear regression</a></sub></td>
<td align="center"><a href="examples/probabilistic_programming/gaussian_mixture_model.py"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/gallery_mixture.png" alt="Gaussian mixture" width="270"></a><br><sub><a href="examples/probabilistic_programming/gaussian_mixture_model.py">Gaussian mixture</a></sub></td>
<td align="center"><a href="examples/probabilistic_programming/hierarchical_linear_regression.py"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/gallery_hierarchical.png" alt="Hierarchical regression" width="270"></a><br><sub><a href="examples/probabilistic_programming/hierarchical_linear_regression.py">Hierarchical regression</a></sub></td>
</tr>
</table>

<details><summary>8 more</summary>

<table>
<tr>
<td align="center"><a href="examples/probabilistic_programming/lotka_volterra_ode.py"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/gallery_lotka_volterra.png" alt="Lotka–Volterra" width="270"></a><br><sub><a href="examples/probabilistic_programming/lotka_volterra_ode.py">Lotka–Volterra</a></sub></td>
<td align="center"><a href="examples/probabilistic_programming/neals_funnel.py"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/gallery_funnel.png" alt="Neal's funnel" width="270"></a><br><sub><a href="examples/probabilistic_programming/neals_funnel.py">Neal's funnel</a></sub></td>
<td align="center"><a href="examples/probabilistic_programming/ising_model.py"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/gallery_ising.png" alt="Ising model" width="270"></a><br><sub><a href="examples/probabilistic_programming/ising_model.py">Ising model</a></sub></td>
</tr>
<tr>
<td align="center"><a href="examples/plane_detection"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/gallery_plane.png" alt="Plane detection" width="270"></a><br><sub><a href="examples/plane_detection">Plane detection</a></sub></td>
<td align="center"><a href="examples/probabilistic_programming/fit_bijector.py"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/gallery_bijector.png" alt="Fit a bijector" width="270"></a><br><sub><a href="examples/probabilistic_programming/fit_bijector.py">Fit a bijector</a></sub></td>
<td align="center"><a href="examples/probabilistic_programming/change_point_switch.py"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/gallery_change_point.png" alt="Change point" width="270"></a><br><sub><a href="examples/probabilistic_programming/change_point_switch.py">Change point</a></sub></td>
</tr>
<tr>
<td align="center"><a href="examples/probabilistic_programming/fit_ellipsoid.py"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/gallery_ellipsoid.png" alt="Ellipsoid fit" width="270"></a><br><sub><a href="examples/probabilistic_programming/fit_ellipsoid.py">Ellipsoid fit</a></sub></td>
<td align="center"><a href="examples/probabilistic_programming/robust_outlier_switch.py"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/gallery_robust_switch.png" alt="Robust outlier switch" width="270"></a><br><sub><a href="examples/probabilistic_programming/robust_outlier_switch.py">Robust outlier switch</a></sub></td>
</tr>
</table>

</details>

### Detection · `paz.applications`

<table>
<tr>
<td align="center"><a href="examples/rf_detr"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/gallery_detection.jpg" alt="RF-DETR" width="270"></a><br><sub><a href="examples/rf_detr">RF-DETR</a></sub></td>
<td align="center"><a href="examples/efficientdet"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/gallery_efficientdet.jpg" alt="EfficientDet" width="270"></a><br><sub><a href="examples/efficientdet">EfficientDet</a></sub></td>
<td align="center"><a href="examples/pf_rpn"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/gallery_proposals.jpg" alt="PF-RPN proposals" width="270"></a><br><sub><a href="examples/pf_rpn">PF-RPN proposals</a></sub></td>
</tr>
</table>

<details><summary>6 more</summary>

<table>
<tr>
<td align="center"><a href="examples/object_detection"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/gallery_ssd.jpg" alt="SSD" width="270"></a><br><sub><a href="examples/object_detection">SSD</a></sub></td>
<td align="center"><a href="examples/hand_detection"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/gallery_hand_detection.jpg" alt="Hand detection" width="270"></a><br><sub><a href="examples/hand_detection">Hand detection</a></sub></td>
<td align="center"><a href="examples/face_detection"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/gallery_face_detection.jpg" alt="Haar face detection" width="270"></a><br><sub><a href="examples/face_detection">Haar face detection</a></sub></td>
</tr>
<tr>
<td align="center"><a href="examples/object_detection/augment_demo.py"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/gallery_augmentation.jpg" alt="Detection augmentation" width="270"></a><br><sub><a href="examples/object_detection/augment_demo.py">Detection augmentation</a></sub></td>
<td align="center"><a href="paz/applications/detectors.py"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/gallery_yunet.jpg" alt="YuNet face detection" width="270"></a><br><sub><a href="paz/applications/detectors.py">YuNet face detection</a></sub></td>
<td align="center"><a href="examples/face_anonymization"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/gallery_face_anonymization.jpg" alt="YuNet face anonymization" width="270"></a><br><sub><a href="examples/face_anonymization">YuNet face anonymization</a></sub></td>
</tr>
</table>

</details>

### Pose and keypoints · `paz.applications`

<table>
<tr>
<td align="center"><a href="examples/human_pose_estimation_2D"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/gallery_human_pose.jpg" alt="Human pose 2D" width="270"></a><br><sub><a href="examples/human_pose_estimation_2D">Human pose 2D</a></sub></td>
<td align="center"><a href="examples/human_pose_estimation_3D"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/gallery_human_pose_3D.png" alt="Human pose 3D" width="270"></a><br><sub><a href="examples/human_pose_estimation_3D">Human pose 3D</a></sub></td>
<td align="center"><a href="examples/hand_pose_estimation"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/gallery_hand_pose.png" alt="Hand pose" width="270"></a><br><sub><a href="examples/hand_pose_estimation">Hand pose</a></sub></td>
</tr>
</table>

<details><summary>2 more</summary>

<table>
<tr>
<td align="center"><a href="examples/keypoint_estimation"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/gallery_face_keypoints.jpg" alt="Face keypoints" width="270"></a><br><sub><a href="examples/keypoint_estimation">Face keypoints</a></sub></td>
<td align="center"><a href="examples/head_pose_estimation_6D"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/gallery_head_pose.png" alt="Head pose" width="270"></a><br><sub><a href="examples/head_pose_estimation_6D">Head pose</a></sub></td>
</tr>
</table>

</details>

Also: [probabilistic facial keypoints](examples/probabilistic_keypoint_estimation).

### Segmentation · `paz.applications`, `paz.models`

<table>
<tr>
<td align="center"><a href="examples/sam2"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/gallery_segmentation.jpg" alt="SAM 2" width="270"></a><br><sub><a href="examples/sam2">SAM 2</a></sub></td>
<td align="center"><a href="examples/sam2/track_video.py"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/gallery_tracking.png" alt="SAM 2 tracking" width="270"></a><br><sub><a href="examples/sam2/track_video.py">SAM 2 tracking</a></sub></td>
<td align="center"><a href="examples/semantic_segmentation"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/gallery_unet.png" alt="U-Net on shapes" width="270"></a><br><sub><a href="examples/semantic_segmentation">U-Net on shapes</a></sub></td>
</tr>
</table>

<details><summary>2 more</summary>

<table>
<tr>
<td align="center"><a href="examples/semantic_segmentation"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/gallery_cityscapes.png" alt="U-Net on Cityscapes" width="270"></a><br><sub><a href="examples/semantic_segmentation">U-Net on Cityscapes</a></sub></td>
<td align="center"><a href="examples/unsupervised_part_segmentation"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/gallery_part_segmentation.jpg" alt="Unsupervised part segmentation (DINOv2)" width="270"></a><br><sub><a href="examples/unsupervised_part_segmentation">Unsupervised part segmentation (DINOv2)</a></sub></td>
</tr>
</table>

</details>

### Foundation models · `paz.models.foundation`

<table>
<tr>
<td align="center"><a href="examples/depth_anything3"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/gallery_depth.jpg" alt="Depth Anything 3" width="270"></a><br><sub><a href="examples/depth_anything3">Depth Anything 3</a></sub></td>
<td align="center"><a href="examples/gemma4"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/gallery_gemma.png" alt="Gemma 4" width="270"></a><br><sub><a href="examples/gemma4">Gemma 4</a></sub></td>
<td align="center"><a href="examples/speech_to_text"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/gallery_whisper.png" alt="Whisper" width="270"></a><br><sub><a href="examples/speech_to_text">Whisper</a></sub></td>
</tr>
</table>

<details><summary>2 more</summary>

<table>
<tr>
<td align="center"><a href="paz/applications/feature_matchers.py"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/gallery_matching.jpg" alt="XFeat matching" width="270"></a><br><sub><a href="paz/applications/feature_matchers.py">XFeat matching</a></sub></td>
<td align="center"><a href="paz/models/foundation/dinov2"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/gallery_dino.jpg" alt="DINO features" width="270"></a><br><sub><a href="paz/models/foundation/dinov2">DINO features</a></sub></td>
</tr>
</table>

</details>

### Few-shot, attention and faces · `paz.models`

<table>
<tr>
<td align="center"><a href="examples/prototypical_networks"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/gallery_protonet.png" alt="Prototypical networks" width="270"></a><br><sub><a href="examples/prototypical_networks">Prototypical networks</a></sub></td>
<td align="center"><a href="examples/model_agnostic_meta_learning"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/gallery_maml.png" alt="MAML" width="270"></a><br><sub><a href="examples/model_agnostic_meta_learning">MAML</a></sub></td>
<td align="center"><a href="examples/eigenfaces"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/gallery_eigenfaces.jpg" alt="Eigenfaces" width="270"></a><br><sub><a href="examples/eigenfaces">Eigenfaces</a></sub></td>
</tr>
</table>

<details><summary>1 more</summary>

<table>
<tr>
<td align="center"><a href="examples/spatial_transformer_networks"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/gallery_stn.png" alt="Spatial transformer" width="270"></a><br><sub><a href="examples/spatial_transformer_networks">Spatial transformer</a></sub></td>
</tr>
</table>

</details>

### Robotics and control · `paz.models.foundation`

<table>
<tr>
<td align="center"><a href="examples/sonic"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/gallery_sonic.png" alt="SONIC" width="270"></a><br><sub><a href="examples/sonic">SONIC</a></sub></td>
<td align="center"><a href="examples/flower"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/gallery_flower.jpg" alt="FLOWER" width="270"></a><br><sub><a href="examples/flower">FLOWER</a></sub></td>
<td align="center"><a href="examples/gear_wbc"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/gallery_gear_wbc.png" alt="GEAR whole-body control" width="270"></a><br><sub><a href="examples/gear_wbc">GEAR whole-body control</a></sub></td>
</tr>
</table>

Also: [a learned G1 walking policy in MuJoCo](examples/learning_to_walk) and [learning to walk with PPO](examples/rl_gym).

### 3D geometry and remote functions · `paz.remote`

<table>
<tr>
<td align="center"><a href="examples/structure_from_motion"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/gallery_structure_from_motion.png" alt="Structure from motion" width="270"></a><br><sub><a href="examples/structure_from_motion">Structure from motion</a></sub></td>
<td align="center"><a href="examples/remote"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/gallery_remote.png" alt="Remote detection" width="270"></a><br><sub><a href="examples/remote">Remote detection</a></sub></td>
</tr>
</table>

## Backend

The reusable modules behind the examples, one figure each with a short snippet. The snippets that read `image.jpg` take any photo.

### `paz.image`

Color jitter, flips, blur and rotations, all jit- and vmap-able.

<p align="center"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/backend_image.jpg" alt="paz.image" width="560"></p>

```python
import jax
import paz

image = paz.image.load("image.jpg")
keys = jax.random.split(jax.random.key(0), 2)
image = paz.image.random_hue(keys[0], image, 0.15)
image = paz.image.random_color_transform(keys[1], image)
image = paz.image.normalize(paz.image.flip_left_right(image))
image = paz.image.apply_gaussian_blur(image, 7, 1.5)
image = paz.image.rotate(image, 15.0, mode="constant")
print(image.shape, image.dtype)
```

### `paz.pointcloud` · `paz.plane`

Point clouds from depth, voxel downsampling, outlier removal and RANSAC plane fits.

<p align="center"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/backend_pointcloud.png" alt="paz.pointcloud · paz.plane" width="560"></p>

```python
import jax
import jax.numpy as jp
import paz

intrinsics = jp.array([[100.0, 0, 32], [0, 100.0, 24], [0, 0, 1]])
depth = jp.full((48, 64), 2.0)
cloud = paz.pointcloud.from_depth(depth, intrinsics).reshape(-1, 3)
sparse = paz.pointcloud.voxel_downsample(cloud, 0.05)
key = jax.random.key(0)
plane, _, inliers = paz.plane.fit_RANSAC(key, cloud, None, 100, 0.01)
print(cloud.shape, sparse.shape, int(inliers.sum()))
```

### `paz.boxes` · `paz.detection`

Box encodings, IOU, jitter, non-maximum suppression and detection augmentation.

<p align="center"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/backend_boxes.png" alt="paz.boxes · paz.detection" width="560"></p>

```python
import jax.numpy as jp
import paz

boxes = jp.array([[10.0, 10, 50, 50], [12, 12, 52, 52], [60, 60, 90, 90]])
print(paz.boxes.compute_IOU(boxes[0], boxes))
scores = jp.array([[0.9], [0.8], [0.7]])
detections = jp.concatenate([boxes, scores], axis=1)
kept = paz.detection.apply_NMS(detections, 0.5, 3)
print(kept[kept[:, 4] != -1])
```

### `paz.SO3` · `paz.SE3`

Sampling, composing and interpolating rotations and rigid poses.

<p align="center"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/backend_lie.png" alt="paz.SO3 · paz.SE3" width="560"></p>

```python
import jax
import jax.numpy as jp
import paz

rotation = paz.SO3.sample(jax.random.key(0))
pose_A = paz.SE3.to_affine_matrix(rotation, jp.array([0.0, 0.0, 5.0]))
pose_B = paz.SE3.translation(jp.array([1.0, 0.0, 5.0]))
relative = paz.SE3.log(paz.SE3.invert(pose_A) @ pose_B)
halfway = pose_A @ paz.SE3.exp(0.5 * relative)
print(halfway[:3, 3])
```

### `paz.pinhole` · `paz.draw`

Camera matrices, projections, bounding boxes and drawing.

<p align="center"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/backend_pinhole.png" alt="paz.pinhole · paz.draw" width="560"></p>

```python
import jax
import jax.numpy as jp
import numpy as np
import paz

intrinsics = paz.pinhole.intrinsics_from_HFOV(240, 320)
pose = paz.SE3.translation(jp.array([0.0, 0.0, 4.0]))
camera_matrix = paz.pinhole.make_camera_matrix(intrinsics, pose)
corners = paz.pinhole.build_cube_corners(-jp.ones(3), jp.ones(3))
project = jax.vmap(paz.pinhole.project_to_2D, (None, 0))
points2D = np.asarray(project(camera_matrix, corners)).astype(int)
image = paz.draw.cube(np.zeros((240, 320, 3), np.uint8), points2D)
print(points2D)
```

### `paz.mask` · `paz.features`

Mask boxes, image gradients and local maxima.

<p align="center"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/backend_masks_keypoints.png" alt="paz.mask · paz.features" width="560"></p>

```python
import jax.numpy as jp
import paz

mask = jp.zeros((64, 64)).at[10:30, 20:50].set(1)
print(paz.mask.to_box(mask, 1))
image = paz.image.normalize(paz.image.load("image.jpg"))
gray = paz.image.rgb_to_gray(image)[..., 0]
strength = jp.linalg.norm(paz.image.apply_sobel(gray), axis=-1)
maxima = paz.features.find_local_maxima(strength, 15) & (strength > 0)
print(int(maxima.sum()))
```

### `paz.distributions` · `paz.bijectors`

Distributions, mixtures and bijector-transformed distributions.

<p align="center"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/backend_distributions.png" alt="paz.distributions · paz.bijectors" width="560"></p>

```python
import jax
import jax.numpy as jp
import paz

weights = paz.distributions.Categorical(probs=jp.array([0.3, 0.7]))
normals = paz.distributions.Normal(jp.array([-1.0, 1.0]), 0.3)
mixture = paz.distributions.MixtureSameFamily(weights, normals)
normal, exp = paz.distributions.Normal(0.0, 0.5), paz.bijectors.Exp()
log_normal = paz.distributions.TransformedDistribution(normal, exp)
samples = log_normal.sample(1000, jax.random.key(0))
print(mixture.prob(jp.array([-1.0, 0.0, 1.0])), samples.min())
```

### `paz.audio`

Log-mel spectrograms.

<p align="center"><img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/backend_audio.png" alt="paz.audio" width="560"></p>

```python
import jax.numpy as jp
import paz

rate, num_samples = 16000, 16000
time = jp.arange(num_samples) / rate
waveform = jp.sin(2.0 * jp.pi * (200.0 + 1900.0 * time) * time)
filters = paz.audio.build_mel_filters(80, 400, rate, 45.245640471924965)
args = waveform, jp.asarray(filters), num_samples, 400, 160
spectrogram = paz.audio.log_mel_spectrogram(*args)
print(spectrogram.shape)
```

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

### Differentiable mesh rendering

The gradient of the mean depth with respect to the vertices of a mesh:

```python
import jax
import jax.numpy as jp
import paz
from paz.graphics import Material, PointLight, Scene
from paz.graphics.mesh import Mesh, build_sphere

shape = (32, 32)
intrinsics = paz.graphics.camera.compute_intrinsics(jp.pi / 3.0, *shape)
eye, up = jp.array([0.0, 0.0, 4.0]), jp.array([0.0, 1.0, 0.0])
pose = paz.SE3.view_transform(eye, jp.zeros(3), up)
lights = [PointLight(jp.ones(3), jp.array([0.0, 5.0, 5.0]))]
vertices, faces, edges = build_sphere(radius=1.0, subdivisions=2)
colors = jp.full(vertices.shape, 0.7)
material = Material(jp.zeros(3), 0.1, 0.7, 0.5, 100.0)

def compute_mean_depth(vertices):
    mesh = Mesh(vertices, colors, jp.eye(4), material, faces, edges)
    scene = Scene([mesh])
    args = shape, intrinsics, pose, scene, None, lights, (1, 1), 1024
    image, depth = paz.graphics.render(*args)
    return jp.mean(depth)

gradient = jax.jit(jax.grad(compute_mean_depth))(vertices)
print(vertices.shape, gradient.shape)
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
| YuNet | Face detection and anonymization | [paz/models/detection/yunet](paz/models/detection/yunet) | [face_anonymization](examples/face_anonymization) |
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

## Media credits

The images and animations above are made with PAZ by the scripts in [scripts/readme](scripts/readme) and are hosted in [altamira-data](https://github.com/oarriaga/altamira-data).

- Photos from COCO val2017, [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/), image ids 785, 5001, 7574, 13659, 58111, 94336, 132796, 146489, 166277, 198641, 211825, 255965, 257896, 284623, 286553, 291791, 343076, 389381, 389812, 409475, 446522, 460841, 520531, 527427, 532690 and 562059. Among them, photos by Flickr users [MollySVH](https://www.flickr.com/photos/18472724@N00/4252543190) (RF-DETR, face detection), [tachyondecay](https://www.flickr.com/photos/tachyondecay/4340091694) (SAM 2), [Nick J Webb](https://www.flickr.com/photos/nickwebb/3404640306) (human pose), [phandcp](https://www.flickr.com/photos/conradpeter/6924897347) (depth), [angusgr](https://www.flickr.com/photos/angusgr/5987177856) (matching), [ubrayj02](https://www.flickr.com/photos/ubrayj02/5457068434) (YuNet face detection and anonymization) and [TexasDarkHorse](https://www.flickr.com/photos/utahdarkhorse/3470619108) (backend figures).
- Stanford Bunny from the [Stanford 3D Scanning Repository](http://graphics.stanford.edu/data/3Dscanrep/), Stanford Computer Graphics Laboratory.
- Spot by Keenan Crane, CC0, in the multi-view mesh optimization.
- Earth texture from NASA's Blue Marble, public domain, on the textured globe.
- Whisper clip from the LibriVox recording of *Moby-Dick*, chapters 1 and 2, read by Stewart Wills, [Public Domain Mark](https://creativecommons.org/publicdomain/mark/1.0/).
- [Omniglot](https://github.com/brendenlake/omniglot) characters (MIT License) for prototypical networks, and cluttered MNIST from [spatial-transformer-tensorflow](https://github.com/daviddao/spatial-transformer-tensorflow) (MIT License) for the spatial transformer.
- Cityscapes: only ground-truth and predicted label maps of validation scenes are shown, no camera frames.
- Eigenfaces: only the mean face and eigenfaces of FER2013 with the FERPlus labels are shown, no individual face.
- CIFAR-10 test images in the action scores figure.

## Citation

If you use PAZ please consider citing it. You can also find our paper here [https://arxiv.org/abs/2010.14541](https://arxiv.org/abs/2010.14541).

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

<details><summary>BibTeX of the research built with PAZ</summary>

```BibTeX
@inproceedings{arriaga2024bayesian,
  title={Bayesian Inverse Graphics for Few-Shot Concept Learning},
  author={Arriaga, Octavio and Guo, Jichen and Adam, Rebecca and Houben, Sebastian and Kirchner, Frank},
  booktitle={International Conference on Neural-Symbolic Learning and Reasoning},
  pages={141--165},
  year={2024},
  organization={Springer}
}

@article{ArriagaCamargo2026Differentiable,
  author    = {Arriaga Camargo, Luis Octavio and Sharma, Proneet Kumar and Guo, Jichen and Otto,
               Marc and Kadwe, Siddhant and Adam, Rebecca},
  title     = {Differentiable Inverse Graphics for Zero-Shot Scene Reconstruction and Robot
               Grasping},
  journal   = {{IEEE} Robotics and Automation Letters},
  volume    = {11},
  number    = {6},
  pages     = {7684--7691},
  month     = may,
  year      = {2026},
  publisher = {IEEE},
  doi       = {10.1109/LRA.2026.3688054},
  url       = {https://robotik.dfki-bremen.de/de/forschung/publikationen/17295}
}

@inproceedings{arriaga2023difficulty,
  title={Difficulty Estimation with Action Scores for Computer Vision Tasks},
  author={Arriaga, Octavio and Palacio, Sebastian and Valdenegro-Toro, Matias},
  booktitle={CVPR Workshops (LatinX in CV)},
  pages={245--253},
  year={2023}
}

@article{arriaga2017real,
  title={Real-time Convolutional Neural Networks for Emotion and Gender Classification},
  author={Arriaga, Octavio and Valdenegro-Toro, Matias and Pl{\"o}ger, Paul},
  journal={arXiv preprint arXiv:1710.07557},
  year={2017}
}
```

</details>

## Funding
PAZ is currently developed in the [Robotics Group](https://robotik.dfki-bremen.de/de/ueber-uns/universitaet-bremen-arbeitsgruppe-robotik.html) of the [University of Bremen](https://www.uni-bremen.de/), together with the [Robotics Innovation Center](https://robotik.dfki-bremen.de/en/startpage.html) of the **German Research Center for Artificial Intelligence** (DFKI) in **Bremen**.
PAZ has been funded by the German Federal Ministry for Economic Affairs and Energy and the [German Aerospace Center](https://www.dlr.de/DE/Home/home_node.html) (DLR).
PAZ been used and/or developed in the projects [TransFIT](https://robotik.dfki-bremen.de/en/research/projects/transfit.html) and [KiMMI-SF](https://robotik.dfki-bremen.de/en/research/projects/kimmi-sf/).

<p align="center">
<img src="https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/funding_partners.png" width="1200">
</p>
