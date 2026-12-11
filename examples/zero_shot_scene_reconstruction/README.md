# Zero-shot scene reconstruction

Reconstructs the objects of a scene from one RGB-D image and its object
masks, with no training on those objects. Each object starts as an
ellipsoid fitted to its points, the scene is refined with differentiable
rendering against the colours, depth and masks, and the ellipsoids are then
deformed into meshes through cages.

![Ellipsoids and then meshes fitted to a scene](https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/zero_shot_reconstruction.gif)

| Script | What it does |
| --- | --- |
| `reconstruct_with_shapes.py` | Fits an ellipsoid to the points of every mask, estimates the camera pose from the floor plane, then runs L-BFGS in three stages: lights and floor material, per-object materials, and object positions and scales. |
| `reconstruct_with_meshes.py` | Turns the fitted shapes into sphere meshes inside deformation cages and optimizes the cage vertices with AdamW against colour, depth and mask losses with smoothness and volume terms. |
| `backend/` | Ellipsoid fits, scene and mesh models, losses and writers shared by both scripts. |

## Run

```bash
cd examples/zero_shot_scene_reconstruction
python3 reconstruct_with_shapes.py --concept_arg 0
python3 reconstruct_with_meshes.py --concept_arg 0
```

The CLEVR-POSE scenes are downloaded on first use and `--concept_arg`
selects one. The mesh script reads the latest shape result of the same
`--concept_arg`. Both scripts use the GPU given by `--gpu_device` (default
0) and take `--gpu_memory` as the fraction of its memory to use;
`--image_size_ratio` lowers the render resolution (1.0 for shapes, 0.2 for
meshes by default).

## Output

Each script writes a timestamped folder under `experiments/CLEVRPOSE`
(`--root`) with its parameters, the optimization traces as images and
videos, loss and metric plots, and the final renders. The mesh script also
writes every object as an OBJ file and an orbit video of the reconstructed
scene.

## Reference

```bibtex
@article{ArriagaCamargo2026Differentiable,
  author    = {Arriaga Camargo, Luis Octavio and Sharma, Proneet Kumar and
               Guo, Jichen and Otto, Marc and Kadwe, Siddhant and
               Adam, Rebecca},
  title     = {Differentiable Inverse Graphics for Zero-Shot Scene
               Reconstruction and Robot Grasping},
  journal   = {{IEEE} Robotics and Automation Letters},
  volume    = {11},
  number    = {6},
  pages     = {7684--7691},
  month     = may,
  year      = {2026},
  publisher = {IEEE},
  doi       = {10.1109/LRA.2026.3688054}
}
```
