# Bayesian inverse graphics

Few-shot concept learning as Bayesian inference over the parameters of a
rendered scene. The scripts fit the shared parts of a scene (lights, floor
and materials) with differentiable rendering, learn priors over the
objects' pose, scale, colour and material, and then sample the posterior of
those parameters for a new image with MCMC.

![Posterior samples of a scene](https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/bayesian_inverse_graphics.gif)

| Script | What it does |
| --- | --- |
| `optimize_scene.py` | Fits the lights, the floor and one material per object class to the training images with differentiable rendering and Adam. |
| `optimize_bijectors.py` | Learns bijector-transformed priors over object shift, rotation, scale, class and material from the fitted scene. |
| `extract_features.py` | Selects the VGG16 feature maps that differ least between the images and renders of the fitted scene, used by an optional feature likelihood. |
| `learn_concept.py` | Samples the posterior of the scene parameters of one image with Metropolis-Hastings chains and writes summaries, plots and posterior samples. |
| `observation_model.py` | The observation model, render function and likelihoods that the scripts share. |

## Run

Run the scripts in order from this directory. Each one writes a
timestamped folder under `--root` (default `experiments`) and the next one
reads the latest of them.

```bash
cd examples/bayesian_inverse_graphics
python3 optimize_scene.py
python3 optimize_bijectors.py
python3 extract_features.py
python3 learn_concept.py --concept 0 --shot_arg 0
```

The FS-CLVR dataset is downloaded on first use. `--dataset_name` selects
its scene: `plain` (default), `dark`, `room` or `ood`. `learn_concept.py`
runs on the GPU by default; pass `--device cpu` to run it on the CPU. It
runs 20 chains of 30 000 samples by default; `--num_chains` and
`--num_samples` make a quicker run.

## Output

`learn_concept.py` writes the observed image, the posterior mean and median
renders, trace and posterior plots of every parameter as PDF, and renders
of posterior samples in `posterior_samples/`.

## Reference

```bibtex
@inproceedings{arriaga2024bayesian,
  title={Bayesian Inverse Graphics for Few-Shot Concept Learning},
  author={Arriaga, Octavio and Guo, Jichen and Adam, Rebecca and
          Houben, Sebastian and Kirchner, Frank},
  booktitle={International Conference on Neural-Symbolic Learning and
             Reasoning},
  pages={141--165},
  year={2024},
  organization={Springer}
}
```
