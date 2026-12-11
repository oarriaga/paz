# Action scores

Action scores estimate how difficult each sample is for a model. The action
of a sample is its loss accumulated over the optimization steps:

```
A(x) = sum_n L(y, m(x; theta_n)) * delta_n
```

with one step per epoch and `delta_n = 1`. Samples that accumulate the most
loss are the hardest to learn; in the paper they are uncommon poses,
ambiguous objects or mislabeled samples. Samples with the lowest action
show what the model finds easy and can reveal biases. Computing the score
needs no change to the model.

![CIFAR10 test samples ranked by action score](https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/action_scores.jpg)

## What the code does

- `train_classifier.py` trains `paz.models.MiniXception` on the CIFAR10
  training split with Adam, reducing the learning rate when the test loss
  stops improving.
- `callbacks.ScalarActionScore` runs the model over the CIFAR10 test split
  at the end of every epoch and stores each sample's categorical
  cross-entropy in `scores.hdf5` (`evaluations`, shape
  `(epochs, num_samples, num_evaluators)`, test-split order; an incomplete
  last batch would be dropped).
- `callbacks.FeatureExtractor` stores the pooled features of the last
  residual block for every test sample in `features.hdf5` when training
  ends.
- `visualize_scores.py` sums the stored losses over the epochs to get the
  action of every test sample. It draws `action_scores.png` with the 6
  hardest and the 6 easiest test samples, each with its true label and
  action, and `action_curves.png` with the per-sample loss curves
  clustered with K-Means (`k = 3`) into easy, medium and hard, each
  cluster center shown with its three closest curves.

## Run

```bash
cd examples/action_scores
python3 train_classifier.py --root experiments --epochs 30
python3 visualize_scores.py --scores experiments/scores.hdf5 \
    --output action_scores.png --curves_output action_curves.png
```

Training writes `experiments/scores.hdf5`, `experiments/features.hdf5` and
`experiments/log.csv`. With 30 epochs it reaches about 75% test accuracy;
the visualization writes the 1280x640 figure above and the 1280x480 loss
curves.

## Reference

```bibtex
@InProceedings{Arriaga_2023_CVPR,
    author    = {Arriaga, Octavio and Palacio, Sebastian and
                 Valdenegro-Toro, Matias},
    title     = {Difficulty Estimation With Action Scores for Computer
                 Vision Tasks},
    booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision
                 and Pattern Recognition (CVPR) Workshops},
    month     = {June},
    year      = {2023},
    pages     = {245-253}
}
```
