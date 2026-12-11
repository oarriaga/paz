# Spatial transformer networks

Trains `paz.models.STN` on cluttered MNIST: 40x40 images with one digit and
random clutter. A small localization network predicts a rotation and a
translation, the input is resampled with bilinear interpolation into a
28x28 crop around the digit, and a classifier reads the crop. The crop is
learned from the class labels alone, with no boxes.

![Cluttered MNIST digits, the attended box and the resampled digit](https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/gallery_stn.png)

| Script | What it does |
| --- | --- |
| `train.py` | Trains the network for 20 epochs, prints the predicted transforms of 32 validation images and shows the images and their crops. |
| `cluttered_mnist.py` | Downloads and splits the cluttered MNIST file. |
| `stn.py` | The bilinear resampling and transform layers. |

## Run

```bash
cd examples/spatial_transformer_networks
python3 train.py
```

`train.py` takes no options; the batch size (256) and the number of epochs
(20) are set at its top. It needs a display for the two windows it opens.

## Data

Cluttered MNIST from
[spatial-transformer-tensorflow](https://github.com/daviddao/spatial-transformer-tensorflow)
(MIT License), downloaded on first use.

## Reference

```bibtex
@inproceedings{jaderberg2015spatial,
  title={Spatial Transformer Networks},
  author={Jaderberg, Max and Simonyan, Karen and Zisserman, Andrew and
          Kavukcuoglu, Koray},
  booktitle={Advances in Neural Information Processing Systems},
  year={2015}
}
```
