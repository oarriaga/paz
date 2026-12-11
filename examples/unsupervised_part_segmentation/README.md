# Unsupervised part segmentation

Finds the same parts across several photos of one object category without
any labels. Each photo is center-cropped and passed through a frozen DINO
vision transformer. The first principal component of the patch features
separates the object from the background, and k-means on the foreground
features of all photos together groups patches into parts. Because the
clusters are shared, a part (for example the head of a cat) gets the same
label in every photo.

![Parts found with DINOv2 across COCO photos](https://raw.githubusercontent.com/oarriaga/altamira-data/master/images/paz_readme/gallery_part_segmentation.jpg)

| Script | What it does |
| --- | --- |
| `demo.py` | Loads the photos, computes foreground masks, a PCA view of the features and the part clusters. |
| `dino.py` | Builds DINOv2 and reads patch features from DINOv2 or DINOv3. |
| `model.py` | Cropping, joint features and foreground masks. |
| `pca.py` | PCA and k-means helpers. |

## Run

```bash
cd examples/unsupervised_part_segmentation
python3 demo.py
python3 demo.py --images cat_1.jpg cat_2.jpg cat_3.jpg cat_4.jpg
```

With no `--images` it downloads four COCO val2017 photos of cats
(CC BY 2.0). Other options: `--num_parts`, `--threshold` (foreground cut on
the first principal component), `--cluster_dimension`, `--H_crop` and
`--W_crop`.

## Expected output

Four windows, one after another: the cropped photos, the foreground masks,
the first three principal components of the foreground features shown as
colors, and the part clusters. On the default cats the clusters separate the
head, the chest and front legs, and the back of the body, with a little
background left in the masks.

## Model

The default `--dino dinov2_vitl14` is DINOv2-L/14 (crops must divide by 14,
518 by default). Its weights are the DINOv2-L encoder of Depth Anything 3,
which paz downloads; the depth head in that file is skipped. `vits16`,
`vitb16` and `vitl16` select DINOv3, which needs the ported DINOv3 weights in
`~/.keras/paz/models` (see `paz/models/foundation/dinov3`) and a crop that
divides by 16, for example `--H_crop 512 --W_crop 512`.

## Requirements

- `scikit-learn` for PCA and k-means.
- A display for the windows.
