# LPIPS — attribution

Port of the Learned Perceptual Image Patch Similarity metric, version 0.1,
from Zhang, Isola, Efros, Shechtman and Wang, "The Unreasonable Effectiveness
of Deep Features as a Perceptual Metric", CVPR 2018
(https://github.com/richzhang/PerceptualSimilarity).

- Metric code and linear layer weights: `lpips==0.1.4`, BSD-2-Clause,
  Copyright (c) 2018 Richard Zhang, Phillip Isola, Alexei A. Efros, Eli
  Shechtman, Oliver Wang.
- AlexNet and VGG16 feature weights: torchvision `IMAGENET1K_V1`
  (torchvision code is BSD-3-Clause). They were trained on ImageNet, whose
  terms restrict the dataset to non-commercial research and education.
  torchvision states that its pretrained weights may carry the terms of the
  dataset they were trained on. Check those terms before commercial use.

`lpips_alex_v0.1_paz_jax.weights.h5` and `lpips_vgg_v0.1_paz_jax.weights.h5`
were converted with `port_weights.py` using torch 2.9.0, torchvision 0.24.0
and lpips 0.1.4. The converted models match the reference to 7e-8 absolute
on random image pairs at 64×64, 100×77 and 224×224.
