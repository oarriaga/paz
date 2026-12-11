# COCO val2017 image 389381, CC BY 2.0
import argparse

import numpy as np
import paz

from style import CORAL, TEAL, DANDELION, INK, GROUND, GALLERY_SIZE
from style import load_coco_photo, crop_to_gallery, downsample, to_uint8


def draw_proposals(photo, num_boxes, H, W):
    propose = paz.applications.DetectPFRPN(0.5, num_boxes, draw=False)
    boxes, scores = propose(photo)
    palette = [to_uint8(color) for color in [CORAL, TEAL, DANDELION, INK]]
    image = np.array(photo)
    # Drawing the weakest first leaves the strongest proposals on top.
    for box_arg, box in reversed(list(enumerate(paz.to_numpy(boxes)))):
        color = palette[box_arg % len(palette)]
        image = paz.draw.box(image, box.tolist(), to_uint8(GROUND), 7)
        image = paz.draw.box(image, box.tolist(), color, 4)
    image = crop_to_gallery(image, (0, 30), photo.shape[1])
    return downsample(paz.image.normalize(image), (H, W))


if __name__ == "__main__":
    description = "Draw the README class-agnostic proposals gallery image"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=GALLERY_SIZE[1])
    parser.add_argument("--height", type=int, default=GALLERY_SIZE[0])
    parser.add_argument("--num_boxes", type=int, default=15)
    parser.add_argument("--output", default="gallery_proposals.png")
    args = parser.parse_args()
    args = load_coco_photo(389381), args.num_boxes, args.height, args.width
    paz.image.write(parser.parse_args().output, draw_proposals(*args))
