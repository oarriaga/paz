# COCO val2017 image 5001, CC BY 2.0
import argparse

import paz

from style import GALLERY_SIZE
from style import load_coco_photo, crop_to_gallery, downsample


def draw_anonymized_faces(photo, H, W):
    anonymize = paz.applications.AnonymizeFacesYuNet()
    boxes, image = anonymize(photo)
    image = crop_to_gallery(paz.to_numpy(image), (0, 0), photo.shape[1])
    return downsample(paz.image.normalize(image), (H, W))


if __name__ == "__main__":
    description = "Draw the README face anonymization gallery image"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=GALLERY_SIZE[1])
    parser.add_argument("--height", type=int, default=GALLERY_SIZE[0])
    parser.add_argument("--output", default="gallery_face_anonymization.png")
    args = parser.parse_args()
    args = load_coco_photo(5001), args.height, args.width
    paz.image.write(parser.parse_args().output, draw_anonymized_faces(*args))
