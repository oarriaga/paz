# COCO val2017 image 286553, CC BY 2.0
import argparse

import numpy as np
import paz

from style import CORAL, TEAL, GALLERY_SIZE
from style import load_coco_photo, crop_to_gallery, downsample, to_uint8
from style import draw_tagged_box


def draw_faces_and_eyes(photo, corner, width, H, W):
    detect_faces = paz.applications.HaarCascadeFrontalFaceDetector(draw=False)
    detect_eyes = paz.applications.HaarCascadeEyeDetector(1.1, draw=False)
    faces = detect_boxes(detect_faces, photo)
    eyes = find_eyes_in_faces(photo, faces, detect_eyes)
    image = paz.draw.boxes(np.array(photo), eyes, to_uint8(TEAL), 3)
    for face in faces:
        image = draw_tagged_box(image, face, "face", to_uint8(CORAL))
    # Cropping after detecting keeps the cascade on the photo it was shown.
    image = crop_to_gallery(image, corner, width)
    return downsample(paz.image.normalize(image), (H, W))


def detect_boxes(detect, image):
    boxes = paz.boxes.remove_invalid(paz.detection.get_boxes(detect(image)))
    return paz.to_numpy(boxes)


def find_eyes_in_faces(photo, faces, detect_eyes):
    # Searching inside each face keeps the eye cascade off the background.
    eyes = []
    for face in faces:
        face_eyes = detect_boxes(detect_eyes, paz.image.crop(photo, face))
        eyes.append(face_eyes + np.tile(face[:2], 2))
    return np.concatenate(eyes).astype(int)


if __name__ == "__main__":
    description = "Draw the README face detection gallery image"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=GALLERY_SIZE[1])
    parser.add_argument("--height", type=int, default=GALLERY_SIZE[0])
    parser.add_argument("--output", default="gallery_face_detection.png")
    args = parser.parse_args()
    args = load_coco_photo(286553), (0, 0), 640, args.height, args.width
    paz.image.write(parser.parse_args().output, draw_faces_and_eyes(*args))
