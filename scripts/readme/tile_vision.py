import argparse

import numpy as np
import paz
from paz.datasets.human_pose import human_links

from style import DANDELION, TEAL, CORAL, INK, GROUND, TILE_SIZE
from style import load_photo, downsample, to_uint8


def draw_perception(photo, H, W):
    detect = paz.applications.DetectRFDETRMedium(0.5, draw=False)
    boxes, labels, scores = detect(photo)
    boxes = sort_by_area(paz.to_numpy(boxes))
    palette = [CORAL, TEAL, DANDELION, GROUND, INK]
    colors = [to_uint8(color) for color in palette[:len(boxes)]]
    class_map = segment_boxes(photo, boxes)
    overlay = paz.draw.overlay_masks(photo, class_map, [(0, 0, 0)] + colors)
    image = np.where(class_map[..., None] > 0, overlay, photo)
    image = paz.draw.boxes(image, boxes, colors, 6)
    image = draw_people(image, estimate_people(photo))
    return downsample(paz.image.normalize(image), (H, W))


def sort_by_area(boxes):
    x_min, y_min, x_max, y_max = boxes.T
    return boxes[np.argsort(-(x_max - x_min) * (y_max - y_min))]


def segment_boxes(image, boxes):
    segment = paz.applications.SAMHieraSmall21(False, draw=False)
    class_map = np.zeros(image.shape[:2], "int32")
    for box_arg, box in enumerate(boxes):
        masks, scores = segment(image, box=box)
        class_map[masks[0]] = box_arg + 1
    return class_map


def estimate_people(image):
    estimate = paz.applications.HigherHRNetHumanPose2D(draw=False)
    keypoints, scores = estimate(image)
    return [points for points, score in zip(keypoints, scores) if score > 0.5]


def draw_people(image, people):
    for points in people:
        points = [(int(x), int(y)) for x, y in points]
        for parent, child in human_links:
            line_args = points[parent], points[child], to_uint8(GROUND), 4
            image = paz.draw.line(image, *line_args)
        for point in points:
            image = paz.draw.keypoint(image, point, to_uint8(DANDELION), 5)
    return image


if __name__ == "__main__":
    description = "Draw the README computer vision tile"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=TILE_SIZE[1])
    parser.add_argument("--height", type=int, default=TILE_SIZE[0])
    parser.add_argument("--output", default="tile_vision.png")
    args = parser.parse_args()
    image = draw_perception(load_photo(), args.height, args.width)
    paz.image.write(args.output, image)
