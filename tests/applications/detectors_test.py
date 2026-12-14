import jax.numpy as jp
import numpy as np

import paz
from paz.applications.detectors import DetectMiniXception
from paz.applications.detectors import EfficientDet
from paz.applications.detectors import YuNet
from paz.applications import detectors


def build_fake_efficientdet(shifts):
    """Predicts one confident 102 pixel box per `(x, y)` anchor shift."""
    rows = []
    for class_arg, (shift_x, shift_y) in enumerate(shifts):
        scores = np.full(90, 1e-4)
        scores[class_arg] = 0.99
        rows.append(np.concatenate([[shift_y, shift_x, 0.0, 0.0], scores]))
    predictions = jp.array(rows, "float32")[None]

    def model(image):
        return predictions

    model.input_shape = (None, 512, 512, 3)
    model.prior_boxes = np.tile([[0.5, 0.5, 0.2, 0.2]], (len(shifts), 1))
    return model


def test_EfficientDet_keeps_boxes_cut_by_image_border():
    centered, cut_by_left, cut_by_bottom = (0.0, 0.0), (-2.6, 0.0), (0.0, 2.6)
    model = build_fake_efficientdet([centered, cut_by_left, cut_by_bottom])
    names = paz.datasets.labels("COCO_EFFICIENTDET")
    detect = EfficientDet(model, names, top_k=3, draw=False)
    boxes, labels, scores = detect(np.zeros((512, 512, 3), "uint8"))
    assert sorted(labels.tolist()) == [0, 1, 2]
    assert boxes.min() >= 0
    assert boxes.max() <= 511


def build_fake_face_detector(draw):
    """Detects one face next to the left border, padded like Haar cascades."""
    detections = jp.array([[8, 21, 142, 155, 0], [-1, -1, -1, -1, 0]])
    return lambda image: detections


def classify_as_second_class(image):
    return jp.array([0.1, 0.9])


def test_DetectMiniXception_keeps_face_at_image_border(monkeypatch):
    name = "HaarCascadeFrontalFaceDetector"
    monkeypatch.setattr(paz.models, name, build_fake_face_detector)
    args = (classify_as_second_class, ["a", "b"], 1.2, False)
    detect = DetectMiniXception(*args)
    boxes, labels, scores = detect(np.zeros((180, 200, 3), "uint8"))
    assert boxes.tolist() == [[0, 7, 155, 168]]
    assert labels.tolist() == [1]


def build_fake_yunet(row, column, x_offset=0.5):
    """Predicts one 32 pixel face near a stride 8 cell."""
    classes = np.zeros((1, 8400, 1), "float32")
    classes[0, row * 80 + column] = 1.0
    boxes = np.zeros((1, 8400, 4), "float32")
    boxes[0, :, 0], boxes[0, :, 1], boxes[0, :, 2:] = x_offset, 0.5, np.log(4.0)
    landmarks = np.zeros((1, 8400, 10), "float32")
    return lambda image: (classes, classes, boxes, landmarks)


def test_YuNet_maps_cell_to_input_pixels():
    forward = build_fake_yunet(row=5, column=10)
    detect = YuNet(forward, (640, 640), 0.6, 0.3, 100, False)
    boxes, scores = detect(np.zeros((960, 1280, 3), "uint8"))
    assert boxes.tolist() == [[136, 56, 200, 120]]
    assert np.allclose(scores, [1.0])


def test_AnonymizeFacesYuNet_covers_face_cut_by_image_border(monkeypatch):
    forward = build_fake_yunet(row=5, column=0, x_offset=0.0)
    monkeypatch.setattr(detectors, "load_yunet", lambda: (forward, (640, 640)))
    image = np.random.default_rng(0).integers(0, 256, (640, 640, 3))
    image = image.astype("uint8")
    boxes, anonymized = detectors.AnonymizeFacesYuNet()(image)
    assert boxes.tolist() == [[0, 23, 20, 64]]
    border = (slice(27, 62), 0)
    assert np.all(np.any(np.array(anonymized)[border] != image[border], -1))
