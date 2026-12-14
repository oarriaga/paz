import cv2
import jax.numpy as jp
import numpy as np
import jax
import keras
from keras import ops
import paz


def SSD(model, score_thresh, prior_boxes, variances, apply_NMS, draw):
    apply_NMS = jax.jit(apply_NMS)

    # Not jitted: inputs are raw, variable-size images, so jitting recompiles
    # (and caches) per unique resolution -- a large memory leak across an eval
    # over a whole dataset. The heavy op (resize) is a cv2 callback regardless.
    def preprocess(image, mean=paz.image.BGR_IMAGENET_MEAN):
        """Single-shot Multi Box Detector preprocessing function."""
        image = paz.image.resize_opencv(image, paz.image.get_input_size(model))
        image = paz.image.RGB_to_BGR(image)
        image = paz.image.subtract_mean(image, jp.array(mean))
        image = paz.cast(image, "float32")
        return jp.expand_dims(image, axis=0)

    def postprocess(detections, image_size):
        """Single-shot Multi Box Detector postprocessing function."""
        detections = jp.squeeze(detections, axis=0)
        detections = paz.detection.decode(detections, prior_boxes, variances)
        detections = paz.detection.remove_class(detections, 0)
        detections = apply_NMS(detections)
        detections = paz.detection.filter_by_score(detections, score_thresh, -1)
        detections = paz.detection.denormalize(detections, *image_size)
        detections = paz.detection.clip(detections, *image_size)
        return detections

    def call(image):
        image_size = paz.image.get_size(image)
        outputs = model(preprocess(image))
        # On the torch backend the model emits torch tensors, which the JAX
        # postprocess cannot consume, so convert them. On the jax backend the
        # output is already a jax array and flows through on-device.
        if keras.backend.backend() == "torch":
            outputs = ops.convert_to_numpy(outputs)
        detections = postprocess(outputs, image_size)
        detections = paz.detection.remove_invalid(detections)
        return paz.detection.to_boxes2D(detections)

    return (lambda x: (y := call(x), draw(x, *y))) if callable(draw) else call


def SSD300VOC(score_thresh=0.60, IOU_thresh=0.45, top_k=200, draw=None):
    """Builds an SSD300 detector with VOC weights and a 300x300 input.

    # Arguments
    - `score_thresh`: Score threshold used to filter detections.
    - `IOU_thresh`: IOU threshold of the per-class non-maximum suppression.
    - `top_k`: `top_k` passed to `paz.detection.apply_per_class_NMS`.
    - `draw`: `None` draws with `paz.draw.boxes2D` and the class names. A
      callable is called as `draw(image, boxes, labels, scores)`. Any other
      value, such as `False`, disables drawing.

    # Returns
    Callable taking an image of shape `(H, W, 3)`. Without drawing it returns
    `(boxes, labels, scores)`, with `boxes` an `int32` array of shape
    `(num_boxes, 4)` in pixel coordinates of the input image. With drawing it
    returns `((boxes, labels, scores), drawn_image)`.

    # Example
    ```python
    detect = paz.applications.SSD300VOC()
    (boxes, labels, scores), drawn_image = detect(image)
    ```
    """
    model = paz.models.detection.SSD300(21, "VOC", "VOC", (300, 300, 3))
    boxes = paz.models.detection.single_shot_detector.build_prior_boxes("VOC")
    names = paz.datasets.labels("VOC")
    label_colors = paz.draw.lincolor(len(names))
    if draw is None:
        draw = paz.partial(paz.draw.boxes2D, names=names, colors=label_colors)
    variances = [0.1, 0.1, 0.2, 0.2]
    apply_NMS = (len(names), IOU_thresh, top_k)
    apply_NMS = paz.lock(paz.detection.apply_per_class_NMS, *apply_NMS)
    return SSD(model, score_thresh, boxes, variances, apply_NMS, draw)


def SSD512COCO(score_thresh=0.60, IOU_thresh=0.45, top_k=200, draw=None):
    """Builds an SSD512 detector with COCO weights and a 512x512 input.

    # Arguments
    - `score_thresh`: Score threshold used to filter detections.
    - `IOU_thresh`: IOU threshold of the per-class non-maximum suppression.
    - `top_k`: `top_k` passed to `paz.detection.apply_per_class_NMS`.
    - `draw`: `None` draws with `paz.draw.boxes2D` and the class names. A
      callable is called as `draw(image, boxes, labels, scores)`. Any other
      value, such as `False`, disables drawing.

    # Returns
    Callable taking an image of shape `(H, W, 3)`. Without drawing it returns
    `(boxes, labels, scores)`, with `boxes` an `int32` array of shape
    `(num_boxes, 4)` in pixel coordinates of the input image. With drawing it
    returns `((boxes, labels, scores), drawn_image)`.
    """
    model = paz.models.detection.SSD512(81, "COCO", "COCO", (512, 512, 3))
    boxes = paz.models.detection.single_shot_detector.build_prior_boxes("COCO")
    names = paz.datasets.labels("COCO")
    label_colors = paz.draw.lincolor(len(names))
    if draw is None:
        draw = paz.partial(paz.draw.boxes2D, names=names, colors=label_colors)
    variances = [0.1, 0.1, 0.2, 0.2]
    apply_NMS = (len(names), IOU_thresh, top_k)
    apply_NMS = paz.lock(paz.detection.apply_per_class_NMS, *apply_NMS)
    return SSD(model, score_thresh, boxes, variances, apply_NMS, draw)


def SSD512HandDetection(score_thresh=0.40, IOU_thresh=0.45, top_k=100, draw=None):  # fmt: skip
    """Builds an SSD512 hand detector with OIV6Hand weights and a 512x512 input.

    # Arguments
    - `score_thresh`: Score threshold used to filter detections.
    - `IOU_thresh`: IOU threshold of the per-class non-maximum suppression.
    - `top_k`: `top_k` passed to `paz.detection.apply_per_class_NMS`.
    - `draw`: `None` draws with `paz.draw.boxes2D` and the class names. A
      callable is called as `draw(image, boxes, labels, scores)`. Any other
      value, such as `False`, disables drawing.

    # Returns
    Callable taking an image of shape `(H, W, 3)`. Without drawing it returns
    `(boxes, labels, scores)`, with `boxes` an `int32` array of shape
    `(num_boxes, 4)` in pixel coordinates of the input image. With drawing it
    returns `((boxes, labels, scores), drawn_image)`.
    """
    model = paz.models.detection.SSD512(2, "OIV6Hand", "OIV6Hand", (512, 512, 3))  # fmt: skip
    boxes = paz.models.detection.single_shot_detector.build_prior_boxes("COCO")
    names = ["hand"]
    colors = paz.draw.lincolor(len(names))
    if draw is None:
        draw = paz.partial(paz.draw.boxes2D, names=names, colors=colors)
    variances = [0.1, 0.1, 0.2, 0.2]
    apply_NMS = (len(names), IOU_thresh, top_k)
    apply_NMS = paz.lock(paz.detection.apply_per_class_NMS, *apply_NMS)
    return SSD(model, score_thresh, boxes, variances, apply_NMS, draw)


def SSD512YCBVideo(score_thresh=0.60, IOU_thresh=0.45, top_k=200, draw=None):
    """Builds an SSD512 detector with YCBVideo weights and a 512x512 input.

    # Arguments
    - `score_thresh`: Score threshold used to filter detections.
    - `IOU_thresh`: IOU threshold of the per-class non-maximum suppression.
    - `top_k`: `top_k` passed to `paz.detection.apply_per_class_NMS`.
    - `draw`: `None` draws with `paz.draw.boxes2D` and the class names. A
      callable is called as `draw(image, boxes, labels, scores)`. Any other
      value, such as `False`, disables drawing.

    # Returns
    Callable taking an image of shape `(H, W, 3)`. Without drawing it returns
    `(boxes, labels, scores)`, with `boxes` an `int32` array of shape
    `(num_boxes, 4)` in pixel coordinates of the input image. With drawing it
    returns `((boxes, labels, scores), drawn_image)`.
    """
    model = paz.models.detection.SSD512(22, "COCO", "YCBVideo", (512, 512, 3))
    build = paz.models.detection.single_shot_detector.build_prior_boxes
    boxes = build("YCBVideo")
    names = paz.datasets.labels("YCBVideo")
    label_colors = paz.draw.lincolor(len(names))
    if draw is None:
        draw = paz.partial(paz.draw.boxes2D, names=names, colors=label_colors)
    variances = [0.1, 0.1, 0.2, 0.2]
    apply_NMS = (len(names), IOU_thresh, top_k)
    apply_NMS = paz.lock(paz.detection.apply_per_class_NMS, *apply_NMS)
    return SSD(model, score_thresh, boxes, variances, apply_NMS, draw)


def SSD300FAT(score_thresh=0.60, IOU_thresh=0.45, top_k=200, draw=None):
    """Builds an SSD300 detector with FAT weights and a 300x300 input.

    # Arguments
    - `score_thresh`: Score threshold used to filter detections.
    - `IOU_thresh`: IOU threshold of the per-class non-maximum suppression.
    - `top_k`: `top_k` passed to `paz.detection.apply_per_class_NMS`.
    - `draw`: `None` draws with `paz.draw.boxes2D` and the class names. A
      callable is called as `draw(image, boxes, labels, scores)`. Any other
      value, such as `False`, disables drawing.

    # Returns
    Callable taking an image of shape `(H, W, 3)`. Without drawing it returns
    `(boxes, labels, scores)`, with `boxes` an `int32` array of shape
    `(num_boxes, 4)` in pixel coordinates of the input image. With drawing it
    returns `((boxes, labels, scores), drawn_image)`.
    """
    model = paz.models.detection.SSD300(22, "FAT", "FAT", (300, 300, 3))
    build = paz.models.detection.single_shot_detector.build_prior_boxes
    boxes = build("FAT")
    names = paz.datasets.labels("FAT")
    label_colors = paz.draw.lincolor(len(names))
    if draw is None:
        draw = paz.partial(paz.draw.boxes2D, names=names, colors=label_colors)
    variances = [0.1, 0.1, 0.2, 0.2]
    apply_NMS = (len(names), IOU_thresh, top_k)
    apply_NMS = paz.lock(paz.detection.apply_per_class_NMS, *apply_NMS)
    return SSD(model, score_thresh, boxes, variances, apply_NMS, draw)


def EFFICIENTDETD0COCO(**kwargs):
    """Builds an EfficientDet-D0 detector with COCO weights.

    # Arguments
    - `kwargs`: Forwarded to `EfficientDet`: `score_thresh` (default `0.60`),
      `nms_thresh` (default `0.45`), `top_k` (default `200`) and `draw`
      (default `None`).

    # Returns
    Callable taking an image of shape `(H, W, 3)`. With the default `draw` it
    returns `((boxes, labels, scores), drawn_image)`, with `boxes` in pixel
    coordinates of the input image. With a non-callable `draw` such as `False`
    it returns `(boxes, labels, scores)`.
    """
    return EfficientDetCOCO(paz.models.EFFICIENTDETD0, **kwargs)


def EFFICIENTDETD1COCO(**kwargs):
    """Builds an EfficientDet-D1 detector with COCO weights.

    # Arguments
    - `kwargs`: Forwarded to `EfficientDet`: `score_thresh` (default `0.60`),
      `nms_thresh` (default `0.45`), `top_k` (default `200`) and `draw`
      (default `None`).

    # Returns
    Callable taking an image of shape `(H, W, 3)`. With the default `draw` it
    returns `((boxes, labels, scores), drawn_image)`, with `boxes` in pixel
    coordinates of the input image. With a non-callable `draw` such as `False`
    it returns `(boxes, labels, scores)`.
    """
    return EfficientDetCOCO(paz.models.EFFICIENTDETD1, **kwargs)


def EFFICIENTDETD2COCO(**kwargs):
    """Builds an EfficientDet-D2 detector with COCO weights.

    # Arguments
    - `kwargs`: Forwarded to `EfficientDet`: `score_thresh` (default `0.60`),
      `nms_thresh` (default `0.45`), `top_k` (default `200`) and `draw`
      (default `None`).

    # Returns
    Callable taking an image of shape `(H, W, 3)`. With the default `draw` it
    returns `((boxes, labels, scores), drawn_image)`, with `boxes` in pixel
    coordinates of the input image. With a non-callable `draw` such as `False`
    it returns `(boxes, labels, scores)`.
    """
    return EfficientDetCOCO(paz.models.EFFICIENTDETD2, **kwargs)


def EFFICIENTDETD3COCO(**kwargs):
    """Builds an EfficientDet-D3 detector with COCO weights.

    # Arguments
    - `kwargs`: Forwarded to `EfficientDet`: `score_thresh` (default `0.60`),
      `nms_thresh` (default `0.45`), `top_k` (default `200`) and `draw`
      (default `None`).

    # Returns
    Callable taking an image of shape `(H, W, 3)`. With the default `draw` it
    returns `((boxes, labels, scores), drawn_image)`, with `boxes` in pixel
    coordinates of the input image. With a non-callable `draw` such as `False`
    it returns `(boxes, labels, scores)`.
    """
    return EfficientDetCOCO(paz.models.EFFICIENTDETD3, **kwargs)


def EFFICIENTDETD4COCO(**kwargs):
    """Builds an EfficientDet-D4 detector with COCO weights.

    # Arguments
    - `kwargs`: Forwarded to `EfficientDet`: `score_thresh` (default `0.60`),
      `nms_thresh` (default `0.45`), `top_k` (default `200`) and `draw`
      (default `None`).

    # Returns
    Callable taking an image of shape `(H, W, 3)`. With the default `draw` it
    returns `((boxes, labels, scores), drawn_image)`, with `boxes` in pixel
    coordinates of the input image. With a non-callable `draw` such as `False`
    it returns `(boxes, labels, scores)`.
    """
    return EfficientDetCOCO(paz.models.EFFICIENTDETD4, **kwargs)


def EFFICIENTDETD5COCO(**kwargs):
    """Builds an EfficientDet-D5 detector with COCO weights.

    # Arguments
    - `kwargs`: Forwarded to `EfficientDet`: `score_thresh` (default `0.60`),
      `nms_thresh` (default `0.45`), `top_k` (default `200`) and `draw`
      (default `None`).

    # Returns
    Callable taking an image of shape `(H, W, 3)`. With the default `draw` it
    returns `((boxes, labels, scores), drawn_image)`, with `boxes` in pixel
    coordinates of the input image. With a non-callable `draw` such as `False`
    it returns `(boxes, labels, scores)`.
    """
    return EfficientDetCOCO(paz.models.EFFICIENTDETD5, **kwargs)


def EFFICIENTDETD6COCO(**kwargs):
    """Builds an EfficientDet-D6 detector with COCO weights.

    # Arguments
    - `kwargs`: Forwarded to `EfficientDet`: `score_thresh` (default `0.60`),
      `nms_thresh` (default `0.45`), `top_k` (default `200`) and `draw`
      (default `None`).

    # Returns
    Callable taking an image of shape `(H, W, 3)`. With the default `draw` it
    returns `((boxes, labels, scores), drawn_image)`, with `boxes` in pixel
    coordinates of the input image. With a non-callable `draw` such as `False`
    it returns `(boxes, labels, scores)`.
    """
    return EfficientDetCOCO(paz.models.EFFICIENTDETD6, **kwargs)


def EFFICIENTDETD7COCO(**kwargs):
    """Builds an EfficientDet-D7 detector with COCO weights.

    # Arguments
    - `kwargs`: Forwarded to `EfficientDet`: `score_thresh` (default `0.60`),
      `nms_thresh` (default `0.45`), `top_k` (default `200`) and `draw`
      (default `None`).

    # Returns
    Callable taking an image of shape `(H, W, 3)`. With the default `draw` it
    returns `((boxes, labels, scores), drawn_image)`, with `boxes` in pixel
    coordinates of the input image. With a non-callable `draw` such as `False`
    it returns `(boxes, labels, scores)`.
    """
    return EfficientDetCOCO(paz.models.EFFICIENTDETD7, **kwargs)


def EfficientDetCOCO(build_model, **kwargs):
    model = build_model(num_classes=90, base_weights="COCO",
                        head_weights="COCO")
    names = paz.datasets.labels("COCO_EFFICIENTDET")
    return EfficientDet(model, names, **kwargs)


def EFFICIENTDETD0VOC(score_thresh=0.60, IOU_thresh=0.45, top_k=200, draw=None):  # fmt: skip
    """Builds an EfficientDet-D0 detector with VOC weights.

    # Arguments
    - `score_thresh`: Score threshold used to filter detections.
    - `IOU_thresh`: IOU threshold of the per-class non-maximum suppression.
    - `top_k`: `top_k` passed to `paz.detection.apply_per_class_NMS`.
    - `draw`: `None` draws with `paz.draw.boxes2D` and the class names. A
      callable is called as `draw(image, boxes, labels, scores)`. Any other
      value, such as `False`, disables drawing.

    # Returns
    Callable taking an image of shape `(H, W, 3)`. Without drawing it returns
    `(boxes, labels, scores)`, with `boxes` an `int32` array of shape
    `(num_boxes, 4)` in pixel coordinates of the input image. With drawing it
    returns `((boxes, labels, scores), drawn_image)`.
    """
    names = paz.datasets.labels("VOC")
    model = paz.models.EFFICIENTDETD0(len(names) + 1, "VOC", "VOC")
    boxes = model.prior_boxes
    label_colors = paz.draw.lincolor(len(names))
    if draw is None:
        draw = paz.partial(paz.draw.boxes2D, names=names, colors=label_colors)
    variances = [0.1, 0.1, 0.2, 0.2]
    apply_NMS = (len(names), IOU_thresh, top_k)
    apply_NMS = paz.lock(paz.detection.apply_per_class_NMS, *apply_NMS)
    return SSD(model, score_thresh, boxes, variances, apply_NMS, draw)


def EfficientDet(model, names, score_thresh=0.60, nms_thresh=0.45,
                 top_k=200, draw=None):
    input_size = model.input_shape[1]
    priors = jp.array(model.prior_boxes) * input_size
    variances = [1.0, 1.0, 1.0, 1.0]
    apply_NMS = (len(names), nms_thresh, top_k)
    apply_NMS = jax.jit(paz.lock(paz.detection.apply_per_class_NMS, *apply_NMS))
    if draw is None:
        colors = paz.draw.lincolor(len(names))
        draw = paz.partial(paz.draw.boxes2D, names=names, colors=colors)

    def preprocess(image):
        image = np.asarray(image, dtype="float32")
        image = image - np.array(paz.image.RGB_IMAGENET_MEAN)
        image = image / np.array(paz.image.RGB_IMAGENET_STDV)
        return scaled_resize(image, input_size)

    def postprocess(outputs, scale, image_size):
        detections = change_box_coordinates(outputs)[0]
        detections = paz.detection.decode(detections, priors, variances)
        detections = scale_boxes(detections, scale)
        detections = apply_NMS(detections)
        detections = paz.detection.filter_by_score(detections, score_thresh, -1)
        detections = paz.detection.clip(detections, *image_size)
        detections = paz.detection.remove_invalid(detections)
        return paz.detection.to_boxes2D(detections)

    def call(image):
        model_input, scale = preprocess(image)
        image_size = paz.image.get_size(image)
        return postprocess(model(model_input), scale, image_size)

    return (lambda x: (y := call(x), draw(x, *y))) if callable(draw) else call


def scaled_resize(image, size):
    H, W = image.shape[:2]
    scale = min(size / W, size / H)
    resized = cv2.resize(image, (int(W * scale), int(H * scale)))
    output = np.zeros((size, size, 3), dtype="float32")
    output[: resized.shape[0], : resized.shape[1]] = resized
    return output[np.newaxis], np.float32(1.0 / scale)


def change_box_coordinates(outputs):
    boxes, classes = outputs[0][:, :4], outputs[0][:, 4:]
    s1, s2, s3, s4 = jp.split(boxes, 4, axis=1)
    boxes = jp.concatenate([s2, s1, s4, s3], axis=1)
    return jp.concatenate([boxes, classes], axis=1)[jp.newaxis]


def scale_boxes(detections, scale):
    boxes = detections[:, :4] * scale
    return jp.concatenate([boxes, detections[:, 4:]], axis=1)


def DetectRFDETRNano(score_thresh=0.50, draw=None):
    """Builds an RF-DETR Nano detector with COCO weights.

    # Arguments
    - `score_thresh`: Score threshold used to filter detections.
    - `draw`: `None` draws with `paz.draw.boxes2D` and the class names. A
      callable is called as `draw(image, boxes, labels, scores)`. Any other
      value, such as `False`, disables drawing.

    # Returns
    Callable taking an image of shape `(H, W, 3)`. Without drawing it returns
    `(boxes, labels, scores)`, with `boxes` an `int32` array of shape
    `(num_boxes, 4)` in pixel coordinates of the input image. With drawing it
    returns `((boxes, labels, scores), drawn_image)`.
    """
    return DetectRFDETRCOCO(paz.models.RFDETRNano, score_thresh, draw)


def DetectRFDETRSmall(score_thresh=0.50, draw=None):
    """Builds an RF-DETR Small detector with COCO weights.

    # Arguments
    - `score_thresh`: Score threshold used to filter detections.
    - `draw`: `None` draws with `paz.draw.boxes2D` and the class names. A
      callable is called as `draw(image, boxes, labels, scores)`. Any other
      value, such as `False`, disables drawing.

    # Returns
    Callable taking an image of shape `(H, W, 3)`. Without drawing it returns
    `(boxes, labels, scores)`, with `boxes` an `int32` array of shape
    `(num_boxes, 4)` in pixel coordinates of the input image. With drawing it
    returns `((boxes, labels, scores), drawn_image)`.
    """
    return DetectRFDETRCOCO(paz.models.RFDETRSmall, score_thresh, draw)


def DetectRFDETRMedium(score_thresh=0.50, draw=None):
    """Builds an RF-DETR Medium detector with COCO weights.

    # Arguments
    - `score_thresh`: Score threshold used to filter detections.
    - `draw`: `None` draws with `paz.draw.boxes2D` and the class names. A
      callable is called as `draw(image, boxes, labels, scores)`. Any other
      value, such as `False`, disables drawing.

    # Returns
    Callable taking an image of shape `(H, W, 3)`. Without drawing it returns
    `(boxes, labels, scores)`, with `boxes` an `int32` array of shape
    `(num_boxes, 4)` in pixel coordinates of the input image. With drawing it
    returns `((boxes, labels, scores), drawn_image)`.
    """
    return DetectRFDETRCOCO(paz.models.RFDETRMedium, score_thresh, draw)


def DetectRFDETRBase(score_thresh=0.50, draw=None):
    """Builds an RF-DETR Base detector with COCO weights.

    # Arguments
    - `score_thresh`: Score threshold used to filter detections.
    - `draw`: `None` draws with `paz.draw.boxes2D` and the class names. A
      callable is called as `draw(image, boxes, labels, scores)`. Any other
      value, such as `False`, disables drawing.

    # Returns
    Callable taking an image of shape `(H, W, 3)`. Without drawing it returns
    `(boxes, labels, scores)`, with `boxes` an `int32` array of shape
    `(num_boxes, 4)` in pixel coordinates of the input image. With drawing it
    returns `((boxes, labels, scores), drawn_image)`.
    """
    return DetectRFDETRCOCO(paz.models.RFDETRBase, score_thresh, draw)


def DetectRFDETRLarge(score_thresh=0.50, draw=None):
    """Builds an RF-DETR Large detector with COCO weights.

    # Arguments
    - `score_thresh`: Score threshold used to filter detections.
    - `draw`: `None` draws with `paz.draw.boxes2D` and the class names. A
      callable is called as `draw(image, boxes, labels, scores)`. Any other
      value, such as `False`, disables drawing.

    # Returns
    Callable taking an image of shape `(H, W, 3)`. Without drawing it returns
    `(boxes, labels, scores)`, with `boxes` an `int32` array of shape
    `(num_boxes, 4)` in pixel coordinates of the input image. With drawing it
    returns `((boxes, labels, scores), drawn_image)`.
    """
    return DetectRFDETRCOCO(paz.models.RFDETRLarge, score_thresh, draw)


def DetectRFDETRCOCO(build_model, score_thresh, draw):
    model = build_model()
    model.load_weights(paz.models.detection.rf_detr.download_weights(model))
    # COCO identifiers start at one, so index zero is not a category. The
    # label set already spells unused identifiers "0", so prepend one more.
    names = ["0"] + paz.datasets.labels("COCO_EFFICIENTDET")
    if draw is None:
        colors = paz.draw.lincolor(len(names))
        draw = paz.partial(paz.draw.boxes2D, names=names, colors=colors)
    return RFDETR(model, score_thresh, draw)


def RFDETR(model, score_thresh, draw, num_select=300):
    forward = jax.jit(lambda x: model(x))
    select = jax.jit(paz.lock(select_detections, num_select))
    # Trained with the torchvision ImageNet statistics, which are rounded
    # differently from paz.image.rgb_IMAGENET_MEAN.
    mean = jp.array([0.485, 0.456, 0.406])
    stdv = jp.array([0.229, 0.224, 0.225])

    def preprocess(image):
        """Squeezes the image into the detector's square input."""
        image = paz.cast(image, "float32") / 255.0
        image = paz.image.resize_opencv(image, paz.image.get_input_size(model))
        image = paz.image.standardize(image, mean, stdv)
        return jp.expand_dims(image, axis=0)

    def postprocess(logits, boxes, image_size):
        detections = select(logits, boxes)
        detections = paz.detection.filter_by_score(detections, score_thresh, -1)
        detections = paz.detection.denormalize(detections, *image_size)
        return paz.detection.clip(detections, *image_size)

    def call(image):
        image_size = paz.image.get_size(image)
        logits, boxes = forward(preprocess(image))
        detections = postprocess(logits, boxes, image_size)
        detections = paz.detection.remove_invalid(detections)
        return paz.detection.to_boxes2D(detections)

    return (lambda x: (y := call(x), draw(x, *y))) if callable(draw) else call


def select_detections(logits, boxes, num_select):
    """Keeps the highest scoring query and class pairs, boxes in corners."""
    scores = jax.nn.sigmoid(logits[0])
    num_classes = scores.shape[1]
    scores, ranked = jax.lax.top_k(jp.reshape(scores, (-1,)), num_select)
    boxes = paz.boxes.to_corner_form(boxes[0][ranked // num_classes])
    labels = paz.cast(ranked % num_classes, "float32")
    return jp.concatenate([boxes, scores[:, None], labels[:, None]], axis=1)


def DetectPFRPN(IOU_thresh=0.5, top_k=100, draw=None):
    """Proposes object boxes without class names or example images."""
    model = paz.models.PFRPN()
    model.load_weights(paz.models.detection.pf_rpn.download_weights(model))
    forward = jax.jit(lambda x: model(x))
    draw = draw_proposals if draw is None else draw
    args = paz.image.get_input_size(model), IOU_thresh, top_k, draw
    return PFRPN(forward, *args)


def PFRPN(forward, input_size, IOU_thresh, top_k, draw):
    select = jax.jit(paz.lock(select_proposals, IOU_thresh, top_k))
    mean = jp.array([123.675, 116.28, 103.53])
    stdv = jp.array([58.395, 57.12, 57.375])

    def preprocess(image):
        """Squeezes the image into the model's fixed input."""
        image = paz.image.resize_opencv(paz.cast(image, "float32"), input_size)
        return jp.expand_dims(paz.image.standardize(image, mean, stdv), axis=0)

    def call(image):
        image_size = paz.image.get_size(image)
        proposals = select(*forward(preprocess(image)))
        proposals = paz.detection.denormalize(proposals, *image_size)
        proposals = paz.detection.clip(proposals, *image_size)
        proposals = paz.detection.remove_invalid(proposals)
        return proposals[:, :4].astype("int32"), proposals[:, 4]

    return (lambda x: (y := call(x), draw(x, *y))) if callable(draw) else call


def select_proposals(scores, boxes, IOU_thresh, top_k):
    """Keeps the best non-overlapping boxes, in corners, with their score."""
    boxes = paz.boxes.to_corner_form(boxes[0])
    proposals = jp.concatenate([boxes, scores[0][:, None]], axis=1)
    return paz.detection.apply_NMS(proposals, IOU_thresh, top_k)


def draw_proposals(image, boxes, scores):
    return paz.draw.boxes(image, boxes, paz.draw.lincolor(len(boxes)))


def DetectMiniXceptionFER(box_scale=1.2, draw=None):
    """Detects faces and classifies each one with MiniXception FER.

    # Arguments
    - `box_scale`: Factor that scales each squared face box before cropping.
    - `draw`: `None` draws with `paz.draw.boxes2D` and the class names. A
      callable is called as `draw(image, boxes, labels, scores)`. Any other
      value, such as `False`, disables drawing.

    # Returns
    Callable taking an image of shape `(H, W, 3)`. Without drawing it returns
    `(boxes, labels, scores)`: the `int32` face boxes in pixel coordinates of
    the input image, and the highest scoring class index and its score for
    each box. With drawing it returns `((boxes, labels, scores), drawn_image)`.
    """
    # TODO add buffer window prediction
    classify = paz.applications.ClassifyMiniXceptionFER()
    names = paz.datasets.labels("FER")
    return DetectMiniXception(classify, names, box_scale, draw)


def DetectMiniXceptionIMDB(box_scale=1.2, draw=None):
    """Detects faces and classifies each one with MiniXception IMDB.

    # Arguments
    - `box_scale`: Factor that scales each squared face box before cropping.
    - `draw`: `None` draws with `paz.draw.boxes2D` and the class names. A
      callable is called as `draw(image, boxes, labels, scores)`. Any other
      value, such as `False`, disables drawing.

    # Returns
    Callable taking an image of shape `(H, W, 3)`. Without drawing it returns
    `(boxes, labels, scores)`: the `int32` face boxes in pixel coordinates of
    the input image, and the highest scoring class index and its score for
    each box. With drawing it returns `((boxes, labels, scores), drawn_image)`.
    """
    classify = paz.applications.ClassifyMiniXceptionIMDB()
    names = paz.datasets.labels("IMDB")
    return DetectMiniXception(classify, names, box_scale, draw)


def DetectMiniXception(classify, names, box_scale, draw):
    """Detects faces with a Haar cascade and classifies each face crop.

    # Arguments
    - `classify`: Callable taking a cropped face image and returning class
      scores.
    - `names`: List of class names used for drawing.
    - `box_scale`: Factor that scales each squared face box before cropping.
    - `draw`: `None` draws with `paz.draw.boxes2D` and the class names. A
      callable is called as `draw(image, boxes, labels, scores)`. Any other
      value, such as `False`, disables drawing.

    # Returns
    Callable taking an image of shape `(H, W, 3)`. Without drawing it returns
    `(boxes, labels, scores)`: the `int32` face boxes in pixel coordinates of
    the input image, and the highest scoring class index and its score for
    each box. With drawing it returns `((boxes, labels, scores), drawn_image)`.
    """
    detect = paz.models.HaarCascadeFrontalFaceDetector(draw=None)
    colors = paz.draw.lincolor(len(names))
    if draw is None:
        draw = paz.partial(paz.draw.boxes2D, names=names, colors=colors)

    def call(image):
        boxes = paz.detection.get_boxes(detect(image))
        boxes = paz.boxes.remove_invalid(boxes)
        boxes = paz.boxes.square(boxes)
        boxes = paz.boxes.scale(boxes, box_scale, box_scale)
        boxes = paz.boxes.clip(boxes, *paz.image.get_size(image))
        boxes = paz.cast(boxes, "int32")
        scores, labels = [], []
        for box in boxes:
            score = classify(paz.image.crop(image, box))
            labels.append(jp.argmax(score))
            scores.append(jp.max(score))
        scores = np.array(scores)
        labels = np.array(labels)
        predictions = (boxes, labels, scores)
        return predictions

    return (lambda x: (y := call(x), draw(x, *y))) if callable(draw) else call


def DetectFacesYuNet(score_thresh=0.6, IOU_thresh=0.3, top_k=1000, draw=None):
    """Detects faces with YuNet.

    # Arguments
    - `score_thresh`: Float. Faces scoring below it are dropped.
    - `IOU_thresh`: Float. IOU above which overlapping faces are suppressed.
    - `top_k`: Integer. Number of best scoring cells kept before suppression.
    - `draw`: `None` draws the boxes in green. A callable is called as
      `draw(image, boxes, scores)`. Any other value, such as `False`,
      disables drawing.

    # Returns
    Callable taking an RGB image of shape `(H, W, 3)`. Without drawing it
    returns `(boxes, scores)`: the `int32` face boxes in corner form and
    pixel coordinates of the input image, and their scores. With drawing it
    returns `((boxes, scores), drawn_image)`.
    """
    draw = draw_faces if draw is None else draw
    args = score_thresh, IOU_thresh, top_k, draw
    return YuNet(*load_yunet(), *args)


def load_yunet():
    model = paz.models.YuNet()
    model.load_weights(paz.models.detection.yunet.download_weights(model))
    return jax.jit(lambda x: model(x)), model.input_shape[1:3]


def YuNet(forward, input_size, score_thresh, IOU_thresh, top_k, draw):
    args = forward, input_size, score_thresh, IOU_thresh, top_k
    detect = build_face_detector(*args)

    def call(image):
        boxes, scores = detect(image)
        boxes = paz.boxes.clip(boxes, *paz.image.get_size(image))
        return boxes.astype("int32"), scores

    return (lambda x: (y := call(x), draw(x, *y))) if callable(draw) else call


def build_face_detector(forward, input_size, score_thresh, IOU_thresh, top_k):
    """Returns face boxes in image pixels, reaching beyond the image border."""
    decode = paz.lock(decode_faces, compute_cells(*input_size))
    select = paz.lock(select_faces, score_thresh, IOU_thresh, top_k)

    @jax.jit
    def preprocess(image):
        """Fits the image into the model input without stretching it."""
        image = paz.cast(image, "float32")
        image = paz.image.resize_with_aspect_ratio(image, *input_size)
        return jp.expand_dims(paz.image.RGB_to_BGR(image), axis=0)

    def postprocess(faces, H, W):
        """Scales the boxes from the model input back to the image."""
        boxes, scores = paz.detection.split(faces)
        H_input, W_input = input_size
        scale = jp.minimum(H_input / H, W_input / W)
        image_box = H_input / scale, W_input / scale
        boxes = paz.boxes.resize(boxes, H_input, W_input, *image_box)
        return paz.detection.merge(boxes, scores)

    # The image size is an argument so the model compiles only once.
    @jax.jit
    def compute_faces(inputs, image_size):
        # The batch holds one image, so its axis is dropped.
        outputs = [jp.squeeze(output, axis=0) for output in forward(inputs)]
        classes, objects, boxes, landmarks = outputs
        faces = select(decode(classes, objects, boxes))
        return postprocess(faces, *image_size)

    def detect(image):
        image_size = jp.array(paz.image.get_size(image), "float32")
        faces = compute_faces(preprocess(image), image_size)
        boxes, scores = paz.detection.split(faces)
        scores = jp.squeeze(scores, axis=1)
        # Boxes may reach beyond the image, so rows are kept by score.
        is_face = scores > 0
        return boxes[is_face], scores[is_face]

    return detect


def compute_cells(H, W):
    """Returns the `(x, y, stride)` of every cell, in model output order."""
    cells = []
    for stride in (8, 16, 32):
        x_range = jp.arange(W // stride)
        y_range = jp.arange(H // stride)
        x, y = jp.meshgrid(x_range, y_range)
        strides = jp.full(x.size, stride)
        cells.append(jp.stack([x.ravel(), y.ravel(), strides], axis=1))
    return jp.concatenate(cells).astype("float32")


def decode_faces(classes, objects, boxes, cells):
    """Returns `[x_min, y_min, x_max, y_max, score]` rows in input pixels."""
    x_cell, y_cell, strides = jp.split(cells, 3, axis=1)
    x_offset, y_offset, log_W, log_H = paz.boxes.split(boxes)
    center_x = (x_cell + x_offset) * strides
    center_y = (y_cell + y_offset) * strides
    W = jp.exp(log_W) * strides
    H = jp.exp(log_H) * strides
    boxes = paz.boxes.merge(center_x, center_y, W, H)
    scores = jp.sqrt(jp.clip(classes, 0, 1) * jp.clip(objects, 0, 1))
    return paz.detection.merge(paz.boxes.to_corner_form(boxes), scores)


def select_faces(detections, score_thresh, IOU_thresh, top_k):
    """Keeps the best non-overlapping faces scoring above `score_thresh`."""
    detections = paz.detection.filter_by_score(detections, score_thresh, 0)
    return paz.detection.apply_NMS(detections, IOU_thresh, top_k)


def draw_faces(image, boxes, scores):
    return paz.draw.boxes(image, boxes, paz.draw.GREEN)


def AnonymizeFacesYuNet(score_thresh=0.3, box_scale=1.3, num_blocks=8):
    """Detects faces with YuNet and pixelates an ellipse over each one.

    # Arguments
    - `score_thresh`: Float. Faces scoring below it are left untouched. Low
      by default, since a missed face is not anonymized.
    - `box_scale`: Factor that scales each face box so that the ellipse
      also covers the chin, the hairline and the ears.
    - `num_blocks`: Integer. Number of mosaic blocks along each side of a
      face box.

    # Returns
    Callable taking an RGB image of shape `(H, W, 3)` and returning
    `(boxes, anonymized_image)`: the scaled `int32` face boxes in corner form
    and pixel coordinates, and the image with every face pixelated.
    """
    detect = build_face_detector(*load_yunet(), score_thresh, 0.3, 1000)
    pixelate = jax.jit(paz.lock(paz.detection.pixelate_ellipses, num_blocks))

    def call(image):
        boxes, scores = detect(image)
        boxes = paz.boxes.scale(boxes, box_scale, box_scale)
        # Padding to a multiple of 16 bounds recompiles without dropping faces.
        padded_boxes = paz.boxes.pad(boxes, 16 * (len(boxes) // 16 + 1))
        anonymized = pixelate(image, padded_boxes)
        boxes = paz.boxes.clip(boxes, *image.shape[:2]).astype("int32")
        return boxes, anonymized

    return call
