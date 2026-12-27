import os

import numpy as np
import jax
import jax.numpy as jp
import pytest

import paz
from paz.applications.segmenters import SAM
from paz.models.foundation.sam2 import hiera, image_encoder
from paz.models.foundation.sam2 import prompt_encoder, mask_decoder
from paz.models.foundation.sam2 import model as sam2_model
from paz.models.foundation.sam2 import preprocessing
from paz.models.foundation.sam2.windows import window_partition
from paz.models.foundation.sam2.windows import window_unpartition
from paz.models.foundation.sam2.configuration import TINY


def test_preprocess_shape_and_normalization():
    image = np.full((30, 40, 3), 255, np.uint8)
    output = np.array(preprocessing.preprocess_image(image))
    assert output.shape == (1024, 1024, 3)
    expected = (1.0 - np.array(preprocessing.MEAN)) / preprocessing.STDV
    assert np.allclose(output[512, 512], expected, atol=1e-4)


def test_transform_coords_maps_to_resolution():
    coords = preprocessing.transform_coords([[50.0, 25.0]], (100, 200))
    assert np.allclose(np.array(coords), [[256.0, 256.0]])


def test_transform_boxes_reshapes_to_corners():
    boxes = preprocessing.transform_boxes([0.0, 0.0, 200.0, 100.0], (100, 200))
    assert np.array(boxes).shape == (1, 2, 2)
    assert np.allclose(np.array(boxes)[0, 1], [1024.0, 1024.0])


def test_window_partition_unpartition_roundtrip():
    x = jp.asarray(np.random.RandomState(0).randn(2, 20, 28, 5), jp.float32)
    windows, padded = window_partition(x, 8)
    assert windows.shape[1:] == (8, 8, 5)
    restored = window_unpartition(windows, 8, padded, (20, 28))
    assert np.allclose(np.array(restored), np.array(x), atol=1e-6)


def test_bicubic_matrix_rows_sum_to_one():
    matrix = hiera.bicubic_resize_matrix(7, 64)
    assert matrix.shape == (64, 7)
    assert np.allclose(matrix.sum(axis=1), 1.0, atol=1e-5)


def test_block_specifications_match_config():
    specifications, stage_ends = hiera.build_block_specifications(TINY)
    assert len(specifications) == sum(TINY.stages)
    assert stage_ends == [0, 2, 9, 11]
    pooled = [index for index, *_ , pool, _ in specifications if pool]
    assert pooled == [1, 3, 10]


def test_image_encoder_output_shapes():
    model = image_encoder.build(TINY)
    embedding, high_res_0, high_res_1, features = model.outputs
    assert tuple(embedding.shape) == (None, 64, 64, 256)
    assert tuple(high_res_0.shape) == (None, 256, 256, 32)
    assert tuple(high_res_1.shape) == (None, 128, 128, 64)
    assert tuple(features.shape) == (None, 64, 64, 256)


def test_point_label_semantics():
    model = prompt_encoder.build_points()
    layer = model.get_layer("point_label_embed")
    corners = np.arange(4 * 256, dtype="float32").reshape(4, 256)
    not_a_point = np.full((1, 256), -7.0, "float32")
    layer.set_weights([corners, not_a_point])
    coords = np.zeros((1, 3, 2), np.float32)
    labels = np.array([[0, 1, -1]], np.float32)
    sparse = np.array(model((coords, labels)))
    difference = sparse[0, 1] - sparse[0, 0]
    assert np.allclose(difference, corners[1] - corners[0], atol=1e-4)
    assert np.allclose(sparse[0, 2], not_a_point[0], atol=1e-4)


def test_mask_downscaling_shape():
    model = prompt_encoder.build_mask_downscaling()
    dense, no_mask = model(np.zeros((1, 256, 256, 1), np.float32))
    assert np.array(dense).shape == (1, 64, 64, 256)
    assert np.array(no_mask).shape == (1, 64, 64, 256)


def decoder_inputs():
    embed = np.zeros((1, 64, 64, 256), np.float32)
    high_res_0 = np.zeros((1, 256, 256, 32), np.float32)
    high_res_1 = np.zeros((1, 128, 128, 64), np.float32)
    sparse = np.zeros((1, 2, 256), np.float32)
    dense = np.zeros((1, 64, 64, 256), np.float32)
    return [embed, high_res_0, high_res_1, sparse, dense, embed]


def test_mask_decoder_shapes():
    masks, iou, obj, tokens = mask_decoder.build()(decoder_inputs())
    assert np.array(masks).shape == (1, 4, 256, 256)
    assert np.array(iou).shape == (1, 4)
    assert np.array(obj).shape == (1, 1)
    assert np.array(tokens).shape == (1, 4, 256)


@pytest.fixture(scope="module")
def bundle():
    # An eager call keeps every activation of the 1024x1024 encoder alive and
    # needs more than 8 GB of memory; the compiled call stays near 2 GB.
    return paz.sam2.image.compile_encoder(sam2_model.build(TINY))


@pytest.fixture(scope="module")
def image():
    return np.random.RandomState(0).randint(0, 256, (80, 120, 3), np.uint8)


@pytest.fixture(scope="module")
def encoding(bundle, image):
    return paz.sam2.image.encode(bundle, image)


POINT = dict(points=[[60.0, 40.0]], labels=[1])
BOX = dict(box=[10.0, 10.0, 60.0, 50.0])
PROMPTS = [POINT, BOX, {**POINT, **BOX}]


@pytest.mark.parametrize("prompt", PROMPTS)
def test_decode_shapes(encoding, prompt):
    logits, scores, low_resolution = paz.sam2.image.decode(encoding, **prompt)
    assert logits.shape == (1, 4, 80, 120)
    assert scores.shape == (1, 4)
    assert low_resolution.shape == (1, 4, 256, 256)
    # Constant masks would make the comparisons in the tests below empty.
    assert (logits > 0).any()
    assert (logits <= 0).any()


@pytest.mark.parametrize("prompt", PROMPTS)
def test_segment_is_first_decoded_mask(encoding, prompt):
    logits, scores, _ = paz.sam2.image.decode(encoding, **prompt)
    mask, score = paz.sam2.image.segment(encoding, **prompt)
    assert mask.shape == (80, 120)
    assert mask.dtype == bool
    assert score.shape == ()
    assert np.array_equal(mask, logits[0, 0] > 0)
    assert np.array_equal(score, scores[0, 0])


@pytest.mark.parametrize("prompt", PROMPTS)
def test_segment_candidates_are_last_decoded_masks(encoding, prompt):
    logits, scores, _ = paz.sam2.image.decode(encoding, **prompt)
    outputs = paz.sam2.image.segment_candidates(encoding, **prompt)
    masks, candidate_scores = outputs
    assert masks.shape == (3, 80, 120)
    assert masks.dtype == bool
    assert candidate_scores.shape == (3,)
    for index in range(3):
        assert np.array_equal(masks[index], logits[0, index + 1] > 0)
        assert np.array_equal(candidate_scores[index], scores[0, index + 1])


def test_low_resolution_logits_prompt_a_second_segmentation(encoding):
    logits, _, low_resolution = paz.sam2.image.decode(encoding, **POINT)
    previous = low_resolution[0, 0]
    refined, _, _ = paz.sam2.image.decode(encoding, mask=previous, **POINT)
    assert refined.shape == logits.shape
    assert not np.allclose(refined, logits, atol=1e-3)


def test_application_without_multimask_returns_the_single_mask(bundle, image):
    segment = SAM(bundle, multimask=False, draw=False)
    masks, scores = segment(image, **POINT)
    encoding = paz.sam2.image.encode(bundle, image)
    mask, score = paz.sam2.image.segment(encoding, **POINT)
    assert masks.shape == (1, 80, 120)
    assert masks.dtype == bool
    assert scores.shape == (1,)
    assert np.array_equal(masks[0], mask)
    assert np.allclose(scores[0], score, atol=1e-5)


def test_encode_and_segment_candidates_jit_cache_is_stable(bundle):
    @jax.jit
    def segment_box(image, box):
        encoding = paz.sam2.image.encode(bundle, image)
        return paz.sam2.image.segment_candidates(encoding, box=box)

    for offset in range(2):
        image = jp.full((80, 120, 3), offset, jp.uint8)
        box = jp.array([10.0, 10.0, 60.0, 50.0]) + offset
        masks, scores = segment_box(image, box)
    assert masks.shape == (3, 80, 120)
    assert scores.shape == (3,)
    assert segment_box._cache_size() == 1


def test_window_partition_jit_cache_is_stable():
    partition = jax.jit(lambda x: window_partition(x, 8)[0])
    for seed in range(3):
        data = jp.asarray(np.random.RandomState(seed).randn(1, 16, 16, 4))
        partition(data)
    assert partition._cache_size() == 1


@pytest.mark.skipif(not os.environ.get("PAZ_SAM2_DOWNLOAD"),
                    reason="set PAZ_SAM2_DOWNLOAD to fetch hosted weights")
def test_pretrained_download_and_embed_shape():
    from paz.models import SAMHieraTiny21
    bundle = paz.sam2.image.compile_encoder(SAMHieraTiny21())
    encoding = paz.sam2.image.encode(bundle, np.zeros((64, 96, 3), np.uint8))
    assert np.array(encoding.features.image_embed).shape == (1, 64, 64, 256)
