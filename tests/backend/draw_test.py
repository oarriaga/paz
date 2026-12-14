import cv2
import numpy as np
import jax
import jax.numpy as jp
import paz


def make_camera_matrix():
    return jp.array(
        [
            [32.0, 0.0, 32.0, 0.0],
            [0.0, 32.0, 32.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ]
    )


def make_transform():
    return jp.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 4.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )


def make_mesh():
    vertices, faces, edges = paz.graphics.mesh.build_sphere(1.0, 0)
    vertices = jp.expand_dims(vertices, axis=0)
    faces = jp.expand_dims(faces, axis=0)
    edges = jp.expand_dims(edges, axis=0)
    transform = jp.expand_dims(make_transform(), axis=0)
    colors = jp.ones_like(vertices)
    mesh_args = vertices, colors, transform, None, faces, edges
    return paz.graphics.mesh.Mesh(*mesh_args)


def test_boxes_accepts_shared_color():
    image = jp.zeros((64, 64, 3), dtype=jp.uint8)
    boxes = jp.array([[5, 5, 20, 20], [30, 30, 50, 50]])
    result = paz.draw.boxes(image, boxes, (10, 20, 30), 2)
    expected = np.array([10, 20, 30], dtype=np.uint8)
    assert result.shape == image.shape
    assert result.dtype == np.uint8
    assert np.any(np.all(result == expected, axis=-1))


def test_boxes_accepts_one_color_per_box():
    image = jp.zeros((64, 64, 3), dtype=jp.uint8)
    boxes = jp.array([[5, 5, 20, 20], [30, 30, 50, 50]])
    colors = [(10, 20, 30), (40, 50, 60)]
    result = paz.draw.boxes(image, boxes, colors, 2)
    color_A = np.array([10, 20, 30], dtype=np.uint8)
    color_B = np.array([40, 50, 60], dtype=np.uint8)
    assert np.any(np.all(result == color_A, axis=-1))
    assert np.any(np.all(result == color_B, axis=-1))


def test_mesh2D_preserves_shape_and_dtype():
    image = jp.zeros((64, 64, 3), dtype=jp.uint8)
    vertices2D = jp.array([[20, 20], [20, 40], [40, 40], [40, 20]])
    edges = jp.array([[0, 1], [1, 2], [2, 3], [3, 0]])
    args = image, vertices2D, edges, (10, 20, 30)
    result = paz.draw.mesh2D(*args, edge_scale=0.5)
    assert result.shape == image.shape
    assert result.dtype == np.uint8
    assert np.any(result != 0)


def test_poses_preserves_shape_and_dtype():
    image = jp.zeros((64, 64, 3), dtype=jp.uint8)
    transforms = jp.stack([make_transform()])
    camera_matrix = make_camera_matrix()
    result = paz.draw.poses(image, transforms, camera_matrix)
    assert result.shape == image.shape
    assert result.dtype == np.uint8
    assert np.any(result != 0)


def test_poses_accepts_explicit_colors():
    image = jp.zeros((64, 64, 3), dtype=jp.uint8)
    transforms = jp.stack([make_transform()])
    camera_matrix = make_camera_matrix()
    colors = ((10, 20, 30),)
    result = paz.draw.poses(image, transforms, camera_matrix, colors=colors)
    expected = np.array([10, 20, 30], dtype=np.uint8)
    assert np.any(np.all(result == expected, axis=-1))


def test_mesh_poses_preserves_shape_and_dtype():
    image = jp.zeros((64, 64, 3), dtype=jp.uint8)
    meshes = make_mesh()
    camera_matrix = make_camera_matrix()
    result = paz.draw.mesh_poses(image, meshes, camera_matrix)
    assert result.shape == image.shape
    assert result.dtype == np.uint8
    assert np.any(result != 0)


def test_mesh_poses_accepts_explicit_colors():
    image = jp.zeros((64, 64, 3), dtype=jp.uint8)
    meshes = make_mesh()
    camera_matrix = make_camera_matrix()
    args = image, meshes, camera_matrix, 2, 4, ((10, 20, 30),)
    result = paz.draw.mesh_poses(*args)
    expected = np.array([10, 20, 30], dtype=np.uint8)
    assert np.any(np.all(result == expected, axis=-1))


def test_blend_background_respects_mask():
    foreground = jp.full((4, 4, 3), 200, jp.uint8)
    background = jp.zeros((4, 4, 3), jp.uint8)
    mask = jp.zeros((4, 4)).at[0, 0].set(1.0)
    blended = paz.draw.blend_background(foreground, background, mask)
    assert int(blended[0, 0, 0]) == 200
    assert int(blended[1, 1, 0]) == 0


def test_add_occlusion_changes_image_and_keeps_shape():
    image = jp.full((32, 32, 3), 200, jp.uint8)
    occluded = paz.draw.add_occlusion(jax.random.PRNGKey(1), image)
    assert occluded.shape == (32, 32, 3)
    assert not bool(jp.all(occluded == 200))


def test_fill_polygon_matches_cv2():
    polygon = jp.array([[12, 10], [50, 16], [55, 48], [28, 58], [10, 38]],
                       jp.float32)
    image = jp.full((64, 64, 3), 200, jp.uint8)
    filled = paz.draw.fill_polygon(image, polygon, jp.zeros(3, jp.uint8))
    reference = np.full((64, 64, 3), 200, np.uint8)
    cv2.fillPoly(reference, [np.asarray(polygon).astype(np.int32)], (0, 0, 0))
    jax_mask = np.asarray((filled == 0).all(-1))
    reference_mask = (reference == 0).all(-1)
    assert (jax_mask == reference_mask).mean() > 0.95


def test_mosaic_keeps_dtype_when_grid_is_not_full():
    images = [np.zeros((4, 4, 3), np.uint8)] * 3
    mosaic = paz.draw.mosaic(images)
    assert mosaic.dtype == np.uint8
    assert mosaic.shape == (8, 8, 3)
    assert np.all(mosaic[4:, 4:] == 255)
    assert np.all(mosaic[:4] == 0)
    assert paz.draw.mosaic(np.array(images)).dtype == np.uint8


def test_mask_outline_draws_only_the_mask_border():
    image = np.zeros((32, 32, 3), "uint8")
    mask = np.zeros((32, 32), bool)
    mask[8:24, 8:24] = True
    outlined = paz.draw.mask_outline(image, mask, (255, 0, 0), 1)
    assert outlined[8, 8:24, 0].min() == 255
    assert outlined[16, 16, 0] == 0
    assert outlined[0, 0, 0] == 0
    assert image.max() == 0


def pixelate_random_image(boxes):
    key = jax.random.PRNGKey(0)
    image = jax.random.randint(key, (120, 160, 3), 0, 256).astype("uint8")
    return image, paz.draw.pixelate_ellipses(image, jp.array(boxes), 4)


def test_pixelate_ellipses_keeps_pixels_outside_ellipses():
    image, pixelated = pixelate_random_image([[40, 20, 120, 100]])
    corners = (slice(20, 30), slice(40, 50))
    outside = (slice(0, 20), slice(None))
    assert jp.array_equal(pixelated[corners], image[corners])
    assert jp.array_equal(pixelated[outside], image[outside])


def test_pixelate_ellipses_fills_each_block_with_one_color():
    image, pixelated = pixelate_random_image([[40, 20, 120, 100]])
    inner_block = pixelated[45:60, 65:80].reshape(-1, 3)
    assert len(np.unique(np.array(inner_block), axis=0)) == 1
    assert not jp.array_equal(pixelated[60, 80], image[60, 80])


def test_pixelate_ellipses_skips_padded_boxes():
    image, pixelated = pixelate_random_image([[-1, -1, -1, -1]])
    assert jp.array_equal(pixelated, image)


def test_pixelate_ellipses_covers_faces_cut_by_image_border():
    image, pixelated = pixelate_random_image([[-60, 20, 60, 100]])
    border_column = (slice(40, 80), 0)
    unchanged = pixelated[border_column] == image[border_column]
    assert not jp.any(jp.all(unchanged, axis=-1))


def test_pixelate_ellipses_keeps_float_colors():
    image = jp.full((120, 160, 3), 0.3, "float32")
    boxes = jp.array([[40, 20, 120, 100]])
    pixelated = paz.draw.pixelate_ellipses(image, boxes, 4)
    assert jp.allclose(pixelated, 0.3)
