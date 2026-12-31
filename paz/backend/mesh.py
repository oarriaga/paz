import jax
import jax.numpy as jp


def build_laplacian(vertices, faces):
    """Build the dense mesh Laplacian L = D - A.

    Each triangle [a, b, c] adds the undirected edges
    (a, b), (b, c), and (c, a). Adjacent vertices get -1
    and each diagonal entry counts how many neighbors that
    vertex has.
    """

    def build_triangle_edges(faces):
        edge_starts = faces[:, [0, 1, 2]].flatten()
        edge_ends = faces[:, [1, 2, 0]].flatten()
        return jp.stack((edge_starts, edge_ends))

    def make_undirected(edges):
        edge_starts = edges[0]
        edge_ends = edges[1]
        rows = jp.concatenate((edge_starts, edge_ends))
        cols = jp.concatenate((edge_ends, edge_starts))
        return jp.unique(jp.stack((rows, cols)), axis=1)

    def build_diagonal_indices(edges):
        rows = edges[0]
        return jp.stack((rows, rows))

    triangle_edges = build_triangle_edges(faces)
    undirected_edges = make_undirected(triangle_edges)
    diagonal_indices = build_diagonal_indices(undirected_edges)
    stacked_indices = (undirected_edges, diagonal_indices)
    laplacian_indices = jp.concatenate(stacked_indices, axis=1)
    num_edges = undirected_edges.shape[1]
    edge_values = -jp.ones(num_edges)
    degree_values = jp.ones(num_edges)
    laplacian_values = jp.concatenate((edge_values, degree_values))
    laplacian = jp.zeros((len(vertices), len(vertices)))
    row_indices = laplacian_indices[0]
    col_indices = laplacian_indices[1]
    entries = zip(row_indices, col_indices, laplacian_values)
    for row, col, value in entries:
        prev = laplacian[row, col]
        laplacian = laplacian.at[row, col].set(jp.add(prev, value))
    return laplacian


def compute_volume(vertices, faces):

    def extract_face_vertices(vertices, faces):
        point_a = vertices[faces[:, 0]]
        point_b = vertices[faces[:, 1]]
        point_c = vertices[faces[:, 2]]
        return point_a, point_b, point_c

    point_a, point_b, point_c = extract_face_vertices(vertices, faces)
    cross_products = jp.cross(point_b, point_c)
    signed_terms = jp.sum(point_a * cross_products, axis=1)
    signed_volume = signed_terms.sum() / 6.0
    return jp.abs(signed_volume)


def compute_face_areas(vertices, faces):
    """Area of every triangle.

    A face lists its three corners; with their positions A, B and C:

        C
        |`.
        |  `.          area = |(B - A) x (C - A)| / 2
        A----B

    # Arguments
        vertices: Array `(num_vertices, 3)`.
        faces: Integer array `(num_faces, 3)` of vertex indices.

    # Returns
        Array `(num_faces,)` of areas.
    """
    corners = [vertices[faces[:, corner]] for corner in range(3)]
    points_A, points_B, points_C = corners
    crosses = jp.cross(points_B - points_A, points_C - points_A)
    # norm = scale * norm(cross / scale) for any scale > 0. With the
    # largest component as the scale, squaring a small cross product
    # does not underflow. The scale is held constant in the gradient,
    # which the identity allows, so that it is never squared either
    scales = jax.lax.stop_gradient(jp.max(jp.abs(crosses), axis=1))
    safe_scales = jp.where(scales > 0.0, scales, 1.0)
    scaled = crosses / jp.expand_dims(safe_scales, axis=1)
    squared_norms = jp.sum(scaled * scaled, axis=1)
    norms = jp.sqrt(jp.where(squared_norms > 0.0, squared_norms, 1.0))
    return scales * norms / 2.0


def compute_vertex_areas(vertices, faces):
    """Surface area that belongs to every vertex.

    Each face gives a third of its area to each of its three corners, so
    the vertex areas add up to the area of the mesh. A vertex can have
    any number of faces around it. For the vertex x with faces f1, f2, f3:

           o-------o
          / `. f2 / `.
         / f1 `. / f3 `.       vertex_area(x) =
        o-------x-------o          (area(f1) + area(f2) + area(f3)) / 3

    # Arguments
        vertices: Array `(num_vertices, 3)`.
        faces: Integer array `(num_faces, 3)` of vertex indices.

    # Returns
        Array `(num_vertices,)` of areas.
    """
    thirds = compute_face_areas(vertices, faces) / 3.0
    areas = jp.zeros(len(vertices))
    for corner in range(3):
        # a vertex receives one third for each time a face lists it
        areas = areas.at[faces[:, corner]].add(thirds)
    return areas
