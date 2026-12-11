# COCO val2017 image 460841, CC BY 2.0. Starts the server of
# `examples/remote/detection` on localhost and calls it like its client.
import argparse
import os
import secrets
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import paz

from style import GROUND, CORAL, TEAL, INK, DANDELION, GALLERY_SIZE
from style import load_coco_photo, downsample, to_uint8, draw_tag
from gallery_ssd import draw_detections

EXAMPLE = Path(__file__).parents[2] / "examples/remote/detection"


def draw_remote_call(photo, port, H, W):
    key = secrets.token_hex(16)
    server = start_server(port, key)
    try:
        boxes2D = call_server(server, photo, port, key.encode())
    finally:
        server.terminate()
    names = ["0"] + paz.datasets.labels("COCO_EFFICIENTDET")
    result = draw_detections(photo, *boxes2D, names)
    canvas = draw_diagram(photo, result)
    return downsample(paz.image.normalize(canvas), (H, W))


def start_server(port, key):
    environment = dict(os.environ, PAZ_REMOTE_KEY=key)
    command = [sys.executable, str(EXAMPLE / "serve.py"), "--port", str(port)]
    return subprocess.Popen(command, env=environment)


def call_server(server, photo, port, key):
    connection = wait_for_connection(server, port, key)
    encoded = paz.image.encode_JPEG(photo, 80)
    boxes2D = paz.remote.call(connection, "detect", encoded)
    connection.close()
    return boxes2D


def wait_for_connection(server, port, key):
    # The server is ready once it accepts a connection.
    connection = None
    while connection is None:
        if server.poll() is not None:
            message = f"serve.py exited with code {server.returncode}"
            raise RuntimeError(message)
        try:
            connection = paz.remote.connect(port, key)
        except ConnectionRefusedError:
            time.sleep(1.0)
    return connection


def draw_diagram(photo, result):
    # Drawn at twice the gallery size and downsampled for smooth edges.
    canvas = np.full((960, 1280, 3), to_uint8(GROUND), np.uint8)
    canvas = paste(canvas, photo, (40, 80))
    canvas = paste(canvas, result, (40, 560))
    canvas = draw_tag(canvas, "client frame", (40, 14), to_uint8(INK), 1.4)
    canvas = draw_tag(canvas, "result", (40, 900 - 6), to_uint8(INK), 1.4)
    canvas = draw_server(canvas, (840, 300), (1240, 660))
    canvas = draw_arrow(canvas, (510, 245), (820, 400), CORAL, "JPEG")
    canvas = draw_arrow(canvas, (820, 560), (510, 725), TEAL, "boxes")
    origin = (520, 492)
    return paz.draw.text(canvas, "paz.remote", origin, 1.6, to_uint8(INK), 4)


def paste(canvas, image, corner):
    x_min, y_min = corner
    image = np.asarray(paz.image.resize(image, (330, 440)))
    canvas[y_min:y_min + 330, x_min:x_min + 440] = image
    return canvas


def draw_server(canvas, corner_A, corner_B):
    canvas = paz.draw.rectangle(canvas, corner_A, corner_B, to_uint8(INK), -1)
    x_min, y_min = corner_A
    canvas = write(canvas, "server", (x_min + 30, y_min + 80), GROUND)
    canvas = write(canvas, "serve.py", (x_min + 30, y_min + 180), GROUND)
    return write(canvas, "RF-DETR", (x_min + 30, y_min + 280), DANDELION)


def write(canvas, message, origin, color):
    return paz.draw.text(canvas, message, origin, 1.6, to_uint8(color), 4)


def draw_arrow(canvas, start, end, color, label):
    start, end = np.array(start), np.array(end)
    direction = (end - start) / np.linalg.norm(end - start)
    normal = np.array([-direction[1], direction[0]])
    base = end - 40 * direction
    line_points = tuple(start.astype(int)), tuple(base.astype(int))
    canvas = paz.draw.line(canvas, *line_points, to_uint8(color), 10)
    head = np.stack([end, base + 22 * normal, base - 22 * normal])
    canvas = paz.draw.fill_polygon(canvas, head, np.array(to_uint8(color)))
    middle = (start + end) / 2
    # Labels sit on the side of the arrow away from the middle of the canvas.
    side = np.sign(middle[1] - 480) * np.sign(normal[1])
    middle = tuple((middle + 50 * side * normal + [-40, 10]).astype(int))
    return write(paz.to_numpy(canvas), label, middle, color)


if __name__ == "__main__":
    description = "Draw the README remote functions gallery image"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=GALLERY_SIZE[1])
    parser.add_argument("--height", type=int, default=GALLERY_SIZE[0])
    parser.add_argument("--port", type=int, default=5123)
    parser.add_argument("--output", default="gallery_remote.png")
    args = parser.parse_args()
    args = load_coco_photo(460841), args.port, args.height, args.width
    paz.image.write(parser.parse_args().output, draw_remote_call(*args))
