# Face anonymization

Detects faces with YuNet and replaces an ellipse over each face with a
mosaic, on a webcam stream or on one image.

## Run

```bash
python3 demo.py
python3 demo.py --image_path group.jpg
```

Options: `--camera` (default 0), `--H` (480), `--W` (640),
`--score_thresh` (0.3), `--box_scale` (1.3), `--num_blocks` (8).

## Output

A window with the faces pixelated. Mosaic blocks grow with each face, so
close faces are hidden as much as distant ones.
