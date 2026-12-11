import argparse
import sys
from pathlib import Path

import jax
import jax.numpy as jp
import paz

from style import DANDELION, TEAL, BORDER, GALLERY_SIZE
from style import downsample, tile_panels

examples = Path(__file__).parents[2] / "examples" / "probabilistic_programming"
sys.path.append(str(examples))
from ising_model import sample_lattice


def draw_lattices(key, H, W, couplings, num_steps, cell_size):
    panel_shape = (H, (W - (len(couplings) - 1) * BORDER) // len(couplings))
    crop_shape = (H // cell_size, panel_shape[1] // cell_size)
    size = max(crop_shape)
    panels = []
    for coupling in couplings:
        lattice = sample_lattice(key, size, coupling, num_steps)
        lattice = lattice[:crop_shape[0], :crop_shape[1]]
        panels.append(color_spins(lattice, panel_shape))
    mosaic = tile_panels(jp.stack(panels), (1, len(couplings)))
    return downsample(paz.image.normalize(mosaic), (H, W))


def color_spins(lattice, shape):
    is_up = ((lattice + 1.0) / 2.0)[..., None]
    image = is_up * DANDELION + (1.0 - is_up) * TEAL
    return paz.image.denormalize(paz.image.resize(image, shape, "nearest"))


if __name__ == "__main__":
    description = "Draw the README Ising model gallery image"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=GALLERY_SIZE[1])
    parser.add_argument("--height", type=int, default=GALLERY_SIZE[0])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--couplings", nargs="+", type=float)
    parser.set_defaults(couplings=[0.25, 0.42, 0.6])
    parser.add_argument("--num_steps", type=int, default=1000)
    parser.add_argument("--cell_size", type=int, default=5)
    parser.add_argument("--output", default="gallery_ising.png")
    args = parser.parse_args()
    key = jax.random.key(args.seed)
    sample_args = (args.couplings, args.num_steps, args.cell_size)
    image = draw_lattices(key, args.height, args.width, *sample_args)
    paz.image.write(args.output, image)
