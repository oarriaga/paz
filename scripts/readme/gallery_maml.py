# Meta-trains the sinusoid regressor of `examples/model_agnostic_meta_learning`
# with that example's settings, then adapts it to one unseen sinusoid.
import argparse
import sys
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jp
import keras
import numpy as np
import paz
import paz.utils.plot as plot

from style import GROUND, TEAL, CORAL, INK, GALLERY_SIZE, to_float

EXAMPLE = Path(__file__).parents[2] / "examples/model_agnostic_meta_learning"
sys.path.append(str(EXAMPLE))
import maml
import sinusoidal

INNER_LEARNING_RATE = 0.01
BOUNDS = (-5.0, 5.0, 0.1, 5.0)


def draw_adaptation(key, num_train_steps, num_shots, H, W):
    train_key, task_key = jax.random.split(key)
    model = build_regressor([40, 40])
    loss = keras.losses.MeanSquaredError()
    parameters = meta_train(train_key, model, loss, num_train_steps)
    args = task_key, 1, num_shots, *BOUNDS
    data, (amplitudes, phases) = sinusoidal.sample_batch(*args)
    support = data[0][0], data[1][0]
    x = jp.linspace(BOUNDS[0], BOUNDS[1], 200).reshape(-1, 1)
    predict = partial(maml.predict, model, loss, INNER_LEARNING_RATE)
    figure, axis = build_canvas(H, W)
    y_true = amplitudes[0] * jp.sin(x - phases[0])
    axis.plot(x, y_true, linestyle="--", **build_style(INK, 3))
    axis.plot(x, maml.call(model, parameters, x), **build_style(CORAL, 4))
    y_adapted = predict(10, parameters, support, x)
    axis.plot(x, y_adapted, **build_style(TEAL, 5))
    axis.scatter(*support, s=120, color=to_float(INK), zorder=3)
    draw_legend(axis, num_shots)
    return figure


def build_regressor(hidden_dimensions):
    x = inputs = keras.Input(shape=(1,))
    for dimension in hidden_dimensions:
        x = keras.layers.Dense(dimension, activation="relu")(x)
    return keras.Model(inputs, keras.layers.Dense(1)(x))


def meta_train(key, model, loss, num_steps):
    optimizer = keras.optimizers.Adam(1e-3)
    optimizer.build(model.trainable_variables)
    args = model, loss, optimizer, INNER_LEARNING_RATE, 1
    train_step = jax.jit(partial(maml.train_step, *args))
    sample = jax.jit(paz.lock(sinusoidal.sample_batch, 4, 20, *BOUNDS))
    state = maml.build_state(model, optimizer)
    for step_key in jax.random.split(key, num_steps):
        loss_value, state = train_step(state, sample(step_key)[0])
    print(f"final meta loss {float(loss_value):.3f}")
    return state[0]


def build_canvas(H, W):
    dpi = 100
    figure, axis = plot.subplots(figsize=(W / dpi, H / dpi), dpi=dpi)
    figure.set_facecolor(to_float(GROUND))
    axis.set_position([0.0, 0.0, 1.0, 1.0])
    axis.set_axis_off()
    plot.set_limits(axis, x=(-5.3, 5.3), y=(-3.6, 6.2))
    axis.axhline(0.0, color=to_float(0.85 * GROUND), linewidth=2, zorder=0)
    return figure, axis


def build_style(color, width):
    return {"color": to_float(color), "linewidth": width}


def draw_legend(axis, num_shots):
    entries = [("meta-learned start", CORAL), ("true sinusoid", INK),
               (f"10 steps on {num_shots} points", TEAL)]
    for entry_arg, (message, color) in enumerate(entries):
        position = (-5.0, 5.6 - 0.8 * entry_arg)
        kwargs = {"color": to_float(color), "fontsize": 22, "va": "center"}
        axis.text(*position, message, fontweight="bold", **kwargs)


if __name__ == "__main__":
    description = "Draw the README MAML gallery image"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=GALLERY_SIZE[1])
    parser.add_argument("--height", type=int, default=GALLERY_SIZE[0])
    parser.add_argument("--train_steps", type=int, default=20_000)
    parser.add_argument("--num_shots", type=int, default=10)
    parser.add_argument("--seed", type=int, default=777)
    parser.add_argument("--output", default="gallery_maml.png")
    args = parser.parse_args()
    keras.utils.set_random_seed(args.seed)
    key = jax.random.PRNGKey(args.seed)
    args = key, args.train_steps, args.num_shots, args.height, args.width
    figure = draw_adaptation(*args)
    figure.canvas.draw()
    image = np.asarray(figure.canvas.buffer_rgba())[..., :3]
    paz.image.write(parser.parse_args().output, image)
