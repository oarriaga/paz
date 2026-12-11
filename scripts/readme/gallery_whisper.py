# The clip is 28.7 s to 44.6 s of the public domain LibriVox recording of
# Moby Dick, chapters 1 and 2, read by Stewart Wills (archive.org item
# moby_dick_librivox, file mobydick_001_002_melville.ogg), as a WAV file.
import argparse
import textwrap

import numpy as np
import paz
import paz.utils.plot as plot
from matplotlib.patches import FancyBboxPatch
from paz.models.foundation.whisper.model import WhisperFrontend

from style import GROUND, DANDELION, TEAL, CORAL, INK, GALLERY_SIZE
from style import to_float
from tile_foundation import color_ramp


def draw_transcription(waveform, sample_rate, H, W):
    transcribe = paz.applications.TranscribeWhisperTinyEN(emit=ignore)
    text = transcribe(waveform, sample_rate).strip()
    print(text)
    figure, axis = build_canvas(H, W)
    # One side margin and equal gaps between audio, model and transcript.
    spectrogram = figure.add_axes([0.055, 0.62, 0.89, 0.33])
    spectrogram.set_axis_off()
    draw_spectrogram(spectrogram, to_mono_16kHz(waveform, sample_rate))
    draw_arrow(axis, (0.5, 0.60), (0.5, 0.55))
    draw_pill(axis, (0.5, 0.49), (0.32, 0.08), "Whisper tiny.en")
    draw_arrow(axis, (0.5, 0.43), (0.5, 0.38))
    draw_quote(axis, (0.5, 0.205), text)
    return figure


def ignore(token_id):
    return None


def build_canvas(H, W):
    figure, axis = plot.subplots(figsize=(W / 100, H / 100), dpi=100)
    figure.set_facecolor(to_float(GROUND))
    axis.set_position([0.0, 0.0, 1.0, 1.0])
    plot.set_limits(axis, x=(0.0, 1.0), y=(0.0, 1.0))
    axis.set_axis_off()
    # Drawn above the spectrogram, which is added later.
    axis.set_zorder(2)
    return figure, axis


def to_mono_16kHz(waveform, sample_rate):
    waveform = paz.audio.to_mono(paz.audio.to_float(waveform))
    return np.asarray(paz.audio.resample(waveform, sample_rate, 16000))


def draw_spectrogram(axis, waveform):
    # The frontend pads to 30 s with 100 frames per second; keep the clip.
    features = WhisperFrontend()(waveform[None])[0, :len(waveform) // 160]
    features = np.asarray(features).T[::-1]
    low, high = np.percentile(features, [40.0, 99.5])
    features = np.clip((features - low) / (high - low), 0.0, 1.0)
    image = color_ramp(features, [GROUND, TEAL, INK, DANDELION])
    axis.imshow(np.asarray(image), aspect="auto", interpolation="bilinear")


def draw_pill(axis, center, size, message):
    (x, y), (width, height) = center, size
    style = f"round,pad=0.0,rounding_size={height / 2}"
    corner = (x - width / 2, y - height / 2)
    patch = FancyBboxPatch(corner, width, height, boxstyle=style)
    patch.set(facecolor=to_float(INK), edgecolor="none", zorder=3)
    axis.add_patch(patch)
    kwargs = {"ha": "center", "va": "center", "color": "white"}
    kwargs.update({"fontsize": 14, "weight": "bold", "zorder": 4})
    axis.text(x, y, message, **kwargs)


def draw_arrow(axis, start, end):
    head = "-|>,head_length=0.4,head_width=0.22"
    properties = {"arrowstyle": head, "color": to_float(CORAL), "lw": 1.8}
    axis.annotate("", xy=end, xytext=start, arrowprops=properties)


def draw_quote(axis, center, text):
    lines = "\n".join(textwrap.wrap(f"“{text}”", 46))
    kwargs = {"ha": "center", "va": "center", "multialignment": "center"}
    kwargs.update({"fontsize": 16, "family": "serif", "linespacing": 1.4})
    axis.text(*center, lines, color=to_float(INK), **kwargs)


if __name__ == "__main__":
    description = "Draw the README speech to text gallery image"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=GALLERY_SIZE[1])
    parser.add_argument("--height", type=int, default=GALLERY_SIZE[0])
    parser.add_argument("--audio_path", required=True)
    parser.add_argument("--output", default="gallery_whisper.png")
    args = parser.parse_args()
    waveform, sample_rate = paz.audio.load(args.audio_path)
    figure = draw_transcription(waveform, sample_rate, args.height, args.width)
    figure.canvas.draw()
    image = np.asarray(figure.canvas.buffer_rgba())[..., :3]
    paz.image.write(args.output, image)
