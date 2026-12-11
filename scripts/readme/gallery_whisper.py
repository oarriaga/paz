# The clip is 28.7 s to 44.6 s of the public domain LibriVox recording of
# Moby Dick, chapters 1 and 2, read by Stewart Wills (archive.org item
# moby_dick_librivox, file mobydick_001_002_melville.ogg), as a WAV file.
import argparse
import textwrap

import numpy as np
import paz
import paz.utils.plot as plot
from paz.models.foundation.whisper.model import WhisperFrontend

from style import GROUND, DANDELION, TEAL, INK, GALLERY_SIZE, to_float
from tile_foundation import color_ramp


def draw_transcription(waveform, sample_rate, H, W):
    transcribe = paz.applications.TranscribeWhisperTinyEN(emit=ignore)
    text = transcribe(waveform, sample_rate).strip()
    print(text)
    waveform = to_mono_16kHz(waveform, sample_rate)
    figure, axes = plot.subplots(2, 1, figsize=(W / 100, H / 100), dpi=100)
    figure.set_facecolor(to_float(GROUND))
    axes[0].set_position([0.04, 0.55, 0.92, 0.40])
    axes[1].set_position([0.04, 0.03, 0.92, 0.48])
    for axis in axes:
        axis.set_axis_off()
    draw_spectrogram(axes[0], waveform)
    draw_tag(axes[0], "whisper tiny.en")
    draw_text(axes[1], text)
    return figure


def ignore(token_id):
    return None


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


def draw_tag(axis, message):
    # Drawn like `style.draw_tag`: white text on a filled box.
    box = {"boxstyle": "square,pad=0.35", "edgecolor": "none"}
    box["facecolor"] = to_float(INK)
    kwargs = {"fontsize": 13, "color": "white", "weight": "bold"}
    kwargs.update({"transform": axis.transAxes, "va": "top", "bbox": box})
    axis.text(0.0, 1.0, message, **kwargs)


def draw_text(axis, text):
    lines = "\n".join(textwrap.wrap(text, 42))
    kwargs = {"fontsize": 18, "family": "serif", "linespacing": 1.35}
    kwargs.update({"color": to_float(INK), "va": "center"})
    axis.text(0.0, 0.5, lines, **kwargs)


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
