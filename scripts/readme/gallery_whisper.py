# The clip is 11.4 s to 18.6 s of the public domain LibriVox recording of
# Pride and Prejudice, chapter 1, read by Karen Savage (archive.org item
# pride_prejudice_krs_librivox, file pride_and_prejudice_01_austen.ogg),
# converted to a WAV file.
import argparse
import textwrap

import numpy as np
import paz
import paz.utils.plot as plot
from paz.models.foundation.whisper.model import WhisperFrontend

from style import GROUND, DANDELION, TEAL, INK, CORAL, GALLERY_SIZE
from style import to_float
from tile_foundation import color_ramp


def draw_transcription(waveform, sample_rate, H, W):
    transcribe = paz.applications.TranscribeWhisperTinyEN(emit=ignore)
    text = transcribe(waveform, sample_rate).strip()
    print(text)
    waveform = to_mono_16kHz(waveform, sample_rate)
    figure, axes = plot.subplots(3, 1, figsize=(W / 100, H / 100), dpi=100)
    figure.set_facecolor(to_float(GROUND))
    positions = [[0.03, 0.72, 0.94, 0.24], [0.03, 0.38, 0.94, 0.32],
                 [0.03, 0.0, 0.94, 0.36]]
    for axis, position in zip(axes, positions):
        axis.set_position(position)
        axis.set_axis_off()
    draw_waveform(axes[0], waveform)
    draw_spectrogram(axes[1], waveform)
    draw_text(axes[2], text)
    return figure


def ignore(token_id):
    return None


def to_mono_16kHz(waveform, sample_rate):
    waveform = paz.audio.to_mono(paz.audio.to_float(waveform))
    return np.asarray(paz.audio.resample(waveform, sample_rate, 16000))


def draw_waveform(axis, waveform):
    time = np.arange(len(waveform)) / 16000
    axis.plot(time, waveform, color=to_float(INK), linewidth=0.6)
    axis.set_xlim(0, time[-1])


def draw_spectrogram(axis, waveform):
    # The frontend pads to 30 s with 100 frames per second; keep the clip.
    features = WhisperFrontend()(waveform[None])[0, :len(waveform) // 160]
    features = np.asarray(features).T[::-1]
    low, high = np.percentile(features, [40.0, 99.5])
    features = np.clip((features - low) / (high - low), 0.0, 1.0)
    image = color_ramp(features, [GROUND, TEAL, INK, DANDELION])
    axis.imshow(np.asarray(image), aspect="auto", interpolation="bilinear")


def draw_text(axis, text):
    lines = "\n".join(textwrap.wrap(f"“{text}”", 40))
    kwargs = {"fontsize": 20, "color": to_float(INK), "va": "center"}
    axis.text(0.0, 0.55, lines, linespacing=1.3, **kwargs)
    kwargs = {"fontsize": 13, "color": to_float(CORAL), "weight": "bold"}
    axis.text(0.0, 0.05, "Whisper tiny.en", **kwargs)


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
