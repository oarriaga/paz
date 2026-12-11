import argparse

import jax.numpy as jp
import numpy as np
import paz

from style import GROUND, DANDELION, TEAL, CORAL, INK, BORDER, to_uint8
from style import downsample
from panels import label
from tile_foundation import color_ramp


def draw_audio_figure(H, W, sample_rate, duration):
    waveform = synthesize_chirp(sample_rate, duration)
    wave_H = H // 4
    wave = label(draw_waveform(waveform, wave_H, W), "chirp waveform")
    spectrum_H = H - wave_H - BORDER
    spectrum = compute_spectrogram(waveform, sample_rate, duration)
    spectrum = draw_spectrogram(spectrum, spectrum_H, W)
    spectrum = label(spectrum, "audio.log_mel_spectrogram")
    line = np.full((BORDER, W, 3), to_uint8(0.9 * GROUND), np.uint8)
    return np.concatenate([wave, line, spectrum], axis=0)


def synthesize_chirp(sample_rate, duration):
    time = jp.arange(int(sample_rate * duration)) / sample_rate
    frequency = 200.0 + (3800.0 / duration) * time / 2.0
    phase = 2.0 * jp.pi * frequency * time
    envelope = 0.5 + 0.5 * jp.sin(2.0 * jp.pi * 1.5 * time) ** 2
    return envelope * (jp.sin(phase) + 0.4 * jp.sin(2.0 * phase))


def compute_spectrogram(waveform, sample_rate, duration):
    num_mels, fft_bins, stride = 80, 400, 160
    max_mel = 45.245640471924965
    args = num_mels, fft_bins, sample_rate, max_mel
    filters = jp.asarray(paz.audio.build_mel_filters(*args))
    num_samples = int(sample_rate * duration)
    args = waveform, filters, num_samples, fft_bins, stride
    return paz.audio.log_mel_spectrogram(*args)


def draw_waveform(waveform, H, W):
    image = np.full((H, W, 3), to_uint8(GROUND), np.uint8)
    columns = np.linspace(0, len(waveform) - 1, 4 * W).astype(int)
    values = np.asarray(waveform)[columns]
    rows = (0.5 - 0.3 * values / np.abs(values).max()) * (H - 16)
    points = np.stack([np.arange(4 * W) / 4, rows], 1).astype(int)
    for point_A, point_B in zip(points[:-1], points[1:]):
        image = paz.draw.line(image, point_A, point_B, to_uint8(TEAL), 1)
    return image


def draw_spectrogram(spectrum, H, W):
    spectrum = jp.flipud(jp.asarray(spectrum).T)
    scaled = (spectrum - spectrum.min()) / (spectrum.max() - spectrum.min())
    image = color_ramp(scaled, [INK, TEAL, DANDELION, CORAL])
    return paz.to_numpy(downsample(image, (H, W)))


if __name__ == "__main__":
    description = "Draw the README paz.audio figure"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=240)
    parser.add_argument("--output", default="backend_audio.png")
    args = parser.parse_args()
    image = draw_audio_figure(args.height, args.width, 16000, 2.0)
    paz.image.write(args.output, image)
