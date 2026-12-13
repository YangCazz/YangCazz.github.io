"""Build the portfolio's static spectrograms from six PCM recordings with NumPy."""
import base64
import json
import wave
from pathlib import Path

import numpy as np

VOICE = Path(__file__).resolve().parents[1] / 'assets/images/showcase/voice'
WIDTH, HEIGHT = 240, 80


def spectrogram(path):
    with wave.open(str(path), 'rb') as src:
        assert src.getsampwidth() == 2 and src.getnchannels() == 1
        sr = src.getframerate()
        samples = np.frombuffer(src.readframes(src.getnframes()), dtype='<i2').astype(float)
    # 32 ms Hann windows sampled uniformly in time. The frequency grid is
    # identical at both sample rates: 256 bins at 31.25 Hz, through 8 kHz.
    length = round(sr * .032)
    padded = np.pad(samples, length // 2)
    centers = np.linspace(0, samples.size-1, WIDTH).round().astype(int)
    windows = padded[centers[:, None] + np.arange(length)] * np.hanning(length)
    power = np.abs(np.fft.rfft(windows, axis=1)[:, :256]) ** 2
    bands = np.stack([chunk.mean(axis=1) for chunk in
                      np.split(power, np.rint(np.arange(1, HEIGHT) * 256/HEIGHT).astype(int), axis=1)])
    db = 10 * np.log10(np.maximum(bands / bands.max(), 1e-7))
    pixels = np.rint(255 * (1+db[::-1]/70)).astype('uint8')
    return base64.b64encode(pixels.tobytes()).decode('ascii')


if __name__ == '__main__':
    data = {'width': WIDTH, 'height': HEIGHT}
    for file in sorted(VOICE.glob('*.wav')):
        data[file.stem] = spectrogram(file)
    (VOICE/'spectra.json').write_bytes(json.dumps(data, separators=(',', ':')).encode('ascii'))
