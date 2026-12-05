"""
dsp.py — the small DSP toolbox shared by receiver.py, detector.py and
benchmark.py. (sender.py only builds signals; everything that *listens*
imports this file.)

Plain-English summary of the method — this is the part to explain in a viva:

1. SLICE.  We cut the audio into short overlapping slices ("windows") of
   WINDOW_SECONDS and analyse one window at a time. The window must be
   SHORTER than one symbol (100 ms) so at least one whole window fits inside
   every tone; we step forward HOP_SECONDS each time, so consecutive windows
   overlap heavily and no tone is skipped.

2. TAPER.  Each window is multiplied by a Hann window (a smooth bell-shaped
   envelope) before the FFT. Multiplying by a rectangle (i.e. doing nothing)
   is equivalent to gating the tone on/off mid-signal, which splatters its
   energy across many neighbouring frequency bins ("spectral leakage") and
   would blur the 100 Hz tone spacing. The Hann taper kills that leakage.

3. TRANSFORM.  numpy.fft.rfft gives the magnitude of every frequency from
   0 Hz up to Nyquist (22 050 Hz at 44 100 Hz sample rate). We zero-pad to
   NFFT points, which does not add information — it just interpolates the
   spectrum on a finer grid so the peak frequency can be read more precisely.

4. LOOK.  The receiver asks "which of the 18 known tones is loudest in this
   window, and by what margin?" (receiver.py). The detector instead asks
   "what fraction of all energy sits in the 18-21.5 kHz band, and is it one
   narrow spike?" (detector.py). Both use the functions below.
"""

import numpy as np
import config

# Pre-computed window lengths in samples (must be integers).
WINDOW_N = int(round(config.WINDOW_SECONDS * config.SAMPLE_RATE))
HOP_N = int(round(config.HOP_SECONDS * config.SAMPLE_RATE))

# The Hann taper itself, pre-computed once (exactly WINDOW_N samples long).
_HANN = np.hanning(WINDOW_N)


def spectrum(window_samples: np.ndarray):
    """Return (freqs_hz, magnitudes) for ONE window of audio.

    `window_samples` must be exactly WINDOW_N samples of float audio in
    [-1, 1]. Steps 2+3 of the summary above.
    """
    tapered = window_samples * _HANN                      # step 2: taper
    spec = np.fft.rfft(tapered, n=config.NFFT)            # step 3: FFT
    mags = np.abs(spec)                                   # complex -> magnitude
    freqs = np.fft.rfftfreq(config.NFFT, d=1.0 / config.SAMPLE_RATE)
    return freqs, mags


def band_indices(freqs: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Indices of the FFT bins whose frequency lies in [lo, hi] Hz."""
    return np.where((freqs >= lo) & (freqs <= hi))[0]


def peak_in_band(freqs: np.ndarray, mags: np.ndarray, lo: float, hi: float):
    """Loudest frequency inside [lo, hi] Hz.

    Returns (peak_freq_hz, peak_magnitude, band_slice_of_mags). The peak is
    simply the bin with the largest magnitude — for a pure tone that bin sits
    on the tone's frequency; for noise it lands wherever the noise happens to
    spike, which is why callers also check the confidence ratio.
    """
    idx = band_indices(freqs, lo, hi)
    i = int(idx[np.argmax(mags[idx])])
    return float(freqs[i]), float(mags[i]), idx


def iter_windows(samples: np.ndarray, window_n: int = WINDOW_N,
                 hop_n: int = HOP_N):
    """Yield (t_center_seconds, window) for every window position — offline
    version, used when the whole signal is already in memory (.wav files).

    `t_center_seconds` is the time of the window's centre relative to the
    start of the recording; the receiver uses these timestamps to align its
    symbol slots.
    """
    for start in range(0, len(samples) - window_n + 1, hop_n):
        t_center = (start + window_n / 2.0) / config.SAMPLE_RATE
        yield t_center, samples[start:start + window_n]


class RollingWindowFeeder:
    """Live-audio twin of iter_windows().

    Feed it microphone chunks as they arrive (e.g. every 50 ms from a
    sounddevice.InputStream); it keeps a rolling buffer and hands back every
    complete WINDOW_N window exactly like the offline generator, advancing
    HOP_N samples per window. Same analysis path for live and .wav input,
    which is what makes receiver.py testable offline.
    """

    def __init__(self):
        self._buf = np.zeros(0, dtype=np.float64)  # samples not yet emitted
        self._pos = 0                              # absolute index of _buf[0]

    def add(self, chunk: np.ndarray):
        """Append new samples; return a list of (t_center, window) tuples."""
        self._buf = np.concatenate([self._buf, chunk])
        out = []
        while len(self._buf) >= WINDOW_N:
            out.append(((self._pos + WINDOW_N / 2.0) / config.SAMPLE_RATE,
                        self._buf[:WINDOW_N].copy()))
            self._pos += HOP_N
            self._buf = self._buf[HOP_N:]   # keep the overlap for next window
        return out


# ---------------------------------------------------------------------------
# .wav helpers (scipy.io.wavfile; int16 on disk, float in memory)
# ---------------------------------------------------------------------------
def save_wav(path: str, samples: np.ndarray) -> None:
    """Write float samples in [-1, 1] as a 16-bit PCM .wav file."""
    from scipy.io import wavfile
    pcm = np.clip(samples * 32767.0, -32768, 32767).astype(np.int16)
    wavfile.write(path, config.SAMPLE_RATE, pcm)


def load_wav(path: str) -> np.ndarray:
    """Read a .wav file and return float samples in [-1, 1] (mono-mixed)."""
    from scipy.io import wavfile
    rate, data = wavfile.read(path)
    if rate != config.SAMPLE_RATE:
        raise ValueError(f"{path}: sample rate {rate} Hz, expected "
                         f"{config.SAMPLE_RATE} Hz (re-record or re-generate).")
    data = data.astype(np.float64)
    if data.ndim > 1:                       # stereo -> mono average
        data = data.mean(axis=1)
    if np.max(np.abs(data)) > 1.5:          # int PCM -> normalise to [-1, 1]
        data = data / max(abs(data.min()), abs(data.max()))
    return data
