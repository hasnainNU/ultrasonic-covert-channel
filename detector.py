"""
detector.py — the guard dog: watches for an ultrasonic covert channel.

Uses the same rolling-buffer + sliding-FFT approach as receiver.py (see
dsp.py), but instead of decoding data it asks three independent questions of
every window — an alert only fires when ALL THREE hold, which is what keeps
the false-positive rate near zero:

  1. ENERGY     Is an unusually large share of ALL spectral energy sitting in
                the near-ultrasonic band DETECTOR_BAND (18-21.5 kHz)?
                -> band_fraction >= DETECTOR_BAND_FRACTION_THRESHOLD

  2. TONE-LIKE  Is that band energy concentrated in ONE narrow spectral peak
                (pure tones, like FSK) rather than spread flat across the
                band (broadband noise)?
                -> in-band peak / in-band median >= DETECTOR_PEAK_SHARPNESS

  3. SUSTAINED  Have 1+2 held for DETECTOR_MIN_WINDOWS consecutive windows?
                Brief transients (a camera shutter, a door click, one noisy
                measurement) never reach that count; a real transmission
                easily does.

When the count first reaches the threshold it prints an ALERT; the event
stays open until the conditions break, then one row is appended to the CSV
log: start/end timestamps, duration, windows, max band fraction, sharpness,
and every distinct peak frequency seen (the "frequency hops").

Run modes:
    python detector.py                            # live microphone, Ctrl+C to stop
    python detector.py --duration 30              # auto-stop after 30 s
    python detector.py --input tx_wave.wav        # analyse a .wav instead
    python detector.py --input tx_wave.wav --csv detections.csv

Tuning: every threshold lives in config.py section 5, clearly commented —
expect to tune them against your own room once.

EDUCATIONAL DEMO ONLY.
"""

import argparse
import csv
import sys
import time
from datetime import datetime

import numpy as np

try:
    import sounddevice as sd
except ImportError:
    sd = None

import config
import dsp

# Live capture chunk size (mirrors receiver.py).
LIVE_CHUNK_SECONDS = 0.050


class Detector:
    """Per-window band-energy monitor with a sustained-condition state."""

    def __init__(self, csv_path: str, quiet: bool = False,
                 threshold: float = None, min_windows: int = None,
                 sharpness: float = None):
        self.csv_path = csv_path
        self.quiet = quiet
        self.threshold = (threshold if threshold is not None
                          else config.DETECTOR_BAND_FRACTION_THRESHOLD)
        self.min_windows = (min_windows if min_windows is not None
                            else config.DETECTOR_MIN_WINDOWS)
        self.sharpness = (sharpness if sharpness is not None
                          else config.DETECTOR_PEAK_SHARPNESS)
        # Per-event accumulation:
        self._consec = 0            # consecutive qualifying windows
        self._first_active_t = None # centre time of first qualifying window
        self._event = None          # dict while an event is open
        self._events = []           # closed events
        self._last_status_t = 0.0   # for the once-per-second status line

    # -- per-window analysis ------------------------------------------------
    def feed(self, t_center: float, window: np.ndarray) -> bool:
        """Analyse one window; returns True while an event is active."""
        freqs, mags = dsp.spectrum(window)

        # ENERGY: share of total power inside the suspicious band.
        # (power = magnitude^2; we skip bins below 200 Hz — DC/rumble would
        # otherwise inflate the denominator and mask real ultrasonic energy)
        total_idx = dsp.band_indices(freqs, 200.0, config.SAMPLE_RATE / 2)
        band_idx = dsp.band_indices(freqs, *config.DETECTOR_BAND)
        total_power = float(np.sum(mags[total_idx] ** 2))
        band_power = float(np.sum(mags[band_idx] ** 2))
        fraction = band_power / (total_power + 1e-12)

        # TONE-LIKE: within the band, how much does the loudest bin tower
        # over the typical bin? Pure tone -> hundreds; white noise -> ~1-2.
        peak_i = int(band_idx[np.argmax(mags[band_idx])])
        peak_freq = float(freqs[peak_i])
        sharp = float(mags[peak_i] / (float(np.median(mags[band_idx])) + 1e-12))

        active = (fraction >= self.threshold) and (sharp >= self.sharpness)

        if active:
            if self._consec == 0:
                self._first_active_t = t_center
            self._consec += 1

            if self._event is None and self._consec >= self.min_windows:
                # Conditions 1+2+3 all hold -> raise the alert.
                start_t = self._first_active_t - config.WINDOW_SECONDS / 2.0
                self._event = {"start_t": start_t,
                               "start_wall": datetime.now(),
                               "max_fraction": fraction, "max_sharp": sharp,
                               "peaks": {}}
                if not self.quiet:
                    print(f"\n*** ALERT *** Possible ultrasonic covert channel "
                          f"detected!\n"
                          f"    band fraction {fraction:.2f} "
                          f"(threshold {self.threshold}), sharpness {sharp:.0f}x, "
                          f"sustained {self._consec} windows "
                          f"({self._consec * config.HOP_SECONDS:.2f} s) — "
                          f"event opened at t={start_t:.2f}s\n")

            if self._event is not None:
                ev = self._event
                ev["max_fraction"] = max(ev["max_fraction"], fraction)
                ev["max_sharp"] = max(ev["max_sharp"], sharp)
                # Track the "frequency hops": every distinct strong peak.
                ev["peaks"][round(peak_freq)] = \
                    ev["peaks"].get(round(peak_freq), 0) + 1
        else:
            # Condition broken: close an open event (if any) and reset.
            if self._event is not None:
                self._close_event(t_center)
            self._consec = 0

        # Once-per-second status line so the operator sees it is alive.
        if not self.quiet and t_center - self._last_status_t >= 1.0:
            self._last_status_t = t_center
            state = "ALERT" if self._event else \
                (f"building ({self._consec}/{self.min_windows})"
                 if self._consec else "clear")
            print(f"[detector] t={t_center:7.1f}s  band_fraction={fraction:6.3f}  "
                  f"sharpness={sharp:8.1f}x  peak={peak_freq:8.1f} Hz  {state}")
        return self._event is not None

    def _close_event(self, t_end: float) -> None:
        ev = self._event
        ev["end_t"] = t_end
        ev["duration"] = t_end - ev["start_t"]
        self._events.append(ev)
        self._event = None
        if not self.quiet:
            freqs_seen = ", ".join(f"{f:.0f}" for f in sorted(ev["peaks"]))
            print(f"[detector] event closed at t={t_end:.2f}s: "
                  f"duration {ev['duration']:.2f}s, "
                  f"peak frequencies: {freqs_seen} Hz")

    # -- CSV -------------------------------------------------------------
    def write_csv(self) -> None:
        """Append one row per closed event (columns documented in README)."""
        if not self._events:
            return
        with open(self.csv_path, "a", newline="") as fh:
            w = csv.writer(fh)
            for ev in self._events:
                peaks = ";".join(f"{f:.0f}({n})"
                                 for f, n in sorted(ev["peaks"].items()))
                w.writerow([
                    ev["start_wall"].isoformat(timespec="seconds"),
                    f"{ev['start_t']:.3f}",
                    f"{ev['end_t']:.3f}",
                    f"{ev['duration']:.3f}",
                    ev["max_fraction"],
                    f"{ev['max_sharp']:.1f}",
                    peaks,
                ])

    def summary(self) -> str:
        if not self._events:
            return "no detection events recorded."
        return (f"{len(self._events)} detection event(s) recorded "
                f"-> {self.csv_path}")


# ---------------------------------------------------------------------------
# Input sources (same shape as receiver.py)
# ---------------------------------------------------------------------------
def run_wav(path: str, det: Detector, quiet: bool = False) -> None:
    samples = dsp.load_wav(path)
    for t_center, window in dsp.iter_windows(samples):
        det.feed(t_center, window)


def run_live(det: Detector, duration: float = None) -> None:
    if sd is None:
        raise RuntimeError("sounddevice is not installed — analyse a .wav "
                           "with --input instead.")
    feeder = dsp.RollingWindowFeeder()
    chunk_n = int(round(LIVE_CHUNK_SECONDS * config.SAMPLE_RATE))
    if duration:
        print(f"[detector] monitoring default microphone for {duration:.0f}s "
              f"(Ctrl+C to stop early) ...")
    else:
        print(f"[detector] monitoring default microphone until Ctrl+C ...")
    deadline = (None if duration is None else time.time() + duration)
    try:
        try:
            stream_ctx = sd.InputStream(samplerate=config.SAMPLE_RATE,
                                        channels=1, blocksize=chunk_n,
                                        dtype="int16")
        except Exception as e:
            raise RuntimeError(f"could not open the default microphone ({e}) "
                               f"— check that a mic is connected/enabled, or "
                               f"use --input FILE.wav instead.")
        with stream_ctx as stream:
            while deadline is None or time.time() < deadline:
                chunk, overflowed = stream.read(chunk_n)
                if overflowed:
                    print("[detector] WARNING: mic buffer overflowed — "
                          "samples were dropped")
                samples = chunk[:, 0].astype(np.float64) / 32768.0
                for t_center, window in feeder.add(samples):
                    det.feed(t_center, window)
    except KeyboardInterrupt:
        print("\n[detector] stopped by user (Ctrl+C)")


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Ultrasonic covert-channel DETECTOR (educational demo): "
                    "watches the microphone (or a .wav) for sustained, "
                    "tone-like energy in the 18-21.5 kHz near-ultrasonic "
                    "band and logs every detection event to CSV.")
    ap.add_argument("--input", "-i", default=None, metavar="FILE.wav",
                    help="analyse this .wav file instead of the live microphone")
    ap.add_argument("--csv", default="detections.csv", metavar="PATH",
                    help="CSV log file for detection events (default: detections.csv)")
    ap.add_argument("--duration", type=float, default=None, metavar="SEC",
                    help="live mode: stop after SEC seconds (default: run until Ctrl+C)")
    ap.add_argument("--threshold", type=float, default=None, metavar="F",
                    help="override DETECTOR_BAND_FRACTION_THRESHOLD")
    ap.add_argument("--min-windows", type=int, default=None, metavar="N",
                    help="override DETECTOR_MIN_WINDOWS")
    ap.add_argument("--sharpness", type=float, default=None, metavar="X",
                    help="override DETECTOR_PEAK_SHARPNESS")
    ap.add_argument("--quiet", "-q", action="store_true",
                    help="suppress per-window status lines")
    args = ap.parse_args()

    det = Detector(csv_path=args.csv, quiet=args.quiet,
                   threshold=args.threshold, min_windows=args.min_windows,
                   sharpness=args.sharpness)
    if args.input:
        try:
            run_wav(args.input, det)
        except FileNotFoundError:
            print(f"ERROR: no such file: {args.input}", file=sys.stderr)
            return 1
        except ValueError as e:
            print(f"ERROR: {e}", file=sys.stderr)
            return 1
    else:
        try:
            run_live(det, duration=args.duration)
        except RuntimeError as e:
            print(f"ERROR: {e}", file=sys.stderr)
            return 1

    det.write_csv()
    print(f"\n[detector] done — {det.summary()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
