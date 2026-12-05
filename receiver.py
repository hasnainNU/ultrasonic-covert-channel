"""
receiver.py — the receiving laptop (or the same laptop decoding a .wav).

Listens through a rolling buffer, slides a short FFT window over the audio
(see dsp.py for the windowing), and drives a three-state machine:

  LISTENING   Ignore everything until the 20 500 Hz START marker appears in
              MIN_MARKER_RUN consecutive windows. No marker -> nothing is
              decoded, so ordinary room noise never produces output.

  RECEIVING   The marker tells us where the "symbol clock" starts. The sender
              emits exactly one (100 ms tone + 10 ms gap) = 110 ms slot per
              nibble, so from the end of the START marker we chop time into
              110 ms slots. For each slot we only take windows that sit
              ENTIRELY inside the slot — such windows are guaranteed to sit
              entirely inside a tone too (a tone fills 100 of the 110 ms),
              which neatly excludes the unreliable windows straddling two
              tones. The slot's clean windows then vote; the winning
              frequency is snapped to the nearest known tone if it lies
              within FREQ_TOLERANCE_HZ. A slot won by the 21 kHz END marker
              -> DONE.

  DONE        Rebuild bytes from nibbles (2 nibbles per byte), verify the
              CRC-8 over the payload, strip it, and AES-256-GCM decrypt
              (payload = nonce || tag || ciphertext). Print the recovered
              plaintext plus per-symbol diagnostics.

Run modes:
    python receiver.py                      # live: default microphone
    python receiver.py --input tx_wave.wav  # offline: decode a .wav file

EDUCATIONAL DEMO ONLY.
"""
import sounddevice as sd
import argparse
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

try:
    import sounddevice as sd
except ImportError:
    sd = None

import config
import dsp
from sender import parse_key

# Symbol labels used by the classifier (distinct from nibble indices 0..15).
START = "START"
END = "END"

# Live capture: the spec's "50 ms chunks" become the InputStream block size.
LIVE_CHUNK_SECONDS = 0.050


@dataclass
class DecodeResult:
    """Everything the decoder learned (benchmark.py reuses this)."""
    started: bool = False            # did we ever lock onto a START marker?
    saw_end: bool = False            # did the transmission end cleanly?
    nibbles: List[Optional[int]] = field(default_factory=list)
    # nibbles[k] = nibble (0..15) classified in slot k, or None = lost symbol.
    diagnostics: List[tuple] = field(default_factory=list)
    # (slot, freq_hz, confidence_ratio) for every classified slot.
    frame: Optional[bytes] = None    # reconstructed frame, None if hopeless
    crc_ok: bool = False
    plaintext: Optional[str] = None


def classify_frequency(freq_hz: float):
    """Snap a measured peak frequency to the nearest known tone.

    Returns START / END / nibble index (0..15), or None if the peak is not
    within FREQ_TOLERANCE_HZ (half the 100 Hz spacing) of any known tone —
    so noise can never push a reading onto a *different* valid tone.
    """
    tol = config.FREQ_TOLERANCE_HZ
    if abs(freq_hz - config.START_MARKER_FREQ) <= tol:
        return START
    if abs(freq_hz - config.END_MARKER_FREQ) <= tol:
        return END
    for nib, f in enumerate(config.FREQS):
        if abs(freq_hz - f) <= tol:
            return nib
    return None


def analyse_window(window: np.ndarray):
    """One sliding window -> (label, peak_freq_hz, confidence_ratio).

    Confidence = loudest in-band magnitude / median in-band magnitude. For a
    genuine tone the peak towers over the noise floor (10x-1000x); for
    silence or broadband noise the spectrum is flat (~1-2x). The
    CONFIDENCE_RATIO threshold is therefore self-calibrating: it works across
    different volumes and microphones without an absolute dB threshold.
    """
    freqs, mags = dsp.spectrum(window)
    f_peak, m_peak, idx = dsp.peak_in_band(freqs, mags,
                                           *config.CLASSIFICATION_BAND)
    ratio = m_peak / (float(np.median(mags[idx])) + 1e-12)
    if ratio < config.CONFIDENCE_RATIO:
        return None, f_peak, ratio          # no believable tone in this window
    return classify_frequency(f_peak), f_peak, ratio


class Decoder:
    """The LISTENING -> RECEIVING -> DONE state machine.

    Feed windows one at a time (from dsp.iter_windows offline, or
    dsp.RollingWindowFeeder live); call finish() when the stream ends.
    """

    def __init__(self, key: Optional[bytes] = None, quiet: bool = False):
        self.key = key if key is not None else config.AES_DEMO_KEY
        self.quiet = quiet
        self.state = "LISTENING"
        self.result = DecodeResult()
        self._start_run = 0        # consecutive windows labelled START
        self._last_start_t = None  # centre time of the latest START window
        self._t0 = None            # start time of symbol slot 0 (the anchor)
        self._slot_votes = {}      # slot -> [(label, freq, ratio), ...]
        self._slot_clean = {}      # slot -> number of clean windows seen
        self._next_slot = 0        # lowest slot not yet finalised

    # -- window-by-window state machine ------------------------------------
    def feed(self, t_center: float, window: np.ndarray) -> None:
        if self.state == "DONE":
            return
        label, f_peak, ratio = analyse_window(window)

        if self.state == "LISTENING":
            if label == START:
                self._start_run += 1
                self._last_start_t = t_center
                if self._start_run == config.MIN_MARKER_RUN:
                    self.result.started = True
                    self.state = "RECEIVING"
                    if not self.quiet:
                        print(f"[receiver] START marker locked at "
                              f"t={t_center:.2f}s — decoding symbols ...")
            else:
                self._start_run = 0     # broken run -> start counting again
            return

        # ---- RECEIVING ----
        if self._t0 is None:
            # Still inside the START marker: keep following it.
            if label == START:
                self._last_start_t = t_center
                return
            # Hardening: a single odd window inside a still-running marker
            # (rare noise) must not yank the anchor, so only trust a
            # non-START window that is a full window-length clear of the
            # last START window.
            if t_center - self._last_start_t < config.WINDOW_SECONDS:
                return
            # The marker tone ended about WINDOW/2 after the last marker
            # window's centre; slot 0 begins one SILENCE_GAP later. The
            # anchor error stays within one hop (~20 ms) — comfortably
            # inside the slack the slot design leaves (tone 100 ms, slot
            # 110 ms).
            self._t0 = (self._last_start_t + config.WINDOW_SECONDS / 2.0
                        + config.SILENCE_GAP)
            if not self.quiet:
                print(f"[receiver] symbol clock anchored: slot 0 starts at "
                      f"t={self._t0:.3f}s, one slot = "
                      f"{config.SYMBOL_PERIOD * 1000:.0f} ms")

        slot = int((t_center - self._t0) // config.SYMBOL_PERIOD)
        if slot < 0:
            return
        if slot >= config.MAX_SYMBOL_SLOTS:
            self.state = "DONE"         # pathological stream, give up
            return

        # Clean windows: centre in [slot_start + W/2, slot_end - W/2], i.e.
        # the window lies fully inside the slot. Since the tone fills the
        # first 100 of the slot's 110 ms, a clean window always lies fully
        # inside the tone — straddle windows never get a vote.
        offset = t_center - (self._t0 + slot * config.SYMBOL_PERIOD)
        if (config.WINDOW_SECONDS / 2.0 <= offset
                <= config.SYMBOL_PERIOD - config.WINDOW_SECONDS / 2.0):
            self._slot_clean[slot] = self._slot_clean.get(slot, 0) + 1
            if label is not None:
                self._slot_votes.setdefault(slot, []).append((label, f_peak, ratio))

        # A window from slot k+1 means slot k is finished.
        while self._next_slot < slot and self.state == "RECEIVING":
            self._finalise_slot(self._next_slot)
            self._next_slot += 1

    def _finalise_slot(self, slot: int) -> None:
        """Vote over the clean windows collected for `slot`, append the nibble."""
        votes = self._slot_votes.pop(slot, [])
        clean = self._slot_clean.get(slot, 0)

        decided, freq, ratio = None, None, None
        if votes:
            label_counts = Counter(v[0] for v in votes)
            top_label, top_n = label_counts.most_common(1)[0]
            if top_n >= 2:              # majority of clean windows agree
                decided = top_label
                freq, ratio = next((f, r) for l, f, r in votes if l == top_label)
            else:                       # disagreement -> trust the strongest
                decided, freq, ratio = max(votes, key=lambda v: v[2])

        if decided == END:
            self.result.saw_end = True
            self.state = "DONE"
            if not self.quiet:
                print(f"[receiver] END marker (slot {slot}) — transmission "
                      f"complete.")
            return

        if decided == START:
            # A START vote during reception is spurious (the real marker is
            # long over) — treat the slot as lost rather than invent data.
            decided = None

        if decided is None:
            self.result.nibbles.append(None)   # never invent a symbol
            if not self.quiet:
                why = ("no clean window" if clean == 0
                       else "spurious/unidentifiable tone "
                            f"({freq:.0f} Hz)" if freq is not None
                       else f"{clean} clean window(s), no confident tone")
                print(f"[receiver] slot {slot:4d}: {why} -> symbol lost")
            return

        self.result.nibbles.append(decided)
        self.result.diagnostics.append((slot, freq, ratio))
        if not self.quiet:
            print(f"[receiver] slot {slot:4d}: {freq:8.1f} Hz  conf {ratio:6.0f}x"
                  f"  -> nibble {decided}")

    def finish(self) -> DecodeResult:
        """Stream over: finalise any slots that saw clean windows, then
        rebuild the frame and decrypt."""
        while self.state == "RECEIVING" and self._next_slot in self._slot_clean:
            self._finalise_slot(self._next_slot)
            self._next_slot += 1
        self._rebuild()
        return self.result

    # -- byte reconstruction + crypto --------------------------------------
    def _rebuild(self) -> None:
        nibs = self.result.nibbles
        if not nibs:
            if not self.quiet:
                print("[receiver] no symbols decoded — no complete "
                      "transmission seen.")
            return
        lost = sum(1 for n in nibs if n is None)
        if lost and not self.quiet:
            print(f"[receiver] WARNING: {lost} symbol(s) lost — frame is "
                  f"corrupt; CRC-8 should catch it.")

        pairs = []
        for i in range(0, len(nibs) - 1, 2):    # every 2 nibbles -> 1 byte
            hi, lo = nibs[i], nibs[i + 1]
            pairs.append(None if hi is None or lo is None else (hi << 4) | lo)
        if any(p is None for p in pairs):
            if not self.quiet:
                print("[receiver] frame cannot be rebuilt from lost symbols.")
            return
        frame = bytes(pairs)
        self.result.frame = frame

        payload, crc_recv = frame[:-1], frame[-1]
        crc_calc = config.crc8(payload)
        self.result.crc_ok = (crc_recv == crc_calc)
        if not self.quiet:
            verdict = ("PASS" if self.result.crc_ok else
                       f"FAIL (computed 0x{crc_calc:02X}, "
                       f"received 0x{crc_recv:02X})")
            print(f"[receiver] CRC-8 over {len(payload)}-byte payload: {verdict}")

        if not self.result.crc_ok:
            return              # don't feed corrupt data into the cipher

        nonce = payload[:config.AES_GCM_NONCE_BYTES]
        tag = payload[config.AES_GCM_NONCE_BYTES:
                      config.AES_GCM_NONCE_BYTES + config.AES_GCM_TAG_BYTES]
        ct = payload[config.AES_GCM_NONCE_BYTES + config.AES_GCM_TAG_BYTES:]
        try:
            from Crypto.Cipher import AES
            cipher = AES.new(self.key, AES.MODE_GCM, nonce=nonce)
            self.result.plaintext = \
                cipher.decrypt_and_verify(ct, tag).decode("utf-8")
        except (ValueError, KeyError):
            print("[receiver] AES-GCM authentication FAILED — wrong key or "
                  "data corrupted in a way CRC-8 did not catch.")


# ---------------------------------------------------------------------------
# Input sources (both feed the exact same Decoder)
# ---------------------------------------------------------------------------
def decode_samples(samples: np.ndarray, key: Optional[bytes] = None,
                   quiet: bool = False) -> DecodeResult:
    """Offline path: decode a float sample array (whole .wav in memory)."""
    dec = Decoder(key=key, quiet=quiet)
    for t_center, window in dsp.iter_windows(samples):
        dec.feed(t_center, window)
        if dec.state == "DONE":
            break
    return dec.finish()


def decode_wav(path: str, key: Optional[bytes] = None,
               quiet: bool = False) -> DecodeResult:
    return decode_samples(dsp.load_wav(path), key=key, quiet=quiet)


def decode_live(key: Optional[bytes] = None, duration: float = 60.0,
                quiet: bool = False) -> DecodeResult:
    """Live path: record the default microphone in 50 ms chunks with a
    sounddevice.InputStream and push chunks through the rolling-window
    feeder into the same decoder used for .wav files."""
    if sd is None:
        raise RuntimeError("sounddevice is not installed — decode a .wav "
                           "with --input instead.")
    dec = Decoder(key=key, quiet=quiet)
    feeder = dsp.RollingWindowFeeder()
    chunk_n = int(round(LIVE_CHUNK_SECONDS * config.SAMPLE_RATE))
    print(f"[receiver] listening on default microphone for up to "
          f"{duration:.0f}s — start the sender now (Ctrl+C to stop) ...")
    deadline = time.time() + duration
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
            while time.time() < deadline and dec.state != "DONE":
                chunk, overflowed = stream.read(chunk_n)
                if overflowed:
                    print("[receiver] WARNING: mic buffer overflowed — "
                          "samples were dropped")
                samples = chunk[:, 0].astype(np.float64) / 32768.0
                for t_center, window in feeder.add(samples):
                    dec.feed(t_center, window)
    except KeyboardInterrupt:
        print("\n[receiver] stopped by user (Ctrl+C)")
    return dec.finish()


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Ultrasonic covert-channel RECEIVER (educational demo): "
                    "waits for the 20.5/21 kHz START/END markers, decodes the "
                    "16-tone FSK symbols between them, verifies CRC-8 and "
                    "AES-256-GCM decrypts the payload. Without --input it "
                    "records the default microphone.")
    ap.add_argument("--input", "-i", default=None, metavar="FILE.wav",
                    help="decode this .wav file instead of the live microphone")
    ap.add_argument("--key", default=None, metavar="HEX64",
                    help="AES-256 key as 64 hex chars "
                         "(default: config.AES_DEMO_KEY — must match sender)")
    ap.add_argument("--duration", type=float, default=60.0, metavar="SEC",
                    help="live mode: stop listening after SEC seconds "
                         "(default: 60.0)")
    ap.add_argument("--quiet", "-q", action="store_true",
                    help="suppress per-symbol diagnostics (summary only)")
    args = ap.parse_args()

    key = parse_key(args.key)
    if args.input:
        res = decode_wav(args.input, key=key, quiet=args.quiet)
    else:
        try:
            res = decode_live(key=key, duration=args.duration, quiet=args.quiet)
        except RuntimeError as e:
            print(f"ERROR: {e}", file=sys.stderr)
            return 1

    print("\n===== RESULT =====")
    print(f"START marker seen : {res.started}")
    print(f"END marker seen   : {res.saw_end}")
    total, lost = len(res.nibbles), sum(1 for n in res.nibbles if n is None)
    print(f"symbols decoded   : {total - lost}/{total}"
          f" ({'all clean' if lost == 0 else str(lost) + ' lost'})")
    print(f"CRC-8             : {'PASS' if res.crc_ok else 'FAIL / N/A'}")
    if res.plaintext is not None:
        print(f"recovered message : {res.plaintext!r}")
        return 0
    print("message           : <could not recover> — see diagnostics above; "
          "try a quieter room, higher volume, or decode the sender's .wav "
          "with --input to isolate the problem.")
    return 2


if __name__ == "__main__":
    sys.exit(main())
