"""
sender.py — the exfiltrating laptop.

Chain of events (all constants live in config.py):

  message (str)
    -> AES-256-GCM encrypt with a random nonce   [pycryptodome]
       payload = nonce(12) || tag(16) || ciphertext(n)
    -> append 1 byte CRC-8 of the payload        -> frame = payload + crc
    -> split frame into 4-bit nibbles (high nibble of each byte first)
    -> play each nibble as a pure sine tone: FREQS[nibble] Hz for
       SYMBOL_DURATION seconds, with SILENCE_GAP of silence after every tone
    -> wrap everything: lead silence, START marker (20.5 kHz), ... data tones
       ..., END marker (21 kHz), tail silence
    -> normalise, play through the speaker (sounddevice) and save a .wav

The .wav lets you test the whole chain on ONE machine:
    python sender.py --message "hi" --no-play
    python receiver.py --input tx_wave.wav

EDUCATIONAL DEMO ONLY — fixed demo key, no real security.
"""

import argparse
import sys

import numpy as np
import sounddevice as sd

# sounddevice is only needed to actually PLAY; importing it guarded means
# --no-play still works on machines with no PortAudio/audio hardware.
try:
    import sounddevice as sd
except ImportError:
    sd = None

from Crypto.Cipher import AES

import config
import dsp


# ---------------------------------------------------------------------------
# Crypto + framing
# ---------------------------------------------------------------------------
def parse_key(key_hex: str = None) -> bytes:
    """--key is a 64-hex-character (32-byte) AES-256 key; default = demo key."""
    if key_hex is None:
        return config.AES_DEMO_KEY
    key = bytes.fromhex(key_hex)
    if len(key) != 32:
        raise ValueError(f"--key must be 64 hex chars (32 bytes), got {len(key)} bytes")
    return key


def encode_message(message: str, key: bytes) -> bytes:
    """message -> frame bytes.  frame = nonce || tag || ciphertext || crc8.

    AES-256-GCM already gives confidentiality AND integrity (the 16-byte tag);
    the CRC-8 on top is deliberate teaching material: it shows the receiver
    detecting physical-layer corruption BEFORE it even attempts a decrypt,
    and lets the benchmark measure the raw channel's bit errors.
    """
    from Crypto.Random import get_random_bytes
    # NB: we pass the nonce explicitly — pycryptodome's GCM default nonce is
    # 16 bytes, and we standardise on the usual 12 bytes (config constant).
    nonce = get_random_bytes(config.AES_GCM_NONCE_BYTES)
    cipher = AES.new(key, AES.MODE_GCM, nonce=nonce)
    ciphertext, tag = cipher.encrypt_and_digest(message.encode("utf-8"))
    payload = nonce + tag + ciphertext
    return payload + bytes([config.crc8(payload)])


# ---------------------------------------------------------------------------
# Waveform synthesis
# ---------------------------------------------------------------------------
def make_tone(freq_hz: float, duration: float) -> np.ndarray:
    """One pure sine tone with 5 ms raised-cosine ramps at both ends.

    The ramp (TONE_AMPLITUDE * 0.5 * (1 - cos(pi*k/ramp))) eases the wave in
    and out. An instant start/end is a click -> broadband energy -> the FFT
    sees smearing into the neighbouring 100 Hz-spaced tones.
    """
    n = int(round(duration * config.SAMPLE_RATE))
    t = np.arange(n) / config.SAMPLE_RATE
    wave = np.sin(2.0 * np.pi * freq_hz * t)
    r = int(round(config.RAMP_SECONDS * config.SAMPLE_RATE))
    ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(r) / r))
    wave[:r] *= ramp
    wave[-r:] *= ramp[::-1]
    return wave


def make_silence(duration: float) -> np.ndarray:
    return np.zeros(int(round(duration * config.SAMPLE_RATE)))


def frame_to_nibbles(frame: bytes):
    """Every byte -> (high nibble, low nibble), i.e. 2 symbols per byte."""
    nibbles = []
    for b in frame:
        nibbles.append(b >> 4)
        nibbles.append(b & 0x0F)
    return nibbles


def build_waveform(frame: bytes):
    """Frame bytes -> (waveform, nibbles). Full transmission timeline:
    LEAD_SILENCE, START marker, GAP, [data tone + GAP] x N, END marker, TAIL.
    The whole waveform is then normalised so its peak equals TONE_AMPLITUDE.
    """
    nibbles = frame_to_nibbles(frame)
    parts = [make_silence(config.LEAD_SILENCE),
             make_tone(config.START_MARKER_FREQ, config.MARKER_DURATION),
             make_silence(config.SILENCE_GAP)]
    for nib in nibbles:
        parts.append(make_tone(config.FREQS[nib], config.SYMBOL_DURATION))
        parts.append(make_silence(config.SILENCE_GAP))
    parts.append(make_tone(config.END_MARKER_FREQ, config.MARKER_DURATION))
    parts.append(make_silence(config.TAIL_SILENCE))
    wave = np.concatenate(parts)
    wave *= config.TONE_AMPLITUDE / np.max(np.abs(wave))
    return wave, nibbles


def transmission_seconds(n_symbols: int) -> float:
    """Time from the first sample of the START marker to the last sample of
    the END marker — the number the benchmark divides payload bits by."""
    return (config.MARKER_DURATION + config.SILENCE_GAP
            + n_symbols * config.SYMBOL_PERIOD
            + config.MARKER_DURATION - config.SILENCE_GAP)


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------
def play(wave: np.ndarray) -> None:
    if sd is None:
        raise RuntimeError("sounddevice not installed — use --no-play "
                           "and decode the .wav instead.")
    try:
        sd.play(wave, config.SAMPLE_RATE)
        sd.wait()                     # block until playback finishes
    except Exception as e:            # no output device / device busy
        raise RuntimeError(f"Could not open the default speaker ({e}). "
                           "Use --no-play and share the .wav file instead.")


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Ultrasonic covert-channel SENDER (educational demo): "
                    "encrypt a message with AES-256-GCM, append CRC-8, and "
                    "transmit it as near-ultrasonic FSK tones (18.5-19.9 kHz) "
                    "wrapped in 20.5/21 kHz START/END markers.")
    ap.add_argument("-m", "--message", required=True,
                    help="plaintext message to transmit")
    ap.add_argument("--key", default=None, metavar="HEX64",
                    help="AES-256 key as 64 hex chars "
                         "(default: config.AES_DEMO_KEY — both machines must match)")
    ap.add_argument("--wav", default="tx_wave.wav", metavar="PATH",
                    help="where to save the generated waveform (default: tx_wave.wav)")
    ap.add_argument("--no-wav", action="store_true",
                    help="do not write the .wav file")
    ap.add_argument("--no-play", action="store_true",
                    help="do not play through the speaker (offline/wav-only mode)")
    args = ap.parse_args()

    key = parse_key(args.key)
    frame = encode_message(args.message, key)
    nibbles = frame_to_nibbles(frame)
    wave, _ = build_waveform(frame)
    t_tx = transmission_seconds(len(frame))

    print(f"message          : {args.message!r}  ({len(args.message.encode('utf-8'))} bytes)")
    print(f"AES-GCM payload  : nonce({config.AES_GCM_NONCE_BYTES}) + "
          f"tag({config.AES_GCM_TAG_BYTES}) + ciphertext "
          f"= {len(frame) - 1} bytes")
    print(f"frame (+CRC-8)   : {len(frame)} bytes -> {len(nibbles)} FSK symbols")
    print(f"transmission time: {t_tx:.2f} s  "
          f"(raw rate ~{len(frame) * 8 / t_tx:.1f} bits/s)")
    print(f"demo key warning : AES_DEMO_KEY is hard-coded — demo only, NOT secure")

    if not args.no_wav:
        dsp.save_wav(args.wav, wave)
        print(f"waveform saved   : {args.wav} "
              f"({len(wave) / config.SAMPLE_RATE:.2f} s @ {config.SAMPLE_RATE} Hz)")

    if not args.no_play:
        print("playing through default speaker ... (press Ctrl+C to abort)")
        try:
            play(wave)
        except RuntimeError as e:
            print(f"ERROR: {e}", file=sys.stderr)
            return 1
        print("playback finished.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
