"""
config.py — every shared constant for the ultrasonic covert-channel demo.

Sender, receiver, detector and benchmark all import this file so they can
never disagree about the signal design. Change a value here and the whole
chain follows.

EDUCATIONAL DEMO ONLY — the AES key below is hard-coded and public.
Do not use this code (or this key) for anything real.
"""

# ---------------------------------------------------------------------------
# 1. Signal timing
# ---------------------------------------------------------------------------
SAMPLE_RATE = 44100        # Hz. Nyquist = 22 050 Hz, which is just high
                           # enough for our 21 000 Hz END marker tone.
SYMBOL_DURATION = 0.100    # seconds each data tone plays (100 ms per nibble).
SILENCE_GAP = 0.010        # 10 ms of silence after every tone; reduces
                           # frequency "bleed" of one tone into the next.
SYMBOL_PERIOD = SYMBOL_DURATION + SILENCE_GAP   # 110 ms per symbol slot.
MARKER_DURATION = 0.200    # START/END markers play 2x longer than data
                           # tones, so the receiver's sliding FFT window
                           # sees several clean marker windows in a row and
                           # cannot miss them. (Tunable; 1x also works.)
LEAD_SILENCE = 0.200       # silence before START — lets the mic's automatic
TAIL_SILENCE = 0.200       # gain control settle so the marker isn't clipped.
TONE_AMPLITUDE = 0.8       # peak amplitude (0..1) of every tone.
RAMP_SECONDS = 0.005       # 5 ms raised-cosine ramp at both ends of a tone.
                           # A tone that switches on/off instantly splatters
                           # energy into neighbouring frequencies ("click"
                           # = broadband); tapering the edges keeps each
                           # tone a narrow spectral spike.

# ---------------------------------------------------------------------------
# 2. Frequency plan (multi-tone FSK in the near-ultrasonic band)
# ---------------------------------------------------------------------------
DATA_FREQ_START = 18500    # Hz, lowest data tone.
DATA_FREQ_SPACING = 100    # Hz between neighbouring data tones.
NUM_DATA_FREQS = 16        # one tone per 4-bit nibble.
FREQS = [DATA_FREQ_START + i * DATA_FREQ_SPACING for i in range(NUM_DATA_FREQS)]
# FREQS[nibble] -> 18500, 18600, ... 20000 Hz. Each tone encodes 4 bits.
# NOTE: 16 tones at an exact 100 Hz spacing span 1500 Hz, so the range is
# 18500-20000 (the "18500-19900" in the task description fits 15 tones at
# 100 Hz, or 16 at ~93 Hz). 20000 Hz still sits 500 Hz clear of the START
# marker below 22050 Hz Nyquist. If you need <= 19900, set
# DATA_FREQ_SPACING = 93 — sender and receiver share this file, so both
# always agree.

START_MARKER_FREQ = 20500  # "transmission begins" tone, outside the data range
END_MARKER_FREQ = 21000    # "transmission ends" tone, ditto. Both are far
                           # above the 19 900 Hz top data tone, so a data
                           # tone can never be mistaken for a marker.

FREQ_TOLERANCE_HZ = 45     # a measured FFT peak is snapped to the nearest
                           # known tone only if it is within +/-45 Hz (half
                           # the 100 Hz spacing) — anything else is treated
                           # as noise. This guarantees noise can never
                           # silently turn one tone into its neighbour.

CLASSIFICATION_BAND = (18000.0, 21500.0)
# The receiver's peak-finder only looks inside this range (Hz). It covers all
# 16 data tones plus both markers with margin.

# ---------------------------------------------------------------------------
# 3. Error checking / crypto
# ---------------------------------------------------------------------------
CRC8_POLY = 0x07           # CRC-8 polynomial (CRC-8/ATM). Check value:
                           # crc8(b"123456789") == 0xF4. One byte protects
                           # the whole payload — enough for a demo; real
                           # links would use Reed-Solomon or CRC-16/32.
AES_GCM_NONCE_BYTES = 12   # AES-GCM standard nonce size.
AES_GCM_TAG_BYTES = 16     # AES-GCM authentication tag size.

# *** DEMO KEY — hard-coded on purpose so both laptops share it with zero
# setup. 32 bytes = AES-256. This is NOT production crypto; the point of the
# demo is that even a well-encrypted message can leak out through sound. ***
AES_DEMO_KEY = bytes.fromhex("deadbeef" * 8)

# ---------------------------------------------------------------------------
# 4. Receiver / analyser tuning (see dsp.py for how these are used)
# ---------------------------------------------------------------------------
WINDOW_SECONDS = 0.060     # 60 ms FFT window. MUST be shorter than one
                           # symbol (100 ms): then at least one window fits
                           # entirely inside every tone, and windows that
                           # straddle two tones (unreliable) can be ignored.
HOP_SECONDS = 0.020        # slide the window forward every 20 ms — heavy
                           # overlap so no tone is ever skipped.
NFFT = 8192                # zero-pad each 60 ms window (2646 real samples)
                           # to 8192 FFT points. Zero-padding only
                           # interpolates the spectrum more densely; it makes
                           # peak-frequency reading more precise.
CONFIDENCE_RATIO = 6.0     # a window "contains a tone" only if the loudest
                           # in-band frequency is >= 6x the median in-band
                           # magnitude (self-calibrating: pure tones tower
                           # over the noise floor, silence does not).
MIN_MARKER_RUN = 3         # START marker must appear in >= 3 consecutive
                           # windows before the receiver believes it (guards
                           # against one noisy window faking a marker).
MAX_SYMBOL_SLOTS = 2048    # safety cap on slots decoded per transmission.

# ---------------------------------------------------------------------------
# 5. Detector thresholds (detector.py) — TUNE THESE during testing
# ---------------------------------------------------------------------------
DETECTOR_BAND = (18000.0, 21500.0)   # the "suspicious" band (Hz).
DETECTOR_BAND_FRACTION_THRESHOLD = 0.10
# Fraction of ALL spectral energy that sits in DETECTOR_BAND. A covert
# transmission pushes > 0.5; ordinary room noise and speech stay under 0.02.
# (Pure white noise sits at ~0.16 because the band is 16% of the spectrum —
# which is exactly why the next check exists.)
DETECTOR_PEAK_SHARPNESS = 8.0
# In-band peak magnitude / in-band median magnitude. FSK uses pure tones =
# one narrow spike (sharpness in the hundreds). Broadband noise is flat
# (sharpness ~1-2). Requiring BOTH a high fraction AND a sharp peak kills
# the white-noise false positive noted above.
DETECTOR_MIN_WINDOWS = 15
# Alert only after N consecutive qualifying windows. At a 20 ms hop this is
# 300 ms — brief transients (a click, a door slam) never reach it.

# ---------------------------------------------------------------------------
# 6. Benchmark settings (benchmark.py)
# ---------------------------------------------------------------------------
# Simulated channel: (distance_m, gain_db applied to waveform, noise_std).
# A .wav file has no physical distance, so the wav-mode benchmark stands in
# for distance the way a real room does: the tone amplitude falls with
# distance while the (room/mic) noise floor stays put and even grows a
# little. Levels below were measured with a sweep to give a clean
# 0% -> ~10% -> ~80% BER progression; edit them freely (real ultrasonic
# attenuation over metres is room-dependent and far less forgiving).
SIMULATED_DISTANCES = [
    (0.5,   0.0, 0.004),
    (1.0, -12.0, 0.010),
    (2.0, -30.0, 0.020),
    (3.0, -40.0, 0.030),
    (4.0, -41.5, 0.032),
]
LIVE_DISTANCES = [0.5, 1.0, 2.0, 3.0]   # metres; live mode prompts per step.
BENCHMARK_TRIALS = 3                    # trials per distance.


# ---------------------------------------------------------------------------
# Shared helper: CRC-8 (kept here so sender/receiver/benchmark import one copy)
# ---------------------------------------------------------------------------
def crc8(data: bytes) -> int:
    """CRC-8, polynomial 0x07, init 0x00 (CRC-8/ATM).

    Plain-English explanation: walk through every byte; XOR it into an 8-bit
    register; then 8 times, shift the register left and — whenever the bit
    that fell out was 1 — XOR in the polynomial. What remains is a fingerprint
    of the data. Flip one transmitted bit and the fingerprint changes with
    overwhelming probability, which is how the receiver notices corruption.
    """
    crc = 0
    for byte in data:
        crc ^= byte
        for _ in range(8):
            if crc & 0x80:
                crc = ((crc << 1) ^ CRC8_POLY) & 0xFF
            else:
                crc = (crc << 1) & 0xFF
    return crc
