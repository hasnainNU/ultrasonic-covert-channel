# Ultrasonic Air-Gap Covert Channel (university course demo)

Three scripts + a benchmark that demonstrate **exfiltrating data between two
air-gapped computers over inaudible near-ultrasonic sound** — and a
**detector** that notices it happening. Everything runs on stock laptops with
speaker + microphone; no extra hardware.

> **Scope & ethics.** This is an educational demonstration for a controlled
> lab environment (your own two machines, your own room). Covert-channel
> research of this kind is a classic information-security topic; the detector
> is included precisely because the defence matters as much as the attack.
> The AES key below is hard-coded and public — **this is not production
> crypto and not a production tool.**

---

## How it works (30-second version)

```
message ──AES-256-GCM──▶ nonce‖tag‖ciphertext ──+CRC-8──▶ frame
frame ──4-bit nibbles──▶ 16 FSK tones (18.5–20.0 kHz, 100 ms each)
         wrapped in START (20.5 kHz) / END (21.0 kHz) marker tones
         ──▶ speaker ◀──(air, inaudible)──▶ microphone ──▶ FFT decoding
```

* Each **nibble** (4 bits) is one pure sine tone: `18500 + 100·nibble` Hz
  (16 tones: 18500…20000 Hz). Every tone is played for `SYMBOL_DURATION`
  (100 ms) followed by a 10 ms silence gap.
* The **START/END markers** sit outside the data range so a data tone can
  never be mistaken for a boundary. The receiver stays silent until START
  appears in several consecutive FFT windows, then locks a **symbol clock**
  (one 110 ms slot per nibble) anchored at the end of the marker, and stops
  at END.
* A **1-byte CRC-8** (poly 0x07) over the payload lets the receiver detect
  corruption *before* attempting AES-GCM decryption.
* Throughput with the defaults: ~70 bits/s (e.g. a 30-byte frame takes ~7.5 s
  including markers). Real published ultrasonic channels are in the same
  order of magnitude — slowness is inherent to the band, not a bug.

The receiver analyses the audio with a **60 ms sliding FFT window stepped
every 20 ms** (window shorter than a tone, heavily overlapped). For each
110 ms slot it only trusts windows fully inside the slot — those are
guaranteed to lie fully inside one tone — takes a majority vote of their
frequency classifications, and snaps the winner to the nearest known tone if
it is within ±45 Hz. Full plain-English commentary is in `dsp.py`,
`receiver.py` and `detector.py`, written to be explainable in a viva.

## Files

| File | Role |
| --- | --- |
| `config.py` | Every shared constant (timing, frequencies, key, thresholds) + CRC-8. Change signal design here only. |
| `dsp.py` | Sliding-window FFT toolbox shared by receiver/detector/benchmark (Hann taper, band peak, rolling live buffer, wav I/O). |
| `sender.py` | Encrypt → frame → tones → play through speaker + save `.wav`. |
| `receiver.py` | Rolling mic buffer → FFT → state machine → CRC → AES decrypt → plaintext. `--input` decodes a `.wav` instead. |
| `detector.py` | Band-energy monitor (18–21.5 kHz): alerts on sustained, tone-like ultrasonic energy; logs events to CSV. |
| `benchmark.py` | Automated send→receive trials at several distances; BER + throughput CSV + two matplotlib plots. |
| `stress_test.py` | 15-case self-test suite (repeated-nibble payloads, empty/long messages, wrong key, noisy channels, detector-independent decode checks). Run: `python3 stress_test.py` — should print 15/15. |
| `demo_wave.wav`, `detections.csv`, `benchmark_results.csv`, `benchmark_ber.png`, `benchmark_throughput.png` | Sample outputs from a reference run (regenerate them yourself with the commands below). |

## Setup

```
pip install numpy scipy sounddevice pycryptodome matplotlib
```

* Linux needs PortAudio for microphone/speaker access: `sudo apt install libportaudio2`.
* Windows/macOS: nothing extra; grant the terminal **microphone permission**.
* Set the system sample rate to 44 100 Hz if your OS lets you choose (most
  devices default to it; 48 kHz also works — Nyquist 24 kHz still covers the
  21 kHz END marker).

## Demo 1 — full chain on ONE machine (no second laptop needed)

```bash
python3 sender.py   --message "Meet at the usual place at 6pm." --no-play --wav demo_wave.wav
python3 receiver.py --input demo_wave.wav            # per-symbol diagnostics + plaintext
python3 detector.py --input demo_wave.wav --csv detections.csv   # one ALERT + CSV event
```

Expected: the receiver prints `symbols decoded 120/120`, `CRC-8 PASS` and the
recovered message; the detector prints one alert event (~13.7 s, band
fraction ≈ 1.0) and appends it to `detections.csv`.

## Demo 2 — two laptops across the (air-gapped) gap

Laptop A (sender):

```bash
python3 sender.py --message "Air gaps are quieter than you think."
```

Laptop B (receiver), started first:

```bash
python3 receiver.py            # listens up to 60 s, Ctrl+C to stop
python3 receiver.py --duration 120   # or longer
```

Either laptop (or a third) can run the guard:

```bash
python3 detector.py                     # live mic, Ctrl+C to stop
python3 detector.py --csv detections.csv
```

Practical tips for the live demo: volume ~80 %, mic a metre or two from the
speaker on the same axis, quiet room, fans/AC off if possible. If laptop mics
roll off early and END markers are missed, lower `END_MARKER_FREQ` to
20 800 Hz in `config.py` (both machines share the file) — many built-in mics
fade above 21 kHz.

## Benchmark

```bash
python3 benchmark.py --mode wav                  # offline, simulated distance
python3 benchmark.py --mode live                 # real speaker→mic loopback:
                                                 # it prompts you to place the
                                                 # mic 0.5/1/2/3 m away
```

Outputs `benchmark_results.csv` (per-trial BER, effective bits/s, CRC and
message verdicts) plus `benchmark_ber.png` (distance vs error rate) and
`benchmark_throughput.png` (distance vs throughput). In `wav` mode "distance"
is a simulated channel: the waveform is attenuated by `gain_db` while a noise
floor of `noise_std` stays put — levels in `config.SIMULATED_DISTANCES` were
swept to give a clean 0 % → ~15 % → 100 % BER progression. BER is measured
over the whole frame (nonce‖tag‖ciphertext‖CRC) in the nibble domain, with a
lost symbol counted as 4 errored bits.

For a two-laptop benchmark, run `benchmark.py --mode live` on the receiver
laptop (it plays and records simultaneously — a valid acoustic loopback), or
run `sender.py` on laptop A while laptop B runs `receiver.py --quiet` and
time/compare manually.

## Tuning cheat-sheet (all in `config.py`)

| Constant | Default | Meaning / when to touch it |
| --- | --- | --- |
| `SYMBOL_DURATION` | 0.100 s | Longer tone → more robust, slower. |
| `SILENCE_GAP` | 0.010 s | Guard between tones; keep < window. |
| `MARKER_DURATION` | 0.200 s | 2× symbol: reliability margin for live mic. |
| `FREQS` (start/spacing) | 18500 + 100·i | 16 tones, 18500–20000 Hz. |
| `START/END_MARKER_FREQ` | 20500 / 21000 | Lower END to ~20 800 if mics struggle. |
| `CONFIDENCE_RATIO` | 6.0 | Peak-vs-median gate; raise if noisy room decodes garbage. |
| `DETECTOR_BAND_FRACTION_THRESHOLD` | 0.10 | Share of energy in 18–21.5 kHz to call "suspicious". |
| `DETECTOR_PEAK_SHARPNESS` | 8.0 | Narrow-peak test: kills broadband false positives (white noise is flat). |
| `DETECTOR_MIN_WINDOWS` | 15 (≈300 ms) | Sustained-duration gate; transient clicks never reach it. |

## Viva notes (the questions you will get)

* **Why a 60 ms window for 100 ms tones?** A window must be shorter than the
  symbol so at least one full window fits inside every tone; windows
  straddling two tones are excluded because their peak is a mix. Frequency
  resolution is set by the window length (a 60 ms Hann mainlobe is ~±33 Hz),
  comfortably finer than the 100 Hz tone spacing.
* **Why Hann-taper before the FFT?** Truncating a sine in a rectangle
  splatters its energy across neighbouring bins (leakage); the Hann taper's
  smooth edges keep each tone a narrow spike ~100 Hz-wide bins apart.
* **Why zero-pad to 8192 points?** Interpolation only — the 2646 real
  samples stay the same, but the peak is read on a finer grid (~5.4 Hz bins).
* **How does the receiver stay self-calibrating?** Confidence is the in-band
  peak divided by the in-band *median*: a tone towers over the floor at any
  volume, silence or broadband noise stays flat, so no absolute dB threshold
  is needed.
* **Why markers instead of just decoding from t=0?** The mic stream starts at
  an arbitrary moment; the marker both wakes the decoder and gives it the
  time reference (symbol clock) — receiver and sender never share a clock.
* **Why CRC-8 when GCM already authenticates?** Different layers: CRC-8
  catches *physical* corruption cheaply and visibly before crypto, and gives
  the benchmark its error signal; GCM's tag is what actually refuses forged
  or wrong-key payloads.
* **What limits range?** Mic/speaker frequency response (most roll off
  20–22 kHz), 1/r² spreading plus ~1 dB/m air absorption near 19 kHz, and
  room reverberation smearing tone boundaries — hence the steep BER cliff at
  a few metres in the benchmark.

## Known limitations (say these out loud in the demo)

* Demo key is hard-coded and shared in `config.py` — fine for the lab, useless
  in reality.
* CRC-8 catches most but not all corruption (1-in-256 slips past); GCM is the
  real integrity check.
* Live mic path is subject to OS audio processing (AGC, echo cancellation,
  sample-rate conversion). Disable "audio enhancements"/echo cancellation for
  best results.
* The detector keys on *this* scheme's band and tone-like signature; a
  different covert channel (different band, spread-spectrum, modulation via
  fan speed or magnetic fields) needs different detectors — defence is a
  cat-and-mouse game, which is the actual lesson of the demo.
