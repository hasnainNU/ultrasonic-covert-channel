"""
benchmark.py — measures how the ultrasonic channel degrades with distance.

For every (distance, trial) it:
  1. encodes a message -> frame bytes (same code path as sender.py),
  2. puts the waveform through a "channel",
  3. decodes it with the exact same Decoder as receiver.py,
  4. records bit error rate and throughput to CSV,
then plots distance-vs-BER and distance-vs-throughput with matplotlib.

Two channel modes:

  --mode wav (default, fully offline, no audio hardware needed)
      A .wav file has no physical distance, so we STAND IN for distance with
      acoustic-style degradation: attenuate the waveform by gain_db and add
      Gaussian noise of standard deviation noise_std. Levels per distance are
      in config.SIMULATED_DISTANCES and were tuned to give a clean
      0% -> high BER progression; edit them freely.
      (This also exercises the identical decode pipeline as live audio, so a
      passing wav benchmark proves the DSP, not the acoustics.)

  --mode live
      Plays the waveform through the speaker and records the microphone AT
      THE SAME TIME (sounddevice.playrec). Physically place the microphone
      the chosen distance from the speaker; the script pauses before each
      distance so you can reposition. On one machine this is a valid
      acoustic loopback test; for two-laptop runs see README.md.

Bit error rate definition (spec: "compare sent bytes vs received bytes"):
we compare SENT frame nibbles against RECEIVED frame nibbles, counting a
lost symbol as 4 errored bits — so BER is measured over the full frame
(nonce + tag + ciphertext + CRC-8), the physical-layer truth, before any
crypto verdict.

EDUCATIONAL DEMO ONLY.
"""

import argparse
import csv
import sys

import numpy as np

try:
    import sounddevice as sd
except ImportError:
    sd = None

import config
import sender
import receiver


# ---------------------------------------------------------------------------
# Channel models
# ---------------------------------------------------------------------------
def channel_simulated(wave: np.ndarray, gain_db: float, noise_std: float,
                      rng: np.random.Generator) -> np.ndarray:
    """Stand-in for distance: attenuate + additive white Gaussian noise."""
    received = wave * (10.0 ** (gain_db / 20.0))
    received = received + rng.normal(0.0, noise_std, len(received))
    return np.clip(received, -1.0, 1.0)     # "sound card" clips at full scale


def channel_live(wave: np.ndarray) -> np.ndarray:
    """Real acoustic channel: play through the default speaker while
    recording the default microphone (one blocking playrec call)."""
    if sd is None:
        raise RuntimeError("sounddevice is not installed — use --mode wav.")
    try:
        rec = sd.playrec(wave, samplerate=config.SAMPLE_RATE, channels=1)
        sd.wait()                            # block until playback finished
    except Exception as e:
        raise RuntimeError(f"could not open speaker/microphone ({e}) — check "
                           f"audio devices, or use --mode wav.")
    return rec[:, 0].astype(np.float64) / 32768.0


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
def nibble_errors(sent_nibbles, recv_nibbles):
    """(errored_bits, total_bits) comparing sent vs received nibble streams.

    A lost symbol (None) counts as 4 errored bits; a decoded-but-wrong
    nibble counts however many of its 4 bits flipped (Hamming distance).
    """
    total = 4 * len(sent_nibbles)
    errors = 0
    for k, sent in enumerate(sent_nibbles):
        got = recv_nibbles[k] if k < len(recv_nibbles) else None
        if got is None:
            errors += 4                      # symbol lost entirely
        elif got != sent:
            errors += bin(sent ^ got).count("1")   # bit flips within the nibble
    return errors, total


def run_trial(message: str, wave: np.ndarray, frame: bytes,
              get_samples, quiet: bool = True):
    """One send -> receive -> score cycle. `get_samples(wave)` is either the
    simulated or the live channel. Returns a results dict."""
    samples = get_samples(wave)
    res = receiver.decode_samples(samples, quiet=quiet)

    sent_nibs = sender.frame_to_nibbles(frame)
    errors, total = nibble_errors(sent_nibs, res.nibbles)
    ber = errors / total if total else 0.0

    t_tx = sender.transmission_seconds(len(frame))
    raw_bps = total / t_tx                       # symbols are 4-bit nibbles
    good_bits = total - errors
    eff_bps = good_bits / t_tx

    return {
        "crc_ok": res.crc_ok,
        "saw_end": res.saw_end,
        "plaintext_ok": res.plaintext == message,
        "symbols_lost": sum(1 for n in res.nibbles if n is None),
        "ber": ber,
        "raw_bps": raw_bps,
        "eff_bps": eff_bps,
    }


# ---------------------------------------------------------------------------
# Modes
# ---------------------------------------------------------------------------
def benchmark_wav(message: str, trials: int) -> list:
    rng = np.random.default_rng(1234)            # reproducible noise
    frame = sender.encode_message(message, sender.parse_key(None))
    wave, _ = sender.build_waveform(frame)
    rows = []
    for dist, gain_db, noise_std in config.SIMULATED_DISTANCES:
        for trial in range(1, trials + 1):
            r = run_trial(message, wave, frame,
                          lambda w: channel_simulated(w, gain_db, noise_std, rng))
            r.update({"mode": "wav", "distance_m": dist,
                      "gain_db": gain_db, "noise_std": noise_std, "trial": trial})
            rows.append(r)
            print(f"[wav] {dist:>4.1f} m (gain {gain_db:+5.1f} dB, noise "
                  f"{noise_std:.3f}) trial {trial}/{trials}: "
                  f"BER {r['ber']:6.3f}  eff {r['eff_bps']:5.1f} bits/s  "
                  f"CRC {'PASS' if r['crc_ok'] else 'FAIL'}  "
                  f"msg {'OK' if r['plaintext_ok'] else 'NOT recovered'}")
    return rows


def benchmark_live(message: str, trials: int) -> list:
    frame = sender.encode_message(message, sender.parse_key(None))
    wave, _ = sender.build_waveform(frame)
    print(f"Live mode: the script plays through the default speaker and "
          f"records the default microphone at the same time.\n"
          f"Place the microphone the stated distance from the speaker "
          f"(same axis, quiet room, volume ~80%).")
    rows = []
    for dist in config.LIVE_DISTANCES:
        input(f"\n>>> Set mic/speaker {dist:.1f} m apart, then press Enter ...")
        for trial in range(1, trials + 1):
            print(f"[live] {dist:.1f} m trial {trial}/{trials}: transmitting ...")
            r = run_trial(message, wave, frame, channel_live)
            r.update({"mode": "live", "distance_m": dist,
                      "gain_db": 0.0, "noise_std": 0.0, "trial": trial})
            rows.append(r)
            print(f"[live] {dist:>4.1f} m trial {trial}/{trials}: "
                  f"BER {r['ber']:6.3f}  eff {r['eff_bps']:5.1f} bits/s  "
                  f"CRC {'PASS' if r['crc_ok'] else 'FAIL'}  "
                  f"msg {'OK' if r['plaintext_ok'] else 'NOT recovered'}")
    return rows


# ---------------------------------------------------------------------------
# Output: CSV + plots
# ---------------------------------------------------------------------------
CSV_COLUMNS = ["mode", "distance_m", "gain_db", "noise_std", "trial",
               "ber", "eff_bps", "raw_bps", "crc_ok", "plaintext_ok",
               "saw_end", "symbols_lost"]


def write_csv(rows, csv_path: str) -> None:
    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in CSV_COLUMNS})


def make_plots(rows, ber_png: str, tput_png: str) -> None:
    import matplotlib
    matplotlib.use("Agg")                        # no display needed
    import matplotlib.pyplot as plt

    # Mean per distance (over trials) for clean curves.
    by_d = {}
    for r in rows:
        by_d.setdefault(r["distance_m"], []).append(r)
    dists = sorted(by_d)
    mean_ber = [np.mean([r["ber"] for r in by_d[d]]) for d in dists]
    mean_eff = [np.mean([r["eff_bps"] for r in by_d[d]]) for d in dists]

    fig, ax = plt.subplots(figsize=(6.4, 4.2), constrained_layout=True)
    ax.plot(dists, mean_ber, "o-", color="#c0392b")
    for d, b in zip(dists, mean_ber):            # annotate every point
        ax.annotate(f"{b:.3f}", (d, b), textcoords="offset points",
                    xytext=(0, 7), ha="center", fontsize=9)
    ax.set_xlabel("distance (m)")
    ax.set_ylabel("bit error rate (frame bits)")
    ax.set_title("Ultrasonic covert channel: BER vs distance\n"
                 "(mean over trials; " + rows[0]["mode"] + " channel)")
    ax.set_ylim(-0.02, 1.02)
    ax.grid(True, alpha=0.3)
    fig.savefig(ber_png, dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 4.2), constrained_layout=True)
    ax.plot(dists, mean_eff, "s-", color="#2471a3", label="effective bits/s")
    ax.plot(dists, [np.mean([r["raw_bps"] for r in by_d[d]]) for d in dists],
            "--", color="gray", label="raw bits/s (no errors)")
    for d, t in zip(dists, mean_eff):
        ax.annotate(f"{t:.1f}", (d, t), textcoords="offset points",
                    xytext=(0, 7), ha="center", fontsize=9)
    ax.set_xlabel("distance (m)")
    ax.set_ylabel("bits per second")
    ax.set_title("Ultrasonic covert channel: throughput vs distance\n"
                 "(mean over trials; " + rows[0]["mode"] + " channel)")
    ax.set_ylim(bottom=0)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right")
    fig.savefig(tput_png, dpi=150)
    plt.close(fig)
    print(f"plots written: {ber_png}, {tput_png}")


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Ultrasonic covert-channel BENCHMARK (educational demo): "
                    "runs sender->receiver trials at several distances, logs "
                    "bit error rate and throughput to CSV and plots "
                    "distance-vs-BER and distance-vs-throughput.")
    ap.add_argument("--mode", choices=("wav", "live"), default="wav",
                    help="wav = offline simulated channel (default, no audio "
                         "hardware needed); live = real speaker->mic "
                         "playrec loopback (you position the devices)")
    ap.add_argument("--message", "-m",
                    default="Benchmark payload: the quick brown fox jumps "
                            "over the lazy dog 0123456789.",
                    help="message to transmit in every trial")
    ap.add_argument("--trials", type=int, default=config.BENCHMARK_TRIALS,
                    help=f"trials per distance (default: {config.BENCHMARK_TRIALS})")
    ap.add_argument("--csv", default="benchmark_results.csv", metavar="PATH",
                    help="results CSV (default: benchmark_results.csv)")
    ap.add_argument("--ber-plot", default="benchmark_ber.png", metavar="PATH",
                    help="output plot for BER vs distance")
    ap.add_argument("--throughput-plot", default="benchmark_throughput.png",
                    metavar="PATH", help="output plot for throughput vs distance")
    args = ap.parse_args()

    print(f"Benchmarking ({args.mode} channel), {args.trials} trial(s) per "
          f"distance, message = {args.message!r}")
    if args.mode == "wav":
        rows = benchmark_wav(args.message, args.trials)
    else:
        try:
            rows = benchmark_live(args.message, args.trials)
        except RuntimeError as e:
            print(f"ERROR: {e}", file=sys.stderr)
            return 1

    write_csv(rows, args.csv)
    make_plots(rows, args.ber_plot, args.throughput_plot)
    print(f"results CSV   : {args.csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
