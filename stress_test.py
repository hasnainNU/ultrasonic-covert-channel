"""Stress tests for the ultrasonic covert-channel project (run from anywhere;
project dir passed as argv[1], default = the download location).

Covers: repeated-nibble payloads (slot-locking stress), empty message,
long message, high-bit nibbles, wrong-key behaviour, and noisy-channel
robustness at several SNRs. Prints PASS/FAIL per case.
"""
import argparse, os, sys
import numpy as np

_ap = argparse.ArgumentParser(
    description="15-case self-test suite for the ultrasonic covert-channel "
                "project: repeated-nibble payloads, empty/long messages, "
                "wrong-key rejection, noisy channels, silence handling and "
                "the CRC-8 reference value. Exits 0 only if all pass.")
_ap.add_argument("--project-dir", default=None, metavar="DIR",
                 help="path to the project folder (default: the folder this "
                      "script lives in)")
_args = _ap.parse_args()

PROJ = _args.project_dir or os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJ)
os.chdir(PROJ)

import sender, receiver, config, dsp
from Crypto.Random import get_random_bytes

results = []

def check(name, cond, extra=""):
    results.append((name, cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {extra}")

def roundtrip(message: str, key=None, rx_key=None, noise_std=0.0, seed=7):
    """Encode -> (optionally add noise) -> decode -> DecodeResult."""
    key = key or sender.parse_key(None)
    frame = sender.encode_message(message, key)
    wave, _ = sender.build_waveform(frame)
    if noise_std:
        rng = np.random.default_rng(seed)
        wave = np.clip(wave + rng.normal(0, noise_std, len(wave)), -1, 1)
    return receiver.decode_samples(wave, key=rx_key, quiet=True), frame

# 1. plain message
r, f = roundtrip("Meet at the usual place at 6pm.")
check("plain message", r.plaintext == "Meet at the usual place at 6pm."
      and r.crc_ok and r.saw_end)

# 2. repeated nibbles: 0x00 bytes -> nibble 0 four times in a row per byte;
#    also 0xff -> nibble 15 repeated, and 0x11 -> same nibble twice per byte.
for payload_desc, msg in [("all 0x00 bytes", "\x00" * 8),
                          ("all 0xff bytes", "\xff" * 8),
                          ("0x11 pattern", "\x11" * 8)]:
    r, f = roundtrip(msg)
    check(f"repeated-nibble payload ({payload_desc})",
          r.plaintext == msg and r.crc_ok,
          f"({len(f)}-byte frame)")

# 3. empty message (frame = nonce+tag+crc only, 29 bytes)
r, f = roundtrip("")
check("empty message", r.plaintext == "" and r.crc_ok)

# 4. long message (200 chars -> 244-byte frame -> 488 symbols)
long_msg = ("The near-ultrasonic band is quiet because almost nothing in a "
            "normal office emits there, and adult hearing fades above "
            "roughly 17 kHz — a blind spot we deliberately exploit here. ") * 2
r, f = roundtrip(long_msg)
check(f"long message ({len(f)} bytes, {2*len(f)} symbols)",
      r.plaintext == long_msg and r.crc_ok and r.saw_end)

# 5. every nibble value exercised (bytes 0x00..0xff)
r, f = roundtrip(bytes(range(256)).decode("latin-1"))
check("all 256 byte values", r.plaintext == bytes(range(256)).decode("latin-1")
      and r.crc_ok)

# 6. custom key roundtrip (both sides same non-default key)
custom = get_random_bytes(32).hex()
r, _ = roundtrip("custom key test", key=bytes.fromhex(custom),
                 rx_key=bytes.fromhex(custom))
check("custom AES key roundtrip", r.plaintext == "custom key test" and r.crc_ok)

# 7. wrong key on receiver -> no plaintext, auth failure reported
r, _ = roundtrip("wrong key test", rx_key=get_random_bytes(32))
check("wrong key rejected", r.plaintext is None and r.crc_ok and r.started)

# 8. noisy channel: decode must survive these SNRs, CRC catches failures
for sigma, expect_ok in [(0.002, True), (0.010, True), (0.030, True),
                         (0.080, False)]:
    r, f = roundtrip("noise robustness probe", noise_std=sigma)
    if expect_ok:
        check(f"noise sigma={sigma:.3f} decodes cleanly",
              r.plaintext == "noise robustness probe" and r.crc_ok)
    else:
        # heavy noise: anything goes EXCEPT a false 'successful' decrypt
        check(f"noise sigma={sigma:.3f} never yields false plaintext",
              r.plaintext in (None, "noise robustness probe"),
              f"(crc_ok={r.crc_ok}, msg_ok={r.plaintext is not None})")

# 9. silent input must decode nothing (no START marker in room silence)
res = receiver.decode_samples(np.zeros(config.SAMPLE_RATE * 5), quiet=True)
check("silence produces no decode", not res.started and not res.nibbles)

# 10. CRC-8 reference value
check("CRC-8 check value 0xF4", config.crc8(b"123456789") == 0xF4)

failed = [n for n, ok in results if not ok]
print(f"\n{len(results) - len(failed)}/{len(results)} tests passed"
      + (f"; FAILED: {failed}" if failed else ""))
sys.exit(1 if failed else 0)
