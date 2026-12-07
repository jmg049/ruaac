#!/usr/bin/env python3
"""Writes src/tables/generated.rs: the floating-point tables of the codec.

Run from the repository root: `python3 tools/gen_tables.py`. Uses only the
standard library; every value is computed in double precision and rounded
once to f32.

Tables:
- sine and Kaiser-Bessel-derived window halves (ISO/IEC 14496-3 4.6.11.3.2),
  long (N = 2048, alpha 4) and short (N = 256, alpha 6);
- |q|^(4/3) for q in 0..=8191 (the inverse quantiser);
- the DCT-IV pre- and post-rotation factors for N = 2048 and N = 256;
- the twiddle factors of every stage of the radix-2 FFT, up to 512 points.
"""

import math
import struct


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def lit(x):
    v = f32(x)
    if v == 0.0:
        return "0.0"
    s = repr(v)
    # repr of the f32 value as a double has more digits than needed; find the
    # shortest decimal that round-trips through f32.
    for digits in range(6, 18):
        t = "%.*g" % (digits, v)
        if f32(float(t)) == v:
            s = t
            break
    if "e" not in s and "." not in s:
        s += ".0"
    return s


def bessel_i0(x):
    total = 1.0
    term = 1.0
    k = 1
    while True:
        term *= (x / (2.0 * k)) ** 2
        total += term
        if term < total * 1e-20:
            break
        k += 1
    return total


def kbd_half(n, alpha):
    """Rising half (n/2 values) of the KBD window of length n."""
    half = n // 2
    w = [bessel_i0(math.pi * alpha * math.sqrt(1.0 - ((j - n / 4.0) / (n / 4.0)) ** 2)) for j in range(half + 1)]
    total = sum(w)
    out = []
    acc = 0.0
    for j in range(half):
        acc += w[j]
        out.append(math.sqrt(acc / total))
    return out


def sine_half(n):
    return [math.sin(math.pi / n * (j + 0.5)) for j in range(n // 2)]


def emit(name, values, per_line=6):
    lines = ["pub(crate) static %s: [f32; %d] = [" % (name, len(values))]
    for i in range(0, len(values), per_line):
        lines.append("    " + ", ".join(lit(v) for v in values[i : i + per_line]) + ",")
    lines.append("];")
    return "\n".join(lines)


def main():
    parts = [
        "//! Floating-point tables, written by `tools/gen_tables.py`. Do not edit by hand.",
        "",
        "#![allow(clippy::unreadable_literal, clippy::excessive_precision)]",
        "",
    ]
    parts.append("/// Rising half of the long sine window, `sin(pi / 2048 * (n + 0.5))`.")
    parts.append(emit("SINE_LONG", sine_half(2048)))
    parts.append("/// Rising half of the short sine window, `sin(pi / 256 * (n + 0.5))`.")
    parts.append(emit("SINE_SHORT", sine_half(256)))
    parts.append("/// Rising half of the long Kaiser-Bessel-derived window (alpha 4).")
    parts.append(emit("KBD_LONG", kbd_half(2048, 4.0)))
    parts.append("/// Rising half of the short Kaiser-Bessel-derived window (alpha 6).")
    parts.append(emit("KBD_SHORT", kbd_half(256, 6.0)))
    parts.append("/// `q^(4/3)` for `q` in `0..=8191`.")
    parts.append(emit("POW43", [q ** (4.0 / 3.0) for q in range(8192)]))

    # Rotation factors exp(-i*pi*(k + 1/4)/m) for the DCT-IV of size m = N/2,
    # stored as interleaved (cos, -sin) pairs for k in 0..m/2.
    for name, n in (("ROT_LONG", 2048), ("ROT_SHORT", 256)):
        m = n // 2
        vals = []
        for k in range(m // 2):
            a = math.pi * (k + 0.25) / m
            vals.append(math.cos(a))
            vals.append(-math.sin(a))
        parts.append(
            "/// DCT-IV rotation factors for N = %d: `exp(-i*pi*(k + 1/4)/%d)` as (re, im) pairs, k in 0..%d."
            % (n, m, m // 2)
        )
        parts.append(emit(name, vals))

    # Post-rotation factors exp(-i*pi*k/m) of the same DCT-IV.
    for name, n in (("POST_LONG", 2048), ("POST_SHORT", 256)):
        m = n // 2
        vals = []
        for k in range(m // 2):
            a = math.pi * k / m
            vals.append(math.cos(a))
            vals.append(-math.sin(a))
        parts.append(
            "/// DCT-IV post-rotation factors for N = %d: `exp(-i*pi*k/%d)` as (re, im) pairs, k in 0..%d."
            % (n, m, m // 2)
        )
        parts.append(emit(name, vals))

    # FFT stage twiddles: the butterflies of a stage of half-size h use exp(-2*pi*i*j/(2h)) for
    # j in 0..h, stored contiguously at offset h - 1 (h = 1, 2, 4, ..., 256), real and imaginary
    # parts in separate arrays.
    re, im = [], []
    h = 1
    while h <= 256:
        for j in range(h):
            a = math.pi * j / h
            re.append(math.cos(a))
            im.append(-math.sin(a))
        h *= 2
    parts.append("/// FFT stage twiddles, real parts: stage of half-size `h` at offset `h - 1`.")
    parts.append(emit("TW_RE", re))
    parts.append("/// FFT stage twiddles, imaginary parts.")
    parts.append(emit("TW_IM", im))

    # TNS coefficient dequantisation (4.6.9.3): sin(c / iqfac), iqfac depending on the sign of c,
    # for c in -2^(res-1) .. 2^(res-1)-1, stored from the most negative value up.
    for name, res in (("TNS_COEF_RES3", 3), ("TNS_COEF_RES4", 4)):
        iqfac = ((1 << (res - 1)) - 0.5) / (math.pi / 2.0)
        iqfac_m = ((1 << (res - 1)) + 0.5) / (math.pi / 2.0)
        vals = []
        for c in range(-(1 << (res - 1)), 1 << (res - 1)):
            vals.append(math.sin(c / (iqfac if c >= 0 else iqfac_m)))
        parts.append(
            "/// TNS reflection coefficients for %d-bit resolution, index `c + %d` for c in %d..=%d."
            % (res, 1 << (res - 1), -(1 << (res - 1)), (1 << (res - 1)) - 1)
        )
        parts.append(emit(name, vals))

    with open("src/tables/generated.rs", "w") as f:
        f.write("\n".join(parts) + "\n")


if __name__ == "__main__":
    main()
