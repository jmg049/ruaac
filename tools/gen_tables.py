#!/usr/bin/env python3
"""Writes src/tables/generated.rs and src/tables/sbr_generated.rs: the floating-point tables of the codec.

Run from the repository root: `python3 tools/gen_tables.py`. Uses only the
standard library; every value is computed in double precision and rounded
once to f32.

Tables:
- sine and Kaiser-Bessel-derived window halves (ISO/IEC 14496-3 4.6.11.3.2),
  long (N = 2048, alpha 4) and short (N = 256, alpha 6);
- |q|^(4/3) for q in 0..=8191 (the inverse quantiser);
- the DCT-IV pre- and post-rotation factors for N = 2048 and N = 256;
- the twiddle factors of every stage of the radix-2 FFT, up to 512 points;
- for SBR and parametric stereo: the rotations of the QMF banks, the mixing matrices, the hybrid
  filters and the decorrelator's phases.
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


def emit_complex(parts, name, doc, values):
    parts.append("/// %s" % doc)
    parts.append(emit(name + "_RE", [v.real for v in values]))
    parts.append("/// Imaginary parts of the same.")
    parts.append(emit(name + "_IM", [v.imag for v in values]))


def mixing(iid_db, icc):
    """The four mixing factors of 8.6.4.6.2 for one intensity difference and coherence: both types."""
    c = 10.0 ** (iid_db / 20.0)
    c1 = math.sqrt(2.0 / (1.0 + c * c))
    c2 = c * c1
    alpha = 0.5 * math.acos(icc)
    beta = alpha * (c1 - c2) / math.sqrt(2.0)
    a = [
        c2 * math.cos(beta + alpha),
        c1 * math.cos(beta - alpha),
        c2 * math.sin(beta + alpha),
        c1 * math.sin(beta - alpha),
    ]
    rho = max(icc, 0.05)
    alpha = 0.5 * math.atan2(2.0 * c * rho, c * c - 1.0)
    mu = c + 1.0 / c
    mu = math.sqrt(1.0 + (4.0 * rho * rho - 4.0) / (mu * mu))
    gamma = math.atan(math.sqrt((1.0 - mu) / (1.0 + mu)))
    if alpha < 0.0:
        alpha += math.pi / 2.0
    r2 = math.sqrt(2.0)
    b = [
        r2 * math.cos(alpha) * math.cos(gamma),
        r2 * math.sin(alpha) * math.cos(gamma),
        -r2 * math.sin(alpha) * math.sin(gamma),
        r2 * math.cos(alpha) * math.sin(gamma),
    ]
    return a, b


def sbr_tables():
    parts = [
        "//! Floating-point tables of SBR and parametric stereo, written by `tools/gen_tables.py`. Do not",
        "//! edit by hand.",
        "",
        "#![allow(clippy::unreadable_literal, clippy::excessive_precision)]",
        "",
    ]
    cis = lambda a: complex(math.cos(a), math.sin(a))
    pi = math.pi
    emit_complex(parts, "FFT_TW", "`exp(2*pi*i*j/64)`.", [cis(2 * pi * j / 64) for j in range(64)])
    emit_complex(parts, "ROT64", "`exp(i*pi*n/64)`.", [cis(pi * n / 64) for n in range(32)])
    emit_complex(parts, "ROT128", "`exp(i*pi*n/128)`.", [cis(pi * n / 128) for n in range(64)])
    emit_complex(
        parts,
        "ANALYSIS_POST",
        "`2 * 32768 * exp(-i*pi*(k + 1/2)/128)`: SBR works on samples in 16-bit PCM range.",
        [65536.0 * cis(-pi * (k + 0.5) / 128) for k in range(32)],
    )
    scale = 1.0 / 64.0 / 32768.0
    emit_complex(
        parts,
        "SYNTHESIS_PRE",
        "`exp(-255*i*pi*(2k + 1)/256) / 64 / 32768`.",
        [scale * cis(-255 * pi * (2 * k + 1) / 256) for k in range(64)],
    )
    coarse = [2, 4, 7, 10, 14, 18, 25]
    fine = [2, 4, 6, 8, 10, 13, 16, 19, 22, 25, 30, 35, 40, 45, 50]
    steps = []
    for t in (coarse, fine):
        steps += [-x for x in reversed(t)] + [0] + t
    icc = [1.0, 0.937, 0.84118, 0.60092, 0.36764, 0.0, -0.589, -1.0]
    for i, name in enumerate(("MIX_A", "MIX_B")):
        parts.append(
            "/// Mixing factors h11, h12, h21, h22 (type %s) for 8 coherences of each of 15 coarse, then 31" % "AB"[i]
        )
        parts.append("/// fine, intensity differences.")
        parts.append(emit(name, [v for s in steps for r in icc for v in mixing(s, r)[i]], 8))
    g = [0.00746082949812, 0.02270420949825, 0.04546865930473, 0.07266113929591, 0.09885108575264, 0.11793710567217]
    g = g + [0.125] + g[::-1]
    emit_complex(
        parts,
        "HYBRID8",
        "The eight-band hybrid filters, 13 taps each, for samples in time order.",
        [g[j] * cis(2 * pi / 8 * (q + 0.5) * (6 - j)) for q in range(8) for j in range(13)],
    )
    centre = [f / 8 for f in (-3, -1, 1, 3, 5, 7, 10, 14, 18, 22)] + [k - 6.5 for k in range(10, 30)]
    emit_complex(
        parts,
        "PHASE",
        "The decorrelator's fractional delay of each allpass band.",
        [cis(-pi * 0.39 * f) for f in centre],
    )
    emit_complex(
        parts,
        "LINK_PHASE",
        "The fractional delay of each of the three allpass links, band by band.",
        [cis(-pi * q * f) for f in centre for q in (0.43, 0.75, 0.347)],
    )
    with open("src/tables/sbr_generated.rs", "w") as f:
        f.write("\n".join(parts) + "\n")


def main():
    sbr_tables()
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

    # DCT-IV rotation factors for size m = N/2, k in 0..m/2, real and imaginary parts in separate
    # arrays: pre-rotation exp(-i*pi*(k + 1/4)/m), post-rotation exp(-i*pi*k/m).
    for tag, n in (("LONG", 2048), ("SHORT", 256)):
        m = n // 2
        for kind, off in (("ROT", 0.25), ("POST", 0.0)):
            re = [math.cos(math.pi * (k + off) / m) for k in range(m // 2)]
            im = [-math.sin(math.pi * (k + off) / m) for k in range(m // 2)]
            what = "exp(-i*pi*(k + 1/4)/%d)" % m if off else "exp(-i*pi*k/%d)" % m
            parts.append("/// DCT-IV %s-rotation for N = %d, real part of `%s`." % (kind.lower(), n, what))
            parts.append(emit("%s_%s_RE" % (kind, tag), re))
            parts.append("/// Imaginary part of the same.")
            parts.append(emit("%s_%s_IM" % (kind, tag), im))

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
