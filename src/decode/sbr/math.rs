//! Float functions for SBR that need neither `std` nor `libm`.

/// Square root of a value that is not negative.
#[cfg(feature = "std")]
#[inline(always)]
pub(super) fn sqrt(x: f32) -> f32 {
    x.sqrt()
}

/// Square root of a value that is not negative.
#[cfg(not(feature = "std"))]
#[inline(always)]
pub(super) fn sqrt(x: f32) -> f32 {
    sqrt_soft(x)
}

/// Square root by Newton's method in double precision, from a guess that halves the exponent.
#[cfg(any(test, not(feature = "std")))]
fn sqrt_soft(x: f32) -> f32 {
    if x <= 0.0 {
        return 0.0;
    }
    let x = f64::from(x);
    let mut y = f64::from_bits((x.to_bits() >> 1) + (1023 << 51));
    for _ in 0..4 {
        y = 0.5 * (y + x / y);
    }
    y as f32
}

/// `2^(n / 2)` for `n` in `-252..=254`.
#[inline(always)]
pub(super) fn exp2_half(n: i32) -> f32 {
    let whole = f32::from_bits((((n >> 1) + 127).clamp(1, 254) as u32) << 23);
    if n & 1 == 0 {
        whole
    } else {
        whole * core::f32::consts::SQRT_2
    }
}

/// Base-2 logarithm of a positive, finite value.
pub(super) fn log2(x: f64) -> f64 {
    let bits = x.to_bits();
    let exponent = ((bits >> 52) & 0x7FF) as i32 - 1023;
    let m = f64::from_bits((bits & ((1 << 52) - 1)) | (1023 << 52));
    // ln(m) = 2 atanh((m - 1) / (m + 1)), with the argument at most 1/3.
    let z = (m - 1.0) / (m + 1.0);
    let z2 = z * z;
    let (mut term, mut sum, mut k) = (z, 0.0, 1.0);
    while k < 40.0 {
        sum += term / k;
        term *= z2;
        k += 2.0;
    }
    f64::from(exponent) + 2.0 * sum / core::f64::consts::LN_2
}

/// `2^x` for `x` in `-1000.0..1000.0`.
pub(super) fn exp2(x: f64) -> f64 {
    let whole = round(x);
    let y = (x - f64::from(whole)) * core::f64::consts::LN_2;
    let (mut term, mut sum, mut k) = (1.0, 1.0, 1.0);
    while k < 20.0 {
        term *= y / k;
        sum += term;
        k += 1.0;
    }
    sum * f64::from_bits(((whole + 1023) as u64) << 52)
}

/// The nearest integer, halves away from zero.
pub(super) fn round(x: f64) -> i32 {
    (x + if x < 0.0 { -0.5 } else { 0.5 }) as i32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn functions_match_std() {
        for i in 1..5000 {
            let x = f64::from(i) * 0.037;
            assert!((log2(x) - x.log2()).abs() < 1e-13, "{x}");
            assert!((exp2(x - 90.0) / (x - 90.0).exp2() - 1.0).abs() < 1e-13, "{x}");
        }
        for x in [0.0f32, 1e-38, 1e-20, 0.3, 1.0, 2.0, 12345.6, 1e20, 3e38] {
            assert!((sqrt_soft(x) - x.sqrt()).abs() <= x.sqrt() * 1.2e-7, "{x}");
        }
        for n in -200..200 {
            let want = (f64::from(n) / 2.0).exp2();
            assert!((f64::from(exp2_half(n)) / want - 1.0).abs() < 2e-7, "{n}");
        }
        assert_eq!([round(2.5), round(-2.5), round(2.4), round(0.0)], [3, -3, 2, 0]);
    }
}
