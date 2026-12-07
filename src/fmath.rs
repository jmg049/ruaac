//! Float functions the encoder needs, from `std` or, without it, from `libm`.

#![allow(dead_code)]

#[cfg(feature = "std")]
mod imp {
    pub(crate) fn sqrtf(x: f32) -> f32 {
        x.sqrt()
    }
    pub(crate) fn log2f(x: f32) -> f32 {
        x.log2()
    }
    pub(crate) fn exp2f(x: f32) -> f32 {
        x.exp2()
    }
    pub(crate) fn ceilf(x: f32) -> f32 {
        x.ceil()
    }
    pub(crate) fn powf(x: f32, y: f32) -> f32 {
        x.powf(y)
    }
    pub(crate) fn pow(x: f64, y: f64) -> f64 {
        x.powf(y)
    }
    pub(crate) fn atan(x: f64) -> f64 {
        x.atan()
    }
    pub(crate) fn log10(x: f64) -> f64 {
        x.log10()
    }
    pub(crate) fn exp(x: f64) -> f64 {
        x.exp()
    }
    pub(crate) fn sin(x: f64) -> f64 {
        x.sin()
    }
    pub(crate) fn asin(x: f64) -> f64 {
        x.asin()
    }
}

#[cfg(all(not(feature = "std"), feature = "libm"))]
mod imp {
    pub(crate) fn sqrtf(x: f32) -> f32 {
        libm::sqrtf(x)
    }
    pub(crate) fn log2f(x: f32) -> f32 {
        libm::log2f(x)
    }
    pub(crate) fn exp2f(x: f32) -> f32 {
        libm::exp2f(x)
    }
    pub(crate) fn ceilf(x: f32) -> f32 {
        libm::ceilf(x)
    }
    pub(crate) fn powf(x: f32, y: f32) -> f32 {
        libm::powf(x, y)
    }
    pub(crate) fn pow(x: f64, y: f64) -> f64 {
        libm::pow(x, y)
    }
    pub(crate) fn atan(x: f64) -> f64 {
        libm::atan(x)
    }
    pub(crate) fn log10(x: f64) -> f64 {
        libm::log10(x)
    }
    pub(crate) fn exp(x: f64) -> f64 {
        libm::exp(x)
    }
    pub(crate) fn sin(x: f64) -> f64 {
        libm::sin(x)
    }
    pub(crate) fn asin(x: f64) -> f64 {
        libm::asin(x)
    }
}

pub(crate) use imp::*;
