//! Stands in for [`sbr`](super::sbr) without the `he-aac` feature: no decoder has SBR.

use alloc::vec::Vec;

use crate::bits::BitReader;
use crate::config::{AudioSpecificConfig, Layout};

pub(super) const SEEK_PREROLL: usize = super::SEEK_PREROLL_FRAMES;

/// SBR of a decoder, which cannot exist.
pub(super) enum Sbr {}

impl Sbr {
    pub(super) fn new(_: &AudioSpecificConfig) -> Option<Self> {
        None
    }

    pub(super) fn adopt(&mut self, _: &Layout) {
        match *self {}
    }

    pub(super) fn is_stereo(&self) -> bool {
        match *self {}
    }

    pub(super) fn reset(&mut self) {
        match *self {}
    }

    pub(super) fn begin(&mut self, _: usize) -> Vec<f32> {
        match *self {}
    }

    pub(super) fn end(&mut self, _: Vec<f32>) {
        match *self {}
    }

    pub(super) fn read(&mut self, _: &mut BitReader<'_>, _: usize, _: bool, _: bool, _: usize) {
        match *self {}
    }

    pub(super) fn run(&mut self, _: &mut [f32]) {
        match *self {}
    }
}
