//! Encodes raw interleaved `f32` little-endian PCM to an ADTS (`.aac`) file and reports the speed
//! and the gapless numbers.
//!
//! ```sh
//! ffmpeg -i input.wav -f f32le input.f32
//! cargo run --release --example encode_adts -- input.f32 48000 2 128000 output.aac
//! ```
//!
//! The bit rate argument may also be `q1` to `q10` for constant quality. The ADTS framing is
//! written here, in the example: the crate itself produces raw access units.

use std::io::Write;
use std::time::Instant;

use ruaac::{AacEncoder, EncoderOptions};

type BoxError = Box<dyn std::error::Error>;

fn main() -> Result<(), BoxError> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [input, rate, channels, bitrate, output] = args.as_slice() else {
        return Err("usage: encode_adts input.f32 sample_rate channels bitrate|qN output.aac".into());
    };
    let rate: u32 = rate.parse()?;
    let channels: usize = channels.parse()?;
    let options = EncoderOptions::new(rate, channels);
    let options = match bitrate.strip_prefix('q') {
        Some(q) => options.quality(q.parse()?),
        None => options.bitrate(bitrate.parse()?),
    };
    let bytes = std::fs::read(input)?;
    let samples: Vec<f32> = bytes
        .chunks_exact(4)
        .filter_map(|b| b.try_into().ok().map(f32::from_le_bytes))
        .collect();
    let frames = samples.len() / channels;

    let mut encoder = AacEncoder::new(&options)?;
    let config = encoder.config().clone();
    let index = u64::from(config.sampling_frequency_index().ok_or("rate without an index")?);
    let chan = u64::from(config.channel_configuration());
    let mut file = std::io::BufWriter::new(std::fs::File::create(output)?);
    let mut write_adts = |au: &[u8]| -> std::io::Result<()> {
        let len = au.len() as u64 + 7;
        let header: u64 =
            (0xFFF << 44) | (1 << 40) | (1 << 38) | (index << 34) | (chan << 30) | (len << 13) | (0x7FF << 2);
        file.write_all(&header.to_be_bytes()[1..])?;
        file.write_all(au)
    };

    let start = Instant::now();
    let mut planar = vec![0.0f32; channels * 1024];
    let mut au = Vec::new();
    let mut pos = 0;
    while pos < frames {
        let n = (frames - pos).min(1024);
        planar.resize(channels * n, 0.0);
        for c in 0..channels {
            for i in 0..n {
                if let (Some(d), Some(&s)) = (planar.get_mut(c * n + i), samples.get((pos + i) * channels + c)) {
                    *d = s;
                }
            }
        }
        if encoder.encode(&planar, &mut au)? {
            write_adts(&au)?;
        }
        pos += n;
    }
    while encoder.finish(&mut au)? {
        write_adts(&au)?;
    }
    let elapsed = start.elapsed().as_secs_f64();
    file.flush()?;
    let seconds = frames as f64 / f64::from(rate);
    println!(
        "{seconds:.1} s of audio in {elapsed:.3} s ({:.0}x realtime); {} access units, priming {}, padding {}",
        seconds / elapsed,
        encoder.access_units(),
        encoder.priming(),
        encoder.padding()
    );
    Ok(())
}
