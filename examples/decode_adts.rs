//! Decodes an ADTS (`.aac`) file and reports the speed, optionally writing raw `f32` output.
//!
//! ```sh
//! cargo run --release --example decode_adts -- input.aac [output.f32]
//! ```
//!
//! The ADTS framing is parsed here, in the example: the crate itself takes raw access units.

use std::io::Write;
use std::time::Instant;

use ruaac::{AacDecoder, AudioSpecificConfig};

type BoxError = Box<dyn std::error::Error>;

fn main() -> Result<(), BoxError> {
    let mut args = std::env::args().skip(1);
    let input = args.next().ok_or("usage: decode_adts input.aac [output.f32]")?;
    let output = args.next();
    let data = std::fs::read(&input)?;

    // Split the ADTS stream into raw data blocks (one per frame).
    let mut aus = Vec::new();
    let mut config = None;
    let mut pos = 0;
    while let Some(h) = data.get(pos..pos + 7) {
        let h: [u8; 7] = h.try_into()?;
        if h[0] != 0xFF || h[1] & 0xF0 != 0xF0 {
            return Err(format!("lost ADTS sync at byte {pos}").into());
        }
        let len = (usize::from(h[3] & 3) << 11) | (usize::from(h[4]) << 3) | (usize::from(h[5]) >> 5);
        let header = if h[1] & 1 == 1 { 7 } else { 9 };
        if config.is_none() {
            let (profile, index, channels) = (h[2] >> 6, (h[2] >> 2) & 15, ((h[2] & 1) << 2) | (h[3] >> 6));
            config = Some(AudioSpecificConfig::from_adts(profile, index, channels)?);
        }
        if len <= header {
            return Err(format!("bad ADTS frame length at byte {pos}").into());
        }
        let Some(au) = data.get(pos + header..pos + len) else {
            eprintln!("ignoring the truncated last frame at byte {pos}");
            break;
        };
        aus.push(au);
        pos += len;
    }
    let config = config.ok_or("no ADTS frames")?;
    let mut decoder = AacDecoder::new(&config)?;
    let channels = decoder.channels();
    let mut pcm = vec![0.0f32; channels.max(1) * 1024];
    let mut out = Vec::new();

    let start = Instant::now();
    for au in &aus {
        let info = decoder.decode(au, &mut pcm)?;
        if output.is_some() {
            for n in 0..info.samples {
                for c in 0..info.channels {
                    out.push(pcm.get(c * 1024 + n).copied().unwrap_or(0.0));
                }
            }
        }
    }
    let elapsed = start.elapsed().as_secs_f64();
    let seconds = aus.len() as f64 * 1024.0 / f64::from(config.sample_rate());
    println!(
        "{} access units, {channels} channels, {seconds:.1} s of audio in {:.3} s ({:.0}x realtime)",
        aus.len(),
        elapsed,
        seconds / elapsed
    );
    if let Some(path) = output {
        let mut file = std::io::BufWriter::new(std::fs::File::create(path)?);
        for v in out {
            file.write_all(&v.to_le_bytes())?;
        }
        file.flush()?;
    }
    Ok(())
}
