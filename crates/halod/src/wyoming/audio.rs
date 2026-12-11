//! Wyoming PCM (`audio-start` / `audio-chunk`) → 16 kHz mono f32 for the
//! ASR models, converted as the chunks arrive so that nothing is left to do
//! at `audio-stop`. 16 kHz mono goes straight into the buffer; other rates
//! and channel counts go through the upload decoder's downmix and resampler.

use crate::audio_decode::{Mono16k, SAMPLE_RATE};

use super::event::Event;

/// Most audio one request may send.
pub const MAX_AUDIO_S: u64 = 600;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Format {
    pub rate: u32,
    /// Bytes per sample: 1 (unsigned), 2, 3 or 4 (signed little-endian).
    pub width: u8,
    pub channels: u16,
}

impl Format {
    /// What Home Assistant sends.
    pub const HA: Format = Format {
        rate: SAMPLE_RATE,
        width: 2,
        channels: 1,
    };

    /// The format fields of `audio-start` / `audio-chunk`; a missing field
    /// takes `fallback`'s value.
    pub fn of(ev: &Event, fallback: Option<Format>) -> Result<Format, String> {
        let field = |key: &str, fb: Option<u64>| {
            ev.uint(key)
                .or(fb)
                .ok_or_else(|| format!("{} has no \"{key}\"", ev.kind))
        };
        let rate = field("rate", fallback.map(|f| f.rate as u64))?;
        let width = field("width", fallback.map(|f| f.width as u64))?;
        let channels = field("channels", fallback.map(|f| f.channels as u64))?;
        if !(1_000..=384_000).contains(&rate) {
            return Err(format!("unsupported sample rate {rate} Hz"));
        }
        if !(1..=4).contains(&width) {
            return Err(format!("unsupported sample width {width} bytes (1 to 4)"));
        }
        if !(1..=32).contains(&channels) {
            return Err(format!("unsupported channel count {channels}"));
        }
        Ok(Format {
            rate: rate as u32,
            width: width as u8,
            channels: channels as u16,
        })
    }

    fn frame_bytes(self) -> usize {
        self.width as usize * self.channels as usize
    }
}

/// One request's audio.
pub struct AudioIn {
    format: Format,
    sink: Sink,
    /// Bytes of a frame split across two chunks.
    carry: Vec<u8>,
    frames: u64,
}

enum Sink {
    /// 16 kHz mono: samples land in the buffer the model gets.
    Direct(Vec<f32>),
    /// Downmixed and resampled as it comes.
    Convert { mono: Box<Mono16k>, scratch: Vec<f32> },
}

impl AudioIn {
    pub fn new(format: Format) -> Result<Self, String> {
        let sink = if format.rate == SAMPLE_RATE && format.channels == 1 {
            // ~5 s of speech before the first reallocation.
            Sink::Direct(Vec::with_capacity(5 * SAMPLE_RATE as usize))
        } else {
            let mono = Mono16k::new(format.rate, format.channels as usize).map_err(|e| e.to_string())?;
            Sink::Convert {
                mono: Box::new(mono),
                scratch: Vec::new(),
            }
        };
        Ok(Self {
            format,
            sink,
            carry: Vec::new(),
            frames: 0,
        })
    }

    pub fn format(&self) -> Format {
        self.format
    }

    /// Append a chunk's payload. A chunk that is not a whole number of
    /// frames leaves the rest for the next one.
    pub fn push(&mut self, bytes: &[u8]) -> Result<(), String> {
        let frame = self.format.frame_bytes();
        let carried;
        let bytes = if self.carry.is_empty() {
            bytes
        } else {
            self.carry.extend_from_slice(bytes);
            carried = std::mem::take(&mut self.carry);
            &carried[..]
        };
        let whole = bytes.len() - bytes.len() % frame;
        let (now, rest) = bytes.split_at(whole);
        self.carry.extend_from_slice(rest);
        self.frames += (now.len() / frame) as u64;
        if self.frames > MAX_AUDIO_S * self.format.rate as u64 {
            return Err(format!(
                "more than {MAX_AUDIO_S} s of audio; send long recordings to POST /v1/audio/transcriptions"
            ));
        }
        let width = self.format.width;
        match &mut self.sink {
            Sink::Direct(pcm) => samples(now, width, pcm),
            Sink::Convert { mono, scratch } => {
                scratch.clear();
                samples(now, width, scratch);
                mono.push(scratch).map_err(|e| e.to_string())?;
            }
        }
        Ok(())
    }

    /// The whole audio, 16 kHz mono.
    pub fn finish(self) -> Result<Vec<f32>, String> {
        match self.sink {
            Sink::Direct(pcm) => Ok(pcm),
            Sink::Convert { mono, .. } => mono.finish().map_err(|e| e.to_string()),
        }
    }
}

/// Little-endian PCM to f32 in -1..1, scaled as the WAV decoder scales it
/// (1 / 2^(bits - 1)); 8-bit samples are unsigned.
fn samples(bytes: &[u8], width: u8, out: &mut Vec<f32>) {
    match width {
        1 => out.extend(bytes.iter().map(|&b| (b as i32 - 128) as f32 * (1.0 / 128.0))),
        2 => out.extend(
            bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| i16::from_le_bytes(b) as f32 * (1.0 / 32_768.0)),
        ),
        3 => out.extend(
            bytes
                .as_chunks::<3>()
                .0
                .iter()
                .map(|&[a, b, c]| (i32::from_le_bytes([0, a, b, c]) >> 8) as f32 * (1.0 / 8_388_608.0)),
        ),
        4 => out.extend(
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&b| i32::from_le_bytes(b) as f32 * (1.0 / 2_147_483_648.0)),
        ),
        _ => unreachable!("Format::of checks the width"),
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn s16(samples: &[i16]) -> Vec<u8> {
        samples.iter().flat_map(|s| s.to_le_bytes()).collect()
    }

    #[test]
    fn formats() {
        let start = Event::with_data("audio-start", json!({"rate": 16000, "width": 2, "channels": 1}));
        assert_eq!(Format::of(&start, None), Ok(Format::HA));
        let chunk = Event::with_data("audio-chunk", json!({"rate": 48000}));
        let f = Format::of(&chunk, Some(Format::HA)).unwrap();
        assert_eq!((f.rate, f.width, f.channels), (48_000, 2, 1));
        assert_eq!(Format::of(&chunk, None), Err("audio-chunk has no \"width\"".into()));
        let bad = Event::with_data("audio-start", json!({"rate": 16000, "width": 8, "channels": 1}));
        assert!(Format::of(&bad, None).unwrap_err().contains("width 8"));
        let bad = Event::with_data("audio-start", json!({"rate": 0, "width": 2, "channels": 1}));
        assert!(Format::of(&bad, None).unwrap_err().contains("rate 0"));
    }

    #[test]
    fn s16_mono_16k_is_scaled_like_the_wav_decoder() {
        let mut a = AudioIn::new(Format::HA).unwrap();
        a.push(&s16(&[0, 16_384, -32_768])).unwrap();
        // An odd chunk: the half sample waits for the next one.
        let tail = s16(&[32_767, -1]);
        a.push(&tail[..3]).unwrap();
        a.push(&tail[3..]).unwrap();
        assert_eq!(a.frames, 5);
        let pcm = a.finish().unwrap();
        assert_eq!(pcm, [0.0, 0.5, -1.0, 32_767.0 / 32_768.0, -1.0 / 32_768.0]);

        // The same samples through a WAV file and the upload decoder.
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: 16_000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut wav = std::io::Cursor::new(Vec::new());
        let mut w = hound::WavWriter::new(&mut wav, spec).unwrap();
        for s in [0i16, 16_384, -32_768, 32_767, -1] {
            w.write_sample(s).unwrap();
        }
        w.finalize().unwrap();
        assert_eq!(crate::audio_decode::decode(wav.get_ref()).unwrap(), pcm);
    }

    #[test]
    fn other_widths() {
        let mut out = Vec::new();
        samples(&[0, 128, 255], 1, &mut out);
        assert_eq!(out, [-1.0, 0.0, 127.0 / 128.0]);
        out.clear();
        samples(&[0x00, 0x00, 0x40, 0xff, 0xff, 0xff], 3, &mut out);
        assert_eq!(out, [0.5, -1.0 / 8_388_608.0]);
        out.clear();
        samples(&i32::MIN.to_le_bytes(), 4, &mut out);
        assert_eq!(out, [-1.0]);
    }

    #[test]
    fn stereo_48k_is_downmixed_and_resampled() {
        let f = Format {
            rate: 48_000,
            width: 2,
            channels: 2,
        };
        let mut a = AudioIn::new(f).unwrap();
        // 1 s of a 440 Hz tone at half scale, the left channel only, in
        // chunks of 1000 frames.
        let frames: Vec<i16> = (0..48_000)
            .flat_map(|i| {
                let v = (i as f32 * 440.0 * std::f32::consts::TAU / 48_000.0).sin() * 16_384.0;
                [v as i16, 0]
            })
            .collect();
        for chunk in frames.chunks(2000) {
            a.push(&s16(chunk)).unwrap();
        }
        assert_eq!(a.frames, 48_000);
        let pcm = a.finish().unwrap();
        assert_eq!(pcm.len(), 16_000);
        let peak = pcm[500..15_500].iter().fold(0.0f32, |m, s| m.max(s.abs()));
        assert!((peak - 0.25).abs() < 0.01, "averaged channels: peak {peak}");
    }

    #[test]
    fn too_long_is_refused() {
        let f = Format {
            rate: 1_000,
            width: 1,
            channels: 1,
        };
        let mut a = AudioIn::new(f).unwrap();
        a.push(&[128; 10]).unwrap();
        // Refused before it is converted.
        let over = vec![128; (MAX_AUDIO_S * 1_000) as usize - 9];
        assert!(a.push(&over).unwrap_err().contains("more than 600 s"));
    }
}
