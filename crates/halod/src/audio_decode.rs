//! Audio upload → 16 kHz mono f32. WAV via hound (symphonia takes the WAV
//! flavours hound refuses), FLAC/MP3/Vorbis via symphonia. Samples are
//! downmixed and resampled as they are decoded, so a long 44.1 kHz file never
//! sits in memory at its original rate.

use std::io::Cursor;

use rubato::audioadapter_buffers::direct::InterleavedSlice;
use rubato::{Fft, FixedSync, Resampler};
use symphonia::core::codecs::audio::AudioDecoderOptions;
use symphonia::core::codecs::audio::well_known::{CODEC_ID_AAC, CODEC_ID_OPUS};
use symphonia::core::errors::Error as SymError;
use symphonia::core::formats::probe::Hint;
use symphonia::core::formats::{FormatOptions, TrackType};
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;

pub const SAMPLE_RATE: u32 = 16_000;
/// Input frames per resampler call.
const CHUNK: usize = 1024;

#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum DecodeError {
    /// Container or codec halod cannot read (HTTP 415).
    #[error("unsupported audio format ({0}): send wav (the halo client converts with ffmpeg)")]
    Unsupported(String),
    /// Readable format, broken data (HTTP 400).
    #[error("cannot decode the audio: {0}")]
    Invalid(String),
}

/// Decode a whole upload to 16 kHz mono.
pub fn decode(bytes: &[u8]) -> Result<Vec<f32>, DecodeError> {
    if is_wav(bytes)
        && let Ok(pcm) = decode_wav(bytes)
    {
        return Ok(pcm);
    }
    decode_symphonia(bytes)
}

fn is_wav(b: &[u8]) -> bool {
    b.len() >= 12 && &b[..4] == b"RIFF" && &b[8..12] == b"WAVE"
}

fn decode_wav(bytes: &[u8]) -> Result<Vec<f32>, DecodeError> {
    let invalid = |e: hound::Error| DecodeError::Invalid(e.to_string());
    let reader = hound::WavReader::new(Cursor::new(bytes)).map_err(invalid)?;
    let spec = reader.spec();
    let mut out = Mono16k::new(spec.sample_rate, spec.channels as usize)?;
    let block_len = CHUNK * spec.channels.max(1) as usize;
    let mut block = Vec::with_capacity(block_len);
    let mut feed = |s: f32, out: &mut Mono16k| {
        block.push(s);
        if block.len() == block_len {
            out.push(&block)?;
            block.clear();
        }
        Ok::<_, DecodeError>(())
    };
    match spec.sample_format {
        hound::SampleFormat::Float => {
            for s in reader.into_samples::<f32>() {
                feed(s.map_err(invalid)?, &mut out)?;
            }
        }
        hound::SampleFormat::Int => {
            let scale = 1.0 / (1u64 << (spec.bits_per_sample.clamp(1, 32) - 1)) as f32;
            for s in reader.into_samples::<i32>() {
                feed(s.map_err(invalid)? as f32 * scale, &mut out)?;
            }
        }
    }
    let rest = block.len() - block.len() % spec.channels.max(1) as usize;
    out.push(&block[..rest])?;
    out.finish()
}

fn decode_symphonia(bytes: &[u8]) -> Result<Vec<f32>, DecodeError> {
    let mss = MediaSourceStream::new(Box::new(Cursor::new(bytes)), Default::default());
    let mut format = symphonia::default::get_probe()
        .probe(&Hint::new(), mss, FormatOptions::default(), MetadataOptions::default())
        .map_err(|_| DecodeError::Unsupported("unknown container".into()))?;
    let track = format
        .default_track(TrackType::Audio)
        .ok_or_else(|| DecodeError::Unsupported("no audio track".into()))?;
    let track_id = track.id;
    let params = track
        .codec_params
        .as_ref()
        .and_then(|p| p.audio())
        .ok_or_else(|| DecodeError::Unsupported("no audio codec parameters".into()))?
        .clone();
    let mut decoder = symphonia::default::get_codecs()
        .make_audio_decoder(&params, &AudioDecoderOptions::default())
        .map_err(|_| DecodeError::Unsupported(codec_name(&params.codec)))?;

    let mut out: Option<Mono16k> = None;
    let mut interleaved: Vec<f32> = Vec::new();
    loop {
        let packet = match format.next_packet() {
            Ok(Some(p)) => p,
            // End of stream, a truncated file, or a chained Ogg stream: keep
            // what was decoded.
            Ok(None) | Err(SymError::IoError(_) | SymError::ResetRequired) => break,
            Err(e) => return Err(DecodeError::Invalid(e.to_string())),
        };
        if packet.track_id != track_id {
            continue;
        }
        let buf = match decoder.decode(&packet) {
            Ok(buf) => buf,
            Err(SymError::DecodeError(_) | SymError::IoError(_)) => continue,
            Err(e) => return Err(DecodeError::Invalid(e.to_string())),
        };
        let spec = buf.spec();
        let mono = match &mut out {
            Some(m) => m,
            None => out.insert(Mono16k::new(spec.rate(), spec.channels().count())?),
        };
        buf.copy_to_vec_interleaved(&mut interleaved);
        mono.push(&interleaved)?;
    }
    out.map_or(Ok(Vec::new()), Mono16k::finish)
}

fn codec_name(id: &symphonia::core::codecs::audio::AudioCodecId) -> String {
    match *id {
        CODEC_ID_OPUS => "opus".into(),
        CODEC_ID_AAC => "aac".into(),
        other => format!("codec {other}"),
    }
}

/// Downmixes interleaved audio to mono and resamples it to 16 kHz as it
/// arrives (also used for Wyoming's PCM chunks).
pub struct Mono16k {
    rate: u32,
    channels: usize,
    resampler: Option<Fft<f32>>,
    /// Mono input not resampled yet.
    pending: Vec<f32>,
    frames_in: usize,
    out: Vec<f32>,
    scratch: Vec<f32>,
}

impl Mono16k {
    pub fn new(rate: u32, channels: usize) -> Result<Self, DecodeError> {
        if rate == 0 || channels == 0 {
            return Err(DecodeError::Invalid(format!("{rate} Hz, {channels} channels")));
        }
        let resampler = (rate != SAMPLE_RATE)
            .then(|| Fft::<f32>::new(rate as usize, SAMPLE_RATE as usize, CHUNK, 1, FixedSync::Input))
            .transpose()
            .map_err(|e| DecodeError::Unsupported(format!("{rate} Hz: {e}")))?;
        let scratch = vec![0.0; resampler.as_ref().map_or(0, |r| r.output_frames_max())];
        Ok(Self {
            rate,
            channels,
            resampler,
            pending: Vec::new(),
            frames_in: 0,
            out: Vec::new(),
            scratch,
        })
    }

    /// Whole frames of interleaved samples (a trailing partial frame is
    /// dropped).
    pub fn push(&mut self, interleaved: &[f32]) -> Result<(), DecodeError> {
        let n = self.channels as f32;
        let mono = interleaved
            .chunks_exact(self.channels)
            .map(|frame| frame.iter().sum::<f32>() / n);
        if self.resampler.is_none() {
            self.out.extend(mono);
            return Ok(());
        }
        let before = self.pending.len();
        self.pending.extend(mono);
        self.frames_in += self.pending.len() - before;
        while self.pending.len() >= CHUNK {
            self.resample_chunk()?;
        }
        Ok(())
    }

    fn resample_chunk(&mut self) -> Result<(), DecodeError> {
        let rs = self.resampler.as_mut().expect("only called when resampling");
        let failed = |e: &dyn std::fmt::Display| DecodeError::Invalid(format!("resampling: {e}"));
        let input = InterleavedSlice::new(&self.pending[..CHUNK], 1, CHUNK).map_err(|e| failed(&e))?;
        let frames = self.scratch.len();
        let mut output = InterleavedSlice::new_mut(&mut self.scratch, 1, frames).map_err(|e| failed(&e))?;
        let (used, made) = rs
            .process_into_buffer(&input, &mut output, None)
            .map_err(|e| failed(&e))?;
        self.out.extend_from_slice(&self.scratch[..made]);
        self.pending.drain(..used);
        Ok(())
    }

    /// The 16 kHz mono audio, the resampler's delay flushed out.
    pub fn finish(mut self) -> Result<Vec<f32>, DecodeError> {
        let Some(rs) = &self.resampler else {
            return Ok(self.out);
        };
        let delay = rs.output_delay();
        let expected = (self.frames_in as u64 * SAMPLE_RATE as u64).div_ceil(self.rate as u64) as usize;
        // Pad with silence until the resampler's delay is flushed out.
        while self.out.len() < delay + expected {
            self.pending.resize(CHUNK, 0.0);
            self.resample_chunk()?;
        }
        self.out.drain(..delay);
        self.out.truncate(expected);
        Ok(self.out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wav(rate: u32, channels: u16, seconds: f32, bits: u16) -> Vec<u8> {
        let spec = hound::WavSpec {
            channels,
            sample_rate: rate,
            bits_per_sample: bits,
            sample_format: if bits == 32 {
                hound::SampleFormat::Float
            } else {
                hound::SampleFormat::Int
            },
        };
        let mut buf = Cursor::new(Vec::new());
        let mut w = hound::WavWriter::new(&mut buf, spec).unwrap();
        let frames = (rate as f32 * seconds) as usize;
        for i in 0..frames {
            let v = (i as f32 * 440.0 * std::f32::consts::TAU / rate as f32).sin() * 0.5;
            for _ in 0..channels {
                if bits == 32 {
                    w.write_sample(v).unwrap();
                } else {
                    w.write_sample((v * i16::MAX as f32) as i16).unwrap();
                }
            }
        }
        w.finalize().unwrap();
        buf.into_inner()
    }

    fn peak(pcm: &[f32]) -> f32 {
        pcm.iter().fold(0.0f32, |m, s| m.max(s.abs()))
    }

    #[test]
    fn wav_16k_mono_is_passed_through() {
        let pcm = decode(&wav(16_000, 1, 1.0, 16)).unwrap();
        assert_eq!(pcm.len(), 16_000);
        assert!((peak(&pcm) - 0.5).abs() < 0.01);
    }

    #[test]
    fn wav_is_downmixed_and_resampled() {
        for (rate, channels, bits) in [(48_000, 2, 16), (44_100, 1, 32), (8_000, 2, 16)] {
            let pcm = decode(&wav(rate, channels, 2.5, bits)).unwrap();
            assert_eq!(pcm.len(), 40_000, "{rate} Hz");
            assert!(
                (peak(&pcm[1000..39_000]) - 0.5).abs() < 0.02,
                "{rate} Hz peak {}",
                peak(&pcm)
            );
        }
    }

    #[test]
    fn short_and_empty_wavs() {
        assert_eq!(decode(&wav(48_000, 1, 0.01, 16)).unwrap().len(), 160);
        assert!(decode(&wav(16_000, 1, 0.0, 16)).unwrap().is_empty());
    }

    /// 0.5 s of a 440 Hz tone at amplitude 1/8, made with ffmpeg (the lossy
    /// encoders lower the peak: ffmpeg itself decodes the mp3 at -21.5 dB).
    #[test]
    fn symphonia_formats() {
        let files: [(&str, &[u8]); 3] = [
            ("flac 16k mono", include_bytes!("../tests/fixtures/tone16k.flac")),
            ("mp3 44.1k stereo", include_bytes!("../tests/fixtures/tone44k.mp3")),
            ("vorbis 44.1k stereo", include_bytes!("../tests/fixtures/tone44k.ogg")),
        ];
        for (name, bytes) in files {
            let pcm = decode(bytes).unwrap();
            assert!((7_500..=9_000).contains(&pcm.len()), "{name}: {} samples", pcm.len());
            assert!((0.07..0.15).contains(&peak(&pcm)), "{name}: peak {}", peak(&pcm));
        }
        let opus = decode(include_bytes!("../tests/fixtures/tone48k.opus.ogg"));
        assert_eq!(opus, Err(DecodeError::Unsupported("opus".into())));
    }

    #[test]
    fn unknown_bytes_are_unsupported() {
        let err = decode(b"OggS this is not really audio at all").unwrap_err();
        assert!(matches!(err, DecodeError::Unsupported(_)), "{err}");
        assert!(err.to_string().contains("send wav"));
        assert!(matches!(decode(b"").unwrap_err(), DecodeError::Unsupported(_)));
    }

    /// Decode speed on a real file:
    /// `HALO_DECODE_FILE=x.flac cargo test --release -p halod decode_speed -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn decode_speed() {
        let path = std::env::var("HALO_DECODE_FILE").expect("set HALO_DECODE_FILE");
        let bytes = std::fs::read(&path).unwrap();
        let t0 = std::time::Instant::now();
        let pcm = decode(&bytes).unwrap();
        let secs = t0.elapsed().as_secs_f32();
        let audio = pcm.len() as f32 / SAMPLE_RATE as f32;
        println!(
            "{path}: {audio:.0} s of audio in {secs:.2} s ({:.0}x realtime)",
            audio / secs
        );
    }
}
