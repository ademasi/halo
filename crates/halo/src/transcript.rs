//! Transcript files next to the input (`<stem>.txt` with `[hh:mm:ss]` lines,
//! `<stem>.srt`), and the partial transcript an interrupted run leaves in
//! `$XDG_STATE_HOME/halo/partial/` so the next run resumes where it stopped.

use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use halo_proto::{Segment, to_srt};
use serde::{Deserialize, Serialize};

use crate::fmt;

/// `[00:01:02] text`, one line per non-empty segment.
pub fn to_txt(segments: &[Segment]) -> String {
    segments
        .iter()
        .filter(|s| !s.text.trim().is_empty())
        .map(|s| format!("[{}] {}\n", fmt::hms(s.start as f64), s.text.trim()))
        .collect()
}

/// The output files of one input.
#[derive(Debug, Clone, PartialEq)]
pub struct Outputs {
    pub txt: PathBuf,
    pub srt: PathBuf,
}

impl Outputs {
    pub fn for_input(input: &Path) -> Self {
        Self {
            txt: input.with_extension("txt"),
            srt: input.with_extension("srt"),
        }
    }

    pub fn existing(&self) -> Vec<&Path> {
        [&self.txt, &self.srt]
            .into_iter()
            .map(PathBuf::as_path)
            .filter(|p| p.exists())
            .collect()
    }

    /// Write both files, each atomically (`.tmp` + rename).
    pub fn write(&self, segments: &[Segment]) -> std::io::Result<()> {
        write_atomic(&self.txt, &to_txt(segments))?;
        write_atomic(&self.srt, &to_srt(segments))
    }

    /// `meeting.txt, meeting.srt` (file names only).
    pub fn names(&self) -> String {
        let name = |p: &Path| {
            p.file_name()
                .map_or_else(String::new, |n| n.to_string_lossy().into_owned())
        };
        format!("{}, {}", name(&self.txt), name(&self.srt))
    }
}

fn write_atomic(path: &Path, text: &str) -> std::io::Result<()> {
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(".tmp");
    std::fs::write(&tmp, text)?;
    std::fs::rename(&tmp, path)
}

/// Segments of an unfinished transcription, valid while the input file is
/// unchanged (same size and mtime).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Partial {
    pub input: PathBuf,
    pub size: u64,
    pub mtime_s: u64,
    pub segments: Vec<Segment>,
}

impl Partial {
    /// Where the partial transcript of `input` lives, under `state_dir`.
    pub fn path(state_dir: &Path, input: &Path) -> PathBuf {
        let abs = std::fs::canonicalize(input).unwrap_or_else(|_| input.to_owned());
        let mut h = std::hash::DefaultHasher::new();
        abs.hash(&mut h);
        state_dir.join(format!("partial/{:016x}.json", h.finish()))
    }

    pub fn state_dir() -> PathBuf {
        dirs::state_dir().unwrap_or_else(std::env::temp_dir).join("halo")
    }

    fn identity(input: &Path) -> Option<(u64, u64)> {
        let meta = std::fs::metadata(input).ok()?;
        let mtime = meta.modified().ok()?.duration_since(UNIX_EPOCH).ok()?.as_secs();
        Some((meta.len(), mtime))
    }

    pub fn new(input: &Path, segments: Vec<Segment>) -> Self {
        let (size, mtime_s) = Self::identity(input).unwrap_or_default();
        Self {
            input: input.to_owned(),
            size,
            mtime_s,
            segments,
        }
    }

    /// The saved partial of `input`, if any and the file did not change.
    pub fn load(state_dir: &Path, input: &Path) -> Option<Self> {
        let text = std::fs::read_to_string(Self::path(state_dir, input)).ok()?;
        let p: Self = serde_json::from_str(&text).ok()?;
        let fresh = Self::identity(input) == Some((p.size, p.mtime_s)) && !p.segments.is_empty();
        fresh.then_some(p)
    }

    pub fn save(&self, state_dir: &Path) -> std::io::Result<()> {
        let path = Self::path(state_dir, &self.input);
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        write_atomic(&path, &serde_json::to_string(self)?)
    }

    pub fn remove(state_dir: &Path, input: &Path) {
        let _ = std::fs::remove_file(Self::path(state_dir, input));
    }

    /// Where the next run starts: the end of the last segment.
    pub fn resume_at(&self) -> f64 {
        self.segments.last().map_or(0.0, |s| s.end as f64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seg(start: f32, end: f32, text: &str) -> Segment {
        Segment {
            start,
            end,
            text: text.into(),
        }
    }

    #[test]
    fn txt_lines() {
        let segs = [
            seg(0.0, 2.0, " Bonjour"),
            seg(2.0, 3.0, "  "),
            seg(3725.4, 3727.0, "à tous "),
        ];
        assert_eq!(to_txt(&segs), "[00:00:00] Bonjour\n[01:02:05] à tous\n");
    }

    #[test]
    fn outputs_sit_next_to_the_input() {
        let o = Outputs::for_input(Path::new("/rec/meeting 2026-10-10.ogg"));
        assert_eq!(o.txt, Path::new("/rec/meeting 2026-10-10.txt"));
        assert_eq!(o.srt, Path::new("/rec/meeting 2026-10-10.srt"));
        assert_eq!(o.names(), "meeting 2026-10-10.txt, meeting 2026-10-10.srt");
    }

    #[test]
    fn write_and_detect_existing() {
        let dir = tempfile::tempdir().unwrap();
        let input = dir.path().join("a.wav");
        std::fs::write(&input, b"x").unwrap();
        let o = Outputs::for_input(&input);
        assert!(o.existing().is_empty());
        o.write(&[seg(1.0, 2.5, "hi")]).unwrap();
        assert_eq!(o.existing().len(), 2);
        assert_eq!(std::fs::read_to_string(&o.txt).unwrap(), "[00:00:01] hi\n");
        assert_eq!(
            std::fs::read_to_string(&o.srt).unwrap(),
            "1\n00:00:01,000 --> 00:00:02,500\nhi\n\n"
        );
    }

    #[test]
    fn partial_round_trip_and_invalidation() {
        let dir = tempfile::tempdir().unwrap();
        let state = dir.path().join("state");
        let input = dir.path().join("a.ogg");
        std::fs::write(&input, b"audio").unwrap();
        assert!(Partial::load(&state, &input).is_none());
        let p = Partial::new(&input, vec![seg(0.0, 12.5, "one")]);
        p.save(&state).unwrap();
        let back = Partial::load(&state, &input).unwrap();
        assert_eq!(back, p);
        assert_eq!(back.resume_at(), 12.5);
        // A changed input invalidates it.
        std::fs::write(&input, b"other audio").unwrap();
        assert!(Partial::load(&state, &input).is_none());
        Partial::remove(&state, &input);
        assert!(!Partial::path(&state, &input).exists());
    }
}
