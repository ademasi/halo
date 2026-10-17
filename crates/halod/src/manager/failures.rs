//! Failed GenAI loads, counted across restarts.
//!
//! A failed GenAI load makes halod restart (see `recycle`), and a fresh
//! halod loads its pinned models at once. On a chip that keeps refusing, a
//! pinned LLM/VLM would then stream its 3 GB HEF to the device every ~20 s
//! for as long as that lasts. So the number of GenAI loads that failed in a
//! row is kept in a file that outlives the process (`Options::failed_loads`),
//! and a fresh halod waits `retry_delay × 2^(n−1)`, at most
//! [`MAX_RETRY_DELAY`], before its first pinned GenAI load. A GenAI load that
//! works resets the count. Loads on request are not held back: their clients
//! retry on their own schedule.

use std::path::Path;
use std::time::Duration;

use tracing::warn;

use super::MAX_RETRY_DELAY;

/// GenAI loads that failed in a row, as last recorded; 0 without a file.
pub(super) fn count(path: Option<&Path>) -> u32 {
    path.and_then(|p| std::fs::read_to_string(p).ok())
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(0)
}

/// Count one more failed GenAI load, or reset the count after one that worked.
pub(super) fn record(path: Option<&Path>, failed: bool) {
    let Some(p) = path else { return };
    let before = count(path);
    let n = if failed { before.saturating_add(1) } else { 0 };
    if n == before {
        return;
    }
    if let Err(e) = std::fs::write(p, format!("{n}\n")) {
        warn!("cannot write {}: {e}", p.display());
    }
}

/// How long a fresh halod waits before its first pinned GenAI load.
pub(super) fn hold_back(failures: u32, base: Duration) -> Duration {
    match failures {
        0 => Duration::ZERO,
        n => base.saturating_mul(1 << (n - 1).min(16)).min(MAX_RETRY_DELAY),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hold_back_doubles_up_to_the_cap() {
        let base = Duration::from_secs(5);
        let waits: Vec<u64> = (0..9).map(|n| hold_back(n, base).as_secs()).collect();
        assert_eq!(waits, [0, 5, 10, 20, 40, 80, 160, 300, 300]);
        assert_eq!(hold_back(u32::MAX, base), MAX_RETRY_DELAY);
    }

    #[test]
    fn the_count_survives_in_its_file_and_resets_on_success() {
        let path = std::env::temp_dir().join(format!("halod-failed-loads-{}", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let p = Some(path.as_path());
        assert_eq!(count(p), 0);
        record(p, false);
        assert!(!path.exists(), "a success with nothing to reset writes nothing");
        record(p, true);
        record(p, true);
        assert_eq!(count(p), 2);
        record(p, false);
        assert_eq!(count(p), 0);
        std::fs::write(&path, "garbage").unwrap();
        assert_eq!(count(p), 0);
        assert_eq!(count(None), 0);
        record(None, true);
        let _ = std::fs::remove_file(&path);
    }
}
