//! Human formatting: sizes, durations, rates, ages and clock times. Pure,
//! except for the local UTC offset captured once at start-up.

use std::collections::VecDeque;
use std::sync::OnceLock;
use std::time::{Duration, Instant};

static UTC_OFFSET_S: OnceLock<i64> = OnceLock::new();

/// Capture the local UTC offset. Call before any thread is spawned: the
/// `time` crate refuses to read it from a multi-threaded process, and clock
/// times then fall back to UTC.
pub fn init_local_offset() {
    let offset = time::UtcOffset::current_local_offset().map_or(0, |o| o.whole_seconds() as i64);
    let _ = UTC_OFFSET_S.set(offset);
}

fn local(ts_ms: u64) -> time::PrimitiveDateTime {
    let secs = (ts_ms / 1000) as i64 + UTC_OFFSET_S.get().copied().unwrap_or(0);
    let utc = time::OffsetDateTime::from_unix_timestamp(secs).unwrap_or(time::OffsetDateTime::UNIX_EPOCH);
    time::PrimitiveDateTime::new(utc.date(), utc.time())
}

/// `18:54:12`, local time.
pub fn clock(ts_ms: u64) -> String {
    let t = local(ts_ms);
    format!("{:02}:{:02}:{:02}", t.hour(), t.minute(), t.second())
}

/// `2026-10-10 18:54`, local time.
pub fn datetime(ts_ms: u64) -> String {
    let t = local(ts_ms);
    format!(
        "{}-{:02}-{:02} {:02}:{:02}",
        t.year(),
        u8::from(t.month()),
        t.day(),
        t.hour(),
        t.minute()
    )
}

/// `0 B`, `512 B`, `1.9 kB`, `115.2 MB`, `1.9 GB` (decimal units).
pub fn bytes(n: u64) -> String {
    const UNITS: [&str; 4] = ["kB", "MB", "GB", "TB"];
    if n < 1000 {
        return format!("{n} B");
    }
    let mut v = n as f64 / 1000.0;
    let mut unit = 0;
    while v >= 1000.0 && unit < UNITS.len() - 1 {
        v /= 1000.0;
        unit += 1;
    }
    format!("{v:.1} {}", UNITS[unit])
}

/// Server memory figures (MiB): `450 MB`, `2.9 GB`.
pub fn mb(mb: u64) -> String {
    if mb < 1024 {
        format!("{mb} MB")
    } else {
        format!("{:.1} GB", mb as f64 / 1024.0)
    }
}

/// `0:05`, `51:11`, `1:02:05`.
pub fn duration(secs: f64) -> String {
    let s = secs.max(0.0).round() as u64;
    let (h, m, s) = (s / 3600, s / 60 % 60, s % 60);
    if h > 0 {
        format!("{h}:{m:02}:{s:02}")
    } else {
        format!("{m}:{s:02}")
    }
}

/// [`duration`], or `--:--` when unknown or absurd.
pub fn eta(secs: Option<f64>) -> String {
    match secs {
        Some(s) if (0.0..100.0 * 3600.0).contains(&s) => duration(s),
        _ => "--:--".into(),
    }
}

/// `00:01:02`, the timestamp of a transcript line.
pub fn hms(secs: f64) -> String {
    let s = secs.max(0.0) as u64;
    format!("{:02}:{:02}:{:02}", s / 3600, s / 60 % 60, s % 60)
}

/// `12s ago`, `5m ago`, `3h ago`, `2d ago`.
pub fn ago(now_ms: u64, ts_ms: u64) -> String {
    let s = now_ms.saturating_sub(ts_ms) / 1000;
    match s {
        0..60 => format!("{s}s ago"),
        60..3600 => format!("{}m ago", s / 60),
        3600..86400 => format!("{}h ago", s / 3600),
        _ => format!("{}d ago", s / 86400),
    }
}

/// `45%`, never `100%` before the end.
pub fn percent(fraction: f64) -> String {
    // The epsilon keeps f32 progress like 0.45 (0.4499999…) at 45%.
    let p = (fraction.clamp(0.0, 1.0) * 100.0 + 1e-4).floor() as u32;
    format!("{}%", if fraction < 1.0 { p.min(99) } else { 100 })
}

/// Sliding window of `(time, value)` samples: the rate of a growing counter
/// over the last few seconds, and the ETA it implies.
#[derive(Debug, Clone)]
pub struct Rate {
    window: Duration,
    samples: VecDeque<(Instant, f64)>,
}

impl Default for Rate {
    fn default() -> Self {
        Self::new(Duration::from_secs(3))
    }
}

impl Rate {
    pub fn new(window: Duration) -> Self {
        Self {
            window,
            samples: VecDeque::new(),
        }
    }

    pub fn push(&mut self, at: Instant, value: f64) {
        while self.samples.len() > 1 && at.duration_since(self.samples[0].0) > self.window {
            self.samples.pop_front();
        }
        self.samples.push_back((at, value));
    }

    /// Units per second, once two samples are at least 200 ms apart.
    pub fn per_sec(&self) -> Option<f64> {
        let (&(t0, v0), &(t1, v1)) = (self.samples.front()?, self.samples.back()?);
        let dt = t1.duration_since(t0).as_secs_f64();
        (dt >= 0.2).then(|| (v1 - v0) / dt)
    }

    /// Seconds until the value reaches `total`.
    pub fn eta(&self, total: f64) -> Option<f64> {
        let rate = self.per_sec().filter(|&r| r > 0.0)?;
        let last = self.samples.back()?.1;
        Some((total - last).max(0.0) / rate)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes() {
        assert_eq!(bytes(0), "0 B");
        assert_eq!(bytes(999), "999 B");
        assert_eq!(bytes(1_900), "1.9 kB");
        assert_eq!(bytes(115_200_000), "115.2 MB");
        assert_eq!(bytes(1_900_000_000), "1.9 GB");
        assert_eq!(mb(450), "450 MB");
        assert_eq!(mb(2970), "2.9 GB");
    }

    #[test]
    fn times() {
        assert_eq!(duration(5.0), "0:05");
        assert_eq!(duration(51.0 * 60.0 + 11.0), "51:11");
        assert_eq!(duration(3725.0), "1:02:05");
        assert_eq!(eta(None), "--:--");
        assert_eq!(eta(Some(f64::INFINITY)), "--:--");
        assert_eq!(eta(Some(250.0)), "4:10");
        assert_eq!(hms(3725.9), "01:02:05");
        assert_eq!(ago(200_000, 75_000), "2m ago");
        assert_eq!(ago(1_000, 5_000), "0s ago");
        assert_eq!(ago(3 * 86_400_000, 0), "3d ago");
        assert_eq!(percent(0.456), "45%");
        assert_eq!(percent(0.999), "99%");
        assert_eq!(percent(1.0), "100%");
    }

    #[test]
    fn clock_and_date() {
        // Tests never call init_local_offset: clock times are UTC.
        let ts: u64 = 1_791_658_452_000; // 2026-10-10 18:54:12 UTC
        assert_eq!(clock(ts), "18:54:12");
        assert_eq!(datetime(ts), "2026-10-10 18:54");
    }

    #[test]
    fn rate_and_eta() {
        let t0 = Instant::now();
        let mut r = Rate::default();
        assert_eq!(r.per_sec(), None);
        r.push(t0, 0.0);
        r.push(t0 + Duration::from_secs(1), 10.0);
        r.push(t0 + Duration::from_secs(2), 20.0);
        assert_eq!(r.per_sec(), Some(10.0));
        assert_eq!(r.eta(100.0), Some(8.0));
        // Old samples fall out of the window.
        r.push(t0 + Duration::from_secs(10), 100.0);
        r.push(t0 + Duration::from_secs(11), 130.0);
        assert_eq!(r.per_sec(), Some(30.0));
    }
}
