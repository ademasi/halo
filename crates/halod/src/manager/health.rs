//! Device liveness, judged from temperature reads (which also feed the
//! status, so no request handler ever waits on the device). A wedged Hailo
//! answers every call with an error, which the backend reports as
//! `temperature_c() == None`. After [`STUCK_AFTER`] failures in a row the
//! device is flagged as not answering: the status and the dashboard show it,
//! reads back off (HailoRT logs every failed call, so polling each second
//! would flood the journal) and new loads are refused until a read works
//! again. A lost connection (HAILO_COMMUNICATION_CLOSED) does not wait for
//! this: halod exits at once (see `main.rs`).

use std::time::Duration;

use parking_lot::Mutex;

/// Failed reads in a row, after at least one good read, that flag the device.
/// A backend that never reports a temperature is never flagged.
pub const STUCK_AFTER: u32 = 3;
/// A read blocking this long flags the device at once.
pub const HANG_AFTER: Duration = Duration::from_secs(15);
const MAX_BACKOFF: Duration = Duration::from_secs(60);

pub(super) struct Health {
    period: Duration,
    state: Mutex<State>,
}

#[derive(Default)]
struct State {
    temperature: Option<f32>,
    ever_read: bool,
    failures: u32,
    error: Option<String>,
}

/// A transition worth a log line and an immediate status event.
#[derive(Debug, PartialEq)]
pub(super) enum Change {
    Stuck(String),
    Recovered,
}

impl Health {
    /// `period`: time between reads while the device answers.
    pub fn new(period: Duration) -> Self {
        Self {
            period,
            state: Mutex::default(),
        }
    }

    pub fn record(&self, reading: Option<f32>) -> Option<Change> {
        let mut s = self.state.lock();
        s.temperature = reading;
        if reading.is_some() {
            s.ever_read = true;
            s.failures = 0;
            return s.error.take().map(|_| Change::Recovered);
        }
        s.failures += 1;
        if !s.ever_read || s.failures < STUCK_AFTER || s.error.is_some() {
            return None;
        }
        let msg = format!(
            "hailo device not answering: {} temperature reads failed in a row; loads are refused until it answers \
             (if it does not recover, stop other processes using the chip, then restart halod)",
            s.failures
        );
        s.error = Some(msg.clone());
        Some(Change::Stuck(msg))
    }

    /// A read has been blocking for `elapsed`.
    pub fn hanging(&self, elapsed: Duration) -> Option<Change> {
        let mut s = self.state.lock();
        s.temperature = None;
        if s.error.is_some() {
            return None;
        }
        let msg = format!(
            "hailo device not answering: a temperature read has been blocking for {} s; loads are refused until it answers",
            elapsed.as_secs()
        );
        s.error = Some(msg.clone());
        Some(Change::Stuck(msg))
    }

    /// Wait before the next read: `period` while reads work, then doubling
    /// per failure up to a minute.
    pub fn next_delay(&self) -> Duration {
        let failures = self.state.lock().failures;
        if failures == 0 {
            return self.period;
        }
        (self.period * 2u32.pow(failures.min(10))).min(MAX_BACKOFF.max(self.period))
    }

    /// Last temperature (None while failing) and the device error, if any.
    pub fn snapshot(&self) -> (Option<f32>, Option<String>) {
        let s = self.state.lock();
        (s.temperature, s.error.clone())
    }

    pub fn error(&self) -> Option<String> {
        self.state.lock().error.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flags_after_repeated_failures_and_recovers() {
        let h = Health::new(Duration::from_secs(1));
        assert_eq!(h.record(Some(70.0)), None);
        assert_eq!(h.record(None), None);
        assert_eq!(h.record(None), None);
        let Some(Change::Stuck(msg)) = h.record(None) else {
            panic!()
        };
        assert!(msg.contains("3 temperature reads failed"), "{msg}");
        assert_eq!(h.record(None), None, "flagged once, not on every failure");
        assert_eq!(h.snapshot(), (None, Some(msg)));
        assert_eq!(h.record(Some(65.0)), Some(Change::Recovered));
        assert_eq!(h.snapshot(), (Some(65.0), None));
    }

    #[test]
    fn a_backend_without_temperature_is_not_flagged() {
        let h = Health::new(Duration::from_secs(1));
        for _ in 0..10 {
            assert_eq!(h.record(None), None);
        }
        assert_eq!(h.error(), None);
    }

    #[test]
    fn reads_back_off_while_failing() {
        let h = Health::new(Duration::from_secs(1));
        h.record(Some(70.0));
        assert_eq!(h.next_delay(), Duration::from_secs(1));
        let delays: Vec<u64> = (0..8)
            .map(|_| {
                h.record(None);
                h.next_delay().as_secs()
            })
            .collect();
        assert_eq!(delays, [2, 4, 8, 16, 32, 60, 60, 60]);
        h.record(Some(70.0));
        assert_eq!(h.next_delay(), Duration::from_secs(1));
    }

    #[test]
    fn a_hanging_read_flags_at_once() {
        let h = Health::new(Duration::from_secs(1));
        let Some(Change::Stuck(msg)) = h.hanging(HANG_AFTER) else {
            panic!()
        };
        assert!(msg.contains("blocking for 15 s"), "{msg}");
        assert_eq!(h.hanging(HANG_AFTER * 2), None);
        assert_eq!(h.record(Some(60.0)), Some(Change::Recovered));
    }
}
