//! Serde types shared by `halod` and `halo`. No I/O lives here.
//!
//! Timestamps are Unix milliseconds (`u64`), durations seconds (`f32`).

mod audio;
mod error;
mod event;
mod model;
mod request;
mod status;
mod vision;

pub use audio::*;
pub use error::*;
pub use event::*;
pub use model::*;
pub use request::*;
pub use status::*;
pub use vision::*;

/// Current time as Unix milliseconds.
pub fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// `GET /health` → `{"status":"ok"}`.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Health {
    pub status: String,
}

impl Health {
    pub fn ok() -> Self {
        Self { status: "ok".into() }
    }
}

#[cfg(test)]
pub(crate) fn round_trip<T>(value: &T) -> T
where
    T: serde::Serialize + serde::de::DeserializeOwned + PartialEq + std::fmt::Debug,
{
    let json = serde_json::to_string(value).unwrap();
    let back: T = serde_json::from_str(&json).unwrap();
    assert_eq!(&back, value, "round trip through {json}");
    back
}
