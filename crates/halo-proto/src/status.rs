use serde::{Deserialize, Serialize};

use crate::{ModelInfo, RequestRecord};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeviceStatus {
    /// e.g. "HAILO10H"; "FAKE" on the fake backend.
    pub arch: String,
    pub fw: String,
    #[serde(default)]
    pub temperature_c: Option<f32>,
    pub host_mem_available_mb: u64,
    pub host_mem_total_mb: u64,
    /// Device memory the loaded models take, in MB. An estimate from the
    /// catalog and HEF sizes, not a reading.
    #[serde(default)]
    pub mem_used_est_mb: u64,
    /// Device memory in use in MB as the device reports it (models and its
    /// own runtime together), read every ~10 s; None if it cannot be read.
    #[serde(default)]
    pub mem_used_mb: Option<u64>,
    /// The accelerator's own memory in MB: the reading's total (7221 on the
    /// Hailo-10H) or the nominal size (8192).
    #[serde(default)]
    pub mem_total_mb: Option<u64>,
    /// Network groups ("core ops") halod's loaded models take on the
    /// device, and how many it may use: the device's 26 (shared by every
    /// process on it) minus the configured reserve. 0 of 0 from older
    /// servers.
    #[serde(default)]
    pub network_groups_used: u32,
    #[serde(default)]
    pub network_groups_max: u32,
    /// Device memory a new load may take now, in MB: the total minus what
    /// is in use (the reading, else the estimate) minus the reserve the
    /// budget keeps. None if the total is unknown.
    #[serde(default)]
    pub mem_free_mb: Option<u64>,
    /// Set while the device does not answer; loads are refused meanwhile.
    #[serde(default)]
    pub error: Option<String>,
}

/// `GET /halo/status`, and the payload of the `status` SSE event.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Status {
    /// halod version.
    pub version: String,
    pub uptime_s: u64,
    /// halod's process id and start time (Unix ms): a change means halod
    /// restarted.
    #[serde(default)]
    pub pid: u32,
    #[serde(default)]
    pub started_at: u64,
    /// halod's resident memory (VmRSS) in MB.
    #[serde(default)]
    pub rss_mb: u64,
    /// Set once halod has decided to restart (to free the device, see
    /// `POST /halo/models/{id}/unload`): why. New requests get 503 until the
    /// new process answers.
    #[serde(default)]
    pub restarting: Option<String>,
    pub device: DeviceStatus,
    pub models: Vec<ModelInfo>,
    /// Queued and running requests, oldest first.
    pub active: Vec<RequestRecord>,
    /// Finished requests, newest first.
    pub recent: Vec<RequestRecord>,
    /// The Wyoming speech-to-text listener, when it is on.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wyoming: Option<WyomingStatus>,
}

/// halod's Wyoming listener (Home Assistant's Assist speech-to-text).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WyomingStatus {
    /// The address it listens on, e.g. `127.0.0.1:10300`.
    pub listen: String,
    /// ASR model for requests that name none.
    pub model: String,
    /// Clients connected now.
    #[serde(default)]
    pub connections: u32,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ModelKind, ModelState, round_trip};

    #[test]
    fn status_round_trips() {
        let s = Status {
            version: "0.1.0".into(),
            uptime_s: 12,
            device: DeviceStatus {
                arch: "HAILO10H".into(),
                fw: "5.4.0".into(),
                temperature_c: Some(71.5),
                host_mem_available_mb: 2900,
                host_mem_total_mb: 8060,
                mem_used_est_mb: 3400,
                mem_used_mb: Some(5217),
                mem_total_mb: Some(7221),
                network_groups_used: 17,
                network_groups_max: 26,
                mem_free_mb: Some(1748),
                error: None,
            },
            pid: 42,
            started_at: 1_700_000_000_000,
            rss_mb: 77,
            restarting: Some("unload qwen3-vl-2b".into()),
            models: vec![ModelInfo::new("yolov8n", ModelKind::Detect, ModelState::Unloaded)],
            active: vec![],
            recent: vec![],
            wyoming: Some(WyomingStatus {
                listen: "127.0.0.1:10300".into(),
                model: "fluid-speech-pro".into(),
                connections: 1,
            }),
        };
        round_trip(&s);
    }

    #[test]
    fn older_servers_parse() {
        let s: Status = serde_json::from_str(
            r#"{"version":"0.1.0","uptime_s":1,"device":{"arch":"FAKE","fw":"0","host_mem_available_mb":1,"host_mem_total_mb":2},"models":[],"active":[],"recent":[]}"#,
        )
        .unwrap();
        assert_eq!((s.pid, s.rss_mb, s.restarting, s.device.error), (0, 0, None, None));
        assert_eq!(s.device.mem_used_mb, None);
        assert_eq!((s.device.network_groups_used, s.device.network_groups_max), (0, 0));
        assert_eq!(s.device.mem_free_mb, None);
        assert_eq!(s.wyoming, None);
    }
}
