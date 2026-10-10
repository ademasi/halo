use serde::{Deserialize, Serialize};

use crate::{ModelInfo, RequestRecord, Status};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LogLevel {
    Error,
    Warn,
    Info,
    Debug,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LogLine {
    pub ts: u64,
    pub level: LogLevel,
    pub msg: String,
}

/// Everything `GET /halo/events` streams. On the wire each event is one SSE
/// message whose `event:` field is [`Event::name`] and whose `data:` is the
/// JSON of the payload ([`Event::data_json`]); [`Event::from_sse`] parses it
/// back. As plain JSON (e.g. `--json` output) it is adjacently tagged:
/// `{"event":"log","data":{…}}`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "event", content = "data", rename_all = "lowercase")]
pub enum Event {
    /// Full snapshot, every second.
    Status(Status),
    /// One model changed state.
    Model(ModelInfo),
    /// A request was created, progressed or finished.
    Request(RequestRecord),
    Log(LogLine),
}

impl Event {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Status(_) => "status",
            Self::Model(_) => "model",
            Self::Request(_) => "request",
            Self::Log(_) => "log",
        }
    }

    /// The SSE `data:` payload.
    pub fn data_json(&self) -> String {
        let r = match self {
            Self::Status(s) => serde_json::to_string(s),
            Self::Model(m) => serde_json::to_string(m),
            Self::Request(r) => serde_json::to_string(r),
            Self::Log(l) => serde_json::to_string(l),
        };
        r.expect("event payloads always serialize")
    }

    /// Rebuild an event from an SSE `event:` name and `data:` payload.
    pub fn from_sse(name: &str, data: &str) -> Result<Self, serde_json::Error> {
        let data: serde_json::Value = serde_json::from_str(data)?;
        serde_json::from_value(serde_json::json!({ "event": name, "data": data }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ModelKind, ModelState, round_trip};

    #[test]
    fn sse_round_trip() {
        let events = [
            Event::Log(LogLine {
                ts: 1,
                level: LogLevel::Warn,
                msg: "hot".into(),
            }),
            Event::Model(ModelInfo::new("qwen2.5-1.5b", ModelKind::Llm, ModelState::Loading)),
            Event::Request(RequestRecord::new("r", ModelKind::Llm, "qwen2.5-1.5b", "peer")),
        ];
        for ev in events {
            let back = Event::from_sse(ev.name(), &ev.data_json()).unwrap();
            assert_eq!(back, ev);
            round_trip(&ev);
        }
    }

    #[test]
    fn adjacent_tagging() {
        let ev = Event::Log(LogLine {
            ts: 5,
            level: LogLevel::Info,
            msg: "x".into(),
        });
        let v = serde_json::to_value(&ev).unwrap();
        assert_eq!(v["event"], "log");
        assert_eq!(v["data"]["level"], "info");
    }
}
