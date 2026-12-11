//! Wyoming event framing (<https://github.com/OHF-Voice/wyoming>): a JSON
//! header line `{"type", "data"?, "data_length"?, "payload_length"?}`, then
//! `data_length` bytes of JSON merged over the header's `data`, then
//! `payload_length` bytes of payload (PCM audio for `audio-chunk`).

use serde_json::{Map, Value};
use tokio::io::{AsyncBufRead, AsyncBufReadExt, AsyncReadExt};

/// The protocol version halod follows, sent in every header as the Python
/// library sends its own.
pub const PROTOCOL_VERSION: &str = "1.12.0";
/// Longest header line accepted.
pub const MAX_HEADER: usize = 64 * 1024;
/// Most additional data accepted.
pub const MAX_DATA: usize = 1024 * 1024;
/// Largest payload accepted (an audio chunk is usually a few KB).
pub const MAX_PAYLOAD: usize = 16 * 1024 * 1024;

#[derive(Debug, Clone, PartialEq, Default)]
pub struct Event {
    pub kind: String,
    pub data: Map<String, Value>,
    pub payload: Vec<u8>,
}

#[derive(Debug, thiserror::Error)]
pub enum FrameError {
    /// The connection failed or closed in the middle of an event.
    #[error(transparent)]
    Io(#[from] std::io::Error),
    /// Bytes that are not a Wyoming event; the stream cannot be resynced.
    #[error("invalid Wyoming event: {0}")]
    Invalid(String),
}

impl Event {
    pub fn new(kind: &str) -> Self {
        Self {
            kind: kind.into(),
            ..Self::default()
        }
    }

    /// `data` is an object (anything else is dropped).
    pub fn with_data(kind: &str, data: Value) -> Self {
        let data = match data {
            Value::Object(m) => m,
            _ => Map::new(),
        };
        Self {
            kind: kind.into(),
            data,
            payload: Vec::new(),
        }
    }

    pub fn with_payload(mut self, payload: Vec<u8>) -> Self {
        self.payload = payload;
        self
    }

    /// A string field of `data`; None if missing, null or not a string.
    pub fn str(&self, key: &str) -> Option<&str> {
        self.data.get(key).and_then(Value::as_str)
    }

    /// An unsigned integer field of `data`.
    pub fn uint(&self, key: &str) -> Option<u64> {
        self.data.get(key).and_then(Value::as_u64)
    }

    /// The event as the Python library writes it: `data` after the header
    /// line, its length in `data_length`.
    pub fn encode(&self) -> Vec<u8> {
        let mut header = Map::new();
        header.insert("type".into(), Value::from(self.kind.as_str()));
        header.insert("version".into(), Value::from(PROTOCOL_VERSION));
        let data = (!self.data.is_empty()).then(|| serde_json::to_vec(&self.data).expect("JSON maps serialize"));
        if let Some(d) = &data {
            header.insert("data_length".into(), Value::from(d.len()));
        }
        if !self.payload.is_empty() {
            header.insert("payload_length".into(), Value::from(self.payload.len()));
        }
        let mut out = serde_json::to_vec(&header).expect("JSON maps serialize");
        out.push(b'\n');
        if let Some(d) = data {
            out.extend_from_slice(&d);
        }
        out.extend_from_slice(&self.payload);
        out
    }
}

/// Read the next event; None at the end of the stream (between events).
/// Blank lines between events are skipped.
pub async fn read_event<R: AsyncBufRead + Unpin>(r: &mut R) -> Result<Option<Event>, FrameError> {
    let mut line = Vec::new();
    loop {
        line.clear();
        let n = (&mut *r)
            .take(MAX_HEADER as u64 + 1)
            .read_until(b'\n', &mut line)
            .await?;
        if n == 0 {
            return Ok(None);
        }
        if line.len() > MAX_HEADER {
            return Err(FrameError::Invalid(format!(
                "header line longer than {MAX_HEADER} bytes"
            )));
        }
        if !line.trim_ascii().is_empty() {
            break;
        }
    }
    let header: Value =
        serde_json::from_slice(&line).map_err(|e| FrameError::Invalid(format!("header is not JSON: {e}")))?;
    let Value::Object(mut header) = header else {
        return Err(FrameError::Invalid("header is not a JSON object".into()));
    };
    let kind = match header.remove("type") {
        Some(Value::String(s)) if !s.is_empty() => s,
        _ => return Err(FrameError::Invalid("header has no \"type\"".into())),
    };
    let mut data = match header.remove("data") {
        None | Some(Value::Null) => Map::new(),
        Some(Value::Object(m)) => m,
        Some(_) => return Err(FrameError::Invalid(format!("{kind}: \"data\" is not an object"))),
    };
    let length = |key: &str, max: usize| -> Result<usize, FrameError> {
        match header.get(key) {
            None | Some(Value::Null) => Ok(0),
            Some(v) => match v.as_u64() {
                Some(n) if n as usize <= max => Ok(n as usize),
                Some(n) => Err(FrameError::Invalid(format!("{kind}: {key} {n} is over {max}"))),
                None => Err(FrameError::Invalid(format!("{kind}: {key} is not an integer"))),
            },
        }
    };
    let data_len = length("data_length", MAX_DATA)?;
    let payload_len = length("payload_length", MAX_PAYLOAD)?;
    if data_len > 0 {
        let mut buf = vec![0; data_len];
        r.read_exact(&mut buf).await?;
        match serde_json::from_slice(&buf) {
            Ok(Value::Object(extra)) => data.extend(extra),
            _ => return Err(FrameError::Invalid(format!("{kind}: data is not a JSON object"))),
        }
    }
    let mut payload = vec![0; payload_len];
    if payload_len > 0 {
        r.read_exact(&mut payload).await?;
    }
    Ok(Some(Event { kind, data, payload }))
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    async fn read_all(bytes: &[u8]) -> Vec<Result<Event, String>> {
        let mut r = bytes;
        let mut out = Vec::new();
        loop {
            match read_event(&mut r).await {
                Ok(Some(ev)) => out.push(Ok(ev)),
                Ok(None) => break,
                Err(e) => {
                    out.push(Err(e.to_string()));
                    break;
                }
            }
        }
        out
    }

    #[tokio::test]
    async fn encodes_like_the_python_library() {
        let ev = Event::with_data("transcript", json!({"text": "allume la lumière"}));
        let bytes = ev.encode();
        let text = String::from_utf8(bytes.clone()).unwrap();
        let (line, rest) = text.split_once('\n').unwrap();
        let header: Value = serde_json::from_str(line).unwrap();
        assert_eq!(
            header,
            json!({"type": "transcript", "version": PROTOCOL_VERSION, "data_length": rest.len()})
        );
        // UTF-8 as is, not \u escapes.
        assert_eq!(rest, r#"{"text":"allume la lumière"}"#);
        assert_eq!(read_all(&bytes).await, [Ok(ev)]);

        let bare = Event::new("describe").encode();
        assert_eq!(
            String::from_utf8(bare).unwrap(),
            format!("{{\"type\":\"describe\",\"version\":\"{PROTOCOL_VERSION}\"}}\n")
        );
    }

    #[tokio::test]
    async fn round_trips_a_chunk_with_payload() {
        let chunk = Event::with_data("audio-chunk", json!({"rate": 16000, "width": 2, "channels": 1}))
            .with_payload(vec![1, 0, 255, 127]);
        let mut stream = chunk.encode();
        stream.extend(Event::new("audio-stop").encode());
        let got = read_all(&stream).await;
        assert_eq!(got, [Ok(chunk), Ok(Event::new("audio-stop"))]);
    }

    #[tokio::test]
    async fn data_in_the_header_and_after_it_is_merged() {
        let stream = b"{\"type\":\"transcribe\",\"data\":{\"language\":\"en\",\"name\":\"a\"},\"data_length\":17}\n{\"language\":\"fr\"}";
        let got = read_all(stream).await;
        let ev = got[0].as_ref().unwrap();
        assert_eq!((ev.str("language"), ev.str("name")), (Some("fr"), Some("a")));
        // Header-only, nulls, a version, blank lines and no final newline.
        let stream = b"\n{\"type\":\"ping\",\"data\":null,\"payload_length\":null,\"version\":\"1.0.0\"}\r\n\n{\"type\":\"describe\"}";
        let got = read_all(stream).await;
        assert_eq!(got, [Ok(Event::new("ping")), Ok(Event::new("describe"))]);
    }

    #[tokio::test]
    async fn bad_input_is_refused() {
        let cases: [(&[u8], &str); 7] = [
            (b"not json\n", "header is not JSON"),
            (b"[1]\n", "not a JSON object"),
            (b"{\"data\":{}}\n", "no \"type\""),
            (b"{\"type\":\"x\",\"data\":3}\n", "\"data\" is not an object"),
            (
                b"{\"type\":\"x\",\"payload_length\":\"4\"}\n",
                "payload_length is not an integer",
            ),
            (b"{\"type\":\"x\",\"payload_length\":99999999999}\n", "is over"),
            (b"{\"type\":\"x\",\"data_length\":2}\n[]", "data is not a JSON object"),
        ];
        for (bytes, want) in cases {
            let got = read_all(bytes).await;
            let err = got.last().unwrap().as_ref().unwrap_err();
            assert!(err.contains(want), "{}: {err}", String::from_utf8_lossy(bytes));
        }
        let long = vec![b' '; MAX_HEADER + 10];
        let err = read_all(&long).await.pop().unwrap().unwrap_err();
        assert!(err.contains("longer than"), "{err}");
        // The stream ends inside the payload.
        let err = read_all(b"{\"type\":\"audio-chunk\",\"payload_length\":8}\n1234")
            .await
            .pop()
            .unwrap()
            .unwrap_err();
        assert!(err.contains("eof"), "{err}");
    }
}
