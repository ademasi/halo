//! The Wyoming server on the fake backend, driven the way Home Assistant's
//! `wyoming` integration drives it (`transcribe` with a language,
//! `audio-start`, 16 kHz s16 mono chunks, `audio-stop`, read until
//! `transcript`), plus the streaming events, other formats, errors and
//! several clients at once. The fake model answers "fake segment <i>" per
//! loud 10 s window.

use std::net::SocketAddr;
use std::time::Duration;

use halo_proto::{ModelKind, RequestRecord, RequestState};
use halod::wyoming::{Event, read_event};
use halod::{AppState, Config};
use serde_json::{Value, json};
use tokio::io::{AsyncWriteExt, BufReader};
use tokio::net::TcpStream;
use tokio::net::tcp::{OwnedReadHalf, OwnedWriteHalf};

async fn server(wyoming: Value) -> (SocketAddr, AppState) {
    let mut cfg = Config {
        token: "secret".into(),
        ..Config::default()
    };
    cfg.wyoming = Some(serde_json::from_value(wyoming).unwrap());
    let (_, state) = halod::fake_app(cfg);
    let addr = halod::wyoming::start(&state).await.unwrap().unwrap();
    (addr, state)
}

async fn default_server() -> (SocketAddr, AppState) {
    server(json!({"listen": "127.0.0.1:0"})).await
}

struct Client {
    rd: BufReader<OwnedReadHalf>,
    wr: OwnedWriteHalf,
}

impl Client {
    async fn connect(addr: SocketAddr) -> Self {
        let (rd, wr) = TcpStream::connect(addr).await.unwrap().into_split();
        Self {
            rd: BufReader::new(rd),
            wr,
        }
    }

    async fn send(&mut self, ev: Event) {
        self.wr.write_all(&ev.encode()).await.unwrap();
    }

    async fn send_json(&mut self, kind: &str, data: Value) {
        self.send(Event::with_data(kind, data)).await;
    }

    async fn recv(&mut self) -> Option<Event> {
        tokio::time::timeout(Duration::from_secs(10), read_event(&mut self.rd))
            .await
            .expect("an answer within 10 s")
            .unwrap()
    }

    /// Events until (and with) `last`.
    async fn until(&mut self, last: &str) -> Vec<Event> {
        let mut out = Vec::new();
        loop {
            let ev = self
                .recv()
                .await
                .unwrap_or_else(|| panic!("closed before {last}: {out:?}"));
            let done = ev.kind == last;
            out.push(ev);
            if done {
                return out;
            }
        }
    }

    /// What Home Assistant sends for one command: `seconds` of s16 audio
    /// at `rate` Hz and `channels`, in 1024-frame chunks; `loud` audio
    /// is a tone the fake model hears.
    async fn speak(&mut self, transcribe: Value, rate: u32, channels: u16, seconds: f32, loud: bool) {
        let format = json!({"rate": rate, "width": 2, "channels": channels});
        self.send_json("transcribe", transcribe).await;
        self.send_json("audio-start", format.clone()).await;
        let frames = (rate as f32 * seconds) as usize;
        let pcm = pcm_s16(frames, channels, loud);
        for chunk in pcm.chunks(1024 * 2 * channels as usize) {
            self.send(Event::with_data("audio-chunk", format.clone()).with_payload(chunk.to_vec()))
                .await;
        }
        self.send_json("audio-stop", json!({})).await;
    }
}

fn pcm_s16(frames: usize, channels: u16, loud: bool) -> Vec<u8> {
    (0..frames)
        .flat_map(|i| {
            let v = if loud {
                ((i as f32 * 0.05).sin() * 8000.0) as i16
            } else {
                0
            };
            std::iter::repeat_n(v, channels as usize)
        })
        .flat_map(i16::to_le_bytes)
        .collect()
}

fn kinds(events: &[Event]) -> Vec<&str> {
    events.iter().map(|e| e.kind.as_str()).collect()
}

/// The newest finished request.
fn last_record(state: &AppState) -> RequestRecord {
    state.manager.status().recent[0].clone()
}

#[tokio::test]
async fn describe_lists_the_asr_models() {
    let (addr, state) = server(json!({"listen": "127.0.0.1:0", "model": "whisper-tiny"})).await;
    let mut c = Client::connect(addr).await;
    c.send(Event::new("describe")).await;
    let info = c.recv().await.unwrap();
    assert_eq!(info.kind, "info");
    let asr = info.data["asr"].as_array().unwrap();
    assert_eq!(asr.len(), 1);
    let program = &asr[0];
    assert_eq!(
        (
            &program["name"],
            &program["installed"],
            &program["requires_external_vad"]
        ),
        (&json!("halod"), &json!(true), &json!(true))
    );
    assert_eq!(program["version"], env!("CARGO_PKG_VERSION"));
    let models = program["models"].as_array().unwrap();
    let names: Vec<&str> = models.iter().map(|m| m["name"].as_str().unwrap()).collect();
    assert_eq!(
        names,
        ["whisper-tiny", "whisper-small", "whisper-base"],
        "the default first"
    );
    for m in models {
        assert_eq!(m["installed"], true);
        assert!(m["attribution"]["url"].as_str().unwrap().starts_with("https://"));
        let langs = m["languages"].as_array().unwrap();
        assert!(langs.contains(&json!("fr")) && langs.contains(&json!("en")), "{m}");
    }
    for other in ["tts", "handle", "intent", "wake", "mic", "snd"] {
        assert_eq!(info.data[other], json!([]), "{other}");
    }
    // The listener shows in the status, with this connection.
    let w = state.manager.status().wyoming.unwrap();
    assert_eq!(
        (w.listen, w.model, w.connections),
        (addr.to_string(), "whisper-tiny".into(), 1)
    );

    c.send_json("ping", json!({"text": "hi"})).await;
    let pong = c.recv().await.unwrap();
    assert_eq!((pong.kind.as_str(), pong.str("text")), ("pong", Some("hi")));
    drop(c);
    for _ in 0..100 {
        if state.manager.status().wyoming.unwrap().connections == 0 {
            return;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    panic!("the connection count did not go back to 0");
}

#[tokio::test]
async fn a_command_the_way_home_assistant_sends_it() {
    let (addr, state) = default_server().await;
    let mut c = Client::connect(addr).await;
    c.speak(json!({"language": "fr"}), 16_000, 1, 25.0, true).await;
    let events = c.until("transcript-stop").await;
    assert_eq!(
        kinds(&events),
        [
            "transcript-start",
            "transcript-chunk",
            "transcript-chunk",
            "transcript-chunk",
            "transcript",
            "transcript-stop"
        ]
    );
    assert_eq!(events[0].str("language"), Some("fr"));
    // Each chunk is the transcript so far.
    assert_eq!(events[2].str("text"), Some("fake segment 0 fake segment 1"));
    let transcript = &events[4];
    assert_eq!(
        Value::Object(transcript.data.clone()),
        json!({"text": "fake segment 0 fake segment 1 fake segment 2", "language": "fr"})
    );
    let r = last_record(&state);
    assert_eq!(
        (r.kind, r.model.as_str(), r.state),
        (ModelKind::Asr, "whisper-small", RequestState::Done)
    );
    assert!(r.peer.starts_with("wyoming 127.0.0.1:"), "{}", r.peer);
    assert_eq!(r.audio_s, Some(25.0));

    // The same connection takes another request, with a named model and a
    // regional language code; silence transcribes to nothing.
    c.speak(
        json!({"name": "Whisper-Tiny", "language": "en-US"}),
        16_000,
        1,
        3.0,
        false,
    )
    .await;
    let events = c.until("transcript-stop").await;
    assert_eq!(kinds(&events), ["transcript-start", "transcript", "transcript-stop"]);
    assert_eq!(
        Value::Object(events[1].data.clone()),
        json!({"text": "", "language": "en"})
    );
    assert_eq!(last_record(&state).model, "whisper-tiny");
}

#[tokio::test]
async fn other_rates_widths_and_no_transcribe_event() {
    let (addr, state) = default_server().await;
    let mut c = Client::connect(addr).await;
    // 48 kHz stereo, chunks without audio-start, no transcribe.
    let format = json!({"rate": 48_000, "width": 2, "channels": 2});
    let pcm = pcm_s16(48_000 * 12, 2, true);
    for chunk in pcm.chunks(4001) {
        // Frames split across chunks.
        c.send(Event::with_data("audio-chunk", format.clone()).with_payload(chunk.to_vec()))
            .await;
    }
    c.send(Event::new("audio-stop")).await;
    let events = c.until("transcript-stop").await;
    let transcript = events.iter().find(|e| e.kind == "transcript").unwrap();
    assert_eq!(
        Value::Object(transcript.data.clone()),
        json!({"text": "fake segment 0 fake segment 1"}),
        "no language asked, none answered"
    );
    assert_eq!(last_record(&state).audio_s, Some(12.0));

    // A command with no audio at all.
    c.send_json("transcribe", json!({})).await;
    c.send_json("audio-start", json!({"rate": 16000, "width": 2, "channels": 1}))
        .await;
    c.send(Event::new("audio-stop")).await;
    let events = c.until("transcript-stop").await;
    assert_eq!(events[1].str("text"), Some(""));
}

#[tokio::test]
async fn refusals_are_error_events() {
    let (addr, _state) = default_server().await;
    let mut c = Client::connect(addr).await;
    // A model of another kind: one error, the audio is ignored.
    c.speak(json!({"name": "qwen3-vl-2b"}), 16_000, 1, 1.0, true).await;
    let err = c.recv().await.unwrap();
    assert_eq!(err.kind, "error");
    assert_eq!(
        err.str("text"),
        Some("model qwen3-vl-2b is a vlm model, not a transcription model")
    );
    assert_eq!(err.str("code"), Some("invalid_request_error"));
    // A bad format.
    c.send_json("audio-start", json!({"rate": 16000, "width": 7, "channels": 1}))
        .await;
    let err = c.recv().await.unwrap();
    assert!(err.str("text").unwrap().contains("width 7"), "{err:?}");
    c.send(Event::new("audio-stop")).await;
    // The connection still works, and an unknown model name gets the default.
    c.speak(json!({"name": "no-such-model"}), 16_000, 1, 2.0, true).await;
    let events = c.until("transcript-stop").await;
    assert_eq!(events[events.len() - 2].str("text"), Some("fake segment 0"));
    // A rate change mid-stream.
    c.send_json("audio-start", json!({"rate": 16000, "width": 2, "channels": 1}))
        .await;
    c.send(Event::with_data("audio-chunk", json!({"rate": 8000, "width": 2, "channels": 1})).with_payload(vec![0; 64]))
        .await;
    let err = c.recv().await.unwrap();
    assert!(err.str("text").unwrap().contains("changed mid-stream"), "{err:?}");
    c.send(Event::new("audio-stop")).await;
    // Garbage: an error, then the server hangs up.
    c.wr.write_all(b"this is not json\n").await.unwrap();
    let err = c.recv().await.unwrap();
    assert!(err.str("text").unwrap().starts_with("invalid Wyoming event"), "{err:?}");
    assert!(c.recv().await.is_none(), "closed");
}

#[tokio::test]
async fn several_clients_at_once() {
    let (addr, state) = default_server().await;
    let clients = (0..6).map(|i| async move {
        let mut c = Client::connect(addr).await;
        c.speak(json!({"language": "en"}), 16_000, 1, 1.0 + 10.0 * (i % 3) as f32, true)
            .await;
        let events = c.until("transcript-stop").await;
        let text = events[events.len() - 2].str("text").unwrap().to_owned();
        (i, text)
    });
    for (i, text) in futures::future::join_all(clients).await {
        let want: Vec<String> = (0..=(i % 3)).map(|n| format!("fake segment {n}")).collect();
        assert_eq!(text, want.join(" "), "client {i}");
    }
    let status = state.manager.status();
    let done = status
        .recent
        .iter()
        .filter(|r| r.peer.starts_with("wyoming ") && r.state == RequestState::Done)
        .count();
    assert_eq!(done, 6);
}

#[tokio::test]
async fn off_without_the_section() {
    let (_, state) = halod::fake_app(Config::default());
    assert_eq!(halod::wyoming::start(&state).await.unwrap(), None);
    assert_eq!(state.manager.status().wyoming, None);
}
