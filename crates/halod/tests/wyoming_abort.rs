//! A Wyoming client that hangs up during its transcription aborts it. Its
//! own test binary: it slows the fake backend down for the whole process.

use std::time::Duration;

use halo_proto::RequestState;
use halod::Config;
use halod::wyoming::Event;
use serde_json::json;
use tokio::io::AsyncWriteExt;
use tokio::net::TcpStream;

#[tokio::test]
async fn hanging_up_mid_transcription_aborts_it() {
    // SAFETY: the only test in this binary, set before anything reads it.
    unsafe { std::env::set_var("HALO_FAKE_DELAY_MS", "300") };
    let cfg = Config {
        wyoming: Some(serde_json::from_value(json!({"listen": "127.0.0.1:0"})).unwrap()),
        ..Config::default()
    };
    let (_, state) = halod::fake_app(cfg);
    let addr = halod::wyoming::start(&state).await.unwrap().unwrap();

    let mut sock = TcpStream::connect(addr).await.unwrap();
    let format = json!({"rate": 16000, "width": 2, "channels": 1});
    let loud: Vec<u8> = (0..16_000 * 30)
        .flat_map(|i| (((i as f32 * 0.05).sin() * 8000.0) as i16).to_le_bytes())
        .collect();
    let mut bytes = Event::with_data("audio-start", format.clone()).encode();
    bytes.extend(Event::with_data("audio-chunk", format).with_payload(loud).encode());
    bytes.extend(Event::new("audio-stop").encode());
    sock.write_all(&bytes).await.unwrap();
    // Wait until the model works on it, then hang up.
    let running = || {
        state
            .manager
            .status()
            .active
            .iter()
            .any(|r| r.state == RequestState::Running)
    };
    for _ in 0..200 {
        if running() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert!(running(), "the transcription started");
    drop(sock);
    for _ in 0..300 {
        if let Some(r) = state.manager.status().recent.first() {
            assert_eq!(r.state, RequestState::Aborted, "{r:?}");
            // 3 windows of 300 ms: aborted after the first or second.
            return;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    panic!("the request did not end");
}
