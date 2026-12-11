//! Model manager behaviour on scripted and fake devices: aliasing, queueing,
//! vision lanes, the one-LLM rule, restarts instead of GenAI unloads, idle
//! unload of vision nets, the RAM guard, abort, panics, device health and
//! pinned-model retries.

mod manager_common;

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use halo_hailo::{Error, Finish};
use halo_proto::{ModelKind, ModelState, RequestState, VisionTask};
use halod::Config;
use halod::config::ModelSpec;
use halod::manager::{JobEvent, JobOutput, ManagerError, Options};
use manager_common::*;

const LONG: Duration = Duration::from_secs(5);

#[tokio::test]
async fn aliases_resolve_to_the_configured_defaults() {
    let (m, _) = manager(Config::default(), halo_hailo::open_fake(), test_options());
    let r = |name: &str, images: bool| m.resolve(name, images).unwrap();
    // Qwen3-VL-2B answers every chat and image request by default.
    for name in ["gpt-4o", "claude-sonnet-4-5", "", "some-unknown-model", "default"] {
        assert_eq!(r(name, false), "qwen3-vl-2b", "{name}");
        assert_eq!(r(name, true), "qwen3-vl-2b", "{name}");
    }
    assert_eq!(r("whisper-1", false), "whisper-small");
    assert_eq!(r("whisper-v3", false), "whisper-small");
    assert_eq!(r("gpt-4o-transcribe", false), "whisper-small");
    assert_eq!(r("whisper-tiny", false), "whisper-tiny");
    // Hailo's own names are aliases, matched case-insensitively.
    assert_eq!(r("qwen3-vl-2b-instruct", false), "qwen3-vl-2b");
    assert_eq!(r("Qwen3-1.7B-Instruct", false), "qwen3-1.7b");
    assert_eq!(r("qwen3-1.7b", false), "qwen3-1.7b");
    // A text-only model asked to look at an image goes to the VLM.
    assert_eq!(r("qwen3-1.7b", true), "qwen3-vl-2b");
    assert_eq!(r("yolov8n", false), "yolov8n");
}

#[tokio::test]
async fn one_job_at_a_time_per_model_fifo_and_models_run_concurrently() {
    let device = Arc::new(TestDevice::default());
    let (m, _) = manager(llm_config(&["a"]), device.clone(), test_options());
    m.load("a").await.unwrap();
    m.load("yolo1").await.unwrap();

    let mut handles = Vec::new();
    for tag in ["a1", "a2", "a3"] {
        handles.push(m.submit("a", chat(tag), "t".into()).await.unwrap());
    }
    handles.push(m.submit("yolo1", detect(), "t".into()).await.unwrap());
    let queued = m.models().into_iter().find(|i| i.id == "a").unwrap().queue_len;
    assert!(queued >= 1, "a's later jobs wait in its queue");
    for h in handles {
        h.finish().await.unwrap();
    }

    let log = device.log.lock().clone();
    let a: Vec<&str> = log.iter().filter(|l| l.contains(" a ")).map(String::as_str).collect();
    assert_eq!(
        a,
        [
            "start a a1",
            "end a a1",
            "start a a2",
            "end a a2",
            "start a a3",
            "end a a3"
        ],
        "{log:?}"
    );
    let pos = |entry: &str| log.iter().position(|l| l == entry).unwrap();
    assert!(pos("start yolo1") < pos("end a a1"), "the net ran alongside a: {log:?}");
}

#[tokio::test]
async fn a_vision_net_runs_concurrency_requests_at_once_genai_one() {
    let device = Arc::new(TestDevice {
        job_time: Duration::from_millis(300),
        ..TestDevice::default()
    });
    let mut cfg = llm_config(&["a"]);
    cfg.models[0].concurrency = Some(4); // ignored: GenAI runs one at a time
    cfg.models[2].concurrency = Some(1); // yolo2
    let (m, _) = manager(cfg, device.clone(), test_options());
    m.load("yolo1").await.unwrap();
    assert_eq!(device.lanes.load(Ordering::SeqCst), 3, "yolo1 has 4 lanes");

    // Four requests run together on yolo1's four lanes.
    let t0 = std::time::Instant::now();
    let mut handles = Vec::new();
    for _ in 0..4 {
        handles.push(m.submit("yolo1", detect(), "t".into()).await.unwrap());
    }
    for h in handles {
        h.finish().await.unwrap();
    }
    assert_eq!(device.most_inferring.load(Ordering::SeqCst), 4);
    assert!(t0.elapsed() < Duration::from_millis(1100), "{:?}", t0.elapsed());

    // The net stays busy until its last running request ends.
    let first = m.submit("yolo1", detect(), "t".into()).await.unwrap();
    tokio::time::sleep(Duration::from_millis(150)).await;
    let second = m.submit("yolo1", detect(), "t".into()).await.unwrap();
    first.finish().await.unwrap();
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert_eq!(state_of(&m, "yolo1"), ModelState::Busy, "the second still runs");
    second.finish().await.unwrap();
    assert_eq!(state_of(&m, "yolo1"), ModelState::Ready);

    // Closing the net closes every lane.
    m.unload("yolo1").await.unwrap();
    assert_eq!(device.lanes.load(Ordering::SeqCst), 0);
    assert_eq!(device.live.load(Ordering::SeqCst), 0);

    // concurrency 1, and any GenAI model: one at a time, in order.
    device.log.lock().clear();
    device.most_inferring.store(0, Ordering::SeqCst);
    let mut handles = Vec::new();
    for tag in ["a1", "a2"] {
        handles.push(m.submit("a", chat(tag), "t".into()).await.unwrap());
    }
    for _ in 0..2 {
        handles.push(m.submit("yolo2", detect(), "t".into()).await.unwrap());
    }
    for h in handles {
        h.finish().await.unwrap();
    }
    assert_eq!(device.lanes.load(Ordering::SeqCst), 0, "yolo2 has one lane");
    assert_eq!(device.most_inferring.load(Ordering::SeqCst), 1);
    let log = device.log.lock().clone();
    let only = |what: &str| -> Vec<String> { log.iter().filter(|l| l.contains(what)).cloned().collect() };
    assert_eq!(
        only(" a "),
        ["start a a1", "end a a1", "start a a2", "end a a2"],
        "{log:?}"
    );
    assert_eq!(
        only("yolo2"),
        ["start yolo2", "end yolo2", "start yolo2", "end yolo2"],
        "{log:?}"
    );
}

#[tokio::test]
async fn a_second_llm_is_refused_not_swapped() {
    let device = Arc::new(TestDevice::default());
    let mut cfg = llm_config(&["a", "b"]);
    cfg.models.push(halod::config::ModelSpec::new(
        "asr",
        halo_proto::ModelKind::Asr,
        "asr.hef",
    ));
    let (m, _) = manager(cfg, device.clone(), test_options());
    m.load("a").await.unwrap();
    let err = m.submit("b", chat("b1"), "t".into()).await.err().unwrap();
    let ManagerError::LlmSlotTaken { ref model, ref holder } = err else {
        panic!("{err:?}")
    };
    assert_eq!((model.as_str(), holder.as_str()), ("b", "a"));
    assert_eq!(err.status_code(), axum::http::StatusCode::CONFLICT);
    assert!(err.to_string().starts_with("a is loaded; unload it first"), "{err}");
    assert_eq!(
        m.status().recent[0].state,
        RequestState::Failed,
        "the request is on record"
    );
    assert_eq!(state_of(&m, "a"), ModelState::Ready);
    assert_eq!(state_of(&m, "b"), ModelState::Unloaded);
    // Whisper and vision nets load next to the LLM.
    m.load("asr").await.unwrap();
    m.load("yolo1").await.unwrap();
    assert_eq!(device.opens.load(Ordering::SeqCst), 1, "b was never opened");
}

#[tokio::test]
async fn unloading_a_genai_model_restarts_halod_after_its_requests() {
    let device = Arc::new(TestDevice {
        job_time: Duration::from_millis(200),
        ..TestDevice::default()
    });
    let (m, _) = manager(llm_config(&["a"]), device.clone(), test_options());
    m.load("yolo1").await.unwrap();
    let mut running = m.submit("a", chat("one"), "t".into()).await.unwrap();
    first_delta(&mut running).await;
    let queued = m.submit("a", chat("two"), "t".into()).await.unwrap();

    let (info, why) = m.unload("a").await.unwrap();
    assert_eq!(why.as_deref(), Some("unload a"));
    assert_eq!(info.state, ModelState::Busy, "never closed in-process");
    assert_eq!(m.status().restarting.as_deref(), Some("unload a"));
    // New work is turned away until the new process answers.
    let err = m.submit("a", chat("three"), "t".into()).await.err().unwrap();
    assert!(matches!(err, ManagerError::Restarting(_)), "{err:?}");
    assert_eq!(err.status_code(), axum::http::StatusCode::SERVICE_UNAVAILABLE);
    assert!(matches!(m.load("yolo2").await, Err(ManagerError::Restarting(_))));

    let restart = tokio::spawn({
        let m = m.clone();
        async move { m.recycle_requested().await }
    });
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert!(!restart.is_finished(), "waits for the running and queued requests");
    running.finish().await.unwrap();
    queued.finish().await.unwrap();
    assert_eq!(tokio::time::timeout(LONG, restart).await.unwrap().unwrap(), "unload a");
    assert_eq!(
        device.live.load(Ordering::SeqCst),
        2,
        "a and yolo1 stay open until shutdown"
    );
    m.shutdown(LONG).await;
    assert_eq!(device.live.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn unloading_what_is_not_loaded_does_nothing() {
    let (m, _) = manager(llm_config(&["a"]), Arc::new(TestDevice::default()), test_options());
    let (info, why) = m.unload("a").await.unwrap();
    assert_eq!((info.state, why), (ModelState::Unloaded, None));
    assert!(m.status().restarting.is_none());
}

#[tokio::test]
async fn idle_vision_nets_unload_and_idle_genai_restarts_halod() {
    let mut cfg = llm_config(&["a"]);
    cfg.vision_idle_unload_s = 1;
    cfg.genai_idle_recycle_s = 2;
    let (m, _) = manager(cfg, Arc::new(TestDevice::default()), test_options());
    m.start();
    m.load("a").await.unwrap();
    m.load("yolo1").await.unwrap();
    tokio::time::sleep(Duration::from_millis(500)).await;
    assert_eq!(state_of(&m, "yolo1"), ModelState::Ready, "not idle long enough yet");
    wait_for("the net's idle unload", LONG, || {
        state_of(&m, "yolo1") == ModelState::Unloaded
    })
    .await;
    assert_eq!(state_of(&m, "a"), ModelState::Ready, "GenAI models are never unloaded");
    assert!(m.status().restarting.is_none());
    let why = tokio::time::timeout(LONG, m.recycle_requested()).await.unwrap();
    assert_eq!(why, "idle for 2s");
    assert_eq!(state_of(&m, "a"), ModelState::Ready);
}

#[tokio::test]
async fn a_running_request_or_a_pinned_model_keeps_halod_up() {
    let device = Arc::new(TestDevice {
        job_time: Duration::from_millis(1500),
        ..TestDevice::default()
    });
    let mut cfg = llm_config(&["a", "pinned"]);
    cfg.genai_idle_recycle_s = 1;
    cfg.models[1].kind = halo_proto::ModelKind::Asr;
    cfg.models[1].pinned = true;
    let (m, _) = manager(cfg, device, test_options());
    m.start();
    wait_for("the pinned load", LONG, || state_of(&m, "pinned") == ModelState::Ready).await;
    tokio::time::sleep(Duration::from_millis(1300)).await;
    assert!(m.status().restarting.is_none(), "a pinned model is never idle");

    let mut cfg = llm_config(&["a"]);
    cfg.genai_idle_recycle_s = 1;
    let device = Arc::new(TestDevice {
        job_time: Duration::from_millis(1500),
        ..TestDevice::default()
    });
    let (m, _) = manager(cfg, device, test_options());
    m.start();
    let h = m.submit("a", chat("long"), "t".into()).await.unwrap();
    tokio::time::sleep(Duration::from_millis(1200)).await;
    assert!(m.status().restarting.is_none(), "busy, not idle");
    h.finish().await.unwrap();
    wait_for("the idle restart", LONG, || m.status().restarting.is_some()).await;
}

#[tokio::test]
async fn ram_guard_unloads_idle_vision_nets_lru_never_genai_then_refuses() {
    // Every open model takes 350 MB of the 1000 MB the host has.
    let device = Arc::new(TestDevice {
        job_time: Duration::from_millis(400),
        ..TestDevice::default()
    });
    let live = device.live.clone();
    let mut opts = test_options();
    opts.ram_guard = true;
    opts.meminfo = Arc::new(move || {
        let used = 350 * live.load(Ordering::SeqCst).max(0) as u64;
        (1000u64.saturating_sub(used), 8000)
    });
    let mut cfg = llm_config(&["a"]);
    cfg.min_free_mb = 300;
    let (m, _) = manager(cfg, device.clone(), opts);

    m.load("yolo1").await.unwrap(); // 1000 → 650
    m.load("yolo2").await.unwrap(); // 650 → 300
    // yolo3 needs 100 + 300 free: yolo1 (least recently used) has to go.
    m.load("yolo3").await.unwrap();
    assert_eq!(state_of(&m, "yolo1"), ModelState::Unloaded);
    assert_eq!(state_of(&m, "yolo2"), ModelState::Ready);
    m.load("a").await.unwrap(); // evicts yolo2
    assert_eq!(state_of(&m, "yolo2"), ModelState::Unloaded);

    m.load("yolo1").await.unwrap(); // evicts yolo3
    assert_eq!(state_of(&m, "yolo3"), ModelState::Unloaded);
    // With yolo1 busy only the LLM could go, and it is never evicted.
    let busy = m.submit("yolo1", detect(), "t".into()).await.unwrap();
    let err = m.load("yolo2").await.unwrap_err();
    let ManagerError::OutOfMemory {
        need_mb,
        available_mb,
        min_free_mb,
        ..
    } = err
    else {
        panic!("{err:?}")
    };
    assert_eq!((need_mb, available_mb, min_free_mb), (100, 300, 300));
    assert_eq!(err.status_code(), axum::http::StatusCode::SERVICE_UNAVAILABLE);
    assert!(err.to_string().contains("300 MB must stay free"), "{err}");
    assert_eq!(state_of(&m, "a"), ModelState::Ready);
    busy.finish().await.unwrap();
}

/// `llm_config(&["a"])` plus a pose net `pose1` (100 MB like the others).
fn with_pose_net() -> Config {
    let mut cfg = llm_config(&["a"]);
    cfg.models.push(ModelSpec {
        host_mb: Some(100),
        device_mb: Some(1000),
        ..ModelSpec::new("pose1", ModelKind::Pose, "pose1.hef")
    });
    cfg
}

#[tokio::test]
async fn pose_nets_serve_then_unload_when_idle_or_short_of_ram_like_detectors() {
    let mut cfg = with_pose_net();
    cfg.vision_idle_unload_s = 1;
    let (m, _) = manager(cfg, Arc::new(TestDevice::default()), test_options());
    m.start();
    let job = halod::manager::Job::Vision {
        task: VisionTask::Pose,
        image: image::RgbImage::new(64, 48),
        threshold: None,
        top_k: None,
    };
    let out = m
        .submit("pose1", job, "t".into())
        .await
        .unwrap()
        .finish()
        .await
        .unwrap();
    let JobOutput::Vision(v) = out else { panic!("{out:?}") };
    assert_eq!(v["poses"].as_array().map(Vec::len), Some(1), "{v}");
    assert!(m.submit("pose1", detect(), "t".into()).await.is_err(), "not a detector");
    wait_for("the pose net's idle unload", LONG, || {
        state_of(&m, "pose1") == ModelState::Unloaded
    })
    .await;

    // Every open net takes 350 MB of 1000: the idle pose net, least recently
    // used, makes room for a third.
    let device = Arc::new(TestDevice::default());
    let live = device.live.clone();
    let mut opts = test_options();
    opts.ram_guard = true;
    opts.meminfo = Arc::new(move || {
        (
            1000u64.saturating_sub(350 * live.load(Ordering::SeqCst).max(0) as u64),
            8000,
        )
    });
    let mut cfg = with_pose_net();
    cfg.min_free_mb = 300;
    let (m, _) = manager(cfg, device, opts);
    m.load("pose1").await.unwrap();
    // Loads stamp `last_used` in ms; keep the two apart.
    tokio::time::sleep(Duration::from_millis(5)).await;
    m.load("yolo1").await.unwrap();
    m.load("yolo2").await.unwrap();
    assert_eq!(state_of(&m, "pose1"), ModelState::Unloaded);
    assert_eq!(state_of(&m, "yolo1"), ModelState::Ready);
}

#[tokio::test]
async fn abort_stops_a_running_job_and_removes_a_queued_one() {
    let (m, _) = manager(Config::default(), halo_hailo::open_fake(), test_options());
    let long = "w ".repeat(300);
    let mut running = m.submit("qwen3-vl-2b", chat(&long), "t".into()).await.unwrap();
    let queued = m.submit("qwen3-vl-2b", chat("x y"), "t".into()).await.unwrap();
    first_delta(&mut running).await;

    assert!(m.abort(&queued.id));
    let out = tokio::time::timeout(Duration::from_millis(500), queued.finish())
        .await
        .expect("a queued job fails right away, not after the running one");
    assert_eq!(out.unwrap_err(), Error::Aborted);

    assert!(m.abort(&running.id));
    let mut stats = None;
    while let Some(ev) = running.events.recv().await {
        if let JobEvent::Done(JobOutput::Chat(s)) = ev {
            stats = Some(s);
        }
    }
    let stats = stats.unwrap();
    assert_eq!(stats.finish, Finish::Aborted);
    assert!(stats.completion_tokens < 300);

    let recent = m.status().recent;
    assert_eq!(recent.len(), 2);
    assert!(recent.iter().all(|r| r.state == RequestState::Aborted));
    assert!(
        recent
            .iter()
            .any(|r| r.error.as_deref() == Some("aborted while queued"))
    );
    assert!(!m.abort(&running.id), "finished requests cannot be aborted");
    assert!(!m.abort("req_nope"));
    assert_eq!(state_of(&m, "qwen3-vl-2b"), ModelState::Ready);
}

#[tokio::test]
async fn a_client_that_stops_reading_does_not_hold_the_model() {
    // The fake streams one event per word; 2000 words overflow the job's
    // event buffer when nobody reads them.
    let (m, _) = manager(Config::default(), halo_hailo::open_fake(), test_options());
    let job = halod::manager::Job::Chat {
        messages: vec![user(&"w ".repeat(1000))],
        tools: vec![],
        params: halo_hailo::GenParams {
            max_tokens: 2000,
            ..Default::default()
        },
        frames: vec![],
    };
    let stalled = m.submit("qwen3-vl-2b", job, "t".into()).await.unwrap();
    wait_for("the stall", LONG, || {
        m.status()
            .active
            .iter()
            .any(|r| r.completion_tokens.unwrap_or(0) >= 256)
    })
    .await;
    assert!(m.abort(&stalled.id));
    let next = m.submit("qwen3-vl-2b", chat("a b"), "t".into()).await.unwrap();
    let out = tokio::time::timeout(LONG, next.finish())
        .await
        .expect("the model is free again");
    assert!(out.is_ok());
    drop(stalled);
}

#[tokio::test]
async fn dropping_a_queued_handle_aborts_it_within_a_tick() {
    let device = Arc::new(TestDevice {
        job_time: Duration::from_millis(800),
        ..TestDevice::default()
    });
    let (m, _) = manager(llm_config(&["a"]), device.clone(), test_options());
    m.start();
    let running = m.submit("a", chat("first"), "t".into()).await.unwrap();
    let queued = m.submit("a", chat("second"), "t".into()).await.unwrap();
    let id = queued.id.clone();
    drop(queued);
    wait_for("the swept record", Duration::from_millis(600), || {
        m.status().recent.iter().any(|r| r.id == id)
    })
    .await;
    let rec = m.status().recent.into_iter().find(|r| r.id == id).unwrap();
    assert_eq!(rec.state, RequestState::Aborted);
    assert_eq!(rec.error.as_deref(), Some("client went away while queued"));
    running.finish().await.unwrap();
    assert!(!device.log.lock().iter().any(|l| l.contains("second")));
}

#[tokio::test]
async fn a_client_hanging_up_during_the_load_strands_nothing() {
    let device = Arc::new(TestDevice {
        open_time: Duration::from_millis(300),
        ..TestDevice::default()
    });
    let (m, _) = manager(llm_config(&["a"]), device.clone(), test_options());
    let submit = m.submit("a", chat("never"), "t".into());
    assert!(tokio::time::timeout(Duration::from_millis(50), submit).await.is_err());
    wait_for("the load to finish anyway", LONG, || {
        state_of(&m, "a") == ModelState::Ready
    })
    .await;
    wait_for("the record to close", LONG, || m.status().active.is_empty()).await;
    assert_eq!(m.status().recent[0].state, RequestState::Aborted);
    assert!(device.log.lock().is_empty(), "the job never ran");
}

#[tokio::test]
async fn a_full_queue_answers_503() {
    let device = Arc::new(TestDevice {
        job_time: Duration::from_millis(300),
        ..TestDevice::default()
    });
    let (m, _) = manager(llm_config(&["a"]), device, test_options());
    let mut handles = Vec::new();
    // One runs, MAX_QUEUED wait.
    for i in 0..=halod::manager::MAX_QUEUED {
        handles.push(m.submit("a", chat(&i.to_string()), "t".into()).await.unwrap());
    }
    wait_for("the first to start", LONG, || {
        m.models()
            .iter()
            .any(|i| i.id == "a" && i.queue_len as usize == halod::manager::MAX_QUEUED)
    })
    .await;
    let err = m.submit("a", chat("one too many"), "t".into()).await.err().unwrap();
    assert!(matches!(err, ManagerError::QueueFull { .. }), "{err:?}");
    assert_eq!(err.status_code(), axum::http::StatusCode::SERVICE_UNAVAILABLE);
    for h in &handles {
        m.abort(&h.id);
    }
}

#[tokio::test]
async fn a_patient_job_waits_out_a_full_queue() {
    let device = Arc::new(TestDevice {
        job_time: Duration::from_millis(200),
        ..TestDevice::default()
    });
    let (m, _) = manager(llm_config(&["a"]), device, test_options());
    let mut handles = Vec::new();
    for i in 0..=halod::manager::MAX_QUEUED {
        handles.push(m.submit("a", chat(&i.to_string()), "t".into()).await.unwrap());
    }
    wait_for("a full queue", LONG, || {
        m.models()
            .iter()
            .any(|i| i.id == "a" && i.queue_len as usize == halod::manager::MAX_QUEUED)
    })
    .await;
    let err = m.submit("a", chat("impatient"), "t".into()).await.err().unwrap();
    assert!(matches!(err, ManagerError::QueueFull { .. }), "{err:?}");
    // Room comes when the running job ends; the patient one takes it.
    let t0 = std::time::Instant::now();
    let patient = m.submit_waiting("a", chat("patient"), "t".into(), LONG).await.unwrap();
    assert!(t0.elapsed() < Duration::from_secs(1), "{:?}", t0.elapsed());
    // Patience runs out while the queue stays full.
    let err = m
        .submit_waiting("a", chat("late"), "t".into(), Duration::from_millis(20))
        .await
        .err()
        .unwrap();
    assert!(matches!(err, ManagerError::QueueFull { .. }), "{err:?}");
    for h in &handles {
        m.abort(&h.id);
    }
    patient.finish().await.unwrap();
    let late = m.status().recent.into_iter().find(|r| r.state == RequestState::Failed);
    assert!(late.is_some_and(|r| r.error.unwrap().contains("requests waiting")));
}

#[tokio::test]
async fn pinned_models_retry_while_the_device_is_busy() {
    let device = Arc::new(TestDevice::default());
    device.busy_opens.store(2, Ordering::SeqCst);
    let mut cfg = llm_config(&["a"]);
    cfg.models[0].pinned = true;
    let (m, _) = manager(cfg, device.clone(), test_options());
    m.start();
    wait_for("the pinned load", LONG, || state_of(&m, "a") == ModelState::Ready).await;
    assert_eq!(device.opens.load(Ordering::SeqCst), 3);
}

#[tokio::test]
async fn a_bad_hef_is_an_error_state_and_not_retried() {
    let device = Arc::new(TestDevice {
        open_error: Some(Error::Hef("truncated".into())),
        ..TestDevice::default()
    });
    let mut cfg = llm_config(&["a"]);
    cfg.models[0].pinned = true;
    let (m, _) = manager(cfg, device.clone(), test_options());
    m.start();
    wait_for("the failed load", LONG, || {
        matches!(state_of(&m, "a"), ModelState::Error { .. })
    })
    .await;
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert_eq!(device.opens.load(Ordering::SeqCst), 1);
    let err = m.submit("a", chat("x"), "t".into()).await.err().unwrap();
    assert!(matches!(err, ManagerError::Backend(Error::Hef(_))), "{err:?}");
    assert_eq!(m.status().recent[0].state, RequestState::Failed);
    assert!(m.status().restarting.is_none(), "a restart would not fix the file");
}

#[tokio::test]
async fn a_failed_genai_load_restarts_halod() {
    let device = Arc::new(TestDevice {
        open_error: Some(Error::Runtime(
            "VLM::create: HAILO_SHUTDOWN_EVENT_SIGNALED (status 57)".into(),
        )),
        ..TestDevice::default()
    });
    let (m, _) = manager(llm_config(&["a"]), device, test_options());
    let err = m.submit("a", chat("x"), "t".into()).await.err().unwrap();
    assert!(matches!(err, ManagerError::Restarting(_)), "{err:?}");
    assert_eq!(err.status_code(), axum::http::StatusCode::SERVICE_UNAVAILABLE);
    assert!(err.to_string().contains("HAILO_SHUTDOWN_EVENT_SIGNALED"), "{err}");
    assert!(matches!(state_of(&m, "a"), ModelState::Error { .. }));
    let why = tokio::time::timeout(LONG, m.recycle_requested()).await.unwrap();
    assert!(why.starts_with("loading a failed"), "{why}");
}

#[tokio::test]
async fn failed_genai_loads_hold_the_next_halods_pinned_load_back() {
    let dir = temp_dir("failed-loads");
    let count_file = dir.join("halod.failed-loads");
    let opts = Options {
        retry_delay: Duration::from_millis(300),
        failed_loads: Some(count_file.clone()),
        ..test_options()
    };
    let count = || {
        std::fs::read_to_string(&count_file)
            .unwrap_or_default()
            .trim()
            .to_owned()
    };
    for _ in 0..2 {
        let device = Arc::new(TestDevice {
            open_error: Some(Error::Runtime(
                "LLM::create: HAILO_COMMUNICATION_CLOSED (status 62)".into(),
            )),
            ..TestDevice::default()
        });
        let (m, _) = manager(llm_config(&["a"]), device, opts.clone());
        let err = m.submit("a", chat("x"), "t".into()).await.err().unwrap();
        assert!(matches!(err, ManagerError::Restarting(_)), "{err:?}");
    }
    assert_eq!(count(), "2");

    // The next halod waits 300 ms × 2 before loading its pinned model.
    let device = Arc::new(TestDevice::default());
    let mut cfg = llm_config(&["a"]);
    cfg.models[0].pinned = true;
    let (m, _) = manager(cfg, device.clone(), opts);
    let t0 = std::time::Instant::now();
    m.start();
    tokio::time::sleep(Duration::from_millis(400)).await;
    assert_eq!(device.opens.load(Ordering::SeqCst), 0, "held back");
    wait_for("the pinned load", LONG, || state_of(&m, "a") == ModelState::Ready).await;
    assert!(t0.elapsed() >= Duration::from_millis(600), "{:?}", t0.elapsed());
    assert_eq!(count(), "0", "a load that works resets the count");
    std::fs::remove_dir_all(dir).unwrap();
}

#[tokio::test]
async fn a_panicking_request_fails_alone_and_restarts_halod() {
    let device = Arc::new(TestDevice::default());
    let (m, _) = manager(llm_config(&["a"]), device, test_options());
    let err = m.submit("a", chat("panic"), "t".into()).await.unwrap().finish().await;
    let Err(Error::Runtime(msg)) = err else {
        panic!("{err:?}")
    };
    assert!(msg.contains("internal error in a"), "{msg}");
    assert_eq!(m.status().recent[0].state, RequestState::Failed);
    assert_eq!(state_of(&m, "a"), ModelState::Ready, "the model thread lives on");
    assert_eq!(m.status().restarting.as_deref(), Some("a panicked"));
}

#[tokio::test]
async fn explicit_vision_unload_waits_for_queued_jobs() {
    let device = Arc::new(TestDevice::default());
    let (m, _) = manager(llm_config(&["a"]), device.clone(), test_options());
    let h1 = m.submit("yolo1", detect(), "t".into()).await.unwrap();
    let h2 = m.submit("yolo1", detect(), "t".into()).await.unwrap();
    let (info, why) = m.unload("yolo1").await.unwrap();
    assert_eq!((info.state, why), (ModelState::Unloaded, None));
    assert!(h1.finish().await.is_ok() && h2.finish().await.is_ok());
    assert_eq!(device.live.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn status_reports_memory_temperature_process_and_tok_per_s() {
    let used = Arc::new(AtomicU64::new(0));
    let mut opts = test_options();
    let u = used.clone();
    opts.meminfo = Arc::new(move || (3000 - u.load(Ordering::SeqCst), 8000));
    let (m, _) = manager(Config::default(), halo_hailo::open_fake(), opts);
    m.start();
    used.store(500, Ordering::SeqCst);
    m.submit("qwen3-vl-2b", chat("a b c"), "1.2.3.4:5".into())
        .await
        .unwrap()
        .finish()
        .await
        .unwrap();
    wait_for("a temperature", LONG, || m.status().device.temperature_c.is_some()).await;
    let s = m.status();
    assert_eq!(s.device.host_mem_available_mb, 2500);
    assert_eq!(s.device.host_mem_total_mb, 8000);
    assert_eq!(s.device.temperature_c, Some(42.0));
    assert_eq!(s.device.mem_total_mb, Some(8192));
    let model = s.models.iter().find(|i| i.id == "qwen3-vl-2b").unwrap();
    assert_eq!(s.device.mem_used_est_mb, model.device_mb, "only the VLM is loaded");
    assert!(model.tok_per_s.is_some() && model.loaded_since.is_some() && model.last_used.is_some());
    assert_eq!(s.pid, std::process::id());
    assert!(s.rss_mb > 0 && s.started_at > 0);
    let rec = &s.recent[0];
    assert_eq!((rec.peer.as_str(), rec.completion_tokens), ("1.2.3.4:5", Some(3)));
    assert!(rec.tok_per_s.is_some() && rec.finished_at.is_some());
}

#[tokio::test]
async fn status_shows_the_device_memory_reading_when_there_is_one() {
    let device = Arc::new(TestDevice {
        memory: Some((5217, 7221)),
        ..TestDevice::default()
    });
    let (m, _) = manager(llm_config(&["a"]), device, test_options());
    m.start();
    wait_for("a memory reading", LONG, || m.status().device.mem_used_mb.is_some()).await;
    let d = m.status().device;
    assert_eq!((d.mem_used_mb, d.mem_total_mb), (Some(5217), Some(7221)));

    let (m, _) = manager(llm_config(&["a"]), Arc::new(TestDevice::default()), test_options());
    m.start();
    wait_for("a temperature", LONG, || m.status().device.temperature_c.is_some()).await;
    let d = m.status().device;
    assert_eq!(d.mem_used_mb, None, "no reading: the estimate stays");
    assert_eq!(d.mem_total_mb, Some(8192), "the nominal size");
}

#[tokio::test]
async fn shutdown_aborts_requests_and_closes_every_model() {
    let device = Arc::new(TestDevice {
        job_time: Duration::from_millis(200),
        ..TestDevice::default()
    });
    let (m, _) = manager(llm_config(&["a"]), device.clone(), test_options());
    m.load("yolo1").await.unwrap();
    let mut running = m.submit("a", chat("a1"), "t".into()).await.unwrap();
    first_delta(&mut running).await;
    let queued = m.submit("a", chat("a2"), "t".into()).await.unwrap();

    m.shutdown(LONG).await;
    assert_eq!(device.live.load(Ordering::SeqCst), 0, "every model closed");
    assert_eq!(state_of(&m, "a"), ModelState::Unloaded);
    assert_eq!(state_of(&m, "yolo1"), ModelState::Unloaded);
    assert!(matches!(queued.finish().await, Err(Error::Aborted)));
    let _ = running.finish().await;
    assert!(
        !device.log.lock().iter().any(|l| l.contains("a2")),
        "the queued job never ran"
    );
}

#[tokio::test]
async fn a_stuck_device_is_flagged_backs_off_refuses_loads_and_recovers() {
    let device = Arc::new(TestDevice::default());
    let (responding, reads) = (device.responding.clone(), device.temperature_reads.clone());
    let mut cfg = llm_config(&["a", "pinned"]);
    cfg.models[1].kind = halo_proto::ModelKind::Asr;
    cfg.models[1].pinned = true;
    let (m, _) = manager(cfg, device.clone(), test_options());
    m.start();
    wait_for("a first reading", LONG, || {
        m.status().device.temperature_c == Some(50.0)
    })
    .await;
    wait_for("the pinned model", LONG, || state_of(&m, "pinned") == ModelState::Ready).await;
    responding.store(false, Ordering::SeqCst);

    wait_for("the device error", LONG, || m.status().device.error.is_some()).await;
    let status = m.status();
    assert_eq!(status.device.temperature_c, None);
    assert!(status.device.error.unwrap().contains("not answering"));
    let err = m.load("a").await.unwrap_err();
    assert!(matches!(err, ManagerError::DeviceUnavailable(_)), "{err:?}");
    assert_eq!(err.status_code(), axum::http::StatusCode::SERVICE_UNAVAILABLE);

    // Reads back off: at a 50 ms period, one second would be 20 reads.
    let before = reads.load(Ordering::SeqCst);
    tokio::time::sleep(Duration::from_secs(1)).await;
    let during = reads.load(Ordering::SeqCst) - before;
    assert!(during <= 4, "{during} reads in 1 s while stuck");

    responding.store(true, Ordering::SeqCst);
    wait_for("recovery", LONG, || m.status().device.error.is_none()).await;
    assert_eq!(m.status().device.temperature_c, Some(50.0));
    assert_eq!(m.load("a").await.unwrap().state, ModelState::Ready);
}

/// Wait until halod's pinned models `cohere` and `fluid` are loaded.
async fn pinned_loaded(m: &halod::Manager) {
    wait_for("the pinned loads", LONG, || {
        state_of(m, "cohere") == ModelState::Ready && state_of(m, "fluid") == ModelState::Ready
    })
    .await;
}

/// Load `ids` in order, a few ms apart so their last use differs.
async fn load_all(m: &halod::Manager, ids: &[&str]) {
    for id in ids {
        m.load(id).await.unwrap();
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

fn network_groups(m: &halod::Manager) -> (u32, u32) {
    let d = m.status().device;
    (d.network_groups_used, d.network_groups_max)
}

#[tokio::test]
async fn the_device_budget_evicts_idle_nets_lru_and_restarts_for_genai_models() {
    let (m, _) = manager(budget_config(), Arc::new(TestDevice::default()), test_options());
    m.start();
    pinned_loaded(&m).await;
    assert_eq!(network_groups(&m), (23, 26));
    let ng = |id: &str| m.models().into_iter().find(|i| i.id == id).unwrap().network_groups;
    assert_eq!(
        [ng("qwen"), ng("yolo1"), ng("cohere"), ng("fluid"), ng("whisper")],
        [3, 1, 14, 9, 2],
        "the catalog's figure, else the usual one of the kind"
    );

    load_all(&m, &["yolo1", "yolo2"]).await;
    assert_eq!(network_groups(&m), (25, 26));
    // Whisper needs 2 of the 1 left: the least recently used net goes.
    m.load("whisper").await.unwrap();
    assert_eq!(state_of(&m, "yolo1"), ModelState::Unloaded);
    assert_eq!(state_of(&m, "yolo2"), ModelState::Ready);
    assert_eq!(network_groups(&m), (26, 26));
    tokio::time::sleep(Duration::from_millis(5)).await;
    // A net next: yolo2 goes, never Whisper (GenAI) or a pinned model.
    m.load("yolo3").await.unwrap();
    assert_eq!(state_of(&m, "yolo2"), ModelState::Unloaded);
    assert_eq!(state_of(&m, "whisper"), ModelState::Ready);

    // The VLM needs 3: closing yolo3 frees 1, Whisper's 2 only go with the
    // process. Nothing is closed for nothing; halod restarts instead.
    let err = m.load("qwen").await.unwrap_err();
    let ManagerError::Restarting(why) = &err else {
        panic!("{err:?}")
    };
    assert!(
        why.starts_with("making room for qwen (3 network groups, 26 of 26 are in use): whisper only free"),
        "{why}"
    );
    assert_eq!(err.status_code(), axum::http::StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(state_of(&m, "yolo3"), ModelState::Ready);
    assert_eq!(state_of(&m, "whisper"), ModelState::Ready);
    let restart = tokio::time::timeout(LONG, m.recycle_requested()).await.unwrap();
    assert_eq!(&restart, why);
}

#[tokio::test]
async fn models_in_use_and_pinned_ones_stay_and_the_refusal_names_them() {
    let device = Arc::new(TestDevice {
        job_time: Duration::from_millis(400),
        ..TestDevice::default()
    });
    let (m, _) = manager(budget_config(), device, test_options());
    m.start();
    pinned_loaded(&m).await;
    load_all(&m, &["yolo1", "yolo2", "whisper"]).await; // whisper evicts yolo1
    assert_eq!(network_groups(&m), (26, 26));

    // yolo2 is busy, and a restart for Whisper would take it down too.
    let busy = m.submit("yolo2", detect(), "t".into()).await.unwrap();
    let err = m.submit("yolo3", detect(), "t".into()).await.err().unwrap();
    let ManagerError::DeviceFull { permanent, .. } = &err else {
        panic!("{err:?}")
    };
    assert!(!permanent);
    assert_eq!(err.status_code(), axum::http::StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        err.to_string(),
        "device full: yolo3 needs 1 network group, 26 of 26 are in use \
         (yolo2 1 in use, cohere 14 pinned, fluid 9 pinned, whisper 2); \
         models in use hold the rest, retry once they are idle"
    );
    assert!(m.status().restarting.is_none());
    let failed = m.status().recent.into_iter().find(|r| r.model == "yolo3").unwrap();
    assert_eq!(failed.state, RequestState::Failed);
    assert!(failed.error.unwrap().starts_with("device full"));

    // yolo2 idle again: it goes, and yolo3 fits.
    busy.finish().await.unwrap();
    m.load("yolo3").await.unwrap();
    assert_eq!(state_of(&m, "yolo2"), ModelState::Unloaded);
    for id in ["cohere", "fluid", "whisper", "yolo3"] {
        assert!(state_of(&m, id).is_loaded(), "{id}");
    }
}

#[tokio::test]
async fn pinned_models_that_cannot_all_fit_leave_the_last_one_refused_for_good() {
    let mut cfg = budget_config();
    cfg.models.push(ModelSpec {
        network_groups: Some(5),
        pinned: true,
        device_mb: Some(100),
        ..ModelSpec::new("extra", ModelKind::Asr, "extra/cohere.json")
    });
    let (m, _) = manager(cfg, Arc::new(TestDevice::default()), test_options());
    m.start();
    // 14 + 9 + 5 = 28: whichever loads last does not fit.
    let refused = |m: &halod::Manager| {
        m.models()
            .into_iter()
            .filter(|i| matches!(i.state, ModelState::Error { .. }))
            .collect::<Vec<_>>()
    };
    wait_for("two pinned loads and a refusal", LONG, || refused(&m).len() == 1).await;
    tokio::time::sleep(Duration::from_millis(100)).await;
    let refused = refused(&m).remove(0);
    let ModelState::Error { msg } = &refused.state else {
        unreachable!()
    };
    assert!(msg.starts_with(&format!("device full: {} needs", refused.id)), "{msg}");
    assert!(msg.ends_with("it cannot load beside the pinned models"), "{msg}");
    let loaded = m.models().into_iter().filter(|i| i.state.is_loaded()).count();
    assert_eq!(loaded, 2);
    assert!(network_groups(&m).0 <= 26);
    // Asking for it again gets 409: no retry helps.
    let err = m.load(&refused.id).await.unwrap_err();
    assert!(
        matches!(err, ManagerError::DeviceFull { permanent: true, .. }),
        "{err:?}"
    );
    assert_eq!(err.status_code(), axum::http::StatusCode::CONFLICT);
}

#[tokio::test]
async fn manifest_asr_models_unload_in_process_genai_asr_restarts() {
    let mut cfg = budget_config();
    for m in &mut cfg.models {
        m.pinned = false;
    }
    cfg.genai_idle_recycle_s = 1;
    let (m, _) = manager(cfg, Arc::new(TestDevice::default()), test_options());
    m.start();
    m.load("cohere").await.unwrap();
    let (info, why) = m.unload("cohere").await.unwrap();
    assert_eq!((info.state, why), (ModelState::Unloaded, None), "closed, no restart");
    m.load("cohere").await.unwrap();
    assert_eq!(state_of(&m, "cohere"), ModelState::Ready, "and loads again");
    // Idle for genai_idle_recycle_s: unloaded on its own, no restart.
    wait_for("the idle unload", LONG, || {
        state_of(&m, "cohere") == ModelState::Unloaded
    })
    .await;
    assert!(m.status().restarting.is_none());

    m.load("whisper").await.unwrap();
    let (_, why) = m.unload("whisper").await.unwrap();
    assert_eq!(why.as_deref(), Some("unload whisper"));
}

#[tokio::test]
async fn device_memory_is_budgeted_from_the_reading() {
    // 4000 MB, 600 for the runtime, 1000 more per open model; 256 kept back.
    let device = Arc::new(TestDevice {
        memory: Some((600, 4000)),
        memory_per_live_mb: 1000,
        job_time: Duration::from_millis(400),
        ..TestDevice::default()
    });
    let (m, _) = manager(llm_config(&["a"]), device, test_options());
    load_all(&m, &["yolo1", "yolo2", "yolo3"]).await; // 3144 → 144 MB free
    // a needs 1000: the least recently used net goes.
    m.load("a").await.unwrap();
    assert_eq!(state_of(&m, "yolo1"), ModelState::Unloaded);
    for id in ["yolo2", "yolo3", "a"] {
        assert_eq!(state_of(&m, id), ModelState::Ready, "{id}");
    }

    // Both nets busy: only a restart for a would free enough, and it would
    // take them down.
    let busy: Vec<_> = futures::future::join_all(["yolo2", "yolo3"].map(|id| m.submit(id, detect(), "t".into())))
        .await
        .into_iter()
        .map(Result::unwrap)
        .collect();
    let err = m.load("yolo1").await.unwrap_err();
    assert_eq!(
        err.to_string(),
        "device full: yolo1 needs ~1000 MB of device memory, 144 MB are free \
         (a ~1000 MB, yolo2 ~1000 MB in use, yolo3 ~1000 MB in use); \
         models in use hold the rest, retry once they are idle"
    );
    assert_eq!(m.status().device.mem_free_mb, Some(144));
    for h in busy {
        h.finish().await.unwrap();
    }
}

#[tokio::test]
async fn a_model_used_moments_ago_counts_as_in_use() {
    let opts = Options {
        evict_grace: Duration::from_millis(400),
        ..test_options()
    };
    let (m, _) = manager(budget_config(), Arc::new(TestDevice::default()), opts);
    m.start();
    pinned_loaded(&m).await;
    load_all(&m, &["yolo1", "yolo2", "yolo3"]).await;
    m.submit("yolo1", detect(), "t".into())
        .await
        .unwrap()
        .finish()
        .await
        .unwrap();
    tokio::time::sleep(Duration::from_millis(450)).await;
    // yolo2 and yolo3 have been idle for the grace, yolo1 was used again.
    m.submit("yolo1", detect(), "t".into())
        .await
        .unwrap()
        .finish()
        .await
        .unwrap();
    m.load("whisper").await.unwrap();
    assert_eq!(state_of(&m, "yolo1"), ModelState::Ready, "used moments ago");
    assert_eq!(state_of(&m, "yolo2"), ModelState::Unloaded);
    assert_eq!(state_of(&m, "yolo3"), ModelState::Unloaded);
    // Full again (23 + 1 + 2), whisper just loaded, yolo1 just used: wait.
    let err = m.load("yolo2").await.unwrap_err();
    assert!(
        matches!(err, ManagerError::DeviceFull { permanent: false, .. }),
        "{err:?}"
    );
    tokio::time::sleep(Duration::from_millis(450)).await;
    m.load("yolo2").await.unwrap();
    assert_eq!(state_of(&m, "yolo1"), ModelState::Unloaded);
}
