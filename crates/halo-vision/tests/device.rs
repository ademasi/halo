//! On-device checks for the vision pipeline, on the Hailo host:
//! `HALO_DEVICE=1 cargo test --release -p halo-vision --features hailo --test device -- --ignored --nocapture`
//! HEFs come from `$HALO_MODELS` (default `~/hailo/models`). Prints per-model latency,
//! detection throughput with one and several lanes, and what the NMS settings cost.
#![cfg(feature = "hailo")]

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use halo_hailo::{Device, Net, NetOptions, NmsOptions};
use halo_proto::{
    ClassifyResponse, DetectResponse, EmbedResponse, Face, FacesResponse, POSE_KEYPOINTS, PoseResponse, VisionTask,
};
use halo_vision::{align_face, decode_image, run};
use image::RgbImage;

const RUNS: u32 = 20;

fn device() -> Option<Arc<dyn Device>> {
    std::env::var_os("HALO_DEVICE")?;
    Some(halo_hailo::open_hailo().expect("open the Hailo device"))
}

fn open(dev: &Arc<dyn Device>, model: &str) -> Box<dyn Net> {
    open_with(dev, model, &NetOptions::default())
}

fn open_with(dev: &Arc<dyn Device>, model: &str, o: &NetOptions) -> Box<dyn Net> {
    let dir = std::env::var("HALO_MODELS")
        .map(PathBuf::from)
        .unwrap_or_else(|_| Path::new(&std::env::var("HOME").unwrap()).join("hailo/models"));
    dev.open_net(&dir.join(format!("{model}.hef")), o).expect(model)
}

fn image(name: &str) -> RgbImage {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data").join(name);
    decode_image(&std::fs::read(&path).unwrap()).unwrap()
}

/// Run `task` once to warm up, then [`RUNS`] times; print the mean device
/// time (`ms` in the response) and the mean wall time of the whole call.
fn bench<T: serde::de::DeserializeOwned>(net: &mut dyn Net, task: VisionTask, model: &str, img: &RgbImage) -> T {
    let first = run(net, task, model, img, None, None).unwrap();
    let (mut device_ms, t0) = (0.0, Instant::now());
    for _ in 0..RUNS {
        let v = run(net, task, model, img, None, None).unwrap();
        device_ms += v["ms"].as_f64().unwrap();
    }
    let wall_ms = t0.elapsed().as_secs_f64() * 1000.0 / f64::from(RUNS);
    let (w, h) = img.dimensions();
    println!(
        "latency {model:<22} {}x{} device {:.2} ms, end to end {:.2} ms",
        w,
        h,
        device_ms / f64::from(RUNS),
        wall_ms
    );
    serde_json::from_value(first).unwrap()
}

fn count(d: &DetectResponse, label: &str) -> usize {
    d.detections.iter().filter(|x| x.label == label).count()
}

#[test]
#[ignore = "needs the Hailo device (HALO_DEVICE=1)"]
fn detect_finds_the_obvious_objects() {
    let Some(dev) = device() else { return };
    for model in ["yolov8n", "yolov11s"] {
        let mut net = open(&dev, model);
        let two: DetectResponse = bench(net.as_mut(), VisionTask::Detect, model, &image("obama_biden.jpg"));
        println!("{model} obama_biden: {:?}", two.detections);
        assert_eq!(count(&two, "person"), 2, "{model}");
        assert!(count(&two, "tie") >= 1, "{model}");
        for d in &two.detections {
            let [x1, y1, x2, y2] = d.bbox;
            assert!(
                0.0 <= x1 && x1 < x2 && x2 <= 512.0 && 0.0 <= y1 && y1 < y2 && y2 <= 512.0,
                "{d:?}"
            );
        }
        // Obama stands left of Biden.
        let people: Vec<_> = two.detections.iter().filter(|d| d.label == "person").collect();
        let (left, right) = (
            people[0].bbox[0].min(people[1].bbox[0]),
            people[0].bbox[0].max(people[1].bbox[0]),
        );
        assert!(left < 200.0 && right > 200.0, "{people:?}");

        let dog: DetectResponse = serde_json::from_value(
            run(
                net.as_mut(),
                VisionTask::Detect,
                model,
                &image("beagle.jpg"),
                None,
                None,
            )
            .unwrap(),
        )
        .unwrap();
        assert_eq!(dog.detections[0].label, "dog", "{model} {:?}", dog.detections);

        let bus: DetectResponse = serde_json::from_value(
            run(net.as_mut(), VisionTask::Detect, model, &image("bus.jpg"), None, None).unwrap(),
        )
        .unwrap();
        assert_eq!(bus.detections[0].label, "bus", "{model} {:?}", bus.detections);
        let [x1, _, x2, _] = bus.detections[0].bbox;
        assert!(x1 > 150.0 && x2 > 560.0, "bus is on the right: {:?}", bus.detections[0]);
    }
}

#[test]
#[ignore = "needs the Hailo device (HALO_DEVICE=1)"]
fn pose_finds_both_people_and_their_joints() {
    let Some(dev) = device() else { return };
    for model in ["yolov8s_pose", "yolov8m_pose"] {
        let mut net = open(&dev, model);
        let r: PoseResponse = bench(net.as_mut(), VisionTask::Pose, model, &image("obama_biden.jpg"));
        println!("{model} obama_biden: {:?}", r.poses);
        assert_eq!(r.poses.len(), 2, "{model}");
        let mut people = r.poses.clone();
        people.sort_by(|a, b| a.bbox[0].total_cmp(&b.bbox[0]));
        // Obama stands left of Biden.
        assert!(
            people[0].bbox[0] < 200.0 && people[1].bbox[0] > 200.0,
            "{model} {people:?}"
        );
        for p in &people {
            let k = |name: &str| p.keypoints[POSE_KEYPOINTS.iter().position(|n| *n == name).unwrap()];
            for name in ["nose", "left_shoulder", "right_shoulder", "left_hip", "right_hip"] {
                assert!(k(name)[2] >= 0.5, "{model} {name}: {p:?}");
            }
            // Head above the shoulders above the hips; both face the camera,
            // so their left shoulder is on the image's right.
            let (ls, rs) = (k("left_shoulder"), k("right_shoulder"));
            assert!(k("nose")[1] < ls[1].min(rs[1]), "{model} {p:?}");
            assert!(
                ls[1].max(rs[1]) < k("left_hip")[1].min(k("right_hip")[1]),
                "{model} {p:?}"
            );
            assert!(ls[0] > rs[0], "{model} {p:?}");
            // Every visible keypoint lies in the person's box (with some slack).
            let [x1, y1, x2, y2] = p.bbox;
            for [x, y, _] in p.keypoints.iter().filter(|k| k[2] >= 0.5) {
                assert!(
                    *x > x1 - 10.0 && *x < x2 + 10.0 && *y > y1 - 10.0 && *y < y2 + 10.0,
                    "{model} {p:?}"
                );
            }
        }
    }
}

fn faces(net: &mut dyn Net, name: &str) -> Vec<Face> {
    let r: FacesResponse =
        serde_json::from_value(run(net, VisionTask::Faces, "scrfd_10g", &image(name), None, None).unwrap()).unwrap();
    println!("scrfd {name}: {:?}", r.faces);
    r.faces
}

fn embed(net: &mut dyn Net, img: &RgbImage, face: &Face) -> Vec<f32> {
    let crop = align_face(img, &face.landmarks);
    let r: EmbedResponse =
        serde_json::from_value(run(net, VisionTask::Embed, "arcface", &crop, None, None).unwrap()).unwrap();
    r.embedding
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

#[test]
#[ignore = "needs the Hailo device (HALO_DEVICE=1)"]
fn faces_and_embeddings_tell_people_apart() {
    let Some(dev) = device() else { return };
    let mut scrfd = open(&dev, "scrfd_10g");
    let two_img = image("obama_biden.jpg");
    let _: FacesResponse = bench(scrfd.as_mut(), VisionTask::Faces, "scrfd_10g", &two_img);

    let mut two = faces(scrfd.as_mut(), "obama_biden.jpg");
    assert_eq!(two.len(), 2);
    two.sort_by(|a, b| a.bbox[0].total_cmp(&b.bbox[0]));
    for f in &two {
        let [x1, y1, x2, y2] = f.bbox;
        assert!(f.score > 0.6 && x2 - x1 > 20.0 && y2 - y1 > 20.0, "{f:?}");
        // Eyes above the mouth, everything inside the box (with some slack).
        assert!(
            f.landmarks[0][1] < f.landmarks[3][1] && f.landmarks[1][1] < f.landmarks[4][1],
            "{f:?}"
        );
        for [x, y] in f.landmarks {
            assert!(x > x1 - 5.0 && x < x2 + 5.0 && y > y1 - 5.0 && y < y2 + 5.0, "{f:?}");
        }
    }
    let obama = faces(scrfd.as_mut(), "obama.jpg");
    let biden = faces(scrfd.as_mut(), "biden.jpg");
    assert_eq!((obama.len(), biden.len()), (1, 1));

    let mut arc = open(&dev, "arcface_mobilefacenet");
    let crop = align_face(&two_img, &two[0].landmarks);
    let _: EmbedResponse = bench(arc.as_mut(), VisionTask::Embed, "arcface_mobilefacenet", &crop);
    let e_obama_two = embed(arc.as_mut(), &two_img, &two[0]);
    let e_biden_two = embed(arc.as_mut(), &two_img, &two[1]);
    let e_obama = embed(arc.as_mut(), &image("obama.jpg"), &obama[0]);
    let e_biden = embed(arc.as_mut(), &image("biden.jpg"), &biden[0]);
    for e in [&e_obama_two, &e_biden_two, &e_obama, &e_biden] {
        assert_eq!(e.len(), 512);
        assert!((cosine(e, e) - 1.0).abs() < 1e-3);
    }
    let same_o = cosine(&e_obama, &e_obama_two);
    let same_b = cosine(&e_biden, &e_biden_two);
    let diff = [
        cosine(&e_obama, &e_biden_two),
        cosine(&e_biden, &e_obama_two),
        cosine(&e_obama, &e_biden),
    ];
    println!("cosine: same obama {same_o:.3}, same biden {same_b:.3}, different {diff:.3?}");
    for d in diff {
        assert!(same_o > d && same_b > d);
    }
}

#[test]
#[ignore = "needs the Hailo device (HALO_DEVICE=1)"]
fn classify_top1_is_sensible() {
    let Some(dev) = device() else { return };
    let mut net = open(&dev, "resnet_v1_18");
    let dog: ClassifyResponse = bench(net.as_mut(), VisionTask::Classify, "resnet_v1_18", &image("beagle.jpg"));
    println!("resnet beagle: {:?}", dog.top);
    assert_eq!(dog.top[0].label, "beagle");
    assert!(dog.top.windows(2).all(|w| w[0].score >= w[1].score));

    let bus: ClassifyResponse = serde_json::from_value(
        run(
            net.as_mut(),
            VisionTask::Classify,
            "resnet_v1_18",
            &image("bus.jpg"),
            None,
            Some(3),
        )
        .unwrap(),
    )
    .unwrap();
    println!("resnet bus: {:?}", bus.top);
    assert_eq!(bus.top.len(), 3);
    let buses = ["school bus", "minibus", "trolleybus", "passenger car", "streetcar"];
    assert!(buses.contains(&bus.top[0].label.as_str()), "{:?}", bus.top);
}

/// Frames per lane in [`lanes_pipeline_frames`].
const LANE_FRAMES: u32 = 60;

/// Detections as labels and whole-pixel boxes, to compare answers.
fn summary(v: &serde_json::Value) -> Vec<(String, [i32; 4])> {
    let d: DetectResponse = serde_json::from_value(v.clone()).unwrap();
    d.detections
        .into_iter()
        .map(|d| (d.label, d.bbox.map(|c| c.round() as i32)))
        .collect()
}

/// `lanes` lanes of `net`, each on its own thread running [`LANE_FRAMES`]
/// detections of `img`; every answer must be `want`. Returns frames/s.
fn lanes_fps(net: Box<dyn Net>, lanes: usize, model: &str, img: &RgbImage, want: &[(String, [i32; 4])]) -> f64 {
    let mut all = vec![net];
    for _ in 1..lanes {
        all.push(all[0].open_lane().expect("open a lane"));
    }
    let t0 = Instant::now();
    std::thread::scope(|s| {
        for mut lane in all {
            s.spawn(move || {
                for _ in 0..LANE_FRAMES {
                    let v = run(lane.as_mut(), VisionTask::Detect, model, img, None, None).unwrap();
                    assert_eq!(summary(&v), want, "{model}: a lane answered differently");
                }
            });
        }
    });
    f64::from(LANE_FRAMES) * lanes as f64 / t0.elapsed().as_secs_f64()
}

/// Several lanes of one net, inferring at the same time, give the same
/// answers as one. Prints frames/s per lane count and batch size, letterbox
/// and NMS parsing included (a detect request without HTTP and JPEG
/// decoding).
#[test]
#[ignore = "needs the Hailo device (HALO_DEVICE=1)"]
fn lanes_pipeline_frames() {
    let Some(dev) = device() else { return };
    let img = image("bus.jpg");
    for model in ["yolov8n", "yolov11s"] {
        let mut net = open(&dev, model);
        let want = summary(&run(net.as_mut(), VisionTask::Detect, model, &img, None, None).unwrap());
        assert_eq!(want[0].0, "bus", "{model} {want:?}");
        drop(net);
        for batch_size in [None, Some(2), Some(4)] {
            for lanes in [1, 2, 4, 6] {
                let o = NetOptions {
                    batch_size,
                    ..NetOptions::default()
                };
                let net = open_with(&dev, model, &o);
                let queue = net.device_queue();
                let fps = lanes_fps(net, lanes, model, &img, &want);
                println!(
                    "lanes {model:<9} batch {:<4} lanes {lanes} (device queue {queue:?}): {fps:6.1} frames/s",
                    batch_size.map_or("auto".to_string(), |b| b.to_string()),
                );
            }
        }
    }
}

/// Median of `n` detections of `img` (after one to warm up): the device
/// time (`ms`, the time in `infer`) and the whole call.
fn median_ms(net: &mut dyn Net, model: &str, img: &RgbImage, n: usize) -> (f64, f64) {
    run(net, VisionTask::Detect, model, img, None, None).unwrap();
    let (mut device, mut wall) = (Vec::new(), Vec::new());
    for _ in 0..n {
        let t0 = Instant::now();
        let v = run(net, VisionTask::Detect, model, img, None, None).unwrap();
        wall.push(t0.elapsed().as_secs_f64() * 1000.0);
        device.push(v["ms"].as_f64().unwrap());
    }
    let median = |v: &mut Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    };
    (median(&mut device), median(&mut wall))
}

/// What HailoRT's NMS settings cost (YOLOv11s): per setting, the median
/// time of a detection with one lane on `bus.jpg` and on a blank frame (no
/// candidate reaches NMS), the detections, and frames/s with several lanes
/// for some. Checks that the score threshold is a floor under the request's
/// and that the boxes per class size the output.
#[test]
#[ignore = "needs the Hailo device (HALO_DEVICE=1)"]
fn nms_options_cost() {
    let Some(dev) = device() else { return };
    let model = "yolov11s";
    let (bus, blank) = (
        image("bus.jpg"),
        RgbImage::from_pixel(640, 640, image::Rgb([114, 114, 114])),
    );
    let nms = |score: Option<f32>, max_boxes: Option<u32>| NmsOptions {
        score_threshold: score,
        max_boxes_per_class: max_boxes,
        ..NmsOptions::default()
    };
    let settings = [
        (nms(None, None), true),
        (nms(Some(0.3), None), false),
        (nms(Some(0.4), None), false),
        (nms(Some(0.5), None), false),
        (nms(None, Some(20)), false),
        (nms(None, Some(10)), false),
        (nms(Some(0.5), Some(10)), true),
        (nms(Some(0.95), Some(1)), false),
    ];
    for (nms, lanes) in settings {
        let o = NetOptions {
            nms,
            ..NetOptions::default()
        };
        let mut net = open_with(&dev, model, &o);
        let floor = nms.score_threshold.unwrap_or(0.2);
        let max_boxes = nms.max_boxes_per_class.unwrap_or(100);
        let outputs = net
            .infer(&halo_vision::to_frame(halo_vision::letterbox(&bus, 640, 640).0))
            .unwrap();
        assert_eq!(outputs[0].shape, [80, max_boxes, 5], "{nms:?}");
        let low: DetectResponse =
            serde_json::from_value(run(net.as_mut(), VisionTask::Detect, model, &bus, Some(0.05), None).unwrap())
                .unwrap();
        assert!(low.detections.iter().all(|d| d.score >= floor), "{nms:?}: {low:?}");
        let (bus_ms, bus_wall) = median_ms(net.as_mut(), model, &bus, 40);
        let (blank_ms, _) = median_ms(net.as_mut(), model, &blank, 40);
        let found = summary(&run(net.as_mut(), VisionTask::Detect, model, &bus, None, None).unwrap());
        let mut line = format!(
            "nms {model} score {floor:<4} max/class {max_boxes:<3}: bus {bus_ms:5.2} ms (call {bus_wall:5.2}), \
             blank {blank_ms:5.2} ms, {} found at 0.25, {} at 0.05",
            found.len(),
            low.detections.len()
        );
        if lanes {
            for n in [2, 4] {
                let net = open_with(&dev, model, &o);
                line += &format!(", {n} lanes {:5.1} frames/s", lanes_fps(net, n, model, &bus, &found));
            }
        }
        println!("{line}");
    }
}
