//! `/halo/vision/{detect,faces,embed,classify,pose}`.
//!
//! Body: JSON `{"model"?, "image", "threshold"?, "top_k"?}` with the image as
//! base64 or a `data:` URI, or multipart with an `image` file part and the
//! same optional fields as text parts. Without `model` the first catalog
//! model of the task's kind serves it. `embed` takes a face crop; any image
//! that is not already a 112×112 crop goes through the default face model
//! first and its largest face is aligned.

use axum::extract::{FromRequest, Multipart, Request, State};
use axum::http::StatusCode;
use axum::http::header::CONTENT_TYPE;
use axum::response::{IntoResponse, Response};
use axum::routing::{MethodRouter, post};
use axum::{Json, Router};
use halo_proto::{FacesResponse, ModelKind, VisionRequest, VisionTask};
use halo_vision::FACE_CROP;
use image::RgbImage;

use super::{Peer, error};
use crate::manager::{Job, JobOutput, ManagerError};
use crate::state::AppState;

pub fn router() -> Router<AppState> {
    Router::new()
        .route("/halo/vision/detect", task(VisionTask::Detect))
        .route("/halo/vision/faces", task(VisionTask::Faces))
        .route("/halo/vision/embed", task(VisionTask::Embed))
        .route("/halo/vision/classify", task(VisionTask::Classify))
        .route("/halo/vision/pose", task(VisionTask::Pose))
}

fn task(task: VisionTask) -> MethodRouter<AppState> {
    post(
        move |State(state): State<AppState>, Peer(peer): Peer, req: Request| async move {
            match serve(task, &state, peer, req).await {
                Ok(body) => Json(body).into_response(),
                Err(fail) => fail.into_response(),
            }
        },
    )
}

/// An error response, kept small until it is rendered.
struct Fail(StatusCode, &'static str, String);

impl Fail {
    fn bad_request(message: impl Into<String>) -> Self {
        Self(StatusCode::BAD_REQUEST, "invalid_request_error", message.into())
    }

    fn internal(message: impl Into<String>) -> Self {
        Self(StatusCode::INTERNAL_SERVER_ERROR, "server_error", message.into())
    }

    /// An axum extractor rejection, keeping its status.
    fn rejected(status: StatusCode, message: String) -> Self {
        Self(status, "invalid_request_error", message)
    }
}

impl From<ManagerError> for Fail {
    fn from(e: ManagerError) -> Self {
        Self(e.status_code(), e.error_type(), e.to_string())
    }
}

impl IntoResponse for Fail {
    fn into_response(self) -> Response {
        error(self.0, self.1, self.2)
    }
}

/// The image as sent: base64 text (JSON) or raw file bytes (multipart).
enum Encoded {
    Base64(String),
    Bytes(Vec<u8>),
}

#[derive(Default)]
struct Input {
    model: Option<String>,
    image: Option<Encoded>,
    threshold: Option<f32>,
    top_k: Option<u32>,
}

async fn serve(task: VisionTask, state: &AppState, peer: String, req: Request) -> Result<serde_json::Value, Fail> {
    let input = read_input(state, req).await?;
    if input.threshold.is_some_and(|t| !(0.0..=1.0).contains(&t)) {
        return Err(Fail::bad_request("threshold must be between 0 and 1"));
    }
    if input.top_k == Some(0) {
        return Err(Fail::bad_request("top_k must be at least 1"));
    }
    let model = match input.model.as_deref().map(str::trim).filter(|m| !m.is_empty()) {
        Some(m) => m.to_owned(),
        None => default_model(state, task.model_kind())?,
    };
    let mut image = decode(input.image.ok_or_else(|| Fail::bad_request("missing image"))?).await?;
    if task == VisionTask::Embed && image.dimensions() != (FACE_CROP, FACE_CROP) {
        image = align_largest_face(state, &peer, image).await?;
    }
    let job = Job::Vision {
        task,
        image,
        threshold: input.threshold,
        top_k: input.top_k,
    };
    run(state, &model, job, peer).await
}

async fn read_input(state: &AppState, req: Request) -> Result<Input, Fail> {
    let multipart = req
        .headers()
        .get(CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|ct| ct.starts_with("multipart/form-data"));
    if !multipart {
        let Json(r) = Json::<VisionRequest>::from_request(req, state)
            .await
            .map_err(|e| Fail::rejected(e.status(), e.body_text()))?;
        return Ok(Input {
            model: r.model,
            image: Some(Encoded::Base64(r.image)),
            threshold: r.threshold,
            top_k: r.top_k,
        });
    }
    let rejected = |e: axum::extract::multipart::MultipartError| Fail::rejected(e.status(), e.body_text());
    let mut form = Multipart::from_request(req, state)
        .await
        .map_err(|e| Fail::rejected(e.status(), e.body_text()))?;
    let mut input = Input::default();
    while let Some(field) = form.next_field().await.map_err(rejected)? {
        let name = field.name().unwrap_or_default().to_owned();
        if name == "image" {
            input.image = Some(Encoded::Bytes(field.bytes().await.map_err(rejected)?.to_vec()));
            continue;
        }
        let text = field.text().await.map_err(rejected)?;
        let text = text.trim();
        match name.as_str() {
            "model" => input.model = Some(text.to_owned()),
            "threshold" => input.threshold = Some(parse_field(&name, text)?),
            "top_k" => input.top_k = Some(parse_field(&name, text)?),
            _ => {}
        }
    }
    Ok(input)
}

fn parse_field<T: std::str::FromStr>(name: &str, text: &str) -> Result<T, Fail> {
    text.parse()
        .map_err(|_| Fail::bad_request(format!("{name}: cannot parse \"{text}\"")))
}

fn default_model(state: &AppState, kind: ModelKind) -> Result<String, Fail> {
    state.manager.default_for(kind).ok_or_else(|| {
        Fail(
            StatusCode::NOT_FOUND,
            "not_found_error",
            format!("no {kind} model in the catalog"),
        )
    })
}

/// Base64 and image decoding, off the async runtime.
async fn decode(image: Encoded) -> Result<RgbImage, Fail> {
    tokio::task::spawn_blocking(move || match image {
        Encoded::Base64(s) => halo_vision::decode_base64_image(&s),
        Encoded::Bytes(b) => halo_vision::decode_image(&b),
    })
    .await
    .map_err(|e| Fail::internal(e.to_string()))?
    .map_err(|e| Fail::bad_request(e.to_string()))
}

/// Find the largest face with the default face model and align it to the
/// ArcFace crop.
async fn align_largest_face(state: &AppState, peer: &str, image: RgbImage) -> Result<RgbImage, Fail> {
    let face_model = default_model(state, ModelKind::Face)?;
    let job = Job::Vision {
        task: VisionTask::Faces,
        image: image.clone(),
        threshold: None,
        top_k: None,
    };
    let faces: FacesResponse = serde_json::from_value(run(state, &face_model, job, peer.to_owned()).await?)
        .map_err(|e| Fail::internal(e.to_string()))?;
    let face = halo_vision::largest_face(&faces.faces).ok_or_else(|| {
        Fail(
            StatusCode::UNPROCESSABLE_ENTITY,
            "invalid_request_error",
            format!("no face found in the image (send a {FACE_CROP}x{FACE_CROP} aligned face crop to skip detection)"),
        )
    })?;
    Ok(halo_vision::align_face(&image, &face.landmarks))
}

async fn run(state: &AppState, model: &str, job: Job, peer: String) -> Result<serde_json::Value, Fail> {
    let handle = state.manager.submit(model, job, peer).await?;
    match handle.finish().await {
        Ok(JobOutput::Vision(v)) => Ok(v),
        Ok(_) => Err(Fail::internal("the model returned a non-vision result")),
        Err(e) => Err(ManagerError::Backend(e).into()),
    }
}

#[cfg(test)]
mod tests {
    use axum::body::Body;
    use base64::Engine;
    use base64::engine::general_purpose::STANDARD;
    use halo_hailo::fake::{FAKE_POSE_HIDDEN, FAKE_POSE_SCORE};
    use halo_proto::{ClassifyResponse, DetectResponse, EmbedResponse, FacesResponse, POSE_KEYPOINTS, PoseResponse};
    use http_body_util::BodyExt;
    use serde_json::{Value, json};
    use tower::ServiceExt;

    use super::*;
    use crate::Config;

    const BOUNDARY: &str = "halo-test-boundary";

    fn app() -> Router {
        // No classify net ships in the seed catalog; add one for the route tests.
        let mut cfg = Config {
            token: "secret".into(),
            ..Config::default()
        };
        cfg.models.push(
            serde_json::from_value(json!({
                "id": "resnet_v1_18", "kind": "classify", "hef": "resnet_v1_18.hef"
            }))
            .unwrap(),
        );
        crate::fake_app(cfg).0
    }

    fn png(w: u32, h: u32) -> Vec<u8> {
        let mut out = Vec::new();
        RgbImage::from_pixel(w, h, image::Rgb([90, 120, 150]))
            .write_to(&mut std::io::Cursor::new(&mut out), image::ImageFormat::Png)
            .unwrap();
        out
    }

    async fn send(req: axum::http::request::Builder, body: Body) -> (StatusCode, Value) {
        let resp = app()
            .oneshot(req.header("authorization", "Bearer secret").body(body).unwrap())
            .await
            .unwrap();
        let status = resp.status();
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        (status, serde_json::from_slice(&bytes).unwrap_or(Value::Null))
    }

    async fn post_json(path: &str, body: Value) -> (StatusCode, Value) {
        let req = Request::post(path).header(CONTENT_TYPE, "application/json");
        send(req, Body::from(body.to_string())).await
    }

    /// `fields`: (name, value); `image` is sent as a file part.
    async fn post_multipart(path: &str, image: &[u8], fields: &[(&str, &str)]) -> (StatusCode, Value) {
        let mut body = Vec::new();
        for (name, value) in fields {
            body.extend(
                format!("--{BOUNDARY}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n").bytes(),
            );
        }
        body.extend(
            format!(
                "--{BOUNDARY}\r\nContent-Disposition: form-data; name=\"image\"; filename=\"x.png\"\r\nContent-Type: application/octet-stream\r\n\r\n"
            )
            .bytes(),
        );
        body.extend_from_slice(image);
        body.extend(format!("\r\n--{BOUNDARY}--\r\n").bytes());
        let req = Request::post(path).header(CONTENT_TYPE, format!("multipart/form-data; boundary={BOUNDARY}"));
        send(req, Body::from(body)).await
    }

    #[tokio::test]
    async fn detect_takes_base64_or_data_uri() {
        let b64 = STANDARD.encode(png(1280, 720));
        let (s, v) = post_json("/halo/vision/detect", json!({ "image": b64 })).await;
        assert_eq!(s, StatusCode::OK, "{v}");
        let r: DetectResponse = serde_json::from_value(v).unwrap();
        assert_eq!((r.model.as_str(), r.width, r.height), ("yolov11s", 1280, 720));
        let labels: Vec<&str> = r.detections.iter().map(|d| d.label.as_str()).collect();
        assert_eq!(labels, ["person", "cat"]);

        let uri = format!("data:image/png;base64,{b64}");
        let (s, v) = post_json("/halo/vision/detect", json!({ "image": uri, "threshold": 0.7 })).await;
        assert_eq!(s, StatusCode::OK, "{v}");
        assert_eq!(v["detections"].as_array().unwrap().len(), 1);
    }

    #[tokio::test]
    async fn multipart_with_model_and_threshold() {
        let fields = [("model", "yolov8n"), ("threshold", "0.7")];
        let (s, v) = post_multipart("/halo/vision/detect", &png(64, 48), &fields).await;
        assert_eq!(s, StatusCode::OK, "{v}");
        let r: DetectResponse = serde_json::from_value(v).unwrap();
        assert_eq!((r.model.as_str(), r.width, r.height), ("yolov8n", 64, 48));
        assert_eq!(r.detections.len(), 1);

        let (s, v) = post_multipart("/halo/vision/classify", &png(300, 200), &[("top_k", "3")]).await;
        assert_eq!(s, StatusCode::OK, "{v}");
        let r: ClassifyResponse = serde_json::from_value(v).unwrap();
        assert_eq!(r.top.len(), 3);
        assert_eq!(r.top[0].label, "tabby");
    }

    #[tokio::test]
    async fn faces_and_embed() {
        let image = STANDARD.encode(png(640, 480));
        let (s, v) = post_json("/halo/vision/faces", json!({ "image": image })).await;
        assert_eq!(s, StatusCode::OK, "{v}");
        let r: FacesResponse = serde_json::from_value(v).unwrap();
        assert_eq!((r.model.as_str(), r.faces.len()), ("scrfd_10g", 1));

        // A full image goes through the face model first; a crop does not.
        for (w, h) in [(640, 480), (FACE_CROP, FACE_CROP)] {
            let image = STANDARD.encode(png(w, h));
            let (s, v) = post_json("/halo/vision/embed", json!({ "image": image })).await;
            assert_eq!(s, StatusCode::OK, "{v}");
            let r: EmbedResponse = serde_json::from_value(v).unwrap();
            assert_eq!((r.model.as_str(), r.embedding.len()), ("arcface_mobilefacenet", 512));
            let norm: f32 = r.embedding.iter().map(|x| x * x).sum::<f32>().sqrt();
            assert!((norm - 1.0).abs() < 1e-4);
        }
    }

    #[tokio::test]
    async fn pose_finds_people_and_their_keypoints() {
        let image = STANDARD.encode(png(1280, 720));
        let (s, v) = post_json("/halo/vision/pose", json!({ "image": image })).await;
        assert_eq!(s, StatusCode::OK, "{v}");
        let r: PoseResponse = serde_json::from_value(v).unwrap();
        assert_eq!((r.model.as_str(), r.width, r.height), ("yolov8m_pose", 1280, 720));
        assert_eq!(r.poses.len(), 1);
        let p = &r.poses[0];
        assert_eq!(p.score, FAKE_POSE_SCORE);
        // The fake person, 272..400 x 176..464 of the 640x640 letterbox
        // (scale 0.5, pad_y 140), in the original's pixels.
        let want = [544.0, 72.0, 800.0, 648.0];
        assert!(
            p.bbox.iter().zip(want).all(|(a, b)| (a - b).abs() < 0.01),
            "{:?}",
            p.bbox
        );
        assert_eq!(p.keypoints.len(), POSE_KEYPOINTS.len());
        for (j, [x, y, score]) in p.keypoints.iter().copied().enumerate() {
            assert!(
                (544.0..=800.0).contains(&x) && (72.0..=648.0).contains(&y),
                "{j}: inside the box"
            );
            assert_eq!(score < 0.5, FAKE_POSE_HIDDEN.contains(&j), "{j}: {score}");
        }

        let fields = [("model", "yolov8s_pose"), ("threshold", "0.9")];
        let (s, v) = post_multipart("/halo/vision/pose", &png(64, 48), &fields).await;
        assert_eq!(s, StatusCode::OK, "{v}");
        let r: PoseResponse = serde_json::from_value(v).unwrap();
        assert_eq!((r.model.as_str(), r.width, r.height), ("yolov8s_pose", 64, 48));
        assert!(r.poses.is_empty());

        // A detector does not serve pose, nor a pose net detection.
        let (s, v) = post_json("/halo/vision/pose", json!({ "image": image, "model": "yolov8n" })).await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "{v}");
        let (s, v) = post_json(
            "/halo/vision/detect",
            json!({ "image": image, "model": "yolov8s_pose" }),
        )
        .await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "{v}");
        let (s, v) = post_json("/halo/vision/pose", json!({ "image": image, "threshold": -0.1 })).await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "{v}");
    }

    #[tokio::test]
    async fn bad_requests() {
        let image = STANDARD.encode(png(8, 8));
        let cases = [
            (json!({ "image": "!!!" }), StatusCode::BAD_REQUEST),
            (
                json!({ "image": STANDARD.encode(b"not an image") }),
                StatusCode::BAD_REQUEST,
            ),
            (json!({ "image": image, "threshold": 2.0 }), StatusCode::BAD_REQUEST),
            (json!({ "image": image, "top_k": 0 }), StatusCode::BAD_REQUEST),
            (
                json!({ "image": image, "model": "resnet_v1_18" }),
                StatusCode::BAD_REQUEST,
            ),
            (json!({ "image": image, "model": "nope" }), StatusCode::NOT_FOUND),
        ];
        for (body, want) in cases {
            let (s, v) = post_json("/halo/vision/detect", body.clone()).await;
            assert_eq!(s, want, "{body} -> {v}");
            assert!(v["error"]["message"].is_string(), "{v}");
        }
        let (s, _) = post_json("/halo/vision/detect", json!({ "model": "yolov8n" })).await;
        assert!(s.is_client_error());
        let (s, v) = post_multipart("/halo/vision/detect", b"junk", &[("threshold", "high")]).await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "{v}");

        let req = Request::post("/halo/vision/detect")
            .header(CONTENT_TYPE, "application/json")
            .body(Body::from(json!({ "image": image }).to_string()))
            .unwrap();
        assert_eq!(app().oneshot(req).await.unwrap().status(), StatusCode::UNAUTHORIZED);
    }
}
