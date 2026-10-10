//! Image pre/post-processing for `/halo/vision/*` and the VLM: decoding,
//! letterboxing, Hailo NMS parsing, SCRFD decoding, face alignment, top-k.
//! No device access; [`run`] drives a [`Net`] through one task.

mod classify;
mod detect;
mod faces;
mod img;
mod labels;
mod resize;

use std::time::Instant;

use halo_hailo::{Net, Result};
use halo_proto::{ClassifyResponse, DetectResponse, Detection, EmbedResponse, Face, FacesResponse, TopK, VisionTask};
use image::RgbImage;

pub use classify::{l2_normalize, softmax_top_k};
pub use detect::{RawDetection, iou, nms, parse_nms_by_class};
pub use faces::{ARCFACE_REFERENCE, FACE_CROP, RawFace, align_face, decode_scrfd, largest_face};
pub use img::{
    Letterbox, center_crop, decode_base64, decode_base64_image, decode_image, letterbox, resize_exact, to_frame,
    vlm_frame,
};
pub use labels::{COCO_LABELS, coco_label, imagenet_label};

pub const DEFAULT_DETECT_THRESHOLD: f32 = 0.25;
pub const DEFAULT_FACE_THRESHOLD: f32 = 0.5;
pub const FACE_NMS_IOU: f32 = 0.4;
pub const DEFAULT_TOP_K: u32 = 5;
/// Classifiers see the central 87.5 % of the image (224 of 256).
pub const IMAGENET_CROP: f32 = 0.875;

#[derive(Debug, thiserror::Error)]
pub enum VisionError {
    #[error("invalid base64 image: {0}")]
    Base64(String),
    #[error("cannot decode image: {0}")]
    Image(String),
}

/// Run one vision task on `net` and return the endpoint's JSON response
/// (`DetectResponse`, `FacesResponse`, `EmbedResponse` or `ClassifyResponse`).
/// `img` is the original image; results are in its pixel coordinates. For
/// `Embed`, `img` must already be a face crop (ideally [`align_face`]'s
/// [`FACE_CROP`]² output; anything else is stretched to the net input).
pub fn run(
    net: &mut dyn Net,
    task: VisionTask,
    model: &str,
    img: &RgbImage,
    threshold: Option<f32>,
    top_k: Option<u32>,
) -> Result<serde_json::Value> {
    let (h, w, _) = net.input_shape();
    let model = model.to_owned();
    let (width, height) = img.dimensions();
    let value = match task {
        VisionTask::Detect => {
            let (input, lb) = letterbox(img, w, h);
            let t0 = Instant::now();
            let outputs = net.infer(&to_frame(input))?;
            let ms = elapsed_ms(t0);
            let nms = outputs.first().ok_or_else(|| runtime("detector returned no output"))?;
            let classes = nms.shape.first().copied().unwrap_or(80) as usize;
            let threshold = threshold.unwrap_or(DEFAULT_DETECT_THRESHOLD);
            let detections = parse_nms_by_class(&nms.data, classes, threshold)
                .into_iter()
                .map(|d| Detection {
                    label: coco_label(d.class_id as usize).to_owned(),
                    class_id: d.class_id,
                    score: d.score,
                    bbox: lb.box_to_src(scale_box(d.bbox, w, h)),
                })
                .collect();
            serde_json::to_value(DetectResponse {
                model,
                width,
                height,
                ms,
                detections,
            })
        }
        VisionTask::Faces => {
            let (input, lb) = letterbox(img, w, h);
            let t0 = Instant::now();
            let outputs = net.infer(&to_frame(input))?;
            let ms = elapsed_ms(t0);
            let threshold = threshold.unwrap_or(DEFAULT_FACE_THRESHOLD);
            let faces = decode_scrfd(&outputs, w, h, threshold, FACE_NMS_IOU)
                .into_iter()
                .map(|f| Face {
                    score: f.score,
                    bbox: lb.box_to_src(f.bbox),
                    landmarks: f.landmarks.map(|[x, y]| {
                        let (x, y) = lb.to_src(x, y);
                        [x, y]
                    }),
                })
                .collect();
            serde_json::to_value(FacesResponse {
                model,
                width,
                height,
                ms,
                faces,
            })
        }
        VisionTask::Embed => {
            let t0 = Instant::now();
            let outputs = net.infer(&to_frame(resize_exact(img, w, h)))?;
            let ms = elapsed_ms(t0);
            let mut embedding = outputs
                .into_iter()
                .next()
                .ok_or_else(|| runtime("embedder returned no output"))?
                .data;
            l2_normalize(&mut embedding);
            serde_json::to_value(EmbedResponse { model, ms, embedding })
        }
        VisionTask::Classify => {
            let input = resize_exact(&center_crop(img, w, h, IMAGENET_CROP), w, h);
            let t0 = Instant::now();
            let outputs = net.infer(&to_frame(input))?;
            let ms = elapsed_ms(t0);
            let logits = outputs
                .first()
                .ok_or_else(|| runtime("classifier returned no output"))?;
            let k = top_k.unwrap_or(DEFAULT_TOP_K) as usize;
            let top = softmax_top_k(&logits.data, k)
                .into_iter()
                .map(|(i, score)| TopK {
                    label: imagenet_label(i),
                    class_id: i as u32,
                    score,
                })
                .collect();
            serde_json::to_value(ClassifyResponse { model, ms, top })
        }
    };
    value.map_err(|e| runtime(&e.to_string()))
}

fn runtime(msg: &str) -> halo_hailo::Error {
    halo_hailo::Error::Runtime(msg.to_owned())
}

fn elapsed_ms(t0: Instant) -> f32 {
    t0.elapsed().as_secs_f32() * 1000.0
}

/// Normalized `[x1,y1,x2,y2]` → net input pixels.
fn scale_box(b: [f32; 4], w: u32, h: u32) -> [f32; 4] {
    [b[0] * w as f32, b[1] * h as f32, b[2] * w as f32, b[3] * h as f32]
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use halo_hailo::fake::FakeNet;
    use halo_proto::{ClassifyResponse, DetectResponse, EmbedResponse, FacesResponse};

    use super::*;

    fn photo() -> RgbImage {
        RgbImage::from_pixel(1280, 720, image::Rgb([10, 20, 30]))
    }

    #[test]
    fn fake_detect_end_to_end() {
        let mut net = FakeNet::for_hef(Path::new("yolov8n.hef"));
        let v = run(&mut net, VisionTask::Detect, "yolov8n", &photo(), None, None).unwrap();
        let r: DetectResponse = serde_json::from_value(v).unwrap();
        assert_eq!((r.width, r.height), (1280, 720));
        assert_eq!(r.detections.len(), 2);
        assert_eq!(r.detections[0].label, "person");
        assert_eq!(r.detections[1].label, "cat");
        // 640x640 letterbox of 1280x720: scale 0.5, pad_y 140.
        // person: x 0.3..0.7, y 0.2..0.8 of the input → x 384..896, y 0..720.
        let b = r.detections[0].bbox;
        assert!((b[0] - 384.0).abs() < 1.0 && (b[2] - 896.0).abs() < 1.0, "{b:?}");
        assert!(b[1] == 0.0 && (b[3] - 720.0).abs() < 1.0, "{b:?}");
    }

    #[test]
    fn fake_faces_embed_classify() {
        let mut faces = FakeNet::for_hef(Path::new("scrfd_10g.hef"));
        let v = run(&mut faces, VisionTask::Faces, "scrfd_10g", &photo(), None, None).unwrap();
        let r: FacesResponse = serde_json::from_value(v).unwrap();
        assert_eq!(r.faces.len(), 1);
        // fake face: cell (8,10) at stride 32 → centre (320,256) in input, box 256..384 x 160..352
        // → original: x 512..768, y (160-140)*2=40 .. (352-140)*2=424
        let b = r.faces[0].bbox;
        assert!(
            (b[0] - 512.0).abs() < 1.0 && (b[1] - 40.0).abs() < 1.0 && (b[3] - 424.0).abs() < 1.0,
            "{b:?}"
        );

        let mut emb = FakeNet::for_hef(Path::new("arcface_mobilefacenet.hef"));
        let v = run(&mut emb, VisionTask::Embed, "arcface", &photo(), None, None).unwrap();
        let r: EmbedResponse = serde_json::from_value(v).unwrap();
        let norm: f32 = r.embedding.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert_eq!(r.embedding.len(), 512);
        assert!((norm - 1.0).abs() < 1e-4);

        let mut cls = FakeNet::for_hef(Path::new("resnet_v1_18.hef"));
        let v = run(&mut cls, VisionTask::Classify, "resnet_v1_18", &photo(), None, Some(3)).unwrap();
        let r: ClassifyResponse = serde_json::from_value(v).unwrap();
        assert_eq!(r.top.len(), 3);
        assert_eq!(r.top[0].class_id, halo_hailo::fake::FAKE_TOP_CLASS);
    }
}
