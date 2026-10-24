//! `halo detect <image>` and `halo pose <image>`: a table of what was found
//! (label/score/box, or score/box/keypoints per person), and with `--save`
//! the image with it drawn on.

use std::io::Write;
use std::path::Path;

use anyhow::Context;
use base64::Engine;
use halo_proto::{DetectResponse, PoseResponse, VisionRequest};

use crate::annotate;
use crate::api::Client;
use crate::out::Out;

/// `data:<mime>;base64,…` of an image file; the type comes from its magic
/// bytes, then its extension.
pub fn data_uri(path: &Path) -> anyhow::Result<String> {
    let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    let ext = path
        .extension()
        .map(|e| e.to_string_lossy().to_lowercase())
        .unwrap_or_default();
    let mime = match (&bytes[..bytes.len().min(12)], ext.as_str()) {
        ([0x89, b'P', b'N', b'G', ..], _) => "image/png",
        ([0xff, 0xd8, 0xff, ..], _) => "image/jpeg",
        ([b'R', b'I', b'F', b'F', _, _, _, _, b'W', b'E', b'B', b'P'], _) => "image/webp",
        ([b'G', b'I', b'F', b'8', ..], _) => "image/gif",
        (_, "png") => "image/png",
        (_, "jpg" | "jpeg") => "image/jpeg",
        (_, "webp") => "image/webp",
        _ => anyhow::bail!("{} is not a PNG, JPEG or WebP image", path.display()),
    };
    let b64 = base64::engine::general_purpose::STANDARD.encode(&bytes);
    Ok(format!("data:{mime};base64,{b64}"))
}

fn request(image: &Path, model: Option<String>, threshold: Option<f32>) -> anyhow::Result<VisionRequest> {
    Ok(VisionRequest {
        model,
        image: Some(data_uri(image)?),
        images: Vec::new(),
        threshold,
        top_k: None,
    })
}

pub async fn detect<O: Write, E: Write>(
    client: &Client,
    image: &Path,
    model: Option<String>,
    threshold: Option<f32>,
    save: Option<&Path>,
    out: &mut Out<O, E>,
) -> anyhow::Result<()> {
    let r = client.detect(&request(image, model, threshold)?).await?;
    if out.json {
        out.result(&serde_json::to_string_pretty(&r)?);
    } else {
        for line in detect_table(&r) {
            out.result(&line);
        }
    }
    if let Some(dst) = save {
        annotate::save(image, &r, dst)?;
    }
    if out.json {
        return Ok(());
    }
    let n = r.detections.len();
    let s = if n == 1 { "" } else { "s" };
    let saved = save.map(|p| format!(" → {}", p.display())).unwrap_or_default();
    out.ok(&format!(
        "{n} detection{s} · {} · {}×{} · {:.1} ms{saved}",
        r.model, r.width, r.height, r.ms
    ));
    Ok(())
}

pub async fn pose<O: Write, E: Write>(
    client: &Client,
    image: &Path,
    model: Option<String>,
    threshold: Option<f32>,
    save: Option<&Path>,
    out: &mut Out<O, E>,
) -> anyhow::Result<()> {
    let r = client.pose(&request(image, model, threshold)?).await?;
    if out.json {
        out.result(&serde_json::to_string_pretty(&r)?);
    } else {
        for line in pose_table(&r) {
            out.result(&line);
        }
    }
    if let Some(dst) = save {
        annotate::save(image, &r, dst)?;
    }
    if out.json {
        return Ok(());
    }
    let n = r.poses.len();
    let who = if n == 1 { "person" } else { "people" };
    let saved = save.map(|p| format!(" → {}", p.display())).unwrap_or_default();
    out.ok(&format!(
        "{n} {who} · {} · {}×{} · {:.1} ms{saved}",
        r.model, r.width, r.height, r.ms
    ));
    Ok(())
}

/// Header plus one row per person: score, box in image pixels and how many
/// of the keypoints are visible (score at least
/// [`annotate::KEYPOINT_MIN_SCORE`], the ones `--save` draws). Empty when
/// there is nobody; `--json` has every keypoint.
pub fn pose_table(r: &PoseResponse) -> Vec<String> {
    if r.poses.is_empty() {
        return Vec::new();
    }
    let mut lines = vec![format!(
        "{:>5}  {:>5} {:>5} {:>5} {:>5}  keypoints",
        "score", "x1", "y1", "x2", "y2"
    )];
    for p in &r.poses {
        let [x1, y1, x2, y2] = p.bbox.map(|v| v.round() as i64);
        let seen = p
            .keypoints
            .iter()
            .filter(|k| k[2] >= annotate::KEYPOINT_MIN_SCORE)
            .count();
        lines.push(format!(
            "{:>5.2}  {x1:>5} {y1:>5} {x2:>5} {y2:>5}  {seen}/{}",
            p.score,
            p.keypoints.len()
        ));
    }
    lines
}

/// Header plus one row per detection; boxes in image pixels. Empty when
/// there is nothing.
pub fn detect_table(r: &DetectResponse) -> Vec<String> {
    if r.detections.is_empty() {
        return Vec::new();
    }
    let w = r.detections.iter().map(|d| d.label.len()).max().unwrap_or(0).max(5);
    let mut lines = vec![format!(
        "{:<w$}  {:>5}  {:>5} {:>5} {:>5} {:>5}",
        "label", "score", "x1", "y1", "x2", "y2"
    )];
    for d in &r.detections {
        let [x1, y1, x2, y2] = d.bbox.map(|v| v.round() as i64);
        lines.push(format!(
            "{:<w$}  {:>5.2}  {x1:>5} {y1:>5} {x2:>5} {y2:>5}",
            d.label, d.score
        ));
    }
    lines
}

#[cfg(test)]
mod tests {
    use halo_proto::{Detection, Pose};

    use super::*;

    #[test]
    fn table() {
        let r = DetectResponse {
            model: "yolov8n".into(),
            width: 640,
            height: 480,
            ms: 4.2,
            detections: vec![
                Detection {
                    label: "person".into(),
                    class_id: 0,
                    score: 0.912,
                    bbox: [12.4, 34.0, 200.0, 180.6],
                },
                Detection {
                    label: "cat".into(),
                    class_id: 15,
                    score: 0.5,
                    bbox: [0.0, 0.0, 639.0, 479.0],
                },
            ],
        };
        assert_eq!(
            detect_table(&r),
            [
                "label   score     x1    y1    x2    y2",
                "person   0.91     12    34   200   181",
                "cat      0.50      0     0   639   479",
            ]
        );
    }

    #[test]
    fn pose_rows() {
        let mut keypoints = [[1.0, 2.0, 0.9]; 17];
        keypoints[0][2] = 0.49;
        keypoints[16][2] = 0.5;
        let mut r = PoseResponse {
            model: "yolov8s_pose".into(),
            width: 640,
            height: 480,
            ms: 9.0,
            poses: vec![Pose {
                score: 0.876,
                bbox: [12.4, 34.0, 200.0, 460.6],
                keypoints,
            }],
        };
        assert_eq!(
            pose_table(&r),
            [
                "score     x1    y1    x2    y2  keypoints",
                " 0.88     12    34   200   461  16/17",
            ]
        );
        r.poses.clear();
        assert!(pose_table(&r).is_empty());
    }

    #[test]
    fn data_uris() {
        let dir = tempfile::tempdir().unwrap();
        let jpg = dir.path().join("x.bin");
        std::fs::write(&jpg, [0xff, 0xd8, 0xff, 0xe0]).unwrap();
        assert!(data_uri(&jpg).unwrap().starts_with("data:image/jpeg;base64,"));
        let txt = dir.path().join("x.txt");
        std::fs::write(&txt, b"hello").unwrap();
        assert!(data_uri(&txt).is_err());
        assert!(data_uri(&dir.path().join("missing.png")).is_err());
    }
}
