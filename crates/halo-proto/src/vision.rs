use serde::{Deserialize, Serialize};

/// The five `/halo/vision/*` endpoints.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum VisionTask {
    Detect,
    Faces,
    Embed,
    Classify,
    Pose,
}

impl VisionTask {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Detect => "detect",
            Self::Faces => "faces",
            Self::Embed => "embed",
            Self::Classify => "classify",
            Self::Pose => "pose",
        }
    }

    /// The model kind that serves this task.
    pub fn model_kind(self) -> crate::ModelKind {
        match self {
            Self::Detect => crate::ModelKind::Detect,
            Self::Faces => crate::ModelKind::Face,
            Self::Embed => crate::ModelKind::Embed,
            Self::Classify => crate::ModelKind::Classify,
            Self::Pose => crate::ModelKind::Pose,
        }
    }
}

/// JSON body of every vision endpoint (multipart `image` is also accepted).
/// Exactly one of `image` and `images` is given: one image gets the task's
/// response, a list gets [`VisionResults`], one response per image in order.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VisionRequest {
    #[serde(default)]
    pub model: Option<String>,
    /// Base64, or a `data:image/…;base64,` URI.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image: Option<String>,
    /// Several images, encoded like `image`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub images: Vec<String>,
    #[serde(default)]
    pub threshold: Option<f32>,
    #[serde(default)]
    pub top_k: Option<u32>,
}

/// Answer to a request with `images`: `results[i]` is what a request with
/// `image: images[i]` would have got (e.g. a [`DetectResponse`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VisionResults<T> {
    pub results: Vec<T>,
}

/// Boxes are `[x1, y1, x2, y2]` in original image pixels.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Detection {
    pub label: String,
    pub class_id: u32,
    pub score: f32,
    #[serde(rename = "box")]
    pub bbox: [f32; 4],
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DetectResponse {
    pub model: String,
    pub width: u32,
    pub height: u32,
    /// Device inference time in milliseconds.
    pub ms: f32,
    pub detections: Vec<Detection>,
}

/// Landmarks: left eye, right eye, nose, left mouth corner, right mouth corner.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Face {
    pub score: f32,
    #[serde(rename = "box")]
    pub bbox: [f32; 4],
    pub landmarks: [[f32; 2]; 5],
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FacesResponse {
    pub model: String,
    pub width: u32,
    pub height: u32,
    pub ms: f32,
    pub faces: Vec<Face>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EmbedResponse {
    pub model: String,
    pub ms: f32,
    /// 512 floats, L2-normalized.
    pub embedding: Vec<f32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TopK {
    pub label: String,
    pub class_id: u32,
    pub score: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClassifyResponse {
    pub model: String,
    pub ms: f32,
    pub top: Vec<TopK>,
}

/// The 17 COCO body keypoints, in the order of [`Pose::keypoints`]. Left and
/// right are the person's own.
pub const POSE_KEYPOINTS: [&str; 17] = [
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
];

/// Keypoint pairs joined when a skeleton is drawn (indices into
/// [`POSE_KEYPOINTS`]): the `JOINT_PAIRS` of Hailo's model zoo and TAPPAS.
pub const POSE_SKELETON: [(usize, usize); 16] = [
    (0, 1),
    (1, 3),
    (0, 2),
    (2, 4),
    (5, 6),
    (5, 7),
    (7, 9),
    (6, 8),
    (8, 10),
    (5, 11),
    (6, 12),
    (11, 12),
    (11, 13),
    (12, 14),
    (13, 15),
    (14, 16),
];

/// One person. `keypoints` are `[x, y, score]` in original image pixels, in
/// [`POSE_KEYPOINTS`] order; the score (0–1) says how likely the keypoint is
/// visible, and a keypoint outside the image is clamped to its edge.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Pose {
    pub score: f32,
    #[serde(rename = "box")]
    pub bbox: [f32; 4],
    pub keypoints: [[f32; 3]; 17],
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PoseResponse {
    pub model: String,
    pub width: u32,
    pub height: u32,
    pub ms: f32,
    pub poses: Vec<Pose>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::round_trip;

    #[test]
    fn box_is_renamed() {
        let d = Detection {
            label: "cat".into(),
            class_id: 15,
            score: 0.9,
            bbox: [1.0, 2.0, 3.0, 4.0],
        };
        let v = serde_json::to_value(&d).unwrap();
        assert_eq!(v["box"], serde_json::json!([1.0, 2.0, 3.0, 4.0]));
        round_trip(&DetectResponse {
            model: "yolov8n".into(),
            width: 640,
            height: 480,
            ms: 4.2,
            detections: vec![d],
        });
    }

    #[test]
    fn vision_types_round_trip() {
        round_trip(&FacesResponse {
            model: "scrfd_10g".into(),
            width: 10,
            height: 10,
            ms: 1.0,
            faces: vec![Face {
                score: 0.8,
                bbox: [0.0; 4],
                landmarks: [[1.0, 2.0]; 5],
            }],
        });
        round_trip(&EmbedResponse {
            model: "arcface_mobilefacenet".into(),
            ms: 0.5,
            embedding: vec![0.6, 0.8],
        });
        round_trip(&ClassifyResponse {
            model: "resnet_v1_18".into(),
            ms: 0.7,
            top: vec![TopK {
                label: "tabby".into(),
                class_id: 281,
                score: 0.7,
            }],
        });
        let r: VisionRequest = serde_json::from_str(r#"{"image":"AAAA"}"#).unwrap();
        assert!(r.model.is_none() && r.threshold.is_none() && r.images.is_empty());
        assert_eq!(r.image.as_deref(), Some("AAAA"));
        // A single image is sent as before, without an `images` key.
        assert_eq!(
            serde_json::to_value(round_trip(&r)).unwrap(),
            serde_json::json!({
                "model": null, "image": "AAAA", "threshold": null, "top_k": null
            })
        );
        let r: VisionRequest = serde_json::from_str(r#"{"images":["AAAA","BBBB"]}"#).unwrap();
        assert_eq!((r.image, r.images.len()), (None, 2));
        round_trip(&VisionResults {
            results: vec![EmbedResponse {
                model: "arcface_mobilefacenet".into(),
                ms: 0.5,
                embedding: vec![1.0],
            }],
        });
        assert_eq!(serde_json::to_value(VisionTask::Faces).unwrap(), "faces");
    }

    #[test]
    fn pose_types() {
        let mut keypoints = [[0.0; 3]; 17];
        keypoints[16] = [5.0, 6.0, 0.25];
        let r = PoseResponse {
            model: "yolov8s_pose".into(),
            width: 640,
            height: 480,
            ms: 9.5,
            poses: vec![Pose {
                score: 0.9,
                bbox: [1.0, 2.0, 3.0, 4.0],
                keypoints,
            }],
        };
        let v = serde_json::to_value(&r).unwrap();
        assert_eq!(v["poses"][0]["box"], serde_json::json!([1.0, 2.0, 3.0, 4.0]));
        assert_eq!(v["poses"][0]["keypoints"][16], serde_json::json!([5.0, 6.0, 0.25]));
        round_trip(&r);
        assert_eq!(serde_json::to_value(VisionTask::Pose).unwrap(), "pose");
        assert_eq!(VisionTask::Pose.model_kind(), crate::ModelKind::Pose);
        assert!(crate::ModelKind::Pose.is_vision_net() && !crate::ModelKind::Pose.is_genai());
        // Every edge joins two different, existing keypoints, each pair once.
        let mut seen = std::collections::HashSet::new();
        for (a, b) in POSE_SKELETON {
            assert!(a < POSE_KEYPOINTS.len() && b < POSE_KEYPOINTS.len() && a != b);
            assert!(seen.insert((a.min(b), a.max(b))), "{a}-{b} twice");
        }
    }
}
