use serde::{Deserialize, Serialize};

/// The four `/halo/vision/*` endpoints.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum VisionTask {
    Detect,
    Faces,
    Embed,
    Classify,
}

impl VisionTask {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Detect => "detect",
            Self::Faces => "faces",
            Self::Embed => "embed",
            Self::Classify => "classify",
        }
    }

    /// The model kind that serves this task.
    pub fn model_kind(self) -> crate::ModelKind {
        match self {
            Self::Detect => crate::ModelKind::Detect,
            Self::Faces => crate::ModelKind::Face,
            Self::Embed => crate::ModelKind::Embed,
            Self::Classify => crate::ModelKind::Classify,
        }
    }
}

/// JSON body of every vision endpoint (multipart `image` is also accepted).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VisionRequest {
    #[serde(default)]
    pub model: Option<String>,
    /// Base64, or a `data:image/…;base64,` URI.
    pub image: String,
    #[serde(default)]
    pub threshold: Option<f32>,
    #[serde(default)]
    pub top_k: Option<u32>,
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
        assert!(r.model.is_none() && r.threshold.is_none());
        round_trip(&r);
        assert_eq!(serde_json::to_value(VisionTask::Faces).unwrap(), "faces");
    }
}
