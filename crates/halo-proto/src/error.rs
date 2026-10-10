use serde::{Deserialize, Serialize};

/// OpenAI-style error body, used by the OpenAI-compatible and halo routes:
/// `{"error":{"message":…,"type":…,"param":null,"code":null}}`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ApiError {
    pub error: ApiErrorBody,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ApiErrorBody {
    pub message: String,
    /// e.g. "invalid_request_error", "authentication_error", "server_error".
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(default)]
    pub param: Option<String>,
    #[serde(default)]
    pub code: Option<String>,
}

impl ApiError {
    pub fn new(kind: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            error: ApiErrorBody {
                message: message.into(),
                kind: kind.into(),
                param: None,
                code: None,
            },
        }
    }
}

/// Anthropic error body: `{"type":"error","error":{"type":…,"message":…}}`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnthropicError {
    #[serde(rename = "type")]
    pub kind: String,
    pub error: AnthropicErrorBody,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnthropicErrorBody {
    #[serde(rename = "type")]
    pub kind: String,
    pub message: String,
}

impl AnthropicError {
    pub fn new(kind: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            kind: "error".into(),
            error: AnthropicErrorBody {
                kind: kind.into(),
                message: message.into(),
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::round_trip;

    #[test]
    fn shapes() {
        let e = ApiError::new("invalid_request_error", "too long");
        assert_eq!(
            serde_json::to_value(&e).unwrap()["error"]["type"],
            "invalid_request_error"
        );
        round_trip(&e);
        let a = AnthropicError::new("invalid_request_error", "nope");
        let v = serde_json::to_value(&a).unwrap();
        assert_eq!(v["type"], "error");
        assert_eq!(v["error"]["message"], "nope");
        round_trip(&a);
    }
}
