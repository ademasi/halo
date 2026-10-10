//! Errors of the chat and audio routes, in the OpenAI or Anthropic envelope.

use axum::http::StatusCode;
use axum::response::Response;
use serde_json::{Value, json};

use crate::manager::ManagerError;
use crate::routes::{anthropic_error, error};

/// An error answer, rendered in either API's envelope.
#[derive(Debug, Clone, PartialEq)]
pub struct Failure {
    pub status: StatusCode,
    pub message: String,
}

/// Non-standard "client closed request"; not retried by the SDKs.
pub const ABORTED: u16 = 499;

impl Failure {
    pub fn new(status: StatusCode, message: impl Into<String>) -> Self {
        Self {
            status,
            message: message.into(),
        }
    }

    pub fn bad_request(message: impl Into<String>) -> Self {
        Self::new(StatusCode::BAD_REQUEST, message)
    }

    pub fn openai_type(&self) -> &'static str {
        match self.status.as_u16() {
            401 => "authentication_error",
            404 => "not_found_error",
            503 => "overloaded_error",
            s if s < 500 => "invalid_request_error",
            _ => "server_error",
        }
    }

    pub fn anthropic_type(&self) -> &'static str {
        match self.status.as_u16() {
            401 => "authentication_error",
            404 => "not_found_error",
            413 => "request_too_large",
            503 => "overloaded_error",
            s if s < 500 => "invalid_request_error",
            _ => "api_error",
        }
    }

    pub fn openai(&self) -> Response {
        error(self.status, self.openai_type(), &self.message)
    }

    pub fn anthropic(&self) -> Response {
        anthropic_error(self.status, self.anthropic_type(), &self.message)
    }

    /// `{"error":{…}}` for an OpenAI-style SSE stream.
    pub fn openai_json(&self) -> Value {
        json!({"error": {"message": self.message, "type": self.openai_type(), "param": null, "code": null}})
    }

    /// The `error` event of an Anthropic stream.
    pub fn anthropic_json(&self) -> Value {
        json!({"type": "error", "error": {"type": self.anthropic_type(), "message": self.message}})
    }
}

impl From<ManagerError> for Failure {
    fn from(e: ManagerError) -> Self {
        match e {
            ManagerError::Backend(b) => b.into(),
            e => Self::new(e.status_code(), e.to_string()),
        }
    }
}

impl From<halo_hailo::Error> for Failure {
    fn from(e: halo_hailo::Error) -> Self {
        use halo_hailo::Error as E;
        match e {
            // "context length" is what clients (flm-transcribe) look for.
            E::ContextOverflow { need, max } => Self::bad_request(format!(
                "prompt is too long: {need} tokens, but the model context length is {max} tokens"
            )),
            E::Aborted => Self::new(StatusCode::from_u16(ABORTED).expect("valid status"), "request aborted"),
            e => {
                let e = ManagerError::Backend(e);
                Self::new(e.status_code(), e.to_string())
            }
        }
    }
}

/// A JSON request body, or a 400 saying what is wrong with it.
pub fn parse_body<T: serde::de::DeserializeOwned>(body: &[u8]) -> Result<T, Failure> {
    serde_json::from_slice(body).map_err(|e| Failure::bad_request(format!("invalid request body: {e}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn failures() {
        let f = Failure::from(halo_hailo::Error::ContextOverflow { need: 3003, max: 2048 });
        assert_eq!(f.status, StatusCode::BAD_REQUEST);
        assert!(f.message.contains("3003") && f.message.contains("2048") && f.message.contains("context length"));
        assert_eq!(f.anthropic_json()["error"]["type"], "invalid_request_error");
        let busy = Failure::from(ManagerError::Backend(halo_hailo::Error::DeviceBusy));
        assert_eq!((busy.status.as_u16(), busy.openai_type()), (503, "overloaded_error"));
        let gone = Failure::from(ManagerError::UnknownModel("x".into()));
        assert_eq!(gone.anthropic_type(), "not_found_error");
        assert_eq!(Failure::from(halo_hailo::Error::Aborted).status.as_u16(), ABORTED);
    }
}
