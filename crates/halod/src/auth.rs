//! `Authorization: Bearer <token>` or `x-api-key: <token>` on every route
//! except `/health`.

use axum::Json;
use axum::extract::{Request, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use halo_proto::{AnthropicError, ApiError};

use crate::state::AppState;

const MESSAGE: &str = "missing or invalid API token (send Authorization: Bearer <token> or x-api-key: <token>)";

pub async fn require_token(State(state): State<AppState>, req: Request, next: Next) -> Response {
    if state.token.is_empty() || presented(req.headers()).is_some_and(|t| constant_time_eq(t, &state.token)) {
        return next.run(req).await;
    }
    if req.uri().path().starts_with("/v1/messages") {
        (
            StatusCode::UNAUTHORIZED,
            Json(AnthropicError::new("authentication_error", MESSAGE)),
        )
            .into_response()
    } else {
        (
            StatusCode::UNAUTHORIZED,
            Json(ApiError::new("authentication_error", MESSAGE)),
        )
            .into_response()
    }
}

fn presented(headers: &HeaderMap) -> Option<&str> {
    let bearer = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer ").or_else(|| v.strip_prefix("bearer ")));
    bearer
        .or_else(|| headers.get("x-api-key").and_then(|v| v.to_str().ok()))
        .map(str::trim)
}

fn constant_time_eq(a: &str, b: &str) -> bool {
    a.len() == b.len() && a.bytes().zip(b.bytes()).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn token_sources() {
        let mut h = HeaderMap::new();
        assert_eq!(presented(&h), None);
        h.insert("x-api-key", "k1".parse().unwrap());
        assert_eq!(presented(&h), Some("k1"));
        h.insert(header::AUTHORIZATION, "Bearer k2".parse().unwrap());
        assert_eq!(presented(&h), Some("k2"));
        assert!(constant_time_eq("abc", "abc") && !constant_time_eq("abc", "abd") && !constant_time_eq("a", "ab"));
    }
}
