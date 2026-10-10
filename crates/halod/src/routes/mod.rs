//! Router composition and helpers shared by the route modules. Each module
//! exposes `pub fn router() -> Router<AppState>`; everything but `/health`
//! sits behind the token check.

pub mod anthropic;
pub mod audio;
pub mod halo;
pub mod openai;
pub mod vision;

use std::convert::Infallible;
use std::net::SocketAddr;

use axum::extract::{ConnectInfo, DefaultBodyLimit, FromRequestParts};
use axum::http::StatusCode;
use axum::http::request::Parts;
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use axum::{Json, Router, middleware};
use halo_proto::{AnthropicError, ApiError, Health};
use tower_http::trace::TraceLayer;

use crate::auth;
use crate::manager::ManagerError;
use crate::state::AppState;

/// Largest accepted request body (an hour of 16 kHz WAV is ~115 MB).
pub const MAX_BODY_BYTES: usize = 512 * 1024 * 1024;

pub fn router(state: AppState) -> Router {
    let api = Router::new()
        .merge(openai::router())
        .merge(anthropic::router())
        .merge(audio::router())
        .merge(vision::router())
        .merge(halo::router())
        .route_layer(middleware::from_fn_with_state(state.clone(), auth::require_token));
    Router::new()
        .route("/health", get(health))
        .merge(api)
        .fallback(|| async { error(StatusCode::NOT_FOUND, "not_found_error", "no such endpoint") })
        .layer(DefaultBodyLimit::max(MAX_BODY_BYTES))
        .layer(TraceLayer::new_for_http())
        .with_state(state)
}

async fn health() -> Json<Health> {
    Json(Health::ok())
}

/// The client's `ip:port`, or "local" when there is no socket (tests).
#[derive(Debug, Clone)]
pub struct Peer(pub String);

impl<S: Send + Sync> FromRequestParts<S> for Peer {
    type Rejection = Infallible;

    async fn from_request_parts(parts: &mut Parts, _state: &S) -> Result<Self, Self::Rejection> {
        let addr = parts
            .extensions
            .get::<ConnectInfo<SocketAddr>>()
            .map(|c| c.0.to_string());
        Ok(Peer(addr.unwrap_or_else(|| "local".into())))
    }
}

/// OpenAI/halo-style error response.
pub fn error(status: StatusCode, kind: &str, message: impl Into<String>) -> Response {
    with_retry_after(status, (status, Json(ApiError::new(kind, message))).into_response())
}

/// Anthropic-style error response.
pub fn anthropic_error(status: StatusCode, kind: &str, message: impl Into<String>) -> Response {
    with_retry_after(
        status,
        (status, Json(AnthropicError::new(kind, message))).into_response(),
    )
}

/// 503s (restarting, out of memory, device busy) say when to retry; the
/// OpenAI and Anthropic SDKs wait that long. A restart takes ~3 s. Other
/// 4xx answers tell those SDKs not to retry at all (they otherwise retry
/// 408/409/429 by default).
fn with_retry_after(status: StatusCode, mut response: Response) -> Response {
    use axum::http::HeaderValue;
    let headers = response.headers_mut();
    if status == StatusCode::SERVICE_UNAVAILABLE {
        headers.insert(axum::http::header::RETRY_AFTER, HeaderValue::from_static("5"));
    } else if status.is_client_error() && status != StatusCode::TOO_MANY_REQUESTS {
        headers.insert("x-should-retry", HeaderValue::from_static("false"));
    }
    response
}

/// A manager error as an OpenAI/halo-style response.
pub fn manager_error(e: &ManagerError) -> Response {
    error(e.status_code(), e.error_type(), e.to_string())
}

pub async fn not_implemented() -> Response {
    error(StatusCode::NOT_IMPLEMENTED, "not_implemented", "not implemented yet")
}
