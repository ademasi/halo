//! Dashboard and control: status snapshot, SSE events, model load/unload/
//! pull, request abort.

use std::convert::Infallible;

use axum::extract::{Path, State};
use axum::http::StatusCode;
use axum::response::sse::{Event as SseEvent, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures::{Stream, StreamExt};
use halo_proto::{ActionResponse, Event, Status};
use tokio_stream::wrappers::BroadcastStream;

use super::{error, manager_error};
use crate::state::AppState;

pub fn router() -> Router<AppState> {
    Router::new()
        .route("/halo/status", get(status))
        .route("/halo/events", get(events))
        .route("/halo/models/{id}/{action}", post(model_action))
        .route("/halo/requests/{id}/abort", post(abort))
}

async fn status(State(state): State<AppState>) -> Json<Status> {
    Json(state.manager.status())
}

/// One `status` snapshot right away, then everything from the event bus.
/// A client that lags behind silently skips the events it missed.
async fn events(State(state): State<AppState>) -> Sse<impl Stream<Item = Result<SseEvent, Infallible>>> {
    let live = BroadcastStream::new(state.events.subscribe()).filter_map(|r| async move { r.ok() });
    let first = Event::Status(state.manager.status());
    let stream = futures::stream::once(async move { first })
        .chain(live)
        .map(|ev| Ok(SseEvent::default().event(ev.name()).data(ev.data_json())));
    Sse::new(stream).keep_alive(KeepAlive::default())
}

async fn model_action(State(state): State<AppState>, Path((id, action)): Path<(String, String)>) -> Response {
    let m = &state.manager;
    let result = match action.as_str() {
        "load" => m.load(&id).await.map(|model| (model, None)),
        "unload" => m.unload(&id).await,
        "pull" => m.pull(&id).await.map(|model| (model, None)),
        _ => {
            return error(
                StatusCode::NOT_FOUND,
                "not_found_error",
                format!("unknown action {action}"),
            );
        }
    };
    match result {
        Ok((model, None)) => Json(ActionResponse {
            ok: true,
            message: format!("{action} {id}: done"),
            model: Some(model),
            restarting: false,
        })
        .into_response(),
        // An ASR/LLM/VLM is only freed by a fresh halod.
        Ok((model, Some(why))) => {
            let body = ActionResponse {
                ok: true,
                message: format!(
                    "halod restarts to free the chip ({why}) once its running requests are done; \
                     everything loaded is unloaded"
                ),
                model: Some(model),
                restarting: true,
            };
            (StatusCode::ACCEPTED, Json(body)).into_response()
        }
        Err(e) => manager_error(&e),
    }
}

async fn abort(State(state): State<AppState>, Path(id): Path<String>) -> Response {
    if state.manager.abort(&id) {
        Json(ActionResponse {
            ok: true,
            message: format!("aborting {id}"),
            model: None,
            restarting: false,
        })
        .into_response()
    } else {
        let body = ActionResponse {
            ok: false,
            message: format!("no active request {id}"),
            model: None,
            restarting: false,
        };
        (StatusCode::NOT_FOUND, Json(body)).into_response()
    }
}
