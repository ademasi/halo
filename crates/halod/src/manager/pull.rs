//! `pull`: download a catalog model's HEF into place, resumable.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use futures::StreamExt;
use halo_proto::ModelState;
use reqwest::StatusCode;
use reqwest::header::{CONTENT_RANGE, RANGE};
use tokio::io::{AsyncWriteExt, BufWriter};
use tracing::{info, warn};

use super::{Inner, ManagerError};

/// Minimum gap between two `downloading` model events.
const PROGRESS_EVERY: Duration = Duration::from_millis(500);

impl Inner {
    pub(super) async fn pull(self: &Arc<Self>, id: &str) -> Result<(), ManagerError> {
        let lock = self
            .pulls
            .get(id)
            .cloned()
            .ok_or_else(|| ManagerError::UnknownModel(id.into()))?;
        let _guard = lock.lock().await;
        let (kind, state, hef, url) = self
            .with_slot(id, |s| {
                (s.spec.kind, s.state.clone(), s.hef.clone(), s.spec.url.clone())
            })
            .ok_or_else(|| ManagerError::UnknownModel(id.into()))?;
        if self.opts.assume_present {
            self.simulate_pull(id, &state).await;
            return Ok(());
        }
        if hef.exists() {
            if matches!(state, ModelState::Absent | ModelState::Error { .. }) {
                self.set_state(id, ModelState::Unloaded);
            }
            return Ok(());
        }
        let Some(url) = url else {
            return Err(halo_hailo::Error::Unsupported(format!("model {id} has no \"url\" in the catalog")).into());
        };

        info!("pulling {id} from {url}");
        self.set_state(id, ModelState::Downloading { progress: 0.0 });
        let t0 = Instant::now();
        let mut last = Instant::now();
        let mut on_progress = |p: f32| {
            if last.elapsed() >= PROGRESS_EVERY {
                last = Instant::now();
                self.set_state(id, ModelState::Downloading { progress: p });
            }
        };
        let result = match self.http() {
            Ok(http) => download(http, &url, &hef, &mut on_progress).await,
            Err(e) => Err(e),
        };
        match result {
            Ok(bytes) => {
                let estimate = super::host_mb_estimate(&*self.device, kind, &hef);
                self.with_slot(id, |s| {
                    if s.spec.host_mb.is_none() {
                        s.host_mb = estimate;
                    }
                    s.state = ModelState::Unloaded;
                });
                self.emit_model(id);
                info!(
                    "pulled {id}: {} MB in {:.0} s",
                    bytes / (1024 * 1024),
                    t0.elapsed().as_secs_f32()
                );
                Ok(())
            }
            Err(e) => {
                warn!("pulling {id} failed: {e}");
                self.set_state(
                    id,
                    ModelState::Error {
                        msg: format!("pull failed: {e}"),
                    },
                );
                Err(ManagerError::Pull(e))
            }
        }
    }

    async fn simulate_pull(&self, id: &str, state: &ModelState) {
        if !matches!(
            state,
            ModelState::Absent | ModelState::Unloaded | ModelState::Error { .. }
        ) {
            return;
        }
        for i in 0..=4 {
            let progress = i as f32 / 4.0;
            self.set_state(id, ModelState::Downloading { progress });
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        self.set_state(id, ModelState::Unloaded);
    }

    fn http(&self) -> Result<&reqwest::Client, String> {
        if let Some(c) = self.http.get() {
            return Ok(c);
        }
        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(15))
            .read_timeout(Duration::from_secs(60))
            .user_agent(concat!("halod/", env!("CARGO_PKG_VERSION")))
            .build()
            .map_err(|e| format!("http client: {e}"))?;
        Ok(self.http.get_or_init(|| client))
    }
}

/// `dest` + `.part`, where an interrupted download waits to be resumed.
fn part_path(dest: &Path) -> PathBuf {
    let mut name = dest.as_os_str().to_owned();
    name.push(".part");
    PathBuf::from(name)
}

/// Download `url` to `dest` through `dest.part`, resuming a previous partial
/// download with a `Range` request. Reports progress 0..=1 when the size is
/// known. Returns the file size.
async fn download(
    http: &reqwest::Client,
    url: &str,
    dest: &Path,
    progress: &mut (dyn FnMut(f32) + Send),
) -> Result<u64, String> {
    let part = part_path(dest);
    if let Some(dir) = dest.parent() {
        tokio::fs::create_dir_all(dir)
            .await
            .map_err(|e| format!("creating {}: {e}", dir.display()))?;
    }
    let have = tokio::fs::metadata(&part).await.map_or(0, |m| m.len());
    let mut req = http.get(url);
    if have > 0 {
        req = req.header(RANGE, format!("bytes={have}-"));
    }
    let resp = req.send().await.map_err(|e| format!("GET {url}: {e}"))?;
    let status = resp.status();
    let range_total = resp
        .headers()
        .get(CONTENT_RANGE)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.rsplit_once('/'))
        .and_then(|(_, total)| total.parse::<u64>().ok());

    let (append, total) = match status {
        StatusCode::PARTIAL_CONTENT if have > 0 => (true, range_total.or(resp.content_length().map(|n| n + have))),
        // The part file already holds everything.
        StatusCode::RANGE_NOT_SATISFIABLE if have > 0 && range_total == Some(have) => {
            return finish(&part, dest, have).await;
        }
        StatusCode::RANGE_NOT_SATISFIABLE if have > 0 => {
            let _ = tokio::fs::remove_file(&part).await;
            return Err(format!("GET {url}: the partial download does not match, pull again"));
        }
        s if s.is_success() => (false, resp.content_length()),
        s => return Err(format!("GET {url}: HTTP {s}")),
    };

    let file = tokio::fs::OpenOptions::new()
        .create(true)
        .write(true)
        .append(append)
        .truncate(!append)
        .open(&part)
        .await
        .map_err(|e| format!("opening {}: {e}", part.display()))?;
    let mut out = BufWriter::with_capacity(1 << 20, file);
    let mut done = if append { have } else { 0 };
    let mut body = resp.bytes_stream();
    while let Some(chunk) = body.next().await {
        let chunk = chunk.map_err(|e| format!("GET {url}: {e} (pull again to resume)"))?;
        out.write_all(&chunk)
            .await
            .map_err(|e| format!("writing {}: {e}", part.display()))?;
        done += chunk.len() as u64;
        if let Some(total) = total.filter(|&t| t > 0) {
            progress((done as f64 / total as f64).min(1.0) as f32);
        }
    }
    out.flush()
        .await
        .map_err(|e| format!("writing {}: {e}", part.display()))?;
    out.into_inner()
        .sync_all()
        .await
        .map_err(|e| format!("syncing {}: {e}", part.display()))?;
    if let Some(total) = total
        && done != total
    {
        return Err(format!("GET {url}: got {done} of {total} bytes (pull again to resume)"));
    }
    finish(&part, dest, done).await
}

async fn finish(part: &Path, dest: &Path, size: u64) -> Result<u64, String> {
    tokio::fs::rename(part, dest)
        .await
        .map_err(|e| format!("renaming {} to {}: {e}", part.display(), dest.display()))?;
    Ok(size)
}
