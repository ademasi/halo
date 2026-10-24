//! Several base URLs for one halod, in priority order (e.g. the LAN address
//! first, a VPN one second). The client uses the first that answers
//! `GET /health`, keeps that choice for the process, and makes it again when
//! the server in use stops accepting connections.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use futures::StreamExt;
use futures::stream::FuturesUnordered;
use reqwest::{StatusCode, Url};
use tokio::time::{Instant, sleep_until};

/// How the servers are probed; [`Timing::default`] is what the client uses.
#[derive(Debug, Clone, Copy)]
pub struct Timing {
    /// How long the preferred server has to answer before a later one that
    /// did answer wins.
    pub patience: Duration,
    /// The next server is probed this long after the previous one, or as
    /// soon as every server before it failed, so a LAN that answers in a few
    /// ms costs no request over the VPN.
    pub stagger: Duration,
    /// A probe without an answer by then counts as down.
    pub limit: Duration,
}

impl Default for Timing {
    fn default() -> Self {
        Self {
            patience: Duration::from_millis(300),
            stagger: Duration::from_millis(100),
            limit: Duration::from_secs(2),
        }
    }
}

pub struct Servers {
    urls: Vec<String>,
    current: AtomicUsize,
    timing: Timing,
    /// One probe at a time; a request that failed meanwhile uses its result.
    probing: tokio::sync::Mutex<()>,
}

impl Servers {
    /// `urls` in priority order; the first is in use until [`pick`](Self::pick).
    pub fn new(urls: Vec<String>, timing: Timing) -> Self {
        assert!(!urls.is_empty(), "at least one server");
        Self {
            urls: urls.iter().map(|u| canonical(u)).collect(),
            current: AtomicUsize::new(0),
            timing,
            probing: tokio::sync::Mutex::new(()),
        }
    }

    pub fn urls(&self) -> &[String] {
        &self.urls
    }

    /// Index of the server in use.
    pub fn current(&self) -> usize {
        self.current.load(Ordering::Relaxed)
    }

    pub fn base(&self) -> &str {
        &self.urls[self.current()]
    }

    /// Use the best server (see [`best`]), or the first when none answers,
    /// so errors name the preferred one. Free with a single server.
    pub async fn pick(&self, http: &reqwest::Client) {
        if self.urls.len() > 1 {
            let i = best(http, &self.urls, self.timing).await.unwrap_or(0);
            self.current.store(i, Ordering::Relaxed);
        }
    }

    /// `failed` refused a connection: probe again and move to the best
    /// server that answers. True when the one in use is now another server,
    /// also when a concurrent request already moved.
    pub async fn failover(&self, http: &reqwest::Client, failed: usize) -> bool {
        if self.urls.len() < 2 {
            return false;
        }
        let _one = self.probing.lock().await;
        if self.current() != failed {
            return true;
        }
        match best(http, &self.urls, self.timing).await {
            Some(i) if i != failed => {
                self.current.store(i, Ordering::Relaxed);
                true
            }
            _ => false,
        }
    }

    /// What follows the server in `url`, a request to one of the servers:
    /// its path and query, to send it to another one.
    pub fn path_of<'u>(&self, url: &'u Url) -> Option<&'u str> {
        self.urls
            .iter()
            .filter_map(|base| url.as_str().strip_prefix(base.as_str()))
            .filter(|rest| rest.starts_with('/'))
            .min_by_key(|rest| rest.len())
    }
}

/// The server to use: the first, in priority order, whose `GET /health`
/// answers 200. A server that has not answered after `patience` loses to
/// any later one that has; when none has by then, the first to answer wins
/// (a slow VPN beats nothing). `None` when none answers within `limit`.
pub async fn best(http: &reqwest::Client, urls: &[String], t: Timing) -> Option<usize> {
    let start = Instant::now();
    // Per server: unknown yet, answered, or failed.
    let mut up: Vec<Option<bool>> = vec![None; urls.len()];
    let mut probes = FuturesUnordered::new();
    let (mut started, mut late) = (0, false);
    loop {
        let failed = |n: usize| up[..n].iter().all(|u| *u == Some(false));
        while started < urls.len() && (failed(started) || start.elapsed() >= t.stagger * started as u32) {
            let (i, url) = (started, &urls[started]);
            probes.push(async move { (i, healthy(http, url, t.limit).await) });
            started += 1;
        }
        if let Some(i) = up.iter().position(|u| *u == Some(true))
            && (late || failed(i))
        {
            return Some(i);
        }
        if failed(urls.len()) {
            return None;
        }
        tokio::select! {
            Some((i, ok)) = probes.next() => up[i] = Some(ok),
            _ = sleep_until(start + t.stagger * started as u32), if started < urls.len() => {}
            _ = sleep_until(start + t.patience), if !late => late = true,
            else => return None,
        }
    }
}

/// `GET <base>/health` answers 200 within `limit`. The body is read so the
/// connection goes back to the pool for the request that follows.
async fn healthy(http: &reqwest::Client, base: &str, limit: Duration) -> bool {
    match http.get(format!("{base}/health")).timeout(limit).send().await {
        Ok(resp) if resp.status() == StatusCode::OK => resp.bytes().await.is_ok(),
        _ => false,
    }
}

/// `url` as [`Url`] writes it, without the trailing slash, so the URLs of
/// requests to it start with it.
fn canonical(url: &str) -> String {
    Url::parse(url).map_or_else(|_| url.to_owned(), |u| u.as_str().trim_end_matches('/').to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paths_follow_the_matching_server() {
        let s = Servers::new(
            vec![
                "http://LAN-host:8840/".into(),
                "http://lan-host:88".into(),
                "http://h/halo".into(),
            ],
            Timing::default(),
        );
        assert_eq!(
            s.urls(),
            ["http://lan-host:8840", "http://lan-host:88", "http://h/halo"]
        );
        let url = Url::parse("http://lan-host:8840/halo/models/a%20b/load?x=1").unwrap();
        assert_eq!(s.path_of(&url), Some("/halo/models/a%20b/load?x=1"));
        assert_eq!(
            s.path_of(&Url::parse("http://h/halo/v1/chat").unwrap()),
            Some("/v1/chat")
        );
        assert_eq!(s.path_of(&Url::parse("http://other/x").unwrap()), None);
    }
}
