//! `$XDG_CONFIG_HOME/halo/config.json`: `{"server": …, "token": …}`, mode 600.
//! `server` is one URL, or several for the same halod in priority order
//! (picked as in [`crate::servers`]).
//! Precedence: flag > env (`HALO_SERVER`, `HALO_TOKEN`, via clap) > file >
//! default. A flag or env server is the only one, used without probing.

use std::io::Write;
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};

use anyhow::Context;
use serde::{Deserialize, Serialize};

pub const DEFAULT_SERVER: &str = "http://localhost:8840";

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ClientConfig {
    #[serde(default)]
    pub server: Option<ServerUrls>,
    #[serde(default)]
    pub token: Option<String>,
}

/// `"server"`: one URL, or a list in priority order (e.g. LAN, then VPN).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged, expecting = "a URL or a list of URLs")]
pub enum ServerUrls {
    One(String),
    Several(Vec<String>),
}

impl ServerUrls {
    pub fn into_vec(self) -> Vec<String> {
        match self {
            ServerUrls::One(url) => vec![url],
            ServerUrls::Several(urls) => urls,
        }
    }
}

impl ClientConfig {
    pub fn path() -> PathBuf {
        dirs::config_dir()
            .unwrap_or_else(|| PathBuf::from("."))
            .join("halo/config.json")
    }

    /// A missing file is an empty config. Warns when the file is readable by
    /// others, since it holds the token.
    pub fn load(path: &Path) -> anyhow::Result<Self> {
        let text = match std::fs::read_to_string(path) {
            Ok(t) => t,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Self::default()),
            Err(e) => return Err(e).with_context(|| format!("reading {}", path.display())),
        };
        if let Ok(meta) = std::fs::metadata(path)
            && meta.permissions().mode() & 0o077 != 0
        {
            eprintln!("warning: {} is readable by others; chmod 600 it", path.display());
        }
        serde_json::from_str(&text).with_context(|| format!("parsing {}", path.display()))
    }

    /// Write with mode 600, creating the directory.
    pub fn save(&self, path: &Path) -> anyhow::Result<()> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let mut f = std::fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .mode(0o600)
            .open(path)?;
        f.set_permissions(std::fs::Permissions::from_mode(0o600))?;
        f.write_all(serde_json::to_string_pretty(self)?.as_bytes())?;
        Ok(())
    }
}

/// Final (server URLs in priority order, token) from flags/env and the
/// file. Blank URLs in the file are ignored; none left means the default.
pub fn resolve(server: Option<String>, token: Option<String>, file: ClientConfig) -> (Vec<String>, Option<String>) {
    let servers = match server {
        Some(url) => vec![normalize(&url)],
        None => {
            let urls = file.server.map(ServerUrls::into_vec).unwrap_or_default();
            let mut urls: Vec<_> = urls
                .iter()
                .filter(|u| !u.trim().is_empty())
                .map(|u| normalize(u))
                .collect();
            if urls.is_empty() {
                urls.push(DEFAULT_SERVER.into());
            }
            urls
        }
    };
    let token = token.or(file.token).filter(|t| !t.is_empty());
    (servers, token)
}

/// Add `http://` when no scheme is given and drop trailing slashes.
pub fn normalize(server: &str) -> String {
    let s = server.trim().trim_end_matches('/');
    if s.contains("://") {
        s.to_owned()
    } else {
        format!("http://{s}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(json: &str) -> anyhow::Result<ClientConfig> {
        Ok(serde_json::from_str(json)?)
    }

    #[test]
    fn precedence_and_normalize() {
        let file = parse(r#"{"server": "hailo-host:9000/", "token": "f"}"#).unwrap();
        assert_eq!(
            resolve(None, None, file.clone()),
            (vec!["http://hailo-host:9000".into()], Some("f".into()))
        );
        assert_eq!(
            resolve(Some("https://x".into()), Some("t".into()), file).0,
            ["https://x"]
        );
        assert_eq!(
            resolve(None, Some(String::new()), ClientConfig::default()),
            (vec![DEFAULT_SERVER.into()], None)
        );
    }

    #[test]
    fn several_servers() {
        let file = parse(r#"{"server": ["lan-host:8840", "http://vpn-host:8840/", " "], "token": "f"}"#).unwrap();
        assert_eq!(
            file.server,
            Some(ServerUrls::Several(vec![
                "lan-host:8840".into(),
                "http://vpn-host:8840/".into(),
                " ".into()
            ]))
        );
        assert_eq!(
            resolve(None, None, file.clone()).0,
            ["http://lan-host:8840", "http://vpn-host:8840"]
        );
        // A flag or HALO_SERVER replaces the whole list.
        assert_eq!(resolve(Some("other:1".into()), None, file).0, ["http://other:1"]);
        assert_eq!(
            resolve(None, None, parse(r#"{"server": []}"#).unwrap()).0,
            [DEFAULT_SERVER]
        );
        let err = format!("{:#}", parse(r#"{"server": 8840}"#).unwrap_err());
        assert!(err.contains("a URL or a list of URLs"), "{err}");
    }

    #[test]
    fn save_is_private_and_round_trips() {
        let dir = std::env::temp_dir().join(format!("halo-cfg-{}", std::process::id()));
        let path = dir.join("sub/config.json");
        let cfg = ClientConfig {
            server: Some(ServerUrls::One("http://h:1".into())),
            token: Some("t".into()),
        };
        cfg.save(&path).unwrap();
        assert_eq!(std::fs::metadata(&path).unwrap().permissions().mode() & 0o777, 0o600);
        assert_eq!(ClientConfig::load(&path).unwrap(), cfg);
        let cfg = ClientConfig {
            server: Some(ServerUrls::Several(vec!["http://h:1".into(), "http://v:1".into()])),
            ..cfg
        };
        cfg.save(&path).unwrap();
        assert_eq!(ClientConfig::load(&path).unwrap(), cfg);
        assert_eq!(
            ClientConfig::load(&dir.join("missing.json")).unwrap(),
            ClientConfig::default()
        );
        std::fs::remove_dir_all(dir).unwrap();
    }
}
