//! `$XDG_CONFIG_HOME/halo/config.json`: `{"server": …, "token": …}`, mode 600.
//! Precedence: flag > env (`HALO_SERVER`, `HALO_TOKEN`, via clap) > file >
//! default.

use std::io::Write;
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};

use anyhow::Context;
use serde::{Deserialize, Serialize};

pub const DEFAULT_SERVER: &str = "http://localhost:8840";

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ClientConfig {
    #[serde(default)]
    pub server: Option<String>,
    #[serde(default)]
    pub token: Option<String>,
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

/// Final (server URL, token) from flags/env and the file.
pub fn resolve(server: Option<String>, token: Option<String>, file: ClientConfig) -> (String, Option<String>) {
    let server = server.or(file.server).unwrap_or_else(|| DEFAULT_SERVER.into());
    let token = token.or(file.token).filter(|t| !t.is_empty());
    (normalize(&server), token)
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

    #[test]
    fn precedence_and_normalize() {
        let file = ClientConfig {
            server: Some("hailo-host:9000/".into()),
            token: Some("f".into()),
        };
        assert_eq!(
            resolve(None, None, file.clone()),
            ("http://hailo-host:9000".into(), Some("f".into()))
        );
        assert_eq!(resolve(Some("https://x".into()), Some("t".into()), file).0, "https://x");
        assert_eq!(
            resolve(None, Some(String::new()), ClientConfig::default()),
            (DEFAULT_SERVER.into(), None)
        );
    }

    #[test]
    fn save_is_private_and_round_trips() {
        let dir = std::env::temp_dir().join(format!("halo-cfg-{}", std::process::id()));
        let path = dir.join("sub/config.json");
        let cfg = ClientConfig {
            server: Some("http://h:1".into()),
            token: Some("t".into()),
        };
        cfg.save(&path).unwrap();
        assert_eq!(std::fs::metadata(&path).unwrap().permissions().mode() & 0o777, 0o600);
        assert_eq!(ClientConfig::load(&path).unwrap(), cfg);
        assert_eq!(
            ClientConfig::load(&dir.join("missing.json")).unwrap(),
            ClientConfig::default()
        );
        std::fs::remove_dir_all(dir).unwrap();
    }
}
