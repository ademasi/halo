//! `halo`: console client for halod. The binary is a thin wrapper; the
//! modules are public so tests can drive them.

pub mod annotate;
pub mod api;
pub mod audio;
pub mod cli;
pub mod commands;
pub mod completions;
pub mod config;
pub mod dashboard;
pub mod fmt;
pub mod out;
pub mod progress;
pub mod servers;
pub mod sse;
pub mod term;
pub mod text;
pub mod theme;
pub mod transcript;
pub mod watch;

use std::io::Write;

use cli::{Cli, Command};
use commands::{ChatOpts, TranscribeOpts};
use out::Out;

/// Run one invocation. Errors are printed by the caller as one `✗` line.
pub async fn run<O: Write, E: Write>(cli: Cli, out: &mut Out<O, E>) -> anyhow::Result<()> {
    if let Some(Command::Completions { shell }) = cli.command {
        out.result_raw(&completions::script(shell));
        return Ok(());
    }
    let file = config::ClientConfig::load(&config::ClientConfig::path())?;
    let (servers, token) = config::resolve(cli.server, cli.token, file);
    let client = api::Client::with_servers(servers, token)?;
    client.pick().await;

    match &cli.command {
        Some(Command::Transcribe { files, .. }) => {
            let s = if files.len() == 1 { "" } else { "s" };
            out.startup(&format!("{} · {} file{s}", client.base(), files.len()));
        }
        _ => out.startup(client.base()),
    }
    let Some(command) = cli.command else {
        use std::io::IsTerminal;
        if !std::io::stdout().is_terminal() {
            anyhow::bail!("the dashboard needs a terminal; try `halo models`");
        }
        if let Some(unfinished) = dashboard::run(client, out.theme).await? {
            out.dim(&format!("● {unfinished}"));
        }
        return Ok(());
    };
    match command {
        Command::Transcribe {
            files,
            lang,
            model,
            force,
        } => {
            let opts = TranscribeOpts {
                files,
                lang,
                model,
                force,
            };
            commands::transcribe(&client, &opts, out).await
        }
        Command::Chat {
            prompt,
            model,
            image,
            max_tokens,
        } => {
            let opts = ChatOpts {
                prompt,
                model,
                image,
                max_tokens,
            };
            commands::chat(&client, &opts, out).await
        }
        Command::See {
            image,
            question,
            model,
            max_tokens,
        } => {
            let opts = ChatOpts {
                prompt: question,
                model,
                image: Some(image),
                max_tokens,
            };
            commands::chat(&client, &opts, out).await
        }
        Command::Detect {
            image,
            model,
            threshold,
            save,
            output,
        } => {
            let dst = output.or_else(|| save.then(|| annotate::default_path(&image, "detect")));
            commands::detect(&client, &image, model, threshold, dst.as_deref(), out).await
        }
        Command::Pose {
            image,
            model,
            threshold,
            save,
            output,
        } => {
            let dst = output.or_else(|| save.then(|| annotate::default_path(&image, "pose")));
            commands::pose(&client, &image, model, threshold, dst.as_deref(), out).await
        }
        Command::Models { ids: true } => {
            // Fail fast: a shell is waiting on the completion.
            let client = client.reconnect_for(std::time::Duration::ZERO);
            for m in client.status_once().await?.models {
                out.result(&format!("{}\t{}", m.id, m.kind));
            }
            Ok(())
        }
        Command::Models { ids: false } => commands::models(&client, out).await,
        Command::Pull { id } => commands::model_action(&client, &id, "pull", out).await,
        Command::Load { id } => commands::model_action(&client, &id, "load", out).await,
        Command::Unload { id } => commands::model_action(&client, &id, "unload", out).await,
        Command::Completions { .. } => unreachable!("handled before connecting"),
    }
}
