//! `halo chat "…"` and `halo see <image> "…"`: one user message, the reply
//! streamed to stdout, a stats line on stderr.

use std::io::{Read, Write};
use std::path::PathBuf;
use std::time::{Duration, Instant};

use futures::StreamExt;
use halo_proto::ModelKind;
use serde_json::{Value, json};

use super::{Interrupt, data_uri};
use crate::api::Client;
use crate::out::Out;
use crate::progress::{self, Phase, Row};
use crate::theme::Theme;
use crate::watch::{Seen, Watch};

#[derive(Debug, Clone, Default)]
pub struct ChatOpts {
    /// `-` reads the prompt from stdin.
    pub prompt: String,
    pub model: Option<String>,
    pub image: Option<PathBuf>,
    pub max_tokens: Option<u32>,
}

/// The request body. Without `--model` the server picks its default chat
/// model, or its default VLM when an image is attached.
pub fn body(opts: &ChatOpts, prompt: &str) -> anyhow::Result<Value> {
    let content = match &opts.image {
        Some(path) => json!([
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": data_uri(path)?}},
        ]),
        None => json!(prompt),
    };
    let mut body = json!({
        "model": opts.model.as_deref().unwrap_or("default"),
        "messages": [{"role": "user", "content": content}],
    });
    if let Some(n) = opts.max_tokens {
        body["max_tokens"] = n.into();
    }
    Ok(body)
}

pub async fn chat<O: Write, E: Write>(client: &Client, opts: &ChatOpts, out: &mut Out<O, E>) -> anyhow::Result<()> {
    let prompt = if opts.prompt == "-" {
        let mut s = String::new();
        std::io::stdin().read_to_string(&mut s)?;
        s
    } else {
        opts.prompt.clone()
    };
    let body = body(opts, &prompt)?;
    if out.json {
        let v = client.chat(&body).await?;
        out.result(&serde_json::to_string_pretty(&v)?);
        return Ok(());
    }

    let who = opts.model.as_deref().unwrap_or("the model");
    out.waiting(Some(&format!("▶ waiting for {who}…")));
    let mut interrupt = Interrupt::new();
    // The first request loads the model (~15 s for Qwen3-VL): show it.
    let t0 = Instant::now();
    let watch = out
        .is_interactive()
        .then(|| Watch::start(client, Duration::from_millis(500)));
    let mut shown: Option<String> = None;
    let mut tick = tokio::time::interval(Duration::from_millis(250));
    let call = client.chat_stream(body);
    tokio::pin!(call);
    let opened = loop {
        tokio::select! {
            r = &mut call => break r,
            _ = tick.tick() => {
                let Some(row) = watch.as_ref().and_then(|w| waiting_row(&w.seen(), &out.theme)) else { continue };
                if shown.is_none() {
                    out.start_rows();
                }
                shown = Some(row.label.clone());
                out.draw_rows(&[row]);
            }
            _ = interrupt.recv() => break Err(anyhow::anyhow!("interrupted")),
        }
    };
    drop(watch);
    if let Some(label) = shown {
        let row = match &opened {
            Ok(_) => Row::new(
                label,
                Phase::Done,
                progress::done(&format!("ready after {:.1} s", t0.elapsed().as_secs_f64()), &out.theme),
            ),
            Err(e) => Row::new(label, Phase::Failed, progress::failed(&format!("{e:#}"), &out.theme)),
        };
        out.end_rows(&[row]);
    }
    let mut stream = match opened {
        Ok(s) => s,
        Err(e) => {
            out.waiting(None);
            return Err(e);
        }
    };
    let mut first = None;
    let (mut chunks, mut usage, mut finish) = (0u32, None, None);
    let mut ends_with_newline = true;
    let result = loop {
        let chunk = tokio::select! {
            c = stream.next() => c,
            _ = interrupt.recv() => break Err(anyhow::anyhow!("interrupted")),
        };
        match chunk {
            None => break Ok(()),
            Some(Err(e)) => break Err(e),
            Some(Ok(c)) => {
                if !c.text.is_empty() {
                    first.get_or_insert_with(Instant::now);
                    chunks += 1;
                    ends_with_newline = c.text.ends_with('\n');
                    out.result_raw(&c.text);
                }
                finish = c.finish.or(finish);
                usage = c.usage.or(usage);
            }
        }
    };
    out.waiting(None);
    if !ends_with_newline {
        out.result_raw("\n");
    }
    result?;

    let tokens = usage.map_or(chunks, |u| u.completion_tokens);
    let mut stats = format!("{tokens} tok");
    if let Some(t) = first.map(|t| t.elapsed().as_secs_f64()).filter(|&s| s > 0.05) {
        stats += &format!(" · {:.1} tok/s", tokens as f64 / t);
    }
    out.dim(&format!("✓ {stats}"));
    if finish.as_deref() == Some("length") {
        out.warn("stopped at the token limit (--max-tokens raises it)");
    }
    Ok(())
}

/// The row shown before the first token: the model loading, or halod
/// restarting; None while the server is simply working.
fn waiting_row(seen: &Seen, t: &Theme) -> Option<Row> {
    if let Some(id) = seen.loading_of(&[ModelKind::Llm, ModelKind::Vlm]) {
        return Some(Row::new(id, Phase::Unknown, progress::unknown("loading model", t)));
    }
    seen.restarting
        .as_ref()
        .map(|_| Row::new("halod", Phase::Unknown, progress::unknown("restarting", t)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_while_waiting() {
        let t = Theme::default();
        let mut seen = Seen::default();
        assert!(waiting_row(&seen, &t).is_none());
        seen.loading = vec![("whisper-small".into(), ModelKind::Asr)];
        assert!(waiting_row(&seen, &t).is_none(), "only language models matter here");
        seen.loading.push(("qwen3-vl-2b".into(), ModelKind::Vlm));
        let row = waiting_row(&seen, &t).unwrap();
        assert_eq!(
            (row.label.as_str(), row.stats.to_string()),
            ("qwen3-vl-2b", "?% · loading model · --:--".into())
        );
        let seen = Seen {
            loading: vec![],
            restarting: Some("unload qwen3-vl-2b".into()),
        };
        assert_eq!(waiting_row(&seen, &t).unwrap().label, "halod");
    }

    #[test]
    fn bodies() {
        let opts = ChatOpts {
            prompt: "hi".into(),
            max_tokens: Some(64),
            ..Default::default()
        };
        let b = body(&opts, "hi").unwrap();
        assert_eq!(
            b,
            json!({"model": "default", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 64})
        );

        let dir = tempfile::tempdir().unwrap();
        let img = dir.path().join("cat.png");
        std::fs::write(&img, b"\x89PNG\r\n\x1a\nrest").unwrap();
        let opts = ChatOpts {
            image: Some(img),
            model: Some("qwen2-vl-2b".into()),
            ..Default::default()
        };
        let b = body(&opts, "what is it?").unwrap();
        assert_eq!(b["model"], "qwen2-vl-2b");
        let parts = &b["messages"][0]["content"];
        assert_eq!(parts[0], json!({"type": "text", "text": "what is it?"}));
        let url = parts[1]["image_url"]["url"].as_str().unwrap();
        assert!(url.starts_with("data:image/png;base64,iVBORw0KGg"), "{url}");
    }
}
