//! Minimal Server-Sent Events reader: `event:` and `data:` fields, comments
//! (keep-alives) skipped, CRLF tolerated, chunks split anywhere.

use futures::{Stream, StreamExt};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Message {
    /// `event:` field; `message` when absent.
    pub event: String,
    /// `data:` lines joined with `\n`.
    pub data: String,
}

#[derive(Debug, Default)]
pub struct Parser {
    buf: Vec<u8>,
    event: Option<String>,
    data: Vec<String>,
}

impl Parser {
    /// Feed raw bytes; returns the messages completed by them.
    pub fn feed(&mut self, chunk: &[u8]) -> Vec<Message> {
        self.buf.extend_from_slice(chunk);
        let mut out = Vec::new();
        while let Some(nl) = self.buf.iter().position(|&b| b == b'\n') {
            let raw: Vec<u8> = self.buf.drain(..=nl).collect();
            let line = String::from_utf8_lossy(&raw);
            let line = line.trim_end_matches(['\n', '\r']);
            if line.is_empty() {
                if !self.data.is_empty() {
                    out.push(Message {
                        event: self.event.take().unwrap_or_else(|| "message".into()),
                        data: std::mem::take(&mut self.data).join("\n"),
                    });
                }
                self.event = None;
                continue;
            }
            if line.starts_with(':') {
                continue;
            }
            let (field, value) = line.split_once(':').unwrap_or((line, ""));
            let value = value.strip_prefix(' ').unwrap_or(value);
            match field {
                "event" => self.event = Some(value.to_owned()),
                "data" => self.data.push(value.to_owned()),
                _ => {}
            }
        }
        out
    }
}

/// The messages of an SSE response body. Ends when the body ends; transport
/// errors come through as `Err`.
pub fn messages(resp: reqwest::Response) -> impl Stream<Item = reqwest::Result<Message>> + Send + Unpin {
    let mut parser = Parser::default();
    resp.bytes_stream()
        .map(move |chunk| -> Vec<reqwest::Result<Message>> {
            match chunk {
                Ok(bytes) => parser.feed(&bytes).into_iter().map(Ok).collect(),
                Err(e) => vec![Err(e)],
            }
        })
        .flat_map(futures::stream::iter)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_events_comments_and_split_chunks() {
        let mut p = Parser::default();
        let wire =
            "event: status\ndata: {\"a\":1}\n\n: keep-alive\n\ndata: [DONE]\r\n\r\nevent: log\ndata: x\ndata: y\n\n";
        // Feed one byte at a time: chunk boundaries must not matter.
        let msgs: Vec<Message> = wire.as_bytes().chunks(1).flat_map(|c| p.feed(c)).collect();
        assert_eq!(
            msgs,
            [
                Message {
                    event: "status".into(),
                    data: "{\"a\":1}".into()
                },
                Message {
                    event: "message".into(),
                    data: "[DONE]".into()
                },
                Message {
                    event: "log".into(),
                    data: "x\ny".into()
                },
            ]
        );
    }

    #[test]
    fn utf8_split_across_chunks() {
        let mut p = Parser::default();
        let wire = "data: {\"text\":\"déjà\"}\n\n".as_bytes();
        let (a, b) = wire.split_at(17); // inside the é
        assert!(p.feed(a).is_empty());
        assert_eq!(p.feed(b)[0].data, "{\"text\":\"déjà\"}");
    }
}
