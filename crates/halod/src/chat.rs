//! Chat plumbing shared by the OpenAI and Anthropic routes: request messages
//! in the backend's canonical form, error mapping, and a [`Generation`] that
//! streams the visible text and ends with tool calls and a stop reason.
//!
//! Canonical messages, one JSON object per message (what the HailoRT GenAI
//! prompt template receives):
//! - `{"role":"system"|"user"|"assistant"|"tool","content":"text"}`; at most one
//!   system message, always first (all system prompts are merged into it).
//! - With images, `content` is a list of `{"type":"image"}` and
//!   `{"type":"text","text":…}` parts; the images go to the job as frames, in
//!   the same order.
//! - Assistant tool calls: `"tool_calls":[{"id","type":"function","function":
//!   {"name","arguments":{…}}}]`, arguments an object as Hugging Face chat
//!   templates expect.
//! - Tool results: `{"role":"tool","tool_call_id","name","content":"text"}`.
//!
//! Stop sequences are matched here, not by the backend, so the routes know
//! which one ended the reply; generation is then aborted, which the
//! dashboard shows as an aborted request.
//!
//! Reasoning: a reply that opens with `<think>…</think>` (Qwen3 and other
//! thinking models; Qwen3-VL-2B-Instruct never does) has that block taken
//! out of the answer. It is dropped unless the request asked for thinking
//! (Anthropic `thinking`, OpenAI `reasoning_effort`); then it comes back as
//! Anthropic `thinking` blocks or OpenAI `reasoning_content`.

mod failure;
mod messages;

use std::collections::VecDeque;
use std::sync::Arc;

use halo_hailo::{Finish, GenParams, GenStats};
use serde_json::Value;

pub use failure::{ABORTED, Failure, parse_body};
pub use messages::{Prompt, base64_decode, data_uri, from_anthropic, from_openai};

use crate::manager::{Job, JobEvent, JobHandle, JobOutput, Manager};
use crate::toolcall::{self, Declared, ToolCall, ToolStream};

/// Why a reply ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StopReason {
    EndTurn,
    /// `max_tokens` reached, or the request was aborted (the text is cut
    /// short either way).
    MaxTokens,
    StopSequence(String),
    ToolUse,
}

impl StopReason {
    pub fn openai(&self) -> &'static str {
        match self {
            Self::EndTurn | Self::StopSequence(_) => "stop",
            Self::MaxTokens => "length",
            Self::ToolUse => "tool_calls",
        }
    }

    pub fn anthropic(&self) -> &'static str {
        match self {
            Self::EndTurn => "end_turn",
            Self::MaxTokens => "max_tokens",
            Self::StopSequence(_) => "stop_sequence",
            Self::ToolUse => "tool_use",
        }
    }

    pub fn stop_sequence(&self) -> Option<&str> {
        match self {
            Self::StopSequence(s) => Some(s),
            _ => None,
        }
    }
}

/// How a generation ended.
#[derive(Debug, Clone)]
pub struct Outcome {
    /// Visible text not yet returned by [`Generation::next`] (all of it from
    /// [`Generation::collect`]).
    pub text: String,
    /// Reasoning not yet returned (all of it from `collect`); always empty
    /// unless the request asked for thinking.
    pub thinking: String,
    pub tool_calls: Vec<ToolCall>,
    pub stop: StopReason,
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
}

pub enum Step {
    /// Reasoning (only when the request asked for it).
    Thinking(String),
    Text(String),
    Done(Outcome),
}

/// How the reply is shaped, beyond the generation parameters.
#[derive(Debug, Clone, Default)]
pub struct ReplyOpts {
    pub stops: Vec<String>,
    /// Return a `<think>` block as reasoning instead of dropping it.
    pub thinking: bool,
    /// Tool call ids start with this (`call_`, `toolu_`).
    pub id_prefix: &'static str,
}

/// A running chat job.
pub struct Generation {
    /// Request id (dashboard record, `POST /halo/requests/{id}/abort`).
    pub id: String,
    manager: Arc<Manager>,
    handle: JobHandle,
    first: Option<JobEvent>,
    think: ThinkSplit,
    stops: StopScan,
    tools: ToolStream,
    stopped_at: Option<String>,
    opts: ReplyOpts,
    ready: VecDeque<Step>,
    done: bool,
}

impl Generation {
    /// Submit the job and wait for its first output, so that errors such as a
    /// context overflow are known before any response is sent.
    pub async fn start(
        manager: Arc<Manager>,
        model: &str,
        prompt: Prompt,
        params: GenParams,
        opts: ReplyOpts,
        peer: String,
    ) -> Result<Self, Failure> {
        let tools = ToolStream::new(!prompt.tools.is_empty(), Declared::new(&prompt.tools));
        let job = Job::Chat {
            messages: prompt.messages.iter().map(Value::to_string).collect(),
            tools: prompt.tools.iter().map(Value::to_string).collect(),
            params,
            frames: prompt.frames,
        };
        let mut handle = manager.submit(model, job, peer).await?;
        let first = loop {
            match handle.events.recv().await {
                Some(JobEvent::Started) => continue,
                Some(JobEvent::Failed(e)) => return Err(e.into()),
                Some(ev) => break ev,
                None => return Err(model_gone()),
            }
        };
        Ok(Self {
            id: handle.id.clone(),
            manager,
            handle,
            first: Some(first),
            think: ThinkSplit::default(),
            stops: StopScan::new(opts.stops.clone()),
            tools,
            stopped_at: None,
            opts,
            ready: VecDeque::new(),
            done: false,
        })
    }

    /// The next piece of reasoning or visible text, then the outcome, then
    /// None.
    pub async fn next(&mut self) -> Result<Option<Step>, Failure> {
        loop {
            if let Some(step) = self.ready.pop_front() {
                return Ok(Some(step));
            }
            if self.done {
                return Ok(None);
            }
            let ev = match self.first.take() {
                Some(ev) => Some(ev),
                None => self.handle.events.recv().await,
            };
            match ev {
                Some(JobEvent::Delta(d)) if self.stopped_at.is_none() => {
                    let (thinking, answer) = self.think.push(&d);
                    self.thinking(thinking);
                    let shown = self.answer(&answer);
                    if !shown.is_empty() {
                        self.ready.push_back(Step::Text(shown));
                    }
                }
                Some(JobEvent::Done(JobOutput::Chat(stats))) => {
                    self.done = true;
                    let outcome = self.outcome(stats);
                    self.ready.push_back(Step::Done(outcome));
                }
                Some(JobEvent::Failed(e)) => {
                    self.done = true;
                    return Err(e.into());
                }
                Some(_) => {}
                None => {
                    self.done = true;
                    return Err(model_gone());
                }
            }
        }
    }

    /// Run to the end; the outcome's `text` and `thinking` are the whole
    /// reply.
    pub async fn collect(mut self) -> Result<Outcome, Failure> {
        let (mut text, mut thinking) = (String::new(), String::new());
        while let Some(step) = self.next().await? {
            match step {
                Step::Thinking(t) => thinking.push_str(&t),
                Step::Text(t) => text.push_str(&t),
                Step::Done(mut outcome) => {
                    text.push_str(&outcome.text);
                    thinking.push_str(&outcome.thinking);
                    outcome.text = text;
                    outcome.thinking = thinking;
                    return Ok(outcome);
                }
            }
        }
        Err(model_gone())
    }

    fn thinking(&mut self, text: String) {
        if self.opts.thinking && !text.is_empty() {
            self.ready.push_back(Step::Thinking(text));
        }
    }

    /// Answer text through the stop sequences and the tool-call scanner;
    /// returns what may be shown now.
    fn answer(&mut self, text: &str) -> String {
        if text.is_empty() || self.stopped_at.is_some() {
            return String::new();
        }
        let (safe, hit) = self.stops.push(text);
        if let Some(seq) = hit {
            self.stopped_at = Some(seq);
            self.manager.abort(&self.id);
        }
        self.tools.push(&safe)
    }

    fn outcome(&mut self, stats: GenStats) -> Outcome {
        let (thinking, answer) = std::mem::take(&mut self.think).finish();
        let mut text = self.answer(&answer);
        let rest = std::mem::take(&mut self.stops).finish();
        text.push_str(&self.tools.push(&rest));
        let (tail, tool_calls) = std::mem::take(&mut self.tools).finish(self.opts.id_prefix);
        text.push_str(&tail);
        let stop = match (self.stopped_at.take(), stats.finish) {
            _ if !tool_calls.is_empty() => StopReason::ToolUse,
            (Some(seq), _) => StopReason::StopSequence(seq),
            (None, Finish::Stop) => StopReason::EndTurn,
            (None, Finish::Length | Finish::Aborted) => StopReason::MaxTokens,
        };
        Outcome {
            text,
            thinking: if self.opts.thinking { thinking } else { String::new() },
            tool_calls,
            stop,
            prompt_tokens: stats.prompt_tokens,
            completion_tokens: stats.completion_tokens,
        }
    }
}

fn model_gone() -> Failure {
    halo_hailo::Error::Runtime("model thread stopped without an answer".into()).into()
}

const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";

/// Takes a leading `<think>…</think>` block out of streamed text. Only a
/// block that opens the reply counts; `<think>` later on is answer text.
#[derive(Debug, Default)]
pub struct ThinkSplit {
    state: Think,
    pending: String,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
enum Think {
    /// Nothing but whitespace (or a prefix of `<think>`) seen yet.
    #[default]
    Start,
    Thinking,
    /// Right after `</think>`: the answer's leading whitespace is dropped.
    Closed,
    Answer,
}

impl ThinkSplit {
    /// Feed a delta; returns the reasoning and the answer text that are
    /// safe to pass on now.
    pub fn push(&mut self, delta: &str) -> (String, String) {
        self.pending.push_str(delta);
        let (mut thinking, mut answer) = (String::new(), String::new());
        loop {
            match self.state {
                Think::Start => {
                    let head = self.pending.trim_start();
                    if let Some(rest) = head.strip_prefix(THINK_OPEN) {
                        self.pending = rest.to_owned();
                        self.state = Think::Thinking;
                    } else if head.is_empty() || THINK_OPEN.starts_with(head) {
                        break;
                    } else {
                        self.state = Think::Answer;
                    }
                }
                Think::Thinking => match self.pending.find(THINK_CLOSE) {
                    Some(i) => {
                        thinking.push_str(&self.pending[..i]);
                        self.pending.drain(..i + THINK_CLOSE.len());
                        self.state = Think::Closed;
                    }
                    None => {
                        let keep = toolcall::partial_suffix(&self.pending, THINK_CLOSE);
                        thinking.extend(self.pending.drain(..self.pending.len() - keep));
                        break;
                    }
                },
                Think::Closed => {
                    let start = self.pending.len() - self.pending.trim_start().len();
                    self.pending.drain(..start);
                    if self.pending.is_empty() {
                        break;
                    }
                    self.state = Think::Answer;
                }
                Think::Answer => {
                    answer.push_str(&std::mem::take(&mut self.pending));
                    break;
                }
            }
        }
        (thinking, answer)
    }

    /// End of text: what is still held back, as (reasoning, answer).
    pub fn finish(self) -> (String, String) {
        match self.state {
            Think::Start | Think::Answer => (String::new(), self.pending),
            Think::Thinking => (self.pending, String::new()),
            Think::Closed => (String::new(), String::new()),
        }
    }
}

/// Matches stop sequences in streamed text, holding back a possible partial
/// match at the end.
#[derive(Debug, Default)]
pub struct StopScan {
    stops: Vec<String>,
    pending: String,
}

impl StopScan {
    pub fn new(stops: Vec<String>) -> Self {
        Self {
            stops: stops.into_iter().filter(|s| !s.is_empty()).collect(),
            pending: String::new(),
        }
    }

    /// Text that is safe to show, and the stop sequence if one just matched
    /// (the text after it is dropped).
    pub fn push(&mut self, delta: &str) -> (String, Option<String>) {
        if self.stops.is_empty() {
            return (delta.to_owned(), None);
        }
        self.pending.push_str(delta);
        let hit = self
            .stops
            .iter()
            .filter_map(|s| self.pending.find(s.as_str()).map(|i| (i, s)))
            .min_by_key(|(i, _)| *i);
        if let Some((i, seq)) = hit {
            let seq = seq.clone();
            let out = self.pending[..i].to_owned();
            self.pending.clear();
            return (out, Some(seq));
        }
        let keep = self
            .stops
            .iter()
            .map(|s| toolcall::partial_suffix(&self.pending, s))
            .max()
            .unwrap_or(0);
        let out = self.pending.drain(..self.pending.len() - keep).collect();
        (out, None)
    }

    /// End of text: whatever was held back.
    pub fn finish(self) -> String {
        self.pending
    }
}

/// Generation parameters from either API; `max_tokens` is capped to the
/// context. Stop sequences are handled by [`StopScan`], not the backend.
pub fn gen_params(
    max_tokens: Option<u32>,
    context: u32,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<u32>,
    seed: Option<i64>,
) -> GenParams {
    let defaults = GenParams::default();
    GenParams {
        max_tokens: max_tokens.unwrap_or(defaults.max_tokens).clamp(1, context.max(1)),
        temperature,
        top_p,
        top_k,
        seed: seed.map(|s| s as u32),
        stop: Vec::new(),
    }
}

/// Seconds since the Unix epoch.
pub fn unix_now() -> u64 {
    halo_proto::now_ms() / 1000
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stop_scan() {
        let mut s = StopScan::new(vec!["END".into(), String::new()]);
        assert_eq!(s.push("abc E"), ("abc ".into(), None));
        assert_eq!(s.push("N"), (String::new(), None));
        assert_eq!(s.push("D tail"), (String::new(), Some("END".into())));
        let mut s = StopScan::new(vec!["END".into()]);
        assert_eq!(s.push("x E"), ("x ".into(), None));
        assert_eq!(s.finish(), "E");
        let mut none = StopScan::new(vec![]);
        assert_eq!(none.push("E"), ("E".into(), None));
    }

    fn split(deltas: &[&str]) -> (String, String) {
        let mut t = ThinkSplit::default();
        let (mut thinking, mut answer) = (String::new(), String::new());
        for d in deltas {
            let (a, b) = t.push(d);
            thinking += &a;
            answer += &b;
        }
        let (a, b) = t.finish();
        (thinking + &a, answer + &b)
    }

    #[test]
    fn think_blocks_are_split_off_the_answer() {
        let s = |a: &str, b: &str| (a.to_owned(), b.to_owned());
        assert_eq!(
            split(&["<thi", "nk>\nI should", " greet.</th", "ink>\n\n", "Hello!"]),
            s("\nI should greet.", "Hello!")
        );
        assert_eq!(split(&["\n<think>\n\n</think>\n\nHi"]), s("\n\n", "Hi"));
        assert_eq!(split(&["Hello", " <think>x</think>"]), s("", "Hello <think>x</think>"));
        assert_eq!(split(&[" ", "Hi"]), s("", " Hi"));
        assert_eq!(split(&["<think>never closed"]), s("never closed", ""));
        assert_eq!(split(&["<th"]), s("", "<th"));
        // Streaming: reasoning comes out as it arrives, the answer only
        // once the block is closed.
        let mut t = ThinkSplit::default();
        assert_eq!(t.push("<think>a</"), ("a".into(), String::new()));
        assert_eq!(t.push("think>b"), (String::new(), "b".into()));
    }

    #[test]
    fn params() {
        let p = gen_params(Some(5000), 2048, Some(0.2), None, Some(4), Some(-1));
        assert_eq!((p.max_tokens, p.top_k, p.seed), (2048, Some(4), Some(u32::MAX)));
        assert_eq!(gen_params(None, 2048, None, None, None, None).max_tokens, 512);
    }
}
