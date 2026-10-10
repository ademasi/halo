//! The model's own chat template, rendered on the host so the prompt can be
//! counted before generating: the runtime does not check the context size
//! and silently produces garbage once a prompt overflows it.

use minijinja::syntax::SyntaxConfig;
use minijinja::value::Serde;
use minijinja::{Environment, Error, ErrorKind, context};
use serde_json::Value;

pub(super) struct ChatTemplate(Environment<'static>);

impl ChatTemplate {
    pub(super) fn new(source: String) -> Result<Self, Error> {
        let mut env = Environment::new();
        // Same whitespace rules as transformers' apply_chat_template.
        env.set_syntax(SyntaxConfig::builder().trim_blocks(true).lstrip_blocks(true).build()?);
        minijinja_contrib::add_to_environment(&mut env);
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_function("raise_exception", |msg: String| -> Result<String, Error> {
            Err(Error::new(ErrorKind::InvalidOperation, msg))
        });
        env.add_template_owned("chat", source)?;
        Ok(Self(env))
    }

    /// The prompt text for `messages` (+ `tools`), ending with the
    /// assistant's generation prompt.
    pub(super) fn render(&self, messages: &[Value], tools: &[Value]) -> Result<String, Error> {
        self.0.get_template("chat")?.render(context! {
            messages => Serde(messages),
            tools => (!tools.is_empty()).then_some(Serde(tools)),
            add_generation_prompt => true,
        })
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    // Qwen2.5-1.5B-Instruct's template as returned by HailoRT 5.4.0, trimmed
    // to the parts these tests exercise.
    const QWEN: &str = r#"{%- if tools %}
    {{- '<|im_start|>system\n' }}
    {%- if messages[0]['role'] == 'system' %}
        {{- messages[0]['content'] }}
    {%- else %}
        {{- 'You are Qwen, created by Alibaba Cloud. You are a helpful assistant.' }}
    {%- endif %}
    {{- "\n\n# Tools\n<tools>" }}
    {%- for tool in tools %}
        {{- "\n" }}
        {{- tool | tojson }}
    {%- endfor %}
    {{- "\n</tools><|im_end|>\n" }}
{%- else %}
    {%- if messages[0]['role'] == 'system' %}
        {{- '<|im_start|>system\n' + messages[0]['content'] + '<|im_end|>\n' }}
    {%- else %}
        {{- '<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n' }}
    {%- endif %}
{%- endif %}
{%- for message in messages %}
    {%- if (message.role == "user") or (message.role == "system" and not loop.first) or (message.role == "assistant" and not message.tool_calls) %}
        {{- '<|im_start|>' + message.role + '\n' + message.content + '<|im_end|>' + '\n' }}
    {%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}
    {{- '<|im_start|>assistant\n' }}
{%- endif %}
"#;

    // Qwen2-VL-2B-Instruct's template as returned by HailoRT 5.4.0.
    const QWEN_VL: &str = "{% set image_count = namespace(value=0) %}{% set video_count = namespace(value=0) %}{% for message in messages %}{% if loop.first and message['role'] != 'system' %}<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n{% endif %}<|im_start|>{{ message['role'] }}\n{% if message['content'] is string %}{{ message['content'] }}<|im_end|>\n{% else %}{% for content in message['content'] %}{% if content['type'] == 'image' or 'image' in content or 'image_url' in content %}{% set image_count.value = image_count.value + 1 %}{% if add_vision_id %}Picture {{ image_count.value }}: {% endif %}<|vision_start|><|image_pad|><|vision_end|>{% elif content['type'] == 'video' or 'video' in content %}{% set video_count.value = video_count.value + 1 %}{% if add_vision_id %}Video {{ video_count.value }}: {% endif %}<|vision_start|><|video_pad|><|vision_end|>{% elif 'text' in content %}{{ content['text'] }}{% endif %}{% endfor %}<|im_end|>\n{% endif %}{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";

    #[test]
    fn renders_qwen_chatml() {
        let t = ChatTemplate::new(QWEN.into()).unwrap();
        let out = t.render(&[json!({"role": "user", "content": "Hi"})], &[]).unwrap();
        assert_eq!(
            out,
            "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n\
             <|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n"
        );
        let out = t
            .render(
                &[
                    json!({"role": "system", "content": "S"}),
                    json!({"role": "user", "content": "Hi"}),
                ],
                &[json!({"type": "function", "function": {"name": "f"}})],
            )
            .unwrap();
        assert!(
            out.starts_with("<|im_start|>system\nS\n\n# Tools\n<tools>\n{") && out.contains(r#""name": "f""#),
            "{out}"
        );
        assert!(out.ends_with("<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n"));
    }

    #[test]
    fn renders_qwen_vl_images() {
        let t = ChatTemplate::new(QWEN_VL.into()).unwrap();
        let msg = json!({"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "What?"}]});
        assert_eq!(
            t.render(&[msg], &[]).unwrap(),
            "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n\
             <|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>What?<|im_end|>\n<|im_start|>assistant\n"
        );
    }

    #[test]
    fn python_methods_and_raise_exception() {
        let t = ChatTemplate::new("{{ messages[0].content.strip().startswith('a') }}".into()).unwrap();
        assert_eq!(t.render(&[json!({"content": " ab "})], &[]).unwrap(), "True");
        let t = ChatTemplate::new("{{ raise_exception('nope') }}".into()).unwrap();
        assert!(t.render(&[], &[]).is_err());
    }
}
