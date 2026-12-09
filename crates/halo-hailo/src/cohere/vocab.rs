//! Token ids to text for Cohere Transcribe, from the model's `tokenizer.json`
//! (SentencePiece BPE with byte fallback). Only decoding is needed: the
//! prompts are fixed id sequences from the manifest.
//!
//! The model's decoder pipeline is Replace("▁" -> " "), ByteFallback, Fuse,
//! Strip(one leading space); special tokens are skipped. Checked against the
//! `tokenizers` library on every id of the vocabulary and on 308 transcripts
//! in 14 languages (cohere-hailo).

use serde_json::Value;

use crate::{Error, Result};

enum Piece {
    Special,
    Byte(u8),
    Text(String),
}

pub struct Vocab {
    pieces: Vec<Piece>,
}

impl Vocab {
    pub fn from_tokenizer_json(json: &str) -> Result<Self> {
        let bad = |what: &str| Error::Runtime(format!("tokenizer.json: {what}"));
        let v: Value = serde_json::from_str(json).map_err(|e| bad(&e.to_string()))?;
        let vocab = v["model"]["vocab"].as_object().ok_or_else(|| bad("no model.vocab"))?;
        let mut pieces: Vec<Option<Piece>> = Vec::new();
        let mut put = |id: usize, p: Piece| {
            if pieces.len() <= id {
                pieces.resize_with(id + 1, || None);
            }
            pieces[id] = Some(p);
        };
        for (text, id) in vocab {
            let id = id.as_u64().ok_or_else(|| bad("non-numeric id"))? as usize;
            put(id, parse_piece(text));
        }
        for t in v["added_tokens"].as_array().into_iter().flatten() {
            let id = t["id"].as_u64().ok_or_else(|| bad("added token without id"))? as usize;
            let text = t["content"].as_str().unwrap_or_default();
            put(
                id,
                if t["special"].as_bool() == Some(true) {
                    Piece::Special
                } else {
                    parse_piece(text)
                },
            );
        }
        let pieces = pieces
            .into_iter()
            .enumerate()
            .map(|(id, p)| p.ok_or_else(|| bad(&format!("id {id} missing"))))
            .collect::<Result<_>>()?;
        Ok(Self { pieces })
    }

    pub fn len(&self) -> usize {
        self.pieces.len()
    }

    pub fn is_empty(&self) -> bool {
        self.pieces.is_empty()
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            match self.pieces.get(id as usize) {
                Some(Piece::Byte(b)) => bytes.push(*b),
                Some(Piece::Text(t)) => bytes.extend_from_slice(t.as_bytes()),
                Some(Piece::Special) | None => {}
            }
        }
        let s = String::from_utf8_lossy(&bytes);
        s.strip_prefix(' ').unwrap_or(&s).to_owned()
    }
}

fn parse_piece(text: &str) -> Piece {
    let b = text.as_bytes();
    if b.len() == 6
        && text.starts_with("<0x")
        && text.ends_with('>')
        && let Ok(v) = u8::from_str_radix(&text[3..5], 16)
    {
        return Piece::Byte(v);
    }
    Piece::Text(text.replace('▁', " "))
}

#[cfg(test)]
mod tests {
    use super::*;

    const TOK: &str = r#"{
        "added_tokens": [{"id": 0, "content": "<unk>", "special": true}, {"id": 1, "content": "<|fr|>", "special": true}],
        "model": {"type": "BPE", "vocab": {"<unk>": 0, "<|fr|>": 1, "▁bon": 2, "jour": 3, "▁à": 4, "<0xC3>": 5, "<0xA9>": 6, "t": 7}}
    }"#;

    #[test]
    fn decodes_pieces_bytes_and_skips_specials() {
        let v = Vocab::from_tokenizer_json(TOK).unwrap();
        assert_eq!(v.len(), 8);
        assert_eq!(v.decode(&[1, 2, 3, 4, 0]), "bonjour à");
        // "é" as two fallback bytes, fused before UTF-8 decoding.
        assert_eq!(v.decode(&[2, 5, 6, 7]), "bonét");
        assert_eq!(v.decode(&[]), "");
    }
}
