//! Text to token ids, with Caramel's pause tags.

use anyhow::{anyhow, bail, Result};
use regex::Regex;
use std::path::Path;
use tokenizers::Tokenizer;

pub const BOS_ID: u32 = 1;
pub const AUDIO_START_ID: u32 = 101;

fn pause_id(tag: &str) -> u32 {
    match tag {
        "<p:200>" => 73442,
        "<p:500>" => 73443,
        _ => 73444, // <p:900>, the only other tag the regex matches
    }
}

pub struct CaramelTokenizer {
    tok: Tokenizer,
    pause: Regex,
}

impl CaramelTokenizer {
    pub fn load(path: &Path) -> Result<Self> {
        let tok = Tokenizer::from_file(path).map_err(|e| anyhow!("loading {}: {e}", path.display()))?;
        Ok(Self { tok, pause: Regex::new("<p:(?:200|500|900)>")? })
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let text = text.split_whitespace().collect::<Vec<_>>().join(" ");
        if text.is_empty() {
            bail!("input text cannot be empty");
        }
        let mut ids = vec![BOS_ID];
        let mut last = 0;
        for m in self.pause.find_iter(&text) {
            self.push(&text[last..m.start()], &mut ids)?;
            ids.push(pause_id(m.as_str()));
            last = m.end();
        }
        self.push(&text[last..], &mut ids)?;
        Ok(ids)
    }

    fn push(&self, chunk: &str, ids: &mut Vec<u32>) -> Result<()> {
        let chunk = chunk.trim();
        if !chunk.is_empty() {
            let enc = self.tok.encode(chunk, false).map_err(|e| anyhow!("tokenizing: {e}"))?;
            ids.extend_from_slice(enc.get_ids());
        }
        Ok(())
    }
}
