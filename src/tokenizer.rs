//! The byte-level BPE tokenizer, as Hugging Face's tokenizers runs it from a model's tokenizer.json (GPT-2's scheme,
//! which SmolLM2 and most Llama-family models use):
//!
//! 1. Special tokens (`<|endoftext|>`, `<|im_start|>`, ...) are found in the text first and kept whole.
//! 2. Pre-tokenization splits the rest into words: each digit on its own (the `Digits` step, when the tokenizer has
//!    it), then GPT-2's pattern: contractions, an optional space and a run of letters, of numbers, or of other
//!    characters, and runs of whitespace (the last space of a run joins the word after it).
//! 3. Each word's UTF-8 bytes become characters by GPT-2's byte table (printable bytes as themselves, the others
//!    shifted past 255), so every byte has a token and nothing is unknown.
//! 4. BPE: the word's adjacent pairs are merged, lowest merge rank first, until no pair has a rank; each piece is then
//!    a vocabulary entry.
//!
//! Decoding reverses the byte table. One approximation: GPT-2's `\p{L}` (letters) is taken as Rust's alphabetic and
//! not numeric, which differs only for some combining marks of non-Latin scripts.

use crate::Error;
use crate::json::Json;
use std::cell::RefCell;
use std::collections::HashMap;

pub struct Tokenizer {
    vocab: HashMap<String, u32>,
    tokens: Vec<String>,                     // by id
    ranks: HashMap<(String, String), usize>, // a merge's rank: lower merges first
    specials: Vec<(String, u32)>,            // longest first, so a longer one wins where two start together
    special_ids: std::collections::HashSet<u32>,
    split_digits: bool,
    byte_char: [char; 256],
    char_byte: HashMap<char, u8>,
    cache: RefCell<HashMap<String, Vec<u32>>>, // words already encoded
}

/// GPT-2's table from bytes to printable characters: the printable bytes are themselves, the rest 256, 257, ...
fn byte_table() -> [char; 256] {
    let mut table = ['\0'; 256];
    let mut next = 256u32;
    for b in 0..=255u32 {
        let printable =
            (b'!' as u32..=b'~' as u32).contains(&b) || (0xA1..=0xAC).contains(&b) || (0xAE..=0xFF).contains(&b);
        table[b as usize] = if printable {
            char::from_u32(b).unwrap()
        } else {
            next += 1;
            char::from_u32(next - 1).unwrap()
        };
    }
    table
}

fn letter(c: char) -> bool {
    c.is_alphabetic() && !c.is_numeric()
}

fn other(c: char) -> bool {
    !c.is_whitespace() && !letter(c) && !c.is_numeric()
}

/// GPT-2's pattern, `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`, as the end of the
/// match that starts at i (there always is one, of at least one character)
fn match_at(s: &[char], i: usize) -> usize {
    let n = s.len();
    if s[i] == '\'' {
        for c in ["s", "t", "re", "ve", "m", "ll", "d"] {
            let c: Vec<char> = c.chars().collect();
            if s[i + 1..].starts_with(&c) {
                return i + 1 + c.len();
            }
        }
    }
    let run = |start: usize, class: fn(char) -> bool| {
        let mut j = start;
        while j < n && class(s[j]) {
            j += 1;
        }
        j
    };
    let after_space = if s[i] == ' ' { i + 1 } else { i };
    for class in [letter as fn(char) -> bool, char::is_numeric, other] {
        if after_space < n && class(s[after_space]) {
            return run(after_space, class);
        }
    }
    // whitespace: the run, less its last character when a non-space follows (that space starts the next word)
    let end = run(i, char::is_whitespace);
    if end < n && end - i > 1 { end - 1 } else { end }
}

impl Tokenizer {
    pub fn from_json(text: &str) -> Result<Tokenizer, Error> {
        let bad = |why: &str| Error::Format(format!("tokenizer.json: {why}"));
        let t = Json::parse(text).map_err(|e| bad(&e.to_string()))?;
        let model = t.get("model").ok_or_else(|| bad("no model"))?;
        if model.get("type").and_then(Json::as_str) != Some("BPE") {
            return Err(bad("only BPE tokenizers are supported"));
        }
        let mut vocab = HashMap::new();
        let mut tokens = Vec::new();
        for (piece, id) in model
            .get("vocab")
            .and_then(Json::as_object)
            .ok_or_else(|| bad("no vocab"))?
        {
            let id = id.as_u64().ok_or_else(|| bad("a vocab id is not a number"))? as usize;
            if tokens.len() <= id {
                tokens.resize(id + 1, String::new());
            }
            tokens[id] = piece.clone();
            vocab.insert(piece.clone(), id as u32);
        }
        let mut ranks = HashMap::new();
        for (rank, m) in model
            .get("merges")
            .and_then(Json::as_array)
            .ok_or_else(|| bad("no merges"))?
            .iter()
            .enumerate()
        {
            // "a b", or ["a", "b"] in newer files
            let pair = match m {
                Json::String(s) => s.split_once(' ').map(|(a, b)| (a.to_string(), b.to_string())),
                Json::Array(p) => match p.as_slice() {
                    [a, b] => a.as_str().zip(b.as_str()).map(|(a, b)| (a.to_string(), b.to_string())),
                    _ => None,
                },
                _ => None,
            };
            ranks
                .entry(pair.ok_or_else(|| bad("a merge is not a pair"))?)
                .or_insert(rank);
        }
        let mut specials = Vec::new();
        for a in t.get("added_tokens").and_then(Json::as_array).unwrap_or(&[]) {
            let content = a
                .get("content")
                .and_then(Json::as_str)
                .ok_or_else(|| bad("an added token has no content"))?;
            let id = a
                .get("id")
                .and_then(Json::as_u64)
                .ok_or_else(|| bad("an added token has no id"))? as u32;
            if tokens.len() <= id as usize {
                tokens.resize(id as usize + 1, String::new());
            }
            tokens[id as usize] = content.to_string();
            specials.push((content.to_string(), id));
        }
        specials.sort_by_key(|(s, _)| std::cmp::Reverse(s.len()));
        let split_digits = t
            .get("pre_tokenizer")
            .and_then(|p| p.get("pretokenizers"))
            .and_then(Json::as_array)
            .is_some_and(|steps| {
                steps.iter().any(|s| {
                    s.get("type").and_then(Json::as_str) == Some("Digits")
                        && s.get("individual_digits").and_then(Json::as_bool) == Some(true)
                })
            });
        let byte_char = byte_table();
        let char_byte = byte_char.iter().enumerate().map(|(b, &c)| (c, b as u8)).collect();
        let special_ids = specials.iter().map(|(_, id)| *id).collect();
        Ok(Tokenizer {
            vocab,
            tokens,
            ranks,
            specials,
            special_ids,
            split_digits,
            byte_char,
            char_byte,
            cache: RefCell::new(HashMap::new()),
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    pub fn id(&self, token: &str) -> Option<u32> {
        self.vocab
            .get(token)
            .copied()
            .or_else(|| self.specials.iter().find(|(s, _)| s == token).map(|(_, id)| *id))
    }

    /// The text's token ids
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut ids = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            // the earliest special token, and the text before it
            let next = self
                .specials
                .iter()
                .filter_map(|(s, id)| rest.find(s.as_str()).map(|at| (at, s.len(), *id)))
                .min_by_key(|&(at, len, _)| (at, std::cmp::Reverse(len)));
            match next {
                Some((at, len, id)) => {
                    self.encode_plain(&rest[..at], &mut ids);
                    ids.push(id);
                    rest = &rest[at + len..];
                }
                None => {
                    self.encode_plain(rest, &mut ids);
                    break;
                }
            }
        }
        ids
    }

    fn encode_plain(&self, text: &str, ids: &mut Vec<u32>) {
        // the Digits step: each digit its own piece; then GPT-2's pattern within each piece
        let mut pieces: Vec<&str> = Vec::new();
        if self.split_digits {
            let mut start = 0;
            for (i, c) in text.char_indices() {
                if c.is_numeric() {
                    pieces.push(&text[start..i]);
                    pieces.push(&text[i..i + c.len_utf8()]);
                    start = i + c.len_utf8();
                }
            }
            pieces.push(&text[start..]);
        } else {
            pieces.push(text);
        }
        for piece in pieces.into_iter().filter(|p| !p.is_empty()) {
            let chars: Vec<char> = piece.chars().collect();
            let mut i = 0;
            while i < chars.len() {
                let end = match_at(&chars, i);
                let word: String = chars[i..end].iter().collect();
                self.encode_word(&word, ids);
                i = end;
            }
        }
    }

    fn encode_word(&self, word: &str, ids: &mut Vec<u32>) {
        if let Some(cached) = self.cache.borrow().get(word) {
            ids.extend_from_slice(cached);
            return;
        }
        let mut parts: Vec<String> = word.bytes().map(|b| self.byte_char[b as usize].to_string()).collect();
        // merge the lowest-ranked adjacent pair until none has a rank
        loop {
            let best = (0..parts.len().saturating_sub(1))
                .filter_map(|i| {
                    self.ranks
                        .get(&(parts[i].clone(), parts[i + 1].clone()))
                        .map(|&r| (r, i))
                })
                .min();
            let Some((_, i)) = best else { break };
            let merged = format!("{}{}", parts[i], parts[i + 1]);
            parts.splice(i..i + 2, [merged]);
        }
        let out: Vec<u32> = parts
            .iter()
            .map(|p| {
                *self
                    .vocab
                    .get(p)
                    .expect("byte-level BPE has a token for every merged piece")
            })
            .collect();
        ids.extend_from_slice(&out);
        self.cache.borrow_mut().insert(word.to_string(), out);
    }

    /// The text of token ids; special tokens included when specials is true
    pub fn decode(&self, ids: &[u32], specials: bool) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            let Some(token) = self.tokens.get(id as usize) else {
                continue;
            };
            if self.special_ids.contains(&id) {
                if specials {
                    bytes.extend_from_slice(token.as_bytes());
                }
                continue;
            }
            for c in token.chars() {
                match self.char_byte.get(&c) {
                    Some(&b) => bytes.push(b),
                    None => bytes.extend_from_slice(c.to_string().as_bytes()),
                }
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // GPT-2's pattern, word by word
    fn words(s: &str) -> Vec<String> {
        let c: Vec<char> = s.chars().collect();
        let (mut i, mut out) = (0, Vec::new());
        while i < c.len() {
            let e = match_at(&c, i);
            out.push(c[i..e].iter().collect());
            i = e;
        }
        out
    }

    #[test]
    fn pretokenizes_as_gpt2() {
        assert_eq!(words("Hello world"), ["Hello", " world"]);
        assert_eq!(words("I'm here's"), ["I", "'m", " here", "'s"]);
        assert_eq!(
            words("a  b"),
            ["a", " ", " b"],
            "the last space of a run joins the next word"
        );
        assert_eq!(words("x   \n"), ["x", "   \n"], "trailing whitespace is one run");
        assert_eq!(words("3.14 is π!"), ["3", ".", "14", " is", " π", "!"]);
        assert_eq!(words("été, 東京"), ["été", ",", " 東京"]);
    }

    #[test]
    fn byte_table_is_gpt2s() {
        let t = byte_table();
        assert_eq!((t[b'A' as usize], t[b' ' as usize], t[b'\n' as usize]), ('A', 'Ġ', 'Ċ'));
        let distinct: std::collections::HashSet<char> = t.iter().copied().collect();
        assert_eq!(distinct.len(), 256);
    }

    // A tiny tokenizer: merges build "hello" and " world"
    #[test]
    fn merges_by_rank_and_round_trips() {
        let mut vocab: Vec<String> = byte_table().iter().map(|c| c.to_string()).collect();
        let merges = ["h e", "l l", "he ll", "hell o", "Ġ w", "o r", "Ġw or", "l d", "Ġwor ld"];
        for m in merges {
            vocab.push(m.replace(' ', ""));
        }
        let escape = |v: &str| v.replace('\\', "\\\\").replace('"', "\\\"");
        let vocab_json: Vec<String> = vocab
            .iter()
            .enumerate()
            .map(|(i, v)| format!("\"{}\": {i}", escape(v)))
            .collect();
        let merges_json: Vec<String> = merges.iter().map(|m| format!("\"{m}\"")).collect();
        let n = vocab.len();
        let json = format!(
            r#"{{"added_tokens": [{{"id": {n}, "content": "<|end|>", "special": true}}],
               "pre_tokenizer": {{"type": "Sequence", "pretokenizers": [{{"type": "Digits", "individual_digits": true}}]}},
               "model": {{"type": "BPE", "vocab": {{{}}}, "merges": [{}]}}}}"#,
            vocab_json.join(","),
            merges_json.join(",")
        );
        let t = Tokenizer::from_json(&json).unwrap();
        let ids = t.encode("hello world<|end|>42");
        let pieces: Vec<&str> = ids.iter().map(|&i| t.tokens[i as usize].as_str()).collect();
        assert_eq!(pieces, ["hello", "Ġworld", "<|end|>", "4", "2"]);
        assert_eq!(t.decode(&ids, true), "hello world<|end|>42");
        assert_eq!(t.decode(&ids, false), "hello world42");
        assert_eq!(
            t.decode(&t.encode("ünïcode ✓\n"), false),
            "ünïcode ✓\n",
            "any bytes round-trip"
        );
    }
}
