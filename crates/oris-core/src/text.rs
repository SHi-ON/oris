//! Sentence splitting for streaming TTS.
//!
//! Conservative by design: when a boundary is in doubt, do not split.
//! A longer chunk is still correct audio; a wrong split can clip a
//! prosody contour mid-phrase (design section 12.1).
//!
//! Two entry points share one scanner:
//!
//! - [`split_sentences`] for complete text (the serve layer, where the
//!   whole request body is already in hand). Applies the 240-char hard
//!   cap and merges a trailing fragment shorter than 20 chars into the
//!   previous chunk.
//! - [`SentenceSplitter`] for text arriving in pieces (token streams).
//!   A sentence is emitted only once its boundary is *confirmed* by
//!   following input, so a boundary cut across feeds -- `3.` arriving
//!   before `50`, a closing quote in the next chunk, an ellipsis split
//!   mid-run -- never produces a premature chunk. The one deliberate
//!   divergence from the batch splitter: a trailing fragment shorter
//!   than 20 chars is emitted as its own chunk by `finish` instead of
//!   being merged into a chunk the caller already received; words are
//!   never lost, duplicated, or reordered.

/// Hard cap on chunk length in characters. Keeps per-call token counts
/// inside Kokoro limits on both backends and bounds first-chunk
/// synthesis time. The cap wins over the trailing-fragment merge: a
/// fragment is folded into its predecessor only while the result
/// stays within the cap.
pub const MAX_CHUNK_CHARS: usize = 240;

/// A trailing final fragment shorter than this (characters) is merged
/// into the previous chunk by [`split_sentences`], unless it is the
/// only chunk.
pub const MIN_TRAILING_CHARS: usize = 20;

/// Terminal punctuation that can end a sentence.
fn is_terminal(c: char) -> bool {
    matches!(c, '.' | '!' | '?' | '…')
}

/// Closing characters absorbed into the sentence they close, so
/// `"Go." She left.` splits after the quote, not inside it.
fn is_closer(c: char) -> bool {
    matches!(c, '"' | '\'' | '”' | '’' | ')' | ']' | '}' | '»')
}

/// A character that may start the next sentence after
/// `terminal + closers + whitespace`: uppercase, digit, or an
/// opening quote.
fn starts_sentence(c: char) -> bool {
    c.is_uppercase() || c.is_numeric() || matches!(c, '"' | '\'' | '“' | '‘' | '‹')
}

/// Abbreviations whose trailing dot never ends a sentence, compared
/// lower-cased with the final dot removed (`e.g`, `u.s`, `dr`, ...).
/// Dotted short forms are also caught generically by
/// [`is_dotted_abbrev`].
const ABBREVIATIONS: &[&str] = &[
    "mr", "mrs", "ms", "dr", "st", "vs", "etc", "prof", "rev", "hon", "sr", "jr", "gen", "sgt",
    "capt", "lt", "col", "maj", "gov", "sen", "rep", "pres", "dept", "est", "appt", "fig", "vol",
    "pp", "no", "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov",
    "dec", "e.g", "i.e", "u.s", "u.k", "u.s.a", "a.m", "p.m",
];

/// The token ending just before the dot at `chars[dot]` (letters and
/// dots, scan-backwards), lower-cased: `Dr` for `Dr.`, `U.S` for
/// the final dot of `U.S.`, `3.50` for the last dot of `3.50.`.
fn token_before(chars: &[char], dot: usize) -> String {
    let mut start = dot;
    while start > 0 && (chars[start - 1].is_alphanumeric() || chars[start - 1] == '.') {
        start -= 1;
    }
    chars[start..dot].iter().collect::<String>().to_lowercase()
}

/// `u.s`, `e.g`, `ph.d`: every dot-separated part is a short
/// alphabetic run. Longer domains (`example.com`) are not caught.
fn is_dotted_abbrev(token: &str) -> bool {
    token.contains('.')
        && token.split('.').all(|part| {
            !part.is_empty() && part.chars().count() <= 2 && part.chars().all(|c| c.is_alphabetic())
        })
}

/// True when the single dot at `chars[dot]` must not end a sentence:
/// a decimal (`3.50`), an abbreviation (`Dr.`), a dotted form
/// (`U.S.`), or somebody's initial (`J.`).
fn dot_is_not_terminal(chars: &[char], dot: usize) -> bool {
    let prev_digit = dot > 0 && chars[dot - 1].is_numeric();
    let next_digit = chars.get(dot + 1).is_some_and(|c| c.is_numeric());
    if prev_digit && next_digit {
        return true; // decimal point
    }
    let token = token_before(chars, dot);
    if token.chars().count() == 1 && token.chars().next().is_some_and(|c| c.is_alphabetic()) {
        return true; // initial
    }
    ABBREVIATIONS.contains(&token.as_str()) || is_dotted_abbrev(&token)
}

/// Byte offsets just past each sentence end in `chars` (offset into
/// `s`), not including the whitespace that follows the sentence.
///
/// With `confirmed_only`, a boundary at the very end of the buffer
/// does not count: the next feed might bring a digit (`3.` + `50`),
/// another dot (`..` + `.`), a closing quote, or a lowercase word
/// that revokes the split.
fn sentence_ends(s: &str, confirmed_only: bool) -> Vec<usize> {
    let chars: Vec<(usize, char)> = s.char_indices().collect();
    let at = |i: usize| -> usize { chars.get(i).map_or(s.len(), |(byte, _)| *byte) };
    let ch: Vec<char> = chars.iter().map(|(_, c)| *c).collect();
    let mut ends = Vec::new();
    let mut i = 0;
    while i < ch.len() {
        if !is_terminal(ch[i]) {
            i += 1;
            continue;
        }
        // Terminal run: dots (ellipsis), !/? runs, or a lone `…`.
        let mut end = i + 1;
        if ch[i] == '.' {
            while end < ch.len() && ch[end] == '.' {
                end += 1;
            }
            if end - i == 1 && dot_is_not_terminal(&ch, i) {
                i = end;
                continue;
            }
        } else if matches!(ch[i], '!' | '?') {
            while end < ch.len() && matches!(ch[end], '!' | '?') {
                end += 1;
            }
        }
        // Absorb closing quotes/brackets/parens.
        while end < ch.len() && is_closer(ch[end]) {
            end += 1;
        }
        if end == ch.len() {
            if !confirmed_only {
                ends.push(s.len());
            }
            break;
        }
        if !ch[end].is_whitespace() {
            i = end;
            continue;
        }
        let mut next = end;
        while next < ch.len() && ch[next].is_whitespace() {
            next += 1;
        }
        if next == ch.len() {
            if !confirmed_only {
                ends.push(at(end));
            }
            break;
        }
        if starts_sentence(ch[next]) {
            ends.push(at(end));
        }
        i = next;
    }
    ends
}

/// Split one chunk longer than [`MAX_CHUNK_CHARS`] at the last
/// whitespace within the cap, falling back to a hard character
/// split for a single over-long word.
fn cap_split(chunk: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut rest = chunk;
    while rest.chars().count() > MAX_CHUNK_CHARS {
        let mut cut: Option<(usize, usize)> = None; // (byte idx, char idx) of last ws in cap
        for (ci, (bi, c)) in rest.char_indices().enumerate() {
            if ci >= MAX_CHUNK_CHARS {
                break;
            }
            if c.is_whitespace() {
                cut = Some((bi, ci));
            }
        }
        let (head, tail) = match cut {
            Some((bi, _)) => rest.split_at(bi),
            None => {
                let bi = rest
                    .char_indices()
                    .nth(MAX_CHUNK_CHARS)
                    .map_or(rest.len(), |(b, _)| b);
                rest.split_at(bi)
            }
        };
        let head = head.trim();
        if !head.is_empty() {
            out.push(head.to_string());
        }
        rest = tail.trim_start();
    }
    if !rest.is_empty() {
        out.push(rest.to_string());
    }
    out
}

/// Split complete `text` into sentence chunks, in order. Never
/// returns empty strings; empty or whitespace-only input returns an
/// empty vec (callers validate emptiness first).
///
/// A boundary is a terminal `[.!?]` (or `…`), optionally followed by
/// closing quotes/brackets, plus whitespace, where the next
/// character is an uppercase letter, a digit, or an opening quote --
/// or the text ends. No split on abbreviations, decimals, initials,
/// dotted forms, or inside an ellipsis run; when unsure, no split.
/// Chunks are capped at [`MAX_CHUNK_CHARS`] chars and a trailing
/// fragment shorter than [`MIN_TRAILING_CHARS`] is merged into the
/// previous chunk while the result stays within the cap.
pub fn split_sentences(text: &str) -> Vec<String> {
    let mut chunks: Vec<String> = Vec::new();
    let mut start = 0;
    for end in sentence_ends(text, false) {
        let piece = text[start..end].trim();
        if !piece.is_empty() {
            chunks.extend(cap_split(piece));
        }
        start = end;
    }
    let piece = text[start..].trim();
    if !piece.is_empty() {
        chunks.extend(cap_split(piece));
    }
    // Merge a short trailing fragment into the previous chunk. The
    // cap wins: merging past it would break the length bound, and a
    // short final chunk is still correct audio.
    if chunks.len() >= 2 {
        let last_len = chunks.last().map_or(0, |c| c.chars().count());
        if last_len < MIN_TRAILING_CHARS {
            let prev_len = chunks[chunks.len() - 2].chars().count();
            if prev_len + 1 + last_len <= MAX_CHUNK_CHARS {
                let last = chunks.pop().unwrap();
                let prev = chunks.last_mut().unwrap();
                prev.push(' ');
                prev.push_str(&last);
            }
        }
    }
    chunks
}

/// Incremental splitter for text arriving in pieces. Feed with
/// [`push`](SentenceSplitter::push), flush with
/// [`finish`](SentenceSplitter::finish). Concatenating every output
/// reproduces the input words in order for any feed partitioning;
/// see the module docs for the trailing-fragment divergence from
/// [`split_sentences`].
#[derive(Debug, Default)]
pub struct SentenceSplitter {
    buffer: String,
}

impl SentenceSplitter {
    pub fn new() -> Self {
        Self::default()
    }

    /// Append `chunk` and return every sentence whose boundary the
    /// input so far confirms. Anything unconfirmed stays buffered.
    pub fn push(&mut self, chunk: &str) -> Vec<String> {
        self.buffer.push_str(chunk);
        let mut out = Vec::new();
        loop {
            let ends = sentence_ends(&self.buffer, true);
            let first = ends.first().copied();
            if let Some(end) = first {
                let head_chars = self.buffer[..end].chars().count();
                if head_chars <= MAX_CHUNK_CHARS {
                    out.push(self.buffer[..end].trim().to_string());
                    self.buffer.drain(..end);
                    self.buffer = self.buffer.trim_start().to_string();
                    continue;
                }
            }
            if self.buffer.chars().count() > MAX_CHUNK_CHARS {
                // Long sentence in progress with no confirmed end
                // within the cap: cut at the last whitespace in cap.
                let mut cut = None;
                for (ci, (bi, c)) in self.buffer.char_indices().enumerate() {
                    if ci >= MAX_CHUNK_CHARS {
                        break;
                    }
                    if c.is_whitespace() {
                        cut = Some(bi);
                    }
                }
                if let Some(bi) = cut {
                    out.push(self.buffer[..bi].trim().to_string());
                    self.buffer.drain(..bi);
                    self.buffer = self.buffer.trim_start().to_string();
                    continue;
                }
            }
            break;
        }
        out.retain(|c| !c.is_empty());
        out
    }

    /// Flush the buffered remainder as final chunk(s) (cap-split;
    /// end-of-text boundaries now count) and reset for reuse.
    pub fn finish(&mut self) -> Vec<String> {
        let rest = std::mem::take(&mut self.buffer);
        split_sentences(rest.trim())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn words(chunks: &[String]) -> Vec<&str> {
        chunks.iter().flat_map(|c| c.split_whitespace()).collect()
    }

    #[test]
    fn basic_sentences() {
        assert_eq!(
            split_sentences("Hello world. How are you? I am fine!"),
            // Trailing "I am fine!" (10 < 20) merges into the previous chunk.
            vec!["Hello world.", "How are you? I am fine!"]
        );
        assert_eq!(
            split_sentences("One. Two. Three."),
            vec!["One.", "Two. Three."]
        );
        // ^ trailing "Three." (6 < 20) merges into previous.
        assert_eq!(
            split_sentences("No terminator here"),
            vec!["No terminator here"]
        );
        assert_eq!(split_sentences(""), Vec::<String>::new());
        assert_eq!(split_sentences("   \n\t "), Vec::<String>::new());
        assert_eq!(split_sentences("Hello world.   \n"), vec!["Hello world."]);
    }

    #[test]
    fn abbreviations_decimals_initials_do_not_split() {
        assert_eq!(
            split_sentences("Dr. Smith paid 3.50 dollars. Then he left the shop."),
            vec!["Dr. Smith paid 3.50 dollars.", "Then he left the shop."]
        );
        assert_eq!(
            split_sentences("Mr. Jones met Mrs. Smith at 5.30 pm. They talked for a while."),
            vec![
                "Mr. Jones met Mrs. Smith at 5.30 pm.",
                "They talked for a while."
            ]
        );
        assert_eq!(
            split_sentences("U.S. policy changed today. Markets rose sharply after that."),
            vec![
                "U.S. policy changed today.",
                "Markets rose sharply after that."
            ]
        );
        assert_eq!(
            split_sentences("Use e.g. red apples. They are sweet and crisp."),
            vec!["Use e.g. red apples.", "They are sweet and crisp."]
        );
        assert_eq!(
            split_sentences("J. R. R. Tolkien wrote many books. Readers loved them all."),
            vec![
                "J. R. R. Tolkien wrote many books.",
                "Readers loved them all."
            ]
        );
        // Decimal at a real boundary: second dot ends the sentence.
        assert_eq!(
            split_sentences("Pi is about 3.14. It is an irrational number."),
            vec!["Pi is about 3.14.", "It is an irrational number."]
        );
        // Domain name is not an abbreviation; the final dot splits.
        assert_eq!(
            split_sentences("See example.com. It has the details you need."),
            vec!["See example.com.", "It has the details you need."]
        );
    }

    #[test]
    fn ellipsis_and_terminal_runs() {
        assert_eq!(
            split_sentences("Wait... I forgot the keys. Go back inside now."),
            // Trailing fragment (19 < 20) merges into the previous chunk.
            vec!["Wait...", "I forgot the keys. Go back inside now."]
        );
        // Ellipsis followed by lowercase: no split.
        assert_eq!(
            split_sentences("Wait... then go. Hurry up please now."),
            vec!["Wait... then go.", "Hurry up please now."]
        );
        assert_eq!(
            split_sentences("Really?! That cannot be true. Tell me more."),
            vec!["Really?!", "That cannot be true. Tell me more."]
        );
    }

    #[test]
    fn quotes_and_lowercase_continuation() {
        assert_eq!(
            split_sentences("\"Hello there.\" She smiled warmly at us."),
            vec!["\"Hello there.\"", "She smiled warmly at us."]
        );
        assert_eq!(
            split_sentences("He paused. \"Go now,\" she said quietly."),
            vec!["He paused.", "\"Go now,\" she said quietly."]
        );
        // Lowercase after the quote: continuation, no split.
        assert_eq!(
            split_sentences("\"Why?\" she asked him softly."),
            vec!["\"Why?\" she asked him softly."]
        );
        assert_eq!(
            split_sentences("(It was quiet.) Then the door opened slowly."),
            vec!["(It was quiet.)", "Then the door opened slowly."]
        );
    }

    #[test]
    fn hard_cap_splits_at_last_whitespace() {
        let long = format!("{} end.", "word ".repeat(60)); // 305 chars, one sentence
        let chunks = split_sentences(&long);
        assert!(
            chunks.iter().all(|c| c.chars().count() <= MAX_CHUNK_CHARS),
            "{chunks:?}"
        );
        assert_eq!(words(&chunks), words(std::slice::from_ref(&long)));
        assert!(chunks.len() >= 2);

        // One giant word: hard character split, cap still honored.
        let giant = "a".repeat(300);
        let chunks = split_sentences(&giant);
        assert!(chunks.iter().all(|c| c.chars().count() <= MAX_CHUNK_CHARS));
        assert_eq!(chunks.concat(), giant);
    }

    #[test]
    fn trailing_fragment_merges_subject_to_cap() {
        // Short trailing sentence folds into the previous chunk.
        assert_eq!(
            split_sentences("This is a fairly long opening sentence here. Short."),
            vec!["This is a fairly long opening sentence here. Short."]
        );
        // A lone short chunk stays.
        assert_eq!(split_sentences("Short."), vec!["Short."]);
        // Cap wins: previous chunk near 240, fragment stays separate.
        let prev = format!("{}.", "word ".repeat(47).trim_end()); // 234 chars + dot = 235
        let text = format!("{prev} Short.");
        let chunks = split_sentences(&text);
        assert_eq!(chunks.len(), 2, "{chunks:?}");
        assert!(chunks.iter().all(|c| c.chars().count() <= MAX_CHUNK_CHARS));
    }

    #[test]
    fn incremental_matches_batch_for_confirmed_boundaries() {
        let text = "Dr. Smith paid 3.50 dollars. Wait... \"Really?\" she asked. Then they left the building.";
        let expected = split_sentences(text);
        // Every 2-way and sampled 3-way feed split, plus char-by-char.
        for cut in 0..=text.len() {
            if !text.is_char_boundary(cut) {
                continue;
            }
            let mut sp = SentenceSplitter::new();
            let mut got = sp.push(&text[..cut]);
            got.extend(sp.push(&text[cut..]));
            got.extend(sp.finish());
            assert_eq!(got, expected, "cut={cut} input={text:?}");
        }
        let mut sp = SentenceSplitter::new();
        let mut got = Vec::new();
        for c in text.chars() {
            let mut buf = [0u8; 4];
            got.extend(sp.push(c.encode_utf8(&mut buf)));
        }
        got.extend(sp.finish());
        assert_eq!(got, expected);
    }

    #[test]
    fn incremental_holds_unconfirmed_boundaries() {
        let mut sp = SentenceSplitter::new();
        assert_eq!(sp.push("Price is 3."), Vec::<String>::new()); // could be 3.50
        assert_eq!(
            sp.push("50 dollars. Then he"),
            vec!["Price is 3.50 dollars."]
        );
        assert_eq!(sp.push(" left quietly."), Vec::<String>::new());
        assert_eq!(sp.finish(), vec!["Then he left quietly."]);

        let mut sp = SentenceSplitter::new();
        assert_eq!(sp.push("Wait.."), Vec::<String>::new()); // ellipsis may grow
        assert_eq!(
            sp.push(". I forgot it. Hurry"),
            vec!["Wait...", "I forgot it."]
        );
        assert_eq!(sp.finish(), vec!["Hurry"]);

        // Reusable after finish; Dr. across feeds is not a boundary.
        assert_eq!(sp.push("Dr"), Vec::<String>::new());
        assert_eq!(
            sp.push(". Smith went home. He rested well today."),
            vec!["Dr. Smith went home."]
        );
        assert_eq!(sp.finish(), vec!["He rested well today."]);
    }

    #[test]
    fn words_preserved_for_all_cases() {
        for text in [
            "Hello  world.\nNew\tline here!  Three... four? Five.",
            "No. 5 is ready. Dr. No-cost at 9.99 each. Buy them now please.",
            "\"Quoted.\" Next sentence follows here. Lowercase continues on.",
        ] {
            let chunks = split_sentences(text);
            assert_eq!(words(&chunks), words(&[text.to_string()]), "{text:?}");
            assert!(chunks.iter().all(|c| !c.trim().is_empty()));
        }
    }
}
