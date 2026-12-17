//! Subtitle (SRT/WebVTT) formatting from word/segment timings.
//!
//! Pure functions over [`WordTiming`]/[`SegmentTiming`]: no I/O, no
//! engine knowledge. Word timings are grouped into cues at sentence
//! terminators, a maximum cue duration, or a maximum cue length;
//! segment timings become one cue each.

use crate::engine::{SegmentTiming, WordTiming};

/// Maximum duration of one cue built from word timings (ms).
pub const MAX_CUE_MS: u64 = 7_000;
/// Maximum characters of cue text built from word timings. Two
/// 42-column lines is the common subtitle readability bound.
pub const MAX_CUE_CHARS: usize = 84;

/// One subtitle cue: display `text` between `start_ms` and `end_ms`
/// (audio-clock milliseconds).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SubtitleCue {
    pub start_ms: u64,
    pub end_ms: u64,
    pub text: String,
}

fn ends_cue(word: &str) -> bool {
    word.ends_with(['.', '!', '?'])
}

/// Group word timings into cues. A cue ends after a word ending in
/// `.`/`!`/`?`, when adding the next word would exceed
/// [`MAX_CUE_CHARS`] characters, or when the cue would exceed
/// [`MAX_CUE_MS`]. Empty/whitespace-only words are skipped. Cue end
/// is the last word's end, raised to `start + 1` when a timing is
/// degenerate (`end <= start`) so the cue is never empty-width.
pub fn cues_from_words(words: &[WordTiming]) -> Vec<SubtitleCue> {
    let mut cues: Vec<SubtitleCue> = Vec::new();
    let mut text = String::new();
    let mut start_ms: u64 = 0;
    let mut last_end_ms: u64 = 0;
    for timing in words {
        let word = timing.word.trim();
        if word.is_empty() {
            continue;
        }
        let candidate_len = if text.is_empty() {
            word.chars().count()
        } else {
            text.chars().count() + 1 + word.chars().count()
        };
        let would_exceed_duration =
            !text.is_empty() && timing.end_ms.saturating_sub(start_ms) > MAX_CUE_MS;
        if !text.is_empty() && (candidate_len > MAX_CUE_CHARS || would_exceed_duration) {
            cues.push(SubtitleCue {
                start_ms,
                end_ms: last_end_ms.max(start_ms + 1),
                text: std::mem::take(&mut text),
            });
        }
        if text.is_empty() {
            start_ms = timing.start_ms;
            text = word.to_string();
        } else {
            text.push(' ');
            text.push_str(word);
        }
        last_end_ms = timing.end_ms;
        if ends_cue(word) {
            cues.push(SubtitleCue {
                start_ms,
                end_ms: last_end_ms.max(start_ms + 1),
                text: std::mem::take(&mut text),
            });
        }
    }
    if !text.is_empty() {
        cues.push(SubtitleCue {
            start_ms,
            end_ms: last_end_ms.max(start_ms + 1),
            text,
        });
    }
    cues
}

/// One cue per non-empty segment timing. Degenerate ends are raised
/// to `start + 1` (see [`cues_from_words`]).
pub fn cues_from_segments(segments: &[SegmentTiming]) -> Vec<SubtitleCue> {
    segments
        .iter()
        .filter_map(|s| {
            let text = s.text.trim().to_string();
            if text.is_empty() {
                return None;
            }
            Some(SubtitleCue {
                start_ms: s.start_ms,
                end_ms: s.end_ms.max(s.start_ms + 1),
                text,
            })
        })
        .collect()
}

/// Format a millisecond timestamp as `HH:MM:SS<sep>mmm`. Hours are
/// zero-padded to at least two digits and expand past 99.
pub fn format_timestamp_ms(ms: u64, millis_sep: char) -> String {
    let millis = ms % 1_000;
    let total_secs = ms / 1_000;
    let secs = total_secs % 60;
    let total_mins = total_secs / 60;
    let mins = total_mins % 60;
    let hours = total_mins / 60;
    format!("{hours:02}:{mins:02}:{secs:02}{millis_sep}{millis:03}")
}

fn cue_text(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Serialize cues as an SRT document: 1-based index, comma-millisecond
/// timestamps, blank line between cues. Empty input yields "".
pub fn format_srt(cues: &[SubtitleCue]) -> String {
    let mut out = String::new();
    for (i, cue) in cues.iter().enumerate() {
        out.push_str(&format!(
            "{}\n{} --> {}\n{}\n\n",
            i + 1,
            format_timestamp_ms(cue.start_ms, ','),
            format_timestamp_ms(cue.end_ms.max(cue.start_ms + 1), ','),
            cue_text(&cue.text),
        ));
    }
    out
}

/// Serialize cues as a WebVTT document (`WEBVTT` header, dot-millisecond
/// timestamps, no cue indices). Empty input yields "WEBVTT\n\n".
pub fn format_vtt(cues: &[SubtitleCue]) -> String {
    let mut out = String::from("WEBVTT\n\n");
    for cue in cues {
        out.push_str(&format!(
            "{} --> {}\n{}\n\n",
            format_timestamp_ms(cue.start_ms, '.'),
            format_timestamp_ms(cue.end_ms.max(cue.start_ms + 1), '.'),
            cue_text(&cue.text),
        ));
    }
    out
}

/// Convenience: words -> SRT body.
pub fn words_to_srt(words: &[WordTiming]) -> String {
    format_srt(&cues_from_words(words))
}

/// Convenience: words -> WebVTT body.
pub fn words_to_vtt(words: &[WordTiming]) -> String {
    format_vtt(&cues_from_words(words))
}

/// Convenience: segments -> SRT body.
pub fn segments_to_srt(segments: &[SegmentTiming]) -> String {
    format_srt(&cues_from_segments(segments))
}

/// Convenience: segments -> WebVTT body.
pub fn segments_to_vtt(segments: &[SegmentTiming]) -> String {
    format_vtt(&cues_from_segments(segments))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn w(word: &str, start_ms: u64, end_ms: u64) -> WordTiming {
        WordTiming {
            word: word.into(),
            start_ms,
            end_ms,
        }
    }

    #[test]
    fn timestamp_formatting_comma_dot_and_hours() {
        assert_eq!(format_timestamp_ms(0, ','), "00:00:00,000");
        assert_eq!(format_timestamp_ms(1_234, ','), "00:00:01,234");
        assert_eq!(format_timestamp_ms(1_234, '.'), "00:00:01.234");
        assert_eq!(format_timestamp_ms(3_723_004, ','), "01:02:03,004");
        // >1h and >99h expand rather than wrap.
        assert_eq!(format_timestamp_ms(360_000_000, ','), "100:00:00,000");
    }

    #[test]
    fn srt_groups_words_and_breaks_at_sentence_end() {
        let words = [
            w("Hello", 0, 400),
            w("world.", 400, 900),
            w("Next", 1_200, 1_500),
            w("cue", 1_500, 2_000),
        ];
        assert_eq!(
            words_to_srt(&words),
            "1\n00:00:00,000 --> 00:00:00,900\nHello world.\n\n\
             2\n00:00:01,200 --> 00:00:02,000\nNext cue\n\n"
        );
    }

    #[test]
    fn vtt_has_header_dot_millis_and_no_indices() {
        let words = [w("Hello", 0, 400), w("world.", 400, 900)];
        assert_eq!(
            words_to_vtt(&words),
            "WEBVTT\n\n00:00:00.000 --> 00:00:00.900\nHello world.\n\n"
        );
    }

    #[test]
    fn empty_timings_yield_empty_srt_and_header_only_vtt() {
        assert_eq!(words_to_srt(&[]), "");
        assert_eq!(words_to_vtt(&[]), "WEBVTT\n\n");
        assert_eq!(segments_to_srt(&[]), "");
    }

    #[test]
    fn degenerate_word_timing_gets_minimum_width_cue() {
        let words = [w("Hi.", 500, 500)];
        assert_eq!(
            words_to_srt(&words),
            "1\n00:00:00,500 --> 00:00:00,501\nHi.\n\n"
        );
    }

    #[test]
    fn cue_breaks_on_char_limit_and_duration_cap() {
        // 30 short words: char limit (84) breaks well before duration.
        let words: Vec<WordTiming> = (0..30).map(|i| w("word", i * 100, i * 100 + 100)).collect();
        let cues = cues_from_words(&words);
        assert!(cues.len() > 1, "{cues:?}");
        for cue in &cues {
            assert!(cue.text.chars().count() <= MAX_CUE_CHARS, "{cue:?}");
        }
        // One long word then another 8s later: duration cap breaks.
        let words = [w("Long", 0, 8_000), w("gap", 8_000, 8_500)];
        let cues = cues_from_words(&words);
        assert_eq!(cues.len(), 2, "{cues:?}");
        assert_eq!(cues[0].text, "Long");
        assert_eq!(cues[1].text, "gap");
    }

    #[test]
    fn segments_become_one_cue_each_and_skip_empty_text() {
        let segs = [
            SegmentTiming {
                text: " First. ".into(),
                start_ms: 0,
                end_ms: 900,
            },
            SegmentTiming {
                text: "  ".into(),
                start_ms: 900,
                end_ms: 1_000,
            },
            SegmentTiming {
                text: "Second".into(),
                start_ms: 1_200,
                end_ms: 1_200,
            },
        ];
        assert_eq!(
            segments_to_vtt(&segs),
            "WEBVTT\n\n00:00:00.000 --> 00:00:00.900\nFirst.\n\n\
             00:00:01.200 --> 00:00:01.201\nSecond\n\n"
        );
    }

    #[test]
    fn hours_over_one_in_cues() {
        let words = [w("Late.", 3_723_004, 3_723_500)];
        assert_eq!(
            words_to_srt(&words),
            "1\n01:02:03,004 --> 01:02:03,500\nLate.\n\n"
        );
    }

    #[test]
    fn multiline_and_whitespace_cue_text_is_collapsed() {
        let cues = [SubtitleCue {
            start_ms: 0,
            end_ms: 1_000,
            text: "a\nb  c".into(),
        }];
        assert_eq!(
            format_srt(&cues),
            "1\n00:00:00,000 --> 00:00:01,000\na b c\n\n"
        );
    }
}
