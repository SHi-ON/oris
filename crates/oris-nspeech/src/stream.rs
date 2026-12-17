//! Streaming STT session: Silero VAD segmentation feeding Moonshine
//! streaming decode, emitting partial/final events.
//!
//! [`StreamSession`] mirrors the upstream `speech::streaming`
//! (`StreamingTranscriber`) / `mic_streaming` logic: audio is sliced
//! into 512-sample (32 ms) VAD frames internally, a pre-buffer is
//! prepended at speech onset, `stream_try_update` yields partials
//! during a segment and `stream_finalize` yields the segment final
//! when a pause is detected (or on [`StreamSession::finish`]).
//!
//! Segment-boundary handling (the gate finding this spike exists to
//! address: plain per-segment finalize split JFK mid-sentence,
//! yielding "Ask not." as its own segment): **tail re-decode
//! overlap**. [`StreamConfig::overlap_ms`] of the previous segment's
//! decode buffer is prepended to the next segment's decode buffer,
//! so words straddling a boundary are re-decoded with full context
//! instead of being clipped at the cut. The duplicated tail words
//! are then removed from the new segment's text by word-level
//! suffix/prefix alignment against the already-committed transcript
//! ([`strip_overlap_prefix`]), so concatenating `Final` texts (or
//! reading [`StreamSession::transcript`]) yields each word once.
//! Partials are stripped the same way while a segment is in flight.
//! This fixes dropped/clipped boundary words when the overlap text
//! still aligns; it does not (and cannot) make segment-final
//! punctuation/casing match a whole-utterance batch transcript —
//! consumers comparing against batch text should compare words.

#[cfg(feature = "nspeech")]
use std::collections::VecDeque;
#[cfg(not(feature = "nspeech"))]
use std::marker::PhantomData;
#[cfg(feature = "nspeech")]
use std::sync::Arc;

use oris_core::{EngineError, StreamSttOpts, StreamingSttSession};

#[cfg(feature = "nspeech")]
use candle_core::Device;
#[cfg(feature = "nspeech")]
use speech::moonshine::{MoonshineModel, MoonshineStream};
#[cfg(feature = "nspeech")]
use speech::silero::{SileroVad, VadStream};

use crate::NspeechEngine;

impl NspeechEngine {
    /// Start a streaming STT session (VAD segmentation + Moonshine
    /// streaming decode) over this engine. See [`StreamSession`].
    pub fn stream_session(&self) -> Result<StreamSession, EngineError> {
        StreamSession::new(self)
    }
}

/// One transcription event from a [`StreamSession`].
#[derive(Debug, Clone, PartialEq)]
pub enum StreamEvent {
    /// Interim transcript for the segment in progress; replaces the
    /// previous partial for that segment. `text` is overlap-stripped
    /// (segment-local new words). `stable_text` is the longest prefix
    /// unchanged from the previous partial for this segment.
    Partial {
        text: String,
        stable_text: String,
        segment_index: u32,
        start_sec: f64,
        end_sec: f64,
    },
    /// Transcript for a completed segment. `text` is the new words
    /// this segment contributed (overlap-stripped); `committed_text`
    /// is the full merged transcript up to and including this segment.
    Final {
        text: String,
        committed_text: String,
        segment_index: u32,
        start_sec: f64,
        end_sec: f64,
    },
}

/// Tunables for [`StreamSession`], mirroring upstream
/// `StreamingConfig` defaults plus the tail-overlap length.
#[derive(Debug, Clone, PartialEq)]
pub struct StreamConfig {
    /// VAD speech probability threshold (0.0–1.0).
    pub speech_threshold: f32,
    /// Minimum speech segment duration (ms) to emit a final.
    pub min_speech_duration_ms: f32,
    /// Audio kept before speech onset (ms), prepended to each segment.
    pub pre_buffer_ms: f32,
    /// Silence duration (ms) after speech that ends a segment.
    pub pause_duration_ms: f32,
    /// Minimum ms of new audio between partial updates.
    pub stream_update_interval_ms: usize,
    /// Minimum audio (ms) before the first partial of a segment.
    pub stream_min_audio_ms: usize,
    /// Tail of the previous segment (ms) re-decoded as the head of
    /// the next segment; duplicated words are stripped on merge.
    /// `0` disables overlap (plain upstream per-segment behaviour).
    pub overlap_ms: usize,
    /// Force-finalize a segment at this many ms of decode buffer.
    /// `0` means the 55 s hard cap; values above 55 s are clamped to
    /// it (see `MAX_SEGMENT_SAMPLES`).
    pub max_segment_ms: u32,
}

impl Default for StreamConfig {
    fn default() -> Self {
        Self {
            speech_threshold: 0.3,
            min_speech_duration_ms: 250.0,
            pre_buffer_ms: 500.0,
            pause_duration_ms: 800.0,
            stream_update_interval_ms: 500,
            stream_min_audio_ms: 500,
            overlap_ms: 1500,
            max_segment_ms: MAX_SEGMENT_MS,
        }
    }
}

/// 512 samples (32 ms) — the VAD frame the upstream streaming logic
/// slices input into, regardless of the caller's push chunk size.
#[cfg(feature = "nspeech")]
const VAD_CHUNK_SIZE: usize = 512;
/// Force-finalize a segment at 55 s of decode buffer: batch
/// `transcribe` falls back to its internal VAD split above 60 s
/// (which loads assets from a hardcoded relative dir), so streaming
/// segments must stay below that bound.
const MAX_SEGMENT_SAMPLES: usize = 55 * 16_000;
const MAX_SEGMENT_MS: u32 = (MAX_SEGMENT_SAMPLES / 16) as u32;

/// Streaming STT session over a loaded [`NspeechEngine`].
///
/// Feed 16 kHz mono f32 PCM in arbitrarily sized chunks with
/// [`StreamSession::push`]; events come back from `push` and from
/// the final [`StreamSession::finish`]. Without the `nspeech`
/// feature, construction fails with a rebuild hint (mirroring
/// [`NspeechEngine::load`]).
pub struct StreamSession {
    config: StreamConfig,
    committed_text: String,
    #[cfg(feature = "nspeech")]
    model: Arc<MoonshineModel>,
    #[cfg(feature = "nspeech")]
    device: Device,
    #[cfg(feature = "nspeech")]
    vad_stream: VadStream,
    #[cfg(feature = "nspeech")]
    moonshine_stream: MoonshineStream,
    #[cfg(feature = "nspeech")]
    current_segment: Vec<f32>,
    #[cfg(feature = "nspeech")]
    prev_tail: Vec<f32>,
    #[cfg(feature = "nspeech")]
    pre_buffer: VecDeque<f32>,
    #[cfg(feature = "nspeech")]
    in_speech: bool,
    #[cfg(feature = "nspeech")]
    silence_frames: usize,
    #[cfg(feature = "nspeech")]
    segment_index: u32,
    #[cfg(feature = "nspeech")]
    last_partial_text: String,
    #[cfg(feature = "nspeech")]
    total_samples_processed: usize,
    #[cfg(feature = "nspeech")]
    current_segment_start: Option<f64>,
    #[cfg(feature = "nspeech")]
    audio_buf: Vec<f32>,
    #[cfg(not(feature = "nspeech"))]
    _phantom: PhantomData<NspeechEngine>,
}

impl StreamSession {
    /// New session with [`StreamConfig::default()`]. Loads the
    /// Silero VAD (`vad16_q8_0.gguf` + `vad16.config.json.zst`) from
    /// the engine's assets directory.
    pub fn new(engine: &NspeechEngine) -> Result<Self, EngineError> {
        Self::with_config(engine, StreamConfig::default())
    }

    /// New session with an explicit config.
    pub fn with_config(engine: &NspeechEngine, config: StreamConfig) -> Result<Self, EngineError> {
        #[cfg(not(feature = "nspeech"))]
        {
            let _ = (engine, &config);
            Err(EngineError::Model(
                "nspeech engine requires the `nspeech` Cargo feature; \
                 rebuild with `--features nspeech`"
                    .into(),
            ))
        }
        #[cfg(feature = "nspeech")]
        {
            // Same device the model was loaded on: re-resolving via
            // `get_device()` can mint a second Metal instance, which
            // candle rejects against the loaded weights (see the
            // device note in `engine.rs`).
            let Some(moonshine) = engine.moonshine_arc() else {
                return Err(EngineError::Unsupported(
                    "nspeech streaming STT is not available: no STT model is loaded \
                     (nspeech-moonshine)"
                        .into(),
                ));
            };
            let Some(device) = engine.device().map(|d| (*d).clone()) else {
                return Err(EngineError::Unsupported(
                    "nspeech streaming STT is not available: engine device is not loaded"
                        .into(),
                ));
            };
            let vad = SileroVad::load_from_gguf_mmap(engine.assets_dir(), &device)
                .map_err(|e| EngineError::Model(e.to_string()))?;
            let vad_stream =
                VadStream::new(vad, &device).map_err(|e| EngineError::Model(e.to_string()))?;
            let moonshine_stream =
                moonshine.stream_new(config.stream_update_interval_ms, config.stream_min_audio_ms);
            Ok(Self {
                config,
                committed_text: String::new(),
                model: moonshine,
                device,
                vad_stream,
                moonshine_stream,
                current_segment: Vec::new(),
                prev_tail: Vec::new(),
                pre_buffer: VecDeque::new(),
                in_speech: false,
                silence_frames: 0,
                segment_index: 0,
                last_partial_text: String::new(),
                total_samples_processed: 0,
                current_segment_start: None,
                audio_buf: Vec::new(),
            })
        }
    }

    /// Full merged transcript of all finalized segments so far.
    pub fn transcript(&self) -> &str {
        &self.committed_text
    }

    /// The config this session runs with.
    pub fn config(&self) -> &StreamConfig {
        &self.config
    }

    /// Feed PCM samples (any chunk size; internally sliced into
    /// 512-sample VAD frames). Returns events generated by this push.
    pub fn push(&mut self, samples: &[f32]) -> Result<Vec<StreamEvent>, EngineError> {
        #[cfg(not(feature = "nspeech"))]
        {
            let _ = samples;
            Err(EngineError::Unsupported(
                "nspeech feature not enabled".into(),
            ))
        }
        #[cfg(feature = "nspeech")]
        {
            if samples.is_empty() {
                return Ok(Vec::new());
            }
            self.audio_buf.extend_from_slice(samples);
            let mut events = Vec::new();

            while self.audio_buf.len() >= VAD_CHUNK_SIZE {
                let chunk: Vec<f32> = self.audio_buf.drain(..VAD_CHUNK_SIZE).collect();
                let probs = self
                    .vad_stream
                    .push(&chunk)
                    .map_err(|e| EngineError::Inference(e.to_string()))?;

                for prob in &probs {
                    if *prob >= self.config.speech_threshold {
                        self.silence_frames = 0;

                        if !self.in_speech {
                            self.in_speech = true;
                            self.current_segment.clear();
                            // Tail re-decode overlap: previous segment's
                            // tail becomes this segment's decode head.
                            self.current_segment.extend(self.prev_tail.iter());
                            self.current_segment.extend(self.pre_buffer.iter());
                            self.segment_index += 1;
                            self.last_partial_text.clear();
                            self.moonshine_stream.reset();
                            let start = (self.total_samples_processed as f64
                                - self.pre_buffer.len() as f64)
                                / 16_000.0;
                            self.current_segment_start = Some(start.max(0.0));
                        }

                        self.current_segment.extend_from_slice(&chunk);

                        if let Some(ev) = self.try_partial()? {
                            events.push(ev);
                        }
                        if self.current_segment.len() >= self.max_segment_samples()
                            && let Some(ev) = self.finalize_current_segment()?
                        {
                            events.push(ev);
                        }
                    } else {
                        if self.in_speech {
                            self.current_segment.extend_from_slice(&chunk);
                            self.silence_frames += 1;

                            if self.silence_frames >= self.pause_frames()
                                && let Some(ev) = self.finalize_current_segment()?
                            {
                                events.push(ev);
                            }
                        }

                        if !self.in_speech {
                            let max = (self.config.pre_buffer_ms * 16.0) as usize;
                            for &s in &chunk {
                                if self.pre_buffer.len() >= max {
                                    self.pre_buffer.pop_front();
                                }
                                self.pre_buffer.push_back(s);
                            }
                        }
                    }

                    self.total_samples_processed += VAD_CHUNK_SIZE;
                }
            }

            Ok(events)
        }
    }

    /// End the utterance: finalize any in-progress segment (including
    /// buffered sub-frame audio) and reset VAD/stream/buffer state so
    /// the session can be reused for a new utterance. The committed
    /// transcript is kept; call [`StreamSession::reset`] to clear it.
    pub fn finish(&mut self) -> Result<Vec<StreamEvent>, EngineError> {
        #[cfg(not(feature = "nspeech"))]
        {
            Err(EngineError::Unsupported(
                "nspeech feature not enabled".into(),
            ))
        }
        #[cfg(feature = "nspeech")]
        {
            let mut events = Vec::new();
            if self.in_speech && !self.audio_buf.is_empty() {
                self.current_segment.extend_from_slice(&self.audio_buf);
            }
            self.audio_buf.clear();
            if (self.in_speech || !self.current_segment.is_empty())
                && let Some(ev) = self.finalize_current_segment()?
            {
                events.push(ev);
            }
            self.reset_stream_state()?;
            Ok(events)
        }
    }

    /// Discard all state, including the committed transcript, without
    /// emitting a final for any in-progress segment.
    pub fn reset(&mut self) -> Result<(), EngineError> {
        #[cfg(not(feature = "nspeech"))]
        {
            Err(EngineError::Unsupported(
                "nspeech feature not enabled".into(),
            ))
        }
        #[cfg(feature = "nspeech")]
        {
            self.committed_text.clear();
            self.segment_index = 0;
            self.reset_stream_state()
        }
    }

    #[cfg(feature = "nspeech")]
    fn max_segment_samples(&self) -> usize {
        clamped_max_segment_ms(self.config.max_segment_ms) as usize * 16
    }

    #[cfg(feature = "nspeech")]
    fn pause_frames(&self) -> usize {
        (self.config.pause_duration_ms / 32.0) as usize
    }

    #[cfg(feature = "nspeech")]
    fn try_partial(&mut self) -> Result<Option<StreamEvent>, EngineError> {
        let text = self
            .model
            .stream_try_update(
                &mut self.moonshine_stream,
                &self.current_segment,
                &self.device,
            )
            .map_err(|e| EngineError::Inference(e.to_string()))?;
        let Some(text) = text else { return Ok(None) };
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return Ok(None);
        }
        // Segment-local text: drop words already committed via the
        // re-decoded overlap tail.
        let display = strip_overlap_prefix(&self.committed_text, trimmed);
        if display.is_empty() || display == self.last_partial_text {
            return Ok(None);
        }
        let stable_text = longest_common_prefix(&self.last_partial_text, &display).to_string();
        self.last_partial_text = display.clone();
        let start = self.current_segment_start.unwrap_or(0.0);
        Ok(Some(StreamEvent::Partial {
            text: display,
            stable_text,
            segment_index: self.segment_index,
            start_sec: start,
            end_sec: start + self.current_segment.len() as f64 / 16_000.0,
        }))
    }

    /// Finalize the current segment buffer, merge its text into the
    /// committed transcript, remember its tail for the next segment's
    /// overlap, and clear segment state. Returns the `Final` event
    /// when the segment produced new words.
    #[cfg(feature = "nspeech")]
    fn finalize_current_segment(&mut self) -> Result<Option<StreamEvent>, EngineError> {
        let min_samples = (self.config.min_speech_duration_ms * 16.0) as usize;
        let overlap_samples = self.config.overlap_ms * 16;
        let tail = tail_of(&self.current_segment, overlap_samples);
        let result = if self.current_segment.len() < min_samples {
            None
        } else {
            let start = self.current_segment_start.unwrap_or(0.0);
            let end = start + self.current_segment.len() as f64 / 16_000.0;
            let raw = self
                .model
                .stream_finalize(
                    &mut self.moonshine_stream,
                    &self.current_segment,
                    &self.device,
                )
                .map_err(|e| EngineError::Inference(e.to_string()))?;
            let trimmed = raw.trim();
            let new_text = if trimmed.is_empty() {
                String::new()
            } else {
                strip_overlap_prefix(&self.committed_text, trimmed)
            };
            if new_text.trim().is_empty() {
                None
            } else {
                self.committed_text = append_text(&self.committed_text, &new_text);
                Some(StreamEvent::Final {
                    text: new_text,
                    committed_text: self.committed_text.clone(),
                    segment_index: self.segment_index,
                    start_sec: start,
                    end_sec: end,
                })
            }
        };
        self.prev_tail = tail;
        self.current_segment.clear();
        self.current_segment_start = None;
        self.in_speech = false;
        self.silence_frames = 0;
        self.last_partial_text.clear();
        Ok(result)
    }

    #[cfg(feature = "nspeech")]
    fn reset_stream_state(&mut self) -> Result<(), EngineError> {
        self.current_segment.clear();
        self.current_segment_start = None;
        self.pre_buffer.clear();
        self.prev_tail.clear();
        self.in_speech = false;
        self.silence_frames = 0;
        self.last_partial_text.clear();
        self.audio_buf.clear();
        self.moonshine_stream.reset();
        self.vad_stream
            .reset()
            .map_err(|e| EngineError::Inference(e.to_string()))?;
        self.total_samples_processed = 0;
        Ok(())
    }
}

/// `endpoint_silence_ms` mapped to the nspeech pause duration,
/// clamped to the design range (400-3000 ms).
fn clamped_pause_ms(ms: u32) -> f32 {
    ms.clamp(400, 3_000) as f32
}

/// `max_segment_ms` mapped to this adapter's segment cap: `0` means
/// unset (the 55 s default); anything above 55 s clamps down, since
/// segments must stay below the upstream 60 s internal-split bound.
fn clamped_max_segment_ms(ms: u32) -> u32 {
    if ms == 0 {
        MAX_SEGMENT_MS
    } else {
        ms.min(MAX_SEGMENT_MS)
    }
}

fn sec_to_ms(sec: f64) -> u64 {
    (sec.max(0.0) * 1_000.0) as u64
}

/// Map one inherent-API event onto the core trait event: segment
/// index becomes the 1-based `segment`, seconds become ms. `text`
/// keeps this API's overlap-stripped segment-local wording.
fn map_trait_event(ev: StreamEvent) -> oris_core::StreamEvent {
    match ev {
        StreamEvent::Partial {
            text,
            segment_index,
            start_sec,
            end_sec,
            ..
        } => oris_core::StreamEvent::Partial {
            text,
            segment: segment_index,
            start_ms: sec_to_ms(start_sec),
            end_ms: sec_to_ms(end_sec),
        },
        StreamEvent::Final {
            text,
            segment_index,
            start_sec,
            end_sec,
            ..
        } => oris_core::StreamEvent::Final {
            text,
            segment: segment_index,
            start_ms: sec_to_ms(start_sec),
            end_ms: sec_to_ms(end_sec),
        },
    }
}

/// `oris_core::StreamingSttSession` adapter over [`StreamSession`]
/// (the inherent API behind `NspeechEngine::stream_session`). The
/// session owns an `Arc` clone of the model, so the boxed trait
/// object is `'static` despite `start_stt_stream` borrowing `&self`.
struct TraitSessionAdapter {
    inner: StreamSession,
    started: bool,
}

impl StreamingSttSession for TraitSessionAdapter {
    fn push(&mut self, samples: &[f32]) -> Result<Vec<oris_core::StreamEvent>, EngineError> {
        self.started = true;
        Ok(self
            .inner
            .push(samples)?
            .into_iter()
            .map(map_trait_event)
            .collect())
    }

    fn finish(&mut self) -> Result<Vec<oris_core::StreamEvent>, EngineError> {
        self.started = true;
        Ok(self
            .inner
            .finish()?
            .into_iter()
            .map(map_trait_event)
            .collect())
    }

    fn configure(&mut self, opts: &StreamSttOpts) {
        if !self.started {
            self.inner.config.pause_duration_ms = clamped_pause_ms(opts.endpoint_silence_ms);
            self.inner.config.max_segment_ms = clamped_max_segment_ms(opts.max_segment_ms);
        }
    }
}

/// Start a trait streaming session on `engine` (the
/// `Engine::start_stt_stream` implementation for nspeech).
pub(crate) fn start_stt_stream(
    engine: &NspeechEngine,
    opts: &StreamSttOpts,
) -> Result<Box<dyn StreamingSttSession>, EngineError> {
    crate::engine::check_language(opts.language.as_deref())?;
    let config = StreamConfig {
        pause_duration_ms: clamped_pause_ms(opts.endpoint_silence_ms),
        max_segment_ms: clamped_max_segment_ms(opts.max_segment_ms),
        ..StreamConfig::default()
    };
    let session = StreamSession::with_config(engine, config)?;
    Ok(Box::new(TraitSessionAdapter {
        inner: session,
        started: false,
    }))
}

#[cfg(feature = "nspeech")]
fn tail_of(samples: &[f32], n: usize) -> Vec<f32> {
    if n == 0 || samples.is_empty() {
        return Vec::new();
    }
    let start = samples.len().saturating_sub(n);
    samples[start..].to_vec()
}

/// Normalized words of `text` for comparison: lowercase, punctuation
/// stripped, whitespace-collapsed (empty tokens dropped).
pub fn normalized_words(text: &str) -> Vec<String> {
    word_spans(text)
        .into_iter()
        .map(|(_, norm)| norm)
        .filter(|w| !w.is_empty())
        .collect()
}

fn word_spans(text: &str) -> Vec<(usize, String)> {
    let mut spans = Vec::new();
    let mut start: Option<usize> = None;
    for (i, c) in text.char_indices() {
        if c.is_whitespace() {
            if let Some(s) = start.take() {
                spans.push((s, normalize_word(&text[s..i])));
            }
        } else if start.is_none() {
            start = Some(i);
        }
    }
    if let Some(s) = start {
        spans.push((s, normalize_word(&text[s..])));
    }
    spans
}

fn normalize_word(word: &str) -> String {
    word.trim_matches(|c: char| !c.is_alphanumeric())
        .to_ascii_lowercase()
}

/// Remove the longest prefix of `segment` whose normalized words
/// repeat the suffix of `committed` (the re-decoded overlap tail).
/// Falls back to the full trimmed segment when nothing aligns.
/// Returns an empty string when the segment is all overlap.
pub fn strip_overlap_prefix(committed: &str, segment: &str) -> String {
    let committed_words = normalized_words(committed);
    let seg_spans: Vec<(usize, String)> = word_spans(segment)
        .into_iter()
        .filter(|(_, n)| !n.is_empty())
        .collect();
    if committed_words.is_empty() || seg_spans.is_empty() {
        return segment.trim().to_string();
    }
    let max_k = committed_words.len().min(seg_spans.len());
    let mut best: Option<usize> = None;
    for k in 1..=max_k {
        let suffix = &committed_words[committed_words.len() - k..];
        let prefix: Vec<&str> = seg_spans[..k].iter().map(|(_, n)| n.as_str()).collect();
        if suffix.iter().map(|s| s.as_str()).collect::<Vec<_>>() == prefix {
            best = Some(k);
        }
    }
    match best {
        None => segment.trim().to_string(),
        Some(k) if k >= seg_spans.len() => String::new(),
        Some(k) => segment[seg_spans[k].0..].trim().to_string(),
    }
}

#[cfg(any(feature = "nspeech", test))]
fn append_text(committed: &str, new: &str) -> String {
    let new = new.trim();
    if committed.is_empty() {
        new.to_string()
    } else if new.is_empty() {
        committed.to_string()
    } else {
        format!("{committed} {new}")
    }
}

#[cfg(any(feature = "nspeech", test))]
fn longest_common_prefix<'a>(a: &'a str, b: &str) -> &'a str {
    let mut len = a.bytes().zip(b.bytes()).take_while(|(x, y)| x == y).count();
    while len > 0 && !a.is_char_boundary(len) {
        len -= 1;
    }
    &a[..len]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overlap_prefix_is_stripped() {
        assert_eq!(
            strip_overlap_prefix(
                "And so my fellow Americans, ask not.",
                "ask not what your country"
            ),
            "what your country"
        );
    }

    #[test]
    fn whole_segment_overlap_yields_empty() {
        assert_eq!(strip_overlap_prefix("hello world", "Hello, world!"), "");
    }

    #[test]
    fn no_alignment_keeps_segment() {
        assert_eq!(
            strip_overlap_prefix("hello world", "something else entirely"),
            "something else entirely"
        );
    }

    #[test]
    fn empty_committed_keeps_segment() {
        assert_eq!(
            strip_overlap_prefix("", "the first segment"),
            "the first segment"
        );
    }

    #[test]
    fn longest_alignment_wins() {
        // Both k=1 ("not") and k=2 ("ask not") align; keep the longest.
        assert_eq!(strip_overlap_prefix("ask not", "ask not what"), "what");
        assert_eq!(
            strip_overlap_prefix("you can do ask not", "not what"),
            "what"
        );
    }

    #[test]
    fn normalized_words_strip_punct_and_case() {
        assert_eq!(
            normalized_words("And SO, my fellow Americans!"),
            ["and", "so", "my", "fellow", "americans"]
        );
    }

    #[test]
    fn longest_common_prefix_cases() {
        assert_eq!(
            longest_common_prefix("hello world", "hello there"),
            "hello "
        );
        assert_eq!(longest_common_prefix("abc", "xyz"), "");
        assert_eq!(longest_common_prefix("same", "same"), "same");
    }

    #[test]
    fn trait_event_mapping_uses_segment_index_and_ms() {
        let partial = map_trait_event(StreamEvent::Partial {
            text: "ask not".into(),
            stable_text: "ask".into(),
            segment_index: 2,
            start_sec: 1.25,
            end_sec: 3.5,
        });
        assert_eq!(
            partial,
            oris_core::StreamEvent::Partial {
                text: "ask not".into(),
                segment: 2,
                start_ms: 1_250,
                end_ms: 3_500,
            }
        );
        let fin = map_trait_event(StreamEvent::Final {
            text: "what".into(),
            committed_text: "ask not what".into(),
            segment_index: 2,
            start_sec: 3.5,
            end_sec: 4.0,
        });
        assert_eq!(
            fin,
            oris_core::StreamEvent::Final {
                text: "what".into(),
                segment: 2,
                start_ms: 3_500,
                end_ms: 4_000,
            }
        );
    }

    #[test]
    fn pause_and_segment_clamps() {
        assert_eq!(clamped_pause_ms(0), 400.0);
        assert_eq!(clamped_pause_ms(1_200), 1_200.0);
        assert_eq!(clamped_pause_ms(99_999), 3_000.0);
        assert_eq!(clamped_max_segment_ms(0), 55_000);
        assert_eq!(clamped_max_segment_ms(10_000), 10_000);
        assert_eq!(clamped_max_segment_ms(999_999), 55_000);
        assert_eq!(StreamConfig::default().max_segment_ms, 55_000);
        // 55 s at 16 samples/ms is 880_000 samples; the ms/samples
        // conversions must agree (16 samples per ms, not per second).
        assert_eq!(MAX_SEGMENT_MS, 55_000);
        assert_eq!(MAX_SEGMENT_SAMPLES, 880_000);
        assert_eq!(MAX_SEGMENT_SAMPLES as u32, MAX_SEGMENT_MS * 16);
    }

    #[test]
    fn append_text_joins_once() {
        assert_eq!(append_text("hello", "world"), "hello world");
        assert_eq!(append_text("", "world"), "world");
        assert_eq!(append_text("hello", ""), "hello");
    }
}
