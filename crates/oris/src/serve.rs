//! HTTP server (`oris serve`): axum router over a shared [`Engine`].
//!
//! All engine calls run on `tokio::task::spawn_blocking` (engines are
//! blocking), as do WAV decode/encode and the startup engine load.
//! The STT route enforces the 16 kHz mono WAV contract here, in the
//! HTTP layer, and rejects anything else with 400 naming the actual
//! rate/channels.

use std::io::{Cursor, Write};
use std::net::IpAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::RwLock;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use axum::{
    Json, Router,
    body::{Body, Bytes},
    extract::{
        DefaultBodyLimit, Multipart, Path, Request, State, WebSocketUpgrade,
        rejection::JsonRejection,
        ws::{CloseFrame, Message, WebSocket},
    },
    http::{HeaderMap, HeaderName, HeaderValue, StatusCode, Uri, header},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use clap::{Args, ValueEnum};
use futures_util::{SinkExt, StreamExt};
use oris_core::{
    Audio16kMono, Engine, EngineError, EngineInfo, SegmentTiming, StreamEvent, StreamSttOpts,
    StreamingSttSession, SynthAudio, SynthOpts, TranscribeOpts, Transcript, VoiceInfo, models,
    split_sentences,
    subtitles::{cues_from_segments, cues_from_words, format_srt, format_vtt},
};
use serde::Deserialize;
use serde_json::{Value, json};

/// sherpa-onnx version reported by `GET /v1/capabilities`. Keep in sync
/// with the `sherpa-onnx = "=2.0.4"` dependency in
/// `crates/oris-sherpa/Cargo.toml`.
const SHERPA_ONNX_VERSION: &str = "2.0.4";

/// Hard request-body cap for every route (413 beyond this).
const MAX_BODY_BYTES: usize = 50 * 1024 * 1024;

/// Maximum `input` characters accepted by the speech route.
const MAX_SPEECH_CHARS: usize = 4096;

/// Concurrent engine calls allowed before requests get 429.
const ENGINE_PERMITS: usize = 8;

/// `response_format` values the transcriptions route accepts.
const STT_RESPONSE_FORMATS: [&str; 5] = ["json", "verbose_json", "text", "srt", "vtt"];

/// `response_format` values the speech route accepts (`stream: true`
/// additionally requires `pcm`).
const TTS_RESPONSE_FORMATS: [&str; 2] = ["wav", "pcm"];

/// Inclusive `speed` range the speech route accepts.
const SPEED_MIN: f32 = 0.25;
const SPEED_MAX: f32 = 4.0;

/// Audio duration cap (seconds) for the nspeech engine, whose batch
/// transcribe path is only proven up to 60 s.
const NSPEECH_MAX_AUDIO_SECS: u64 = 60;

/// Default concurrent streaming-STT WebSocket sessions (each pins one
/// blocking thread; `--max-stream-sessions` overrides).
const DEFAULT_MAX_STREAM_SESSIONS: usize = 4;
/// Default maximum streaming session duration in seconds
/// (`--stream-max-seconds` overrides). On expiry the session flushes
/// and closes normally rather than erroring mid-utterance.
const DEFAULT_STREAM_MAX_SECONDS: u64 = 600;

/// WebSocket transport caps for the streaming route: a single audio
/// frame at the recommended 100 ms is 3.2 KiB, so these leave ample
/// headroom while bounding one message/frame.
const STREAM_WS_MAX_MESSAGE_BYTES: usize = 256 * 1024;
const STREAM_WS_MAX_FRAME_BYTES: usize = 64 * 1024;
/// Inbound audio frames buffered between the socket task and the
/// session thread (about 6.4 s of audio at 100 ms frames).
const STREAM_INBOUND_CAPACITY: usize = 64;
/// Outbound events buffered between the session thread and the
/// socket task.
const STREAM_OUTBOUND_CAPACITY: usize = 32;

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum EngineArg {
    Sherpa,
    Nspeech,
}

/// `oris serve` flags. Every field is optional at parse time; the
/// effective value comes from [`resolve_serve_config`] with
/// precedence CLI flag > environment variable > `oris.yaml` config
/// file > built-in default. The models directory follows the same
/// order via the global `--models-dir` on `Cli`.
#[derive(Debug, Args)]
pub struct ServeArgs {
    /// Path to an `oris.yaml` config file (env ORIS_CONFIG; otherwise
    /// ./oris.yaml, then $XDG_CONFIG_HOME/oris/oris.yaml, then
    /// ~/.config/oris/oris.yaml are searched).
    #[arg(long, value_name = "PATH")]
    pub config: Option<PathBuf>,
    /// Inference backend.
    #[cfg_attr(feature = "nspeech", arg(long, value_enum))]
    #[cfg_attr(
        not(feature = "nspeech"),
        arg(
            long,
            value_enum,
            help = "Inference backend. (nspeech requires a build with --features nspeech)"
        )
    )]
    pub engine: Option<EngineArg>,
    /// Address to bind. Loopback by default; non-loopback warns (no auth).
    #[arg(long)]
    pub host: Option<String>,
    /// TCP port to listen on (1-65535).
    #[arg(long, value_parser = clap::value_parser!(u16).range(1..=65535))]
    pub port: Option<u16>,
    /// Engine thread count (positive). Clamped with a warning to the
    /// usable CPU count: engine threads (sherpa `num_threads` / the
    /// rayon pool) run alongside tokio's worker pool (one worker per
    /// CPU by default, running HTTP/IO) and `spawn_blocking` tasks, so
    /// oversubscription starves serving. Leaving a core free helps --
    /// on the 6-core benchmark host, 4 threads was the sweet spot.
    #[arg(long)]
    pub threads: Option<u32>,
    /// Default TTS voice when a speech request omits `voice`.
    #[arg(long)]
    pub voice: Option<String>,
    /// Auto-download missing models on startup (env ORIS_AUTO).
    /// Bare `--auto` means true; `--auto=false` forces it off.
    #[arg(long, value_name = "BOOL", num_args = 0..=1, default_missing_value = "true")]
    pub auto: Option<bool>,
    /// Registry model name to load (default: engine default); run oris models list
    #[arg(long)]
    pub stt_model: Option<String>,
    /// Registry model name to load (default: engine default); run oris models list
    #[arg(long)]
    pub tts_model: Option<String>,
    /// Maximum concurrent streaming STT WebSocket sessions.
    #[arg(long, default_value_t = DEFAULT_MAX_STREAM_SESSIONS)]
    pub max_stream_sessions: usize,
    /// Maximum streaming STT session duration in seconds; on expiry
    /// the session flushes and closes normally.
    #[arg(long, default_value_t = DEFAULT_STREAM_MAX_SECONDS)]
    pub stream_max_seconds: u64,
    /// Never access the network; model downloads are disabled.
    #[arg(long)]
    pub offline: bool,
    /// Warm up the engine at startup with one tiny synthesis and one
    /// 1 s noise transcription, so the first real request does not pay
    /// lazy-init latency. Off by default; readiness is reported only
    /// after a requested warmup completes.
    #[arg(long)]
    pub warmup: bool,
}

/// Shared state for every handler.
#[derive(Clone)]
pub struct AppState {
    pub engine: Arc<dyn Engine>,
    pub engine_name: String,
    pub ready: Arc<AtomicBool>,
    /// Voice used when a speech request omits `voice` (then the engine's
    /// first voice, then the empty string which the engine rejects).
    pub default_voice: Option<String>,
    /// Bounds concurrent engine calls; handlers `try_acquire_owned`
    /// before `spawn_blocking` and answer 429 when exhausted.
    pub semaphore: Arc<tokio::sync::Semaphore>,
    /// Maximum transcription audio duration in seconds, when the
    /// engine has a proven batch limit (nspeech: 60 s).
    pub max_audio_secs: Option<u64>,
    /// Models directory, for `downloaded` flags on model listings.
    pub models_dir: PathBuf,
    /// Bounds concurrent streaming STT sessions; acquired before the
    /// WebSocket upgrade, held for the session's lifetime.
    pub stream_sessions: Arc<tokio::sync::Semaphore>,
    /// Concurrent-session limit named in the 503 when exhausted.
    pub max_stream_sessions: usize,
    /// Maximum streaming session duration in seconds.
    pub stream_max_seconds: u64,
    /// Monotonic counter for session ids (`s1`, `s2`, ...).
    pub stream_session_counter: Arc<AtomicU64>,
    /// Counters served by `GET /v1/stats`; shared across clones.
    pub stats: Arc<Stats>,
}

impl AppState {
    pub fn new(engine: Arc<dyn Engine>, ready: Arc<AtomicBool>) -> Self {
        let engine_name = engine.name().to_string();
        let max_audio_secs = if engine_name == "nspeech" {
            Some(NSPEECH_MAX_AUDIO_SECS)
        } else {
            None
        };
        Self {
            engine,
            engine_name,
            ready,
            default_voice: None,
            semaphore: Arc::new(tokio::sync::Semaphore::new(ENGINE_PERMITS)),
            max_audio_secs,
            models_dir: PathBuf::from("./models"),
            stream_sessions: Arc::new(tokio::sync::Semaphore::new(DEFAULT_MAX_STREAM_SESSIONS)),
            max_stream_sessions: DEFAULT_MAX_STREAM_SESSIONS,
            stream_max_seconds: DEFAULT_STREAM_MAX_SECONDS,
            stream_session_counter: Arc::new(AtomicU64::new(0)),
            stats: Arc::new(Stats::new()),
        }
    }
}

/// Counters served by `GET /v1/stats`.
///
/// Counting rules: `requests` counts attempted HTTP inference
/// requests (OpenAI and raw transcribe/synthesize, including
/// failures) plus successful WebSocket upgrades. `transcriptions`
/// counts successful HTTP transcriptions (including the SSE
/// routes at the point their transcript/session is accepted) and
/// each non-empty WebSocket final segment. `syntheses` counts
/// successful HTTP syntheses. Client errors are 4xx responses
/// (including 413 and 429) from those handlers; server errors are
/// 5xx. Latency samples are taken only for HTTP transcribe/
/// synthesize successes (`engine_ms` when the engine reports one,
/// otherwise the wall time around the engine call); WebSocket
/// finals and streaming-SSE session starts carry no sample.
/// Reading stats never counts itself.
#[derive(Debug)]
pub struct Stats {
    started: Instant,
    requests: AtomicU64,
    transcriptions: AtomicU64,
    syntheses: AtomicU64,
    client_errors: AtomicU64,
    server_errors: AtomicU64,
    transcribe_latency_ms_sum: AtomicU64,
    transcribe_latency_count: AtomicU64,
    synthesize_latency_ms_sum: AtomicU64,
    synthesize_latency_count: AtomicU64,
    ws_active: AtomicI64,
    ws_total: AtomicU64,
}

impl Stats {
    fn new() -> Self {
        Self {
            started: Instant::now(),
            requests: AtomicU64::new(0),
            transcriptions: AtomicU64::new(0),
            syntheses: AtomicU64::new(0),
            client_errors: AtomicU64::new(0),
            server_errors: AtomicU64::new(0),
            transcribe_latency_ms_sum: AtomicU64::new(0),
            transcribe_latency_count: AtomicU64::new(0),
            synthesize_latency_ms_sum: AtomicU64::new(0),
            synthesize_latency_count: AtomicU64::new(0),
            ws_active: AtomicI64::new(0),
            ws_total: AtomicU64::new(0),
        }
    }

    fn inc_requests(&self) {
        self.requests.fetch_add(1, Ordering::Relaxed);
    }

    fn record_transcription(&self, latency_ms: Option<u64>) {
        self.transcriptions.fetch_add(1, Ordering::Relaxed);
        if let Some(latency_ms) = latency_ms {
            self.transcribe_latency_ms_sum
                .fetch_add(latency_ms, Ordering::Relaxed);
            self.transcribe_latency_count
                .fetch_add(1, Ordering::Relaxed);
        }
    }

    fn record_synthesis(&self, latency_ms: u64) {
        self.syntheses.fetch_add(1, Ordering::Relaxed);
        self.synthesize_latency_ms_sum
            .fetch_add(latency_ms, Ordering::Relaxed);
        self.synthesize_latency_count
            .fetch_add(1, Ordering::Relaxed);
    }

    fn record_error(&self, status: StatusCode) {
        if status.is_client_error() {
            self.client_errors.fetch_add(1, Ordering::Relaxed);
        } else if status.is_server_error() {
            self.server_errors.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn ws_upgrade(&self) {
        self.requests.fetch_add(1, Ordering::Relaxed);
        self.ws_total.fetch_add(1, Ordering::Relaxed);
        self.ws_active.fetch_add(1, Ordering::Relaxed);
    }

    fn ws_close(&self) {
        self.ws_active.fetch_sub(1, Ordering::Relaxed);
    }

    fn snapshot(
        &self,
        inference_slots: usize,
        inference_slots_free: usize,
        stream_sessions_active: usize,
    ) -> Value {
        fn avg_ms(sum: u64, count: u64) -> f64 {
            if count == 0 {
                0.0
            } else {
                sum as f64 / count as f64
            }
        }
        json!({
            "requests": self.requests.load(Ordering::Relaxed),
            "transcriptions": self.transcriptions.load(Ordering::Relaxed),
            "syntheses": self.syntheses.load(Ordering::Relaxed),
            "uptime_secs": self.started.elapsed().as_secs(),
            "client_errors": self.client_errors.load(Ordering::Relaxed),
            "server_errors": self.server_errors.load(Ordering::Relaxed),
            "latency": {
                "transcribe": {
                    "count": self.transcribe_latency_count.load(Ordering::Relaxed),
                    "avg_ms": avg_ms(
                        self.transcribe_latency_ms_sum.load(Ordering::Relaxed),
                        self.transcribe_latency_count.load(Ordering::Relaxed),
                    ),
                },
                "synthesize": {
                    "count": self.synthesize_latency_count.load(Ordering::Relaxed),
                    "avg_ms": avg_ms(
                        self.synthesize_latency_ms_sum.load(Ordering::Relaxed),
                        self.synthesize_latency_count.load(Ordering::Relaxed),
                    ),
                },
            },
            "ws_active": self.ws_active.load(Ordering::Relaxed),
            "ws_total": self.ws_total.load(Ordering::Relaxed),
            "inference_slots": inference_slots,
            "inference_slots_free": inference_slots_free,
            "stream_sessions_active": stream_sessions_active,
        })
    }
}

fn elapsed_ms(started: Instant) -> u64 {
    u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX)
}

/// Engine cell that starts empty and is filled once the startup load
/// finishes. `run` binds and serves with this slot before loading so
/// `/health` answers and `/health/ready` reports 503 during load,
/// instead of the port refusing connections until the engine is up.
/// Calls that arrive before the fill get an honest `Unsupported`
/// naming the still-loading state; the ready flag gates the rest.
struct EngineSlot {
    name: &'static str,
    inner: RwLock<Option<Arc<dyn Engine>>>,
}

impl EngineSlot {
    fn new(engine: EngineArg) -> Self {
        Self {
            name: match engine {
                EngineArg::Sherpa => "sherpa",
                EngineArg::Nspeech => "nspeech",
            },
            inner: RwLock::new(None),
        }
    }

    fn set(&self, engine: Arc<dyn Engine>) {
        *self.inner.write().unwrap_or_else(|e| e.into_inner()) = Some(engine);
    }

    fn get(&self) -> Option<Arc<dyn Engine>> {
        self.inner.read().unwrap_or_else(|e| e.into_inner()).clone()
    }

    fn still_loading(direction: &str) -> EngineError {
        EngineError::Unsupported(format!(
            "engine is still loading: {direction} is unavailable until \
             /health/ready reports ready; try again shortly"
        ))
    }
}

impl Engine for EngineSlot {
    fn name(&self) -> &str {
        self.name
    }

    fn info(&self) -> EngineInfo {
        self.get().map_or_else(
            || EngineInfo {
                stt_sample_rate: 0,
                tts_sample_rate: None,
                streaming_stt: false,
                stt_available: false,
                tts_available: false,
            },
            |engine| engine.info(),
        )
    }

    fn voices(&self) -> Vec<VoiceInfo> {
        self.get().map_or_else(Vec::new, |engine| engine.voices())
    }

    fn transcribe(
        &self,
        audio: &Audio16kMono,
        opts: &TranscribeOpts,
    ) -> Result<Transcript, EngineError> {
        match self.get() {
            Some(engine) => engine.transcribe(audio, opts),
            None => Err(Self::still_loading("STT")),
        }
    }

    fn synthesize(
        &self,
        text: &str,
        voice: &str,
        opts: &SynthOpts,
    ) -> Result<SynthAudio, EngineError> {
        match self.get() {
            Some(engine) => engine.synthesize(text, voice, opts),
            None => Err(Self::still_loading("TTS")),
        }
    }

    fn start_stt_stream(
        &self,
        opts: &StreamSttOpts,
    ) -> Result<Box<dyn StreamingSttSession>, EngineError> {
        match self.get() {
            Some(engine) => engine.start_stt_stream(opts),
            None => Err(Self::still_loading("streaming STT")),
        }
    }
}

/// Error body: `{"error": {"message", "type", "code", "param"}}` with
/// the status mapped from the engine error kind. 5xx engine/internal
/// failures answer with a generic message; the underlying detail is
/// logged to stderr only.
#[derive(Debug)]
struct ApiError {
    status: StatusCode,
    message: String,
    code: &'static str,
}

impl ApiError {
    fn with_code(status: StatusCode, code: &'static str, message: impl Into<String>) -> Self {
        Self {
            status,
            message: message.into(),
            code,
        }
    }

    fn bad_request(message: impl Into<String>) -> Self {
        Self::with_code(StatusCode::BAD_REQUEST, "invalid_request", message)
    }

    fn invalid_audio(message: impl Into<String>) -> Self {
        Self::with_code(StatusCode::BAD_REQUEST, "invalid_audio", message)
    }

    fn internal(detail: impl Into<String>) -> Self {
        let detail = detail.into();
        eprintln!("engine error: {detail}");
        Self::with_code(
            StatusCode::INTERNAL_SERVER_ERROR,
            "engine_error",
            "engine error",
        )
    }

    fn payload_too_large(message: impl Into<String>) -> Self {
        Self::with_code(StatusCode::PAYLOAD_TOO_LARGE, "payload_too_large", message)
    }

    fn error_type(&self) -> &'static str {
        if self.status == StatusCode::TOO_MANY_REQUESTS || self.status.is_server_error() {
            "server_error"
        } else {
            "invalid_request_error"
        }
    }
}

/// Map a multipart parse/read error to its HTTP status: body-limit
/// failures are 413, everything else is a malformed 400.
fn multipart_error(err: axum::extract::multipart::MultipartError) -> ApiError {
    if err.status() == StatusCode::PAYLOAD_TOO_LARGE {
        ApiError::payload_too_large(err.body_text())
    } else {
        ApiError::bad_request(err.body_text())
    }
}

impl From<EngineError> for ApiError {
    fn from(err: EngineError) -> Self {
        let message = err.to_string();
        match err {
            EngineError::UnknownVoice(_) => {
                Self::with_code(StatusCode::NOT_FOUND, "unknown_voice", message)
            }
            EngineError::InvalidAudio(_) => {
                Self::with_code(StatusCode::BAD_REQUEST, "invalid_audio", message)
            }
            EngineError::Unsupported(_) => {
                Self::with_code(StatusCode::NOT_IMPLEMENTED, "unsupported_engine", message)
            }
            EngineError::Model(_) | EngineError::Inference(_) => ApiError::internal(message),
        }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (
            self.status,
            Json(json!({
                "error": {
                    "message": self.message,
                    "type": self.error_type(),
                    "code": self.code,
                    "param": Value::Null,
                }
            })),
        )
            .into_response()
    }
}

/// Canonical voices only: OpenAI-style aliases (`alloy`, `echo`, …)
/// are resolved by each engine at synthesis time and deliberately
/// not listed here, so the list matches voices the engine reports.
fn voices_json(state: &AppState) -> Value {
    Value::Array(
        state
            .engine
            .voices()
            .iter()
            .map(|v| json!({ "id": v.id, "name": v.name }))
            .collect(),
    )
}

async fn health() -> Json<Value> {
    Json(json!({ "status": "ok" }))
}

async fn get_stats(State(state): State<AppState>) -> Json<Value> {
    let inference_slots_free = state.semaphore.available_permits();
    let stream_sessions_active = state
        .max_stream_sessions
        .saturating_sub(state.stream_sessions.available_permits());
    Json(
        state
            .stats
            .snapshot(ENGINE_PERMITS, inference_slots_free, stream_sessions_active),
    )
}

fn resolve_voice(state: &AppState, voice: Option<&str>) -> String {
    voice
        .map(str::to_string)
        .or_else(|| state.default_voice.clone())
        .or_else(|| state.engine.voices().first().map(|v| v.id.clone()))
        .unwrap_or_default()
}

async fn ready(State(state): State<AppState>) -> impl IntoResponse {
    if state.ready.load(Ordering::SeqCst) {
        (StatusCode::OK, Json(json!({ "status": "ready" })))
    } else {
        (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({ "status": "not_ready" })),
        )
    }
}

fn model_json(m: &models::ModelInfo, models_dir: &std::path::Path) -> Value {
    json!({
        "id": m.name,
        "object": "model",
        "created": 0,
        "owned_by": "oris",
        "name": m.name,
        "kind": m.kind.as_str(),
        "bytes": m.bytes,
        "url": m.url,
        "downloaded": m.is_downloaded(models_dir),
    })
}

async fn list_models(State(state): State<AppState>) -> Json<Value> {
    Json(json!({
        "object": "list",
        "data": models::REGISTRY
            .iter()
            .map(|m| model_json(m, &state.models_dir))
            .collect::<Vec<_>>(),
        "models": models::REGISTRY
            .iter()
            .map(|m| json!({
                "name": m.name,
                "kind": m.kind.as_str(),
                "bytes": m.bytes,
                "url": m.url,
            }))
            .collect::<Vec<_>>(),
    }))
}

async fn get_model(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> Result<Json<Value>, ApiError> {
    match models::find(&id) {
        Some(m) => Ok(Json(model_json(m, &state.models_dir))),
        None => Err(ApiError::with_code(
            StatusCode::NOT_FOUND,
            "unknown_model",
            format!("unknown model `{id}`"),
        )),
    }
}

async fn not_found() -> ApiError {
    ApiError::with_code(StatusCode::NOT_FOUND, "not_found", "not found")
}

/// Engine a registry entry belongs to, from its `sherpa-`/`nspeech-`
/// name prefix. Registry names are pinned in `oris-core::models`, so
/// every entry resolves; `None` only guards a future unprefixed entry.
fn model_engine(name: &str) -> Option<&'static str> {
    if name.starts_with("sherpa-") {
        Some("sherpa")
    } else if name.starts_with("nspeech-") {
        Some("nspeech")
    } else {
        None
    }
}

/// OpenAI-style capability (`audio.stt`/`audio.tts`) a model kind
/// serves, mirroring the manifest shape clients expect. Auxiliary
/// kinds (VAD, lexicon) serve no audio endpoint directly.
fn capability_of_kind(kind: models::ModelKind) -> Option<&'static str> {
    match kind {
        models::ModelKind::Stt => Some("audio.stt"),
        models::ModelKind::Tts => Some("audio.tts"),
        models::ModelKind::Vad | models::ModelKind::Lexicon => None,
    }
}

/// True for registry STT entries usable by the streaming route: the
/// sherpa Zipformer models (either registered revision loads) and
/// nspeech Moonshine, whose model is streaming-capable upstream.
fn is_streaming_model(m: &models::ModelInfo) -> bool {
    m.kind == models::ModelKind::Stt
        && (m.name.contains("streaming") || m.name == "nspeech-moonshine")
}

/// One registry entry as a capabilities-manifest model: identity,
/// owning engine, kind/capability, size, and whether it is installed.
fn capability_model_json(m: &models::ModelInfo, models_dir: &std::path::Path) -> Value {
    json!({
        "id": m.name,
        "name": m.name,
        "engine": model_engine(m.name),
        "kind": m.kind.as_str(),
        "capability": capability_of_kind(m.kind),
        "bytes": m.bytes,
        "url": m.url,
        "downloaded": m.is_downloaded(models_dir),
        "streaming": is_streaming_model(m),
    })
}

async fn capabilities(State(state): State<AppState>) -> Json<Value> {
    let info = state.engine.info();
    let manifest_models: Vec<Value> = models::REGISTRY
        .iter()
        .map(|m| capability_model_json(m, &state.models_dir))
        .collect();
    let mut by_capability = serde_json::Map::new();
    let mut by_engine = serde_json::Map::new();
    fn push_group(map: &mut serde_json::Map<String, Value>, key: &str, name: &str) {
        map.entry(key.to_string())
            .or_insert_with(|| json!([]))
            .as_array_mut()
            .unwrap()
            .push(json!(name));
    }
    for m in models::REGISTRY {
        if let Some(cap) = capability_of_kind(m.kind) {
            push_group(&mut by_capability, cap, m.name);
        }
        if let Some(engine) = model_engine(m.name) {
            push_group(&mut by_engine, engine, m.name);
        }
    }
    let streaming_models: Vec<Value> = models::REGISTRY
        .iter()
        .filter(|m| {
            is_streaming_model(m) && model_engine(m.name) == Some(state.engine_name.as_str())
        })
        .map(|m| {
            json!({
                "id": m.name,
                "name": m.name,
                "downloaded": m.is_downloaded(&state.models_dir),
            })
        })
        .collect();
    // Advertise only the directions this instance actually loaded:
    // a partial install (STT-only or TTS-only) must not claim the
    // missing direction.
    let mut capability_list = Vec::new();
    if info.stt_available {
        capability_list.push("audio.stt");
    }
    if info.tts_available {
        capability_list.push("audio.tts");
    }
    Json(json!({
        "service": "oris",
        "description": "OpenAI-compatible speech server (STT and TTS) \
                        running entirely on CPU. Point any OpenAI client \
                        at this base URL.",
        "openai_compatible": true,
        "engine": state.engine_name,
        "sherpa_onnx": SHERPA_ONNX_VERSION,
        "capabilities": capability_list,
        "info": {
            "stt_sample_rate": info.stt_sample_rate,
            "tts_sample_rate": info.tts_sample_rate,
            "streaming_stt": info.streaming_stt,
            "stt_available": info.stt_available,
            "tts_available": info.tts_available,
        },
        "models": manifest_models,
        "models_by_capability": by_capability,
        "models_by_engine": by_engine,
        "formats": {
            "stt": {
                "request_content_types": ["multipart/form-data"],
                "audio_formats": ["wav"],
                "audio": {
                    "sample_rate": info.stt_sample_rate,
                    "channels": 1,
                    "bits_per_sample": 16,
                },
                "response_formats": STT_RESPONSE_FORMATS,
            },
            "tts": {
                "request_content_types": ["application/json"],
                "response_formats": TTS_RESPONSE_FORMATS,
                "stream_response_format": "pcm",
                "sample_rate": info.tts_sample_rate,
            },
        },
        "limits": {
            "max_body_bytes": MAX_BODY_BYTES,
            "max_speech_input_chars": MAX_SPEECH_CHARS,
            "speed_min": SPEED_MIN,
            "speed_max": SPEED_MAX,
            "max_audio_secs": state.max_audio_secs,
            "concurrent_engine_permits": ENGINE_PERMITS,
            "max_stream_sessions": state.max_stream_sessions,
            "stream_max_seconds": state.stream_max_seconds,
        },
        "voices": voices_json(&state),
        "streaming": {
            "stt_ws": "/v1/audio/transcriptions/stream",
            "stt_ws_available": info.streaming_stt,
            "stt_available": info.stt_available,
            "pcm_frame_ms": [20, 100],
            "stt_sse": "POST /v1/audio/transcriptions with multipart stream=true",
            "stt_sse_events": [
                "transcript.text.delta",
                "transcript.text.done",
                "error",
            ],
            "tts_available": info.tts_available,
            "tts_stream_format": "pcm",
            "models": streaming_models,
            "max_sessions": state.max_stream_sessions,
            "max_seconds": state.stream_max_seconds,
        },
        "endpoints": [
            "GET /health",
            "GET /healthz",
            "GET /health/ready",
            "GET /v1/models",
            "GET /v1/models/{id}",
            "GET /v1/capabilities",
            "GET /v1/audio/voices",
            "POST /v1/audio/transcriptions",
            "GET /v1/audio/transcriptions/stream",
            "POST /v1/audio/speech",
            "GET /v1/stats",
            "POST /v1/transcribe",
            "POST /v1/synthesize",
        ],
    }))
}

async fn list_voices(State(state): State<AppState>) -> Json<Value> {
    Json(json!({ "voices": voices_json(&state) }))
}

/// Embedded demo page served at `GET /`: a single self-contained
/// HTML document (no external assets, no server-side state) driving
/// the batch transcription, speech, and WebSocket streaming-STT
/// routes of this same server.
const DEMO_HTML: &str = r##"<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Oris</title>
<style>
body{font-family:system-ui,sans-serif;margin:2rem auto;max-width:44rem;padding:0 1rem}
section{border:1px solid #ccc;border-radius:.5rem;margin:1rem 0;padding:1rem}
pre{white-space:pre-wrap;word-break:break-word;background:#f6f6f6;padding:.5rem;min-height:1.5rem}
</style>
</head>
<body>
<h1>Oris</h1>

<section>
<h2>Transcribe</h2>
<input type="file" id="transcribe-file" accept="audio/*,.wav">
<button id="transcribe-btn">Transcribe</button>
<pre id="transcribe-result"></pre>
</section>

<section>
<h2>Synthesize</h2>
<textarea id="synth-text" rows="3" cols="50" placeholder="Text to speak"></textarea><br>
<label>Voice <select id="synth-voice"></select></label>
<button id="synth-btn">Speak</button><br>
<audio id="synth-audio" controls></audio>
</section>

<section>
<h2>Stream transcription (WebSocket)</h2>
<input type="file" id="stream-file" accept="audio/*,.wav">
<button id="stream-btn">Stream</button>
<pre id="stream-log"></pre>
</section>

<script>
"use strict";
const $ = id => document.getElementById(id);
const show = (id, text) => { $(id).textContent = text; };

$("transcribe-btn").onclick = async () => {
  const file = $("transcribe-file").files[0];
  if (!file) { show("transcribe-result", "pick a file first"); return; }
  const form = new FormData();
  form.append("file", file);
  show("transcribe-result", "transcribing...");
  try {
    const res = await fetch("/v1/audio/transcriptions", { method: "POST", body: form });
    show("transcribe-result", await res.text());
  } catch (e) { show("transcribe-result", String(e)); }
};

fetch("/v1/audio/voices").then(r => r.json()).then(data => {
  for (const v of data.voices || []) {
    const opt = document.createElement("option");
    opt.value = v.id; opt.textContent = v.name || v.id;
    $("synth-voice").appendChild(opt);
  }
}).catch(e => console.error(e));

$("synth-btn").onclick = async () => {
  const res = await fetch("/v1/audio/speech", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      input: $("synth-text").value,
      voice: $("synth-voice").value || undefined,
      response_format: "wav"
    })
  });
  if (!res.ok) { alert(await res.text()); return; }
  $("synth-audio").src = URL.createObjectURL(await res.blob());
};

$("stream-btn").onclick = async () => {
  const file = $("stream-file").files[0];
  const log = $("stream-log");
  if (!file) { log.textContent = "pick a file first"; return; }
  log.textContent = "";
  const decoded = await new AudioContext().decodeAudioData(await file.arrayBuffer());
  const offline = new OfflineAudioContext(1, Math.ceil(decoded.duration * 16000), 16000);
  const source = offline.createBufferSource();
  source.buffer = decoded;
  source.connect(offline.destination);
  source.start();
  const pcm = (await offline.startRendering()).getChannelData(0);
  const ws = new WebSocket(
    (location.protocol === "https:" ? "wss://" : "ws://") + location.host +
    "/v1/audio/transcriptions/stream");
  ws.binaryType = "arraybuffer";
  ws.onmessage = ev => { log.textContent += ev.data + "\n"; };
  ws.onerror = ev => { log.textContent += "error\n"; };
  ws.onopen = () => {
    for (let i = 0; i < pcm.length; i += 1600) {
      const chunk = pcm.subarray(i, i + 1600);
      const bytes = new Int16Array(chunk.length);
      for (let j = 0; j < chunk.length; j++)
        bytes[j] = Math.max(-32768, Math.min(32767, Math.round(chunk[j] * 32767)));
      ws.send(bytes.buffer);
    }
    ws.close();
  };
};
</script>
</body>
</html>
"##;

/// `connect-src` source for the demo page: the request host[:port]
/// (the `Host` header, or the request URI authority) when present
/// and made only of guard-safe characters, so the echoed value can
/// never break out of the CSP header; otherwise just `'self'`.
fn demo_connect_src(authority: Option<&str>) -> String {
    match authority {
        Some(a)
            if !a.is_empty()
                && a.len() <= 255
                && a.bytes().all(|b| {
                    b.is_ascii_alphanumeric()
                        || matches!(b, b'-' | b'.' | b'_' | b':' | b'[' | b']')
                }) =>
        {
            format!("'self' ws://{a}")
        }
        _ => "'self'".to_string(),
    }
}

/// `GET /`: the embedded demo page (see [`DEMO_HTML`]). Inline
/// script/style are allowed by the page's own CSP; everything else
/// is same-origin, and there is no cross-origin framing.
async fn demo_page(uri: Uri, headers: HeaderMap) -> Response {
    // Origin-form requests carry no URI authority; the Host header
    // is the authority then. Absolute-form (proxies, tests) use it.
    let host = headers
        .get(header::HOST)
        .and_then(|v| v.to_str().ok())
        .or_else(|| uri.authority().map(|a| a.as_str()));
    let csp = format!(
        "default-src 'self'; script-src 'unsafe-inline'; \
         style-src 'unsafe-inline'; connect-src {}; frame-ancestors 'none'",
        demo_connect_src(host)
    );
    (
        [
            (header::CONTENT_TYPE, "text/html; charset=utf-8"),
            (header::CONTENT_SECURITY_POLICY, csp.as_str()),
            (header::X_CONTENT_TYPE_OPTIONS, "nosniff"),
            (header::CACHE_CONTROL, "no-store"),
        ],
        DEMO_HTML,
    )
        .into_response()
}

/// Decode a 16 kHz mono 16-bit WAV into the STT input contract.
fn decode_wav(bytes: &[u8]) -> Result<Audio16kMono, ApiError> {
    let mut reader = hound::WavReader::new(Cursor::new(bytes))
        .map_err(|e| ApiError::invalid_audio(format!("invalid WAV: {e}")))?;
    let spec = reader.spec();
    if spec.sample_rate != 16_000 || spec.channels != 1 {
        return Err(ApiError::invalid_audio(format!(
            "expected 16000 Hz mono WAV, got {} Hz, {} channel(s)",
            spec.sample_rate, spec.channels
        )));
    }
    if spec.sample_format != hound::SampleFormat::Int || spec.bits_per_sample != 16 {
        return Err(ApiError::invalid_audio(format!(
            "expected 16-bit integer WAV samples, got {:?} {}-bit",
            spec.sample_format, spec.bits_per_sample
        )));
    }
    let samples: Vec<f32> = reader
        .samples::<i16>()
        .map(|s| s.map(|v| f32::from(v) / 32_768.0))
        .collect::<Result<_, _>>()
        .map_err(|e| ApiError::invalid_audio(format!("invalid WAV samples: {e}")))?;
    if samples.is_empty() {
        return Err(ApiError::invalid_audio("invalid WAV: no audio samples"));
    }
    if samples.len() < 1600 {
        return Err(ApiError::invalid_audio("invalid WAV: audio too short"));
    }
    Ok(Audio16kMono { samples })
}

/// Decode any WAV in the raw-route contract (4 kHz-384 kHz, any
/// channel count, 8/16/24/32-bit int or 32-bit float) into 16 kHz
/// mono f32: downmix by averaging channels, then linear-resample.
/// The OpenAI route keeps the strict [`decode_wav`] guard; this is
/// the raw `/v1/transcribe` route only. Audio over 30 minutes is
/// 413 `audio_too_long`; under 1600 post-resample samples is the
/// same 400 `invalid_audio` as the strict route.
fn decode_wav_generalized(bytes: &[u8]) -> Result<Audio16kMono, ApiError> {
    let mut reader = hound::WavReader::new(Cursor::new(bytes))
        .map_err(|e| ApiError::invalid_audio(format!("invalid WAV: {e}")))?;
    let spec = reader.spec();
    if spec.channels == 0 {
        return Err(ApiError::invalid_audio("invalid WAV: no audio channels"));
    }
    if !(4_000..=384_000).contains(&spec.sample_rate) {
        return Err(ApiError::invalid_audio(format!(
            "unsupported WAV sample rate {} Hz: expected 4000-384000 Hz",
            spec.sample_rate
        )));
    }
    let supported = match spec.sample_format {
        hound::SampleFormat::Int => matches!(spec.bits_per_sample, 8 | 16 | 24 | 32),
        hound::SampleFormat::Float => spec.bits_per_sample == 32,
    };
    if !supported {
        return Err(ApiError::invalid_audio(format!(
            "unsupported WAV samples: expected 8/16/24/32-bit integer or 32-bit float, got {:?} {}-bit",
            spec.sample_format, spec.bits_per_sample
        )));
    }
    let frames = u64::from(reader.duration());
    if frames > 1_800u64 * u64::from(spec.sample_rate) {
        return Err(ApiError::with_code(
            StatusCode::PAYLOAD_TOO_LARGE,
            "audio_too_long",
            format!(
                "audio duration {:.1}s exceeds the 30 minute limit",
                frames as f64 / f64::from(spec.sample_rate)
            ),
        ));
    }
    let interleaved: Vec<f32> = match (spec.sample_format, spec.bits_per_sample) {
        (hound::SampleFormat::Int, 8) => reader
            .samples::<i8>()
            .map(|s| s.map(|v| f32::from(v) / 128.0))
            .collect::<Result<_, _>>(),
        (hound::SampleFormat::Int, 16) => reader
            .samples::<i16>()
            .map(|s| s.map(|v| f32::from(v) / 32_768.0))
            .collect::<Result<_, _>>(),
        (hound::SampleFormat::Int, 24) => reader
            .samples::<i32>()
            .map(|s| s.map(|v| v as f64 / 8_388_608.0))
            .collect::<Result<_, _>>()
            .map(|v: Vec<f64>| v.into_iter().map(|x| x as f32).collect()),
        (hound::SampleFormat::Int, 32) => reader
            .samples::<i32>()
            .map(|s| s.map(|v| v as f64 / 2_147_483_648.0))
            .collect::<Result<_, _>>()
            .map(|v: Vec<f64>| v.into_iter().map(|x| x as f32).collect()),
        (hound::SampleFormat::Float, 32) => reader.samples::<f32>().collect::<Result<_, _>>(),
        _ => {
            return Err(ApiError::invalid_audio(format!(
                "unsupported WAV samples: {:?} {}-bit",
                spec.sample_format, spec.bits_per_sample
            )));
        }
    }
    .map_err(|e| ApiError::invalid_audio(format!("invalid WAV samples: {e}")))?;
    let channels = spec.channels as usize;
    let mono: Vec<f32> = if channels == 1 {
        interleaved
    } else {
        interleaved
            .chunks_exact(channels)
            .map(|frame| frame.iter().sum::<f32>() / channels as f32)
            .collect()
    };
    let samples = if spec.sample_rate == 16_000 || mono.is_empty() {
        mono
    } else {
        let out_len =
            ((mono.len() as f64 * 16_000.0 / f64::from(spec.sample_rate)).round() as usize).max(1);
        let step = f64::from(spec.sample_rate) / 16_000.0;
        let last = mono.len() - 1;
        (0..out_len)
            .map(|i| {
                let pos = i as f64 * step;
                let idx = (pos.floor() as usize).min(last);
                let frac = (pos - idx as f64) as f32;
                let next = mono[(idx + 1).min(last)];
                mono[idx] + (next - mono[idx]) * frac
            })
            .collect()
    };
    if samples.len() < 1600 {
        return Err(ApiError::invalid_audio("invalid WAV: audio too short"));
    }
    Ok(Audio16kMono { samples })
}

/// Acquire one engine permit, or answer 429 `engine_busy`. The permit
/// is held by the caller across the blocking engine call.
fn acquire_engine_permit(state: &AppState) -> Result<tokio::sync::OwnedSemaphorePermit, ApiError> {
    state.semaphore.clone().try_acquire_owned().map_err(|_| {
        ApiError::with_code(
            StatusCode::TOO_MANY_REQUESTS,
            "engine_busy",
            "engine is busy: too many concurrent requests",
        )
    })
}

async fn transcriptions(
    State(state): State<AppState>,
    multipart: Multipart,
) -> Result<Response, ApiError> {
    state.stats.inc_requests();
    match transcriptions_inner(State(state.clone()), multipart).await {
        Ok(response) => Ok(response),
        Err(err) => {
            state.stats.record_error(err.status);
            Err(err)
        }
    }
}

async fn transcriptions_inner(
    State(state): State<AppState>,
    mut multipart: Multipart,
) -> Result<Response, ApiError> {
    let mut file_bytes: Option<Vec<u8>> = None;
    let mut language: Option<String> = None;
    let mut response_format: Option<String> = None;
    let mut stream_flag = false;
    while let Some(field) = multipart.next_field().await.map_err(multipart_error)? {
        let name = field.name().map(str::to_string);
        match name.as_deref() {
            Some("file") => {
                file_bytes = Some(field.bytes().await.map_err(multipart_error)?.to_vec());
            }
            Some("language") => {
                language = Some(field.text().await.map_err(multipart_error)?);
            }
            Some("response_format") => {
                response_format = Some(field.text().await.map_err(multipart_error)?);
            }
            Some("stream") => {
                let value = field.text().await.map_err(multipart_error)?;
                stream_flag = parse_stream_flag(&value)?;
            }
            Some(
                "model"
                | "prompt"
                | "temperature"
                | "timestamp_granularities"
                | "timestamp_granularities[]",
            ) => {
                let _ = field.text().await.map_err(multipart_error)?;
            }
            Some(other) => {
                return Err(ApiError::bad_request(format!(
                    "unknown multipart field `{other}`: expected `file`, `language`, \
                     `model`, `prompt`, `temperature`, `timestamp_granularities`, \
                     `response_format`, or `stream`"
                )));
            }
            None => {
                return Err(ApiError::bad_request("multipart field without a name"));
            }
        }
    }
    let format = response_format.as_deref().unwrap_or("json");
    if !STT_RESPONSE_FORMATS.contains(&format) {
        return Err(ApiError::bad_request(format!(
            "unsupported response_format `{format}`: expected one of \
             `json`, `verbose_json`, `text`, `srt`, `vtt`"
        )));
    }
    let bytes =
        file_bytes.ok_or_else(|| ApiError::bad_request("missing multipart `file` field"))?;
    let decoded = tokio::task::spawn_blocking(move || decode_wav(&bytes))
        .await
        .map_err(|e| ApiError::internal(format!("decode task failed: {e}")))?;
    let audio = decoded?;
    let duration_secs = audio.samples.len() as f64 / 16_000.0;
    if let Some(cap) = state.max_audio_secs
        && audio.samples.len() as u64 > cap * 16_000
    {
        return Err(ApiError::bad_request(format!(
            "audio duration {duration_secs:.1}s exceeds the {} engine limit of {cap}s",
            state.engine_name
        )));
    }

    // Subtitle formats may need the audio again for the streaming
    // fallback after the (moving) transcribe closure consumes it.
    let subtitle_samples: Option<Vec<f32>> = if matches!(format, "srt" | "vtt") {
        Some(audio.samples.clone())
    } else {
        None
    };
    let permit = acquire_engine_permit(&state)?;
    if stream_flag && state.engine_name != "sherpa" {
        // Streaming engines (nspeech): drive a real StreamSession over
        // the uploaded audio and map its partial/final events to SSE
        // deltas. The session starts before any SSE byte is sent, so
        // a start failure is still a normal JSON error; an
        // Unsupported start falls through to the batch SSE path.
        let engine = state.engine.clone();
        let session_language = language.clone();
        let started = tokio::task::spawn_blocking(move || {
            engine.start_stt_stream(&StreamSttOpts {
                language: session_language,
                ..StreamSttOpts::default()
            })
        })
        .await
        .map_err(|e| ApiError::internal(format!("stream session task failed: {e}")))?;
        match started {
            Ok(session) => {
                state.stats.record_transcription(None);
                return Ok(transcriptions_sse_stream(session, audio, permit));
            }
            Err(EngineError::Unsupported(_)) => {}
            Err(err) => return Err(ApiError::from(err)),
        }
    }
    let _permit = permit;
    let engine = state.engine.clone();
    let opts = TranscribeOpts { language };
    let engine_started = Instant::now();
    let transcript = tokio::task::spawn_blocking(move || engine.transcribe(&audio, &opts))
        .await
        .map_err(|e| ApiError::internal(format!("transcription task failed: {e}")))?
        .map_err(ApiError::from)?;
    let latency_ms = if transcript.engine_ms > 0 {
        transcript.engine_ms
    } else {
        elapsed_ms(engine_started)
    };
    state.stats.record_transcription(Some(latency_ms));
    if stream_flag {
        // Batch SSE (sherpa, or a streaming start that answered
        // Unsupported): the whole transcript in one delta, then done.
        return Ok(sse_batch_response(&transcript.text));
    }
    match format {
        "text" => Ok((
            [(header::CONTENT_TYPE, "text/plain; charset=utf-8")],
            transcript.text,
        )
            .into_response()),
        "verbose_json" => Ok(Json(verbose_json(&transcript, duration_secs)).into_response()),
        "srt" | "vtt" => {
            let cues = subtitle_cues(
                &state,
                &transcript,
                subtitle_samples.as_deref().unwrap_or(&[]),
                format,
            )
            .await?;
            let (body, content_type) = if format == "srt" {
                (format_srt(&cues), "text/plain; charset=utf-8")
            } else {
                (format_vtt(&cues), "text/vtt; charset=utf-8")
            };
            Ok(([(header::CONTENT_TYPE, content_type)], body).into_response())
        }
        _ => Ok(Json(json!({ "text": transcript.text })).into_response()),
    }
}

/// Verbose JSON body: timings only when the engine supplied them
/// (segments derived from words when the engine gave words alone);
/// empty arrays when it supplied none -- never fabricated.
fn verbose_json(transcript: &Transcript, duration_secs: f64) -> Value {
    let words: Vec<Value> = transcript
        .words
        .iter()
        .map(|w| {
            json!({
                "word": w.word,
                "start": w.start_ms as f64 / 1_000.0,
                "end": w.end_ms as f64 / 1_000.0,
            })
        })
        .collect();
    let segments: Vec<Value> = transcript_segments(transcript)
        .iter()
        .enumerate()
        .map(|(i, s)| {
            json!({
                "id": i,
                "seek": s.start_ms as f64 / 1_000.0,
                "start": s.start_ms as f64 / 1_000.0,
                "end": s.end_ms as f64 / 1_000.0,
                "text": s.text,
            })
        })
        .collect();
    json!({
        "text": transcript.text,
        "language": "en",
        "duration": duration_secs,
        "words": words,
        "segments": segments,
    })
}

/// Segment timings for a transcript: its own segments when present,
/// else cues derived from its words re-shaped as segments.
fn transcript_segments(transcript: &Transcript) -> Vec<SegmentTiming> {
    if !transcript.segments.is_empty() {
        return transcript.segments.clone();
    }
    cues_from_words(&transcript.words)
        .into_iter()
        .map(|c| SegmentTiming {
            text: c.text,
            start_ms: c.start_ms,
            end_ms: c.end_ms,
        })
        .collect()
}

/// Cues for `srt`/`vtt`: engine segments first, then word-derived
/// cues, then (when the batch result carries no timings) the
/// segment finals of a streaming session driven over the same
/// audio. No timings anywhere is a 400 naming the limitation.
async fn subtitle_cues(
    state: &AppState,
    transcript: &Transcript,
    samples: &[f32],
    format: &str,
) -> Result<Vec<oris_core::subtitles::SubtitleCue>, ApiError> {
    if !transcript.segments.is_empty() {
        return Ok(cues_from_segments(&transcript.segments));
    }
    if !transcript.words.is_empty() {
        return Ok(cues_from_words(&transcript.words));
    }
    let engine = state.engine.clone();
    let samples = samples.to_vec();
    let segments =
        tokio::task::spawn_blocking(move || -> Result<Vec<SegmentTiming>, EngineError> {
            let mut session = engine.start_stt_stream(&StreamSttOpts::default())?;
            let mut out: Vec<SegmentTiming> = Vec::new();
            let mut collect = |events: Vec<StreamEvent>| {
                for ev in events {
                    if let StreamEvent::Final {
                        text,
                        start_ms,
                        end_ms,
                        ..
                    } = ev
                        && !text.trim().is_empty()
                    {
                        out.push(SegmentTiming {
                            text: text.trim().to_string(),
                            start_ms,
                            end_ms,
                        });
                    }
                }
            };
            for chunk in samples.chunks(1_600) {
                collect(session.push(chunk)?);
            }
            collect(session.finish()?);
            Ok(out)
        })
        .await
        .map_err(|e| ApiError::internal(format!("subtitle streaming task failed: {e}")))?;
    match segments {
        Ok(segs) if !segs.is_empty() => Ok(cues_from_segments(&segs)),
        Ok(_) => Err(ApiError::bad_request(format!(
            "response_format `{format}` unavailable: engine `{}` provided no \
             word/segment timestamps in batch transcription and its streaming \
             session produced no final segments for this audio",
            state.engine_name
        ))),
        Err(EngineError::Unsupported(msg)) => Err(ApiError::bad_request(format!(
            "response_format `{format}` unavailable: engine `{}` provided no \
             word/segment timestamps in batch transcription and has no \
             streaming-STT fallback ({msg})",
            state.engine_name
        ))),
        Err(e) => Err(ApiError::from(e)),
    }
}

/// Parse the multipart `stream` field of the transcriptions route:
/// `"true"`/`"1"` stream, `"false"`/`"0"`/empty do not, anything
/// else is a 400 naming the value.
fn parse_stream_flag(value: &str) -> Result<bool, ApiError> {
    match value.trim().to_ascii_lowercase().as_str() {
        "true" | "1" => Ok(true),
        "false" | "0" | "" => Ok(false),
        other => Err(ApiError::bad_request(format!(
            "invalid `stream` value `{other}`: expected `true` or `false`"
        ))),
    }
}

/// Audio pushed per streaming-session step on the SSE route
/// (100 ms at 16 kHz; adapters slice further internally).
const SSE_PUSH_SAMPLES: usize = 1_600;

/// One SSE frame: `event: <event>\ndata: <json>\n\n`. The JSON is
/// single-line by construction (`serde_json` escapes newlines).
fn sse_frame(event: &str, data: &Value) -> String {
    format!("event: {event}\ndata: {data}\n\n")
}

fn sse_delta_frame(delta: &str) -> String {
    sse_frame(
        "transcript.text.delta",
        &json!({ "type": "transcript.text.delta", "delta": delta }),
    )
}

fn sse_done_frame(text: &str) -> String {
    sse_frame(
        "transcript.text.done",
        &json!({ "type": "transcript.text.done", "text": text }),
    )
}

/// Mid-stream failure frame, sent after the SSE headers are already
/// on the wire (pre-stream failures stay normal JSON errors):
/// `event: error`, data `{"type":"error","error":{"kind","message"}}`.
fn sse_error_frame(kind: &str, message: &str) -> String {
    sse_frame(
        "error",
        &json!({
            "type": "error",
            "error": { "kind": kind, "message": message },
        }),
    )
}

/// SSE response framing shared by the batch and streaming paths:
/// `text/event-stream`, no proxy caching/buffering.
fn sse_response(body: Body) -> Response {
    (
        [
            (header::CONTENT_TYPE, "text/event-stream"),
            (header::CACHE_CONTROL, "no-cache"),
            (header::CONNECTION, "keep-alive"),
            (
                axum::http::HeaderName::from_static("x-accel-buffering"),
                "no",
            ),
        ],
        body,
    )
        .into_response()
}

/// Batch SSE body: one `transcript.text.delta` carrying the whole
/// transcript (omitted when it is empty), then
/// `transcript.text.done` with the authoritative full text. This is
/// the sherpa path and the fallback for engines without a streaming
/// session: the offline recognizer decodes in one pass, so partials
/// would be fabricated replays — none are emitted.
fn sse_batch_response(text: &str) -> Response {
    let mut frames = String::new();
    if !text.is_empty() {
        frames.push_str(&sse_delta_frame(text));
    }
    frames.push_str(&sse_done_frame(text));
    sse_response(Body::from(frames))
}

/// Incremental text to emit for one segment event. Core stream
/// events carry the segment's full current text, never a delta, so
/// the already-emitted prefix is subtracted; a revised text that no
/// longer extends the emitted prefix is emitted whole (the closing
/// `transcript.text.done` text remains authoritative).
fn sse_suffix_delta<'t>(emitted: &str, text: &'t str) -> &'t str {
    text.strip_prefix(emitted).unwrap_or(text)
}

/// Maps core streaming events to SSE delta text. Partials/finals
/// are segment-local full texts; deltas are the not-yet-emitted
/// suffix of the current segment, with a single space joining a
/// new segment to the text already emitted. Finals accumulate the
/// full transcript returned by [`SseDeltaMapper::finish_text`].
#[derive(Default)]
struct SseDeltaMapper {
    current_segment: Option<u32>,
    emitted_in_segment: String,
    segment_emitting: bool,
    emitted_any: bool,
    committed: String,
    last_segment_text: String,
}

impl SseDeltaMapper {
    /// Delta text to emit for `ev`, or `None` when it carries no
    /// new text (duplicate partial, empty final).
    fn on_event(&mut self, ev: &StreamEvent) -> Option<String> {
        let (text, segment) = match ev {
            StreamEvent::Partial { text, segment, .. } => (text, *segment),
            StreamEvent::Final { text, segment, .. } => (text, *segment),
        };
        if self.current_segment != Some(segment) {
            self.current_segment = Some(segment);
            self.emitted_in_segment.clear();
            self.segment_emitting = false;
        }
        let suffix = sse_suffix_delta(&self.emitted_in_segment, text);
        let mut delta = None;
        if !suffix.is_empty() {
            let mut out = String::new();
            if self.emitted_any && !self.segment_emitting && !suffix.starts_with(' ') {
                out.push(' ');
            }
            out.push_str(suffix);
            delta = Some(out);
            self.segment_emitting = true;
            self.emitted_any = true;
        }
        self.emitted_in_segment = text.clone();
        self.last_segment_text = text.clone();
        if matches!(ev, StreamEvent::Final { .. }) {
            let committed_text = text.trim();
            if !committed_text.is_empty() {
                if !self.committed.is_empty() {
                    self.committed.push(' ');
                }
                self.committed.push_str(committed_text);
            }
            self.current_segment = None;
            self.emitted_in_segment.clear();
            self.segment_emitting = false;
        }
        delta
    }

    /// Authoritative full text for `transcript.text.done`: the
    /// joined segment finals, or the last segment text when a
    /// session ended on partials only.
    fn finish_text(&self) -> String {
        if !self.committed.is_empty() {
            self.committed.clone()
        } else {
            self.last_segment_text.clone()
        }
    }
}

/// Engine-error wire kind shared by the WebSocket and SSE error
/// shapes.
fn engine_error_kind(err: &EngineError) -> &'static str {
    match err {
        EngineError::InvalidAudio(_) => "invalid_audio",
        EngineError::Model(_) => "model",
        EngineError::Inference(_) => "inference",
        EngineError::UnknownVoice(_) => "unknown_voice",
        EngineError::Unsupported(_) => "unsupported",
    }
}

/// Producer for the streaming SSE route: pushes the uploaded audio
/// through one session in 100 ms steps on this blocking thread and
/// forwards delta frames over `tx`, then the done frame. A push/
/// finish failure sends one error frame and ends the stream (the
/// accepted cost of HTTP streaming, as on the speech route); a
/// dropped receiver (client disconnect) ends the thread silently.
fn run_sse_session(
    mut session: Box<dyn oris_core::StreamingSttSession>,
    audio: Audio16kMono,
    tx: tokio::sync::mpsc::Sender<String>,
) {
    let mut mapper = SseDeltaMapper::default();
    let emit = |events: &[StreamEvent], mapper: &mut SseDeltaMapper| -> bool {
        for ev in events {
            if let Some(delta) = mapper.on_event(ev)
                && tx.blocking_send(sse_delta_frame(&delta)).is_err()
            {
                return false;
            }
        }
        true
    };
    for chunk in audio.samples.chunks(SSE_PUSH_SAMPLES) {
        match session.push(chunk) {
            Ok(events) => {
                if !emit(&events, &mut mapper) {
                    return;
                }
            }
            Err(err) => {
                eprintln!("oris serve: SSE transcription stream failed: {err}");
                let _ =
                    tx.blocking_send(sse_error_frame(engine_error_kind(&err), &err.to_string()));
                return;
            }
        }
    }
    match session.finish() {
        Ok(events) => {
            if !emit(&events, &mut mapper) {
                return;
            }
        }
        Err(err) => {
            eprintln!("oris serve: SSE transcription stream failed: {err}");
            let _ = tx.blocking_send(sse_error_frame(engine_error_kind(&err), &err.to_string()));
            return;
        }
    }
    let _ = tx.blocking_send(sse_done_frame(&mapper.finish_text()));
}

/// Streaming SSE response: the session producer above feeds a
/// bounded channel drained as the body; the engine permit rides in
/// the body stream so it is held for the stream's lifetime.
fn transcriptions_sse_stream(
    session: Box<dyn oris_core::StreamingSttSession>,
    audio: Audio16kMono,
    permit: tokio::sync::OwnedSemaphorePermit,
) -> Response {
    let (tx, rx) = tokio::sync::mpsc::channel::<String>(16);
    tokio::task::spawn_blocking(move || run_sse_session(session, audio, tx));
    let stream = futures_util::stream::unfold((rx, permit), |(mut rx, permit)| async move {
        rx.recv()
            .await
            .map(|frame| (Ok::<String, std::convert::Infallible>(frame), (rx, permit)))
    });
    sse_response(Body::from_stream(stream))
}

#[derive(Debug, Deserialize)]
struct SpeechRequest {
    input: String,
    voice: Option<String>,
    response_format: Option<String>,
    speed: Option<f32>,
    #[serde(default)]
    stream: Option<bool>,
}

fn pcm_bytes(samples: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(samples.len() * 2);
    for &s in samples {
        bytes.extend_from_slice(&to_i16(s).to_le_bytes());
    }
    bytes
}

fn to_i16(sample: f32) -> i16 {
    if !sample.is_finite() {
        0
    } else {
        (sample.clamp(-1.0, 1.0) * 32_767.0).round() as i16
    }
}

fn encode_wav(samples: &[f32], sample_rate: u32) -> Result<Vec<u8>, ApiError> {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    // hound 3.5's WavWriter borrows the sink; hand it `&mut buffer` so the
    // encoded bytes stay reachable after `finalize` consumes the writer.
    let mut buffer = Cursor::new(Vec::new());
    {
        let mut writer = hound::WavWriter::new(&mut buffer, spec)
            .map_err(|e| ApiError::internal(format!("encoding WAV: {e}")))?;
        for &s in samples {
            writer
                .write_sample(to_i16(s))
                .map_err(|e| ApiError::internal(format!("encoding WAV: {e}")))?;
        }
        writer
            .finalize()
            .map_err(|e| ApiError::internal(format!("encoding WAV: {e}")))?;
    }
    Ok(buffer.into_inner())
}

fn encode_wav_f32(samples: &[f32], sample_rate: u32) -> Result<Vec<u8>, ApiError> {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate,
        bits_per_sample: 32,
        sample_format: hound::SampleFormat::Float,
    };
    let mut buffer = Cursor::new(Vec::new());
    {
        let mut writer = hound::WavWriter::new(&mut buffer, spec)
            .map_err(|e| ApiError::internal(format!("encoding WAV: {e}")))?;
        for &s in samples {
            writer
                .write_sample(s)
                .map_err(|e| ApiError::internal(format!("encoding WAV: {e}")))?;
        }
        writer
            .finalize()
            .map_err(|e| ApiError::internal(format!("encoding WAV: {e}")))?;
    }
    Ok(buffer.into_inner())
}

async fn speech(
    State(state): State<AppState>,
    req: Result<Json<SpeechRequest>, JsonRejection>,
) -> Result<Response, ApiError> {
    state.stats.inc_requests();
    match speech_inner(State(state.clone()), req).await {
        Ok(response) => Ok(response),
        Err(err) => {
            state.stats.record_error(err.status);
            Err(err)
        }
    }
}

async fn speech_inner(
    State(state): State<AppState>,
    req: Result<Json<SpeechRequest>, JsonRejection>,
) -> Result<Response, ApiError> {
    let Json(req) = req.map_err(|rejection| {
        if rejection.status() == StatusCode::PAYLOAD_TOO_LARGE {
            ApiError::payload_too_large(rejection.body_text())
        } else {
            ApiError::with_code(
                StatusCode::BAD_REQUEST,
                "invalid_json",
                rejection.body_text(),
            )
        }
    })?;
    if req.input.trim().is_empty() {
        return Err(ApiError::bad_request("`input` must not be empty"));
    }
    let input_chars = req.input.chars().count();
    if input_chars > MAX_SPEECH_CHARS {
        return Err(ApiError::bad_request(format!(
            "`input` must be at most {MAX_SPEECH_CHARS} characters, got {input_chars}"
        )));
    }
    let format = req.response_format.as_deref().unwrap_or("wav");
    if !TTS_RESPONSE_FORMATS.contains(&format) {
        return Err(ApiError::bad_request(format!(
            "unsupported response_format `{format}`: expected `wav` or `pcm`"
        )));
    }
    let stream = req.stream.unwrap_or(false);
    if stream && req.response_format.as_deref() != Some("pcm") {
        return Err(ApiError::bad_request(format!(
            "`stream: true` requires `response_format: \"pcm\"`, got `{format}`: \
             a WAV header cannot be written before the total length is known"
        )));
    }
    let speed = req.speed.unwrap_or(1.0);
    if !speed.is_finite() || !(SPEED_MIN..=SPEED_MAX).contains(&speed) {
        return Err(ApiError::bad_request(format!(
            "speed must be between {SPEED_MIN:.2} and {SPEED_MAX:.1}, got {speed}"
        )));
    }
    let permit = acquire_engine_permit(&state)?;
    let voice = resolve_voice(&state, req.voice.as_deref());
    let synth_started = Instant::now();

    if stream {
        let result = speech_stream(state.engine.clone(), req.input, voice, speed, permit).await;
        if result.is_ok() {
            state.stats.record_synthesis(elapsed_ms(synth_started));
        }
        return result;
    }
    let _permit = permit;

    let engine = state.engine.clone();
    let input = req.input;
    let audio = tokio::task::spawn_blocking(move || {
        engine.synthesize(&input, &voice, &SynthOpts { speed })
    })
    .await
    .map_err(|e| ApiError::internal(format!("synthesis task failed: {e}")))?
    .map_err(ApiError::from)?;
    state.stats.record_synthesis(elapsed_ms(synth_started));

    if format == "pcm" {
        let bytes = pcm_bytes(&audio.samples);
        Ok(([(header::CONTENT_TYPE, "audio/L16")], bytes).into_response())
    } else {
        let samples = audio.samples;
        let sample_rate = audio.sample_rate;
        let encoded = tokio::task::spawn_blocking(move || encode_wav(&samples, sample_rate))
            .await
            .map_err(|e| ApiError::internal(format!("WAV encode task failed: {e}")))?;
        let bytes = encoded?;
        Ok(([(header::CONTENT_TYPE, "audio/wav")], bytes).into_response())
    }
}

/// Streaming speech (`"stream": true`, PCM only): synthesize the
/// first sentence before returning the response so a first-chunk
/// failure is a normal JSON error, then feed the remaining sentence
/// chunks from one blocking producer task into a bounded channel
/// drained as a chunked body. A later-chunk failure drops the sender
/// after logging, truncating the body -- the accepted cost of HTTP
/// streaming (design sections 4.1/4.2/12.2). The engine permit rides
/// in the body stream so it is held for the stream's lifetime.
async fn speech_stream(
    engine: Arc<dyn Engine>,
    input: String,
    voice: String,
    speed: f32,
    permit: tokio::sync::OwnedSemaphorePermit,
) -> Result<Response, ApiError> {
    let chunks = split_sentences(&input);
    let (first_text, rest) = chunks
        .split_first()
        .expect("non-empty input always yields a sentence");
    let first_engine = engine.clone();
    let first_voice = voice.clone();
    let first_chunk = first_text.to_string();
    let first_audio = tokio::task::spawn_blocking(move || {
        first_engine.synthesize(&first_chunk, &first_voice, &SynthOpts { speed })
    })
    .await
    .map_err(|e| ApiError::internal(format!("synthesis task failed: {e}")))?
    .map_err(ApiError::from)?;
    let first_rate = first_audio.sample_rate;

    let (tx, rx) = tokio::sync::mpsc::channel::<Vec<u8>>(8);
    tx.send(pcm_bytes(&first_audio.samples))
        .await
        .map_err(|_| ApiError::internal("streaming speech channel closed"))?;

    let rest: Vec<String> = rest.to_vec();
    if !rest.is_empty() {
        let producer_engine = engine.clone();
        let producer_voice = voice.clone();
        tokio::task::spawn_blocking(move || {
            for chunk in &rest {
                let audio = match producer_engine.synthesize(
                    chunk,
                    &producer_voice,
                    &SynthOpts { speed },
                ) {
                    Ok(audio) => audio,
                    Err(e) => {
                        eprintln!(
                            "oris serve: streaming speech chunk failed, aborting stream: {e}"
                        );
                        return;
                    }
                };
                if audio.sample_rate != first_rate {
                    eprintln!(
                        "oris serve: streaming speech sample rate changed \
                         ({first_rate} Hz then {} Hz), aborting stream",
                        audio.sample_rate
                    );
                    return;
                }
                if tx.blocking_send(pcm_bytes(&audio.samples)).is_err() {
                    return; // client disconnected
                }
            }
        });
    }

    let stream = futures_util::stream::unfold((rx, permit), |(mut rx, permit)| async move {
        rx.recv()
            .await
            .map(|bytes| (Ok::<Vec<u8>, std::convert::Infallible>(bytes), (rx, permit)))
    });
    Ok((
        [(header::CONTENT_TYPE, "audio/L16")],
        Body::from_stream(stream),
    )
        .into_response())
}
#[derive(Debug, Deserialize)]
struct RawSynthesizeRequest {
    text: String,
    voice: Option<String>,
    #[serde(default)]
    seed: Option<Value>,
    format: Option<String>,
}

async fn raw_transcribe(State(state): State<AppState>, body: Bytes) -> Result<Response, ApiError> {
    state.stats.inc_requests();
    match raw_transcribe_inner(State(state.clone()), body).await {
        Ok(response) => Ok(response),
        Err(err) => {
            state.stats.record_error(err.status);
            Err(err)
        }
    }
}

async fn raw_transcribe_inner(
    State(state): State<AppState>,
    body: Bytes,
) -> Result<Response, ApiError> {
    let decoded = tokio::task::spawn_blocking(move || decode_wav_generalized(&body))
        .await
        .map_err(|e| ApiError::internal(format!("decode task failed: {e}")))?;
    let audio = decoded?;
    let duration_ms = (audio.samples.len() as u64 * 1_000) / 16_000;
    let duration_secs = audio.samples.len() as f64 / 16_000.0;
    if let Some(cap) = state.max_audio_secs
        && audio.samples.len() as u64 > cap * 16_000
    {
        return Err(ApiError::bad_request(format!(
            "audio duration {duration_secs:.1}s exceeds the {} engine limit of {cap}s",
            state.engine_name
        )));
    }
    let permit = acquire_engine_permit(&state)?;
    let _permit = permit;
    let engine = state.engine.clone();
    let engine_started = Instant::now();
    let transcript = tokio::task::spawn_blocking(move || {
        engine.transcribe(
            &audio,
            &TranscribeOpts {
                language: Some("en".to_string()),
            },
        )
    })
    .await
    .map_err(|e| ApiError::internal(format!("transcription task failed: {e}")))?
    .map_err(ApiError::from)?;
    let processing_time_ms = if transcript.engine_ms > 0 {
        transcript.engine_ms
    } else {
        elapsed_ms(engine_started)
    };
    state.stats.record_transcription(Some(processing_time_ms));
    Ok(Json(json!({
        "text": transcript.text,
        "language": "en",
        "duration_ms": duration_ms,
        "processing_time_ms": processing_time_ms,
    }))
    .into_response())
}

async fn raw_synthesize(
    State(state): State<AppState>,
    req: Result<Json<RawSynthesizeRequest>, JsonRejection>,
) -> Result<Response, ApiError> {
    state.stats.inc_requests();
    match raw_synthesize_inner(State(state.clone()), req).await {
        Ok(response) => Ok(response),
        Err(err) => {
            state.stats.record_error(err.status);
            Err(err)
        }
    }
}

/// Raw synthesize validation mirrors the speech handler (non-empty
/// text, 4096-char cap, shared voice resolution) with one deliberate
/// divergence: over-long text is 413 `text_too_long` here, while the
/// OpenAI speech route keeps its existing 400 for the same cap.
async fn raw_synthesize_inner(
    State(state): State<AppState>,
    req: Result<Json<RawSynthesizeRequest>, JsonRejection>,
) -> Result<Response, ApiError> {
    let Json(req) = req.map_err(|rejection| {
        if rejection.status() == StatusCode::PAYLOAD_TOO_LARGE {
            ApiError::payload_too_large(rejection.body_text())
        } else {
            ApiError::with_code(
                StatusCode::BAD_REQUEST,
                "invalid_json",
                rejection.body_text(),
            )
        }
    })?;
    let _seed_ignored = &req.seed;
    if req.text.trim().is_empty() {
        return Err(ApiError::bad_request("`text` must not be empty"));
    }
    let text_chars = req.text.chars().count();
    if text_chars > MAX_SPEECH_CHARS {
        return Err(ApiError::with_code(
            StatusCode::PAYLOAD_TOO_LARGE,
            "text_too_long",
            format!(
                "`text` must be at most {MAX_SPEECH_CHARS} characters, got {text_chars}; \
                 split it into shorter requests"
            ),
        ));
    }
    let format = req.format.as_deref().unwrap_or("wav");
    let kind = match format {
        "wav" => "wav",
        "wav_f32" | "f32" | "float" => "wav_f32",
        "pcm" | "pcm16" => "pcm",
        other => {
            return Err(ApiError::bad_request(format!(
                "unsupported format `{other}`: expected `wav`, `wav_f32`, or `pcm`"
            )));
        }
    };
    let voice = resolve_voice(&state, req.voice.as_deref());
    let permit = acquire_engine_permit(&state)?;
    let _permit = permit;
    let engine = state.engine.clone();
    let input = req.text;
    let synth_started = Instant::now();
    let audio = tokio::task::spawn_blocking(move || {
        engine.synthesize(&input, &voice, &SynthOpts { speed: 1.0 })
    })
    .await
    .map_err(|e| ApiError::internal(format!("synthesis task failed: {e}")))?
    .map_err(ApiError::from)?;
    state.stats.record_synthesis(elapsed_ms(synth_started));
    if kind == "pcm" {
        let rate = audio.sample_rate.to_string();
        let bytes = pcm_bytes(&audio.samples);
        return Ok((
            [
                ("content-type", "audio/L16"),
                ("x-sample-rate", rate.as_str()),
                ("x-channels", "1"),
            ],
            bytes,
        )
            .into_response());
    }
    let samples = audio.samples;
    let sample_rate = audio.sample_rate;
    let encoded = if kind == "wav_f32" {
        tokio::task::spawn_blocking(move || encode_wav_f32(&samples, sample_rate)).await
    } else {
        tokio::task::spawn_blocking(move || encode_wav(&samples, sample_rate)).await
    }
    .map_err(|e| ApiError::internal(format!("WAV encode task failed: {e}")))?;
    let bytes = encoded?;
    Ok(([(header::CONTENT_TYPE, "audio/wav")], bytes).into_response())
}

/// One message from the socket task to the session thread. The
/// session thread owns all recognizer state and is driven over this
/// bounded channel (backpressure propagates to the TCP window; no
/// drop-oldest policy, which would silently corrupt the audio).
enum StreamInbound {
    Config(StreamSttOpts),
    Audio(Vec<f32>),
    Stop,
}

/// One message from the session thread back to the socket task.
#[derive(Debug)]
enum StreamOutbound {
    Ready,
    Event(StreamEvent),
    Error {
        kind: &'static str,
        message: String,
        close_code: u16,
    },
    Done {
        segments: u64,
        audio_ms: u64,
        partials: u64,
    },
}

/// Map an engine error from a streaming session to its wire error
/// kind. Session failures are fatal to the session (close 1011),
/// not to the server.
fn engine_error_outbound(err: EngineError) -> StreamOutbound {
    let kind = engine_error_kind(&err);
    let message = err.to_string();
    StreamOutbound::Error {
        kind,
        message,
        close_code: 1011,
    }
}

fn ws_close(code: u16) -> Message {
    Message::Close(Some(CloseFrame {
        code,
        reason: "".into(),
    }))
}

fn stream_error_json(session: &str, kind: &str, message: &str) -> Value {
    json!({
        "type": "error",
        "session": session,
        "error": { "kind": kind, "message": message },
    })
}

fn stream_event_json(session: &str, seq: u64, ev: &StreamEvent) -> Value {
    match ev {
        StreamEvent::Partial {
            text,
            segment,
            start_ms,
            end_ms,
        } => json!({
            "type": "partial",
            "session": session,
            "seq": seq,
            "segment": segment,
            "text": text,
            "start_ms": start_ms,
            "end_ms": end_ms,
        }),
        StreamEvent::Final {
            text,
            segment,
            start_ms,
            end_ms,
        } => json!({
            "type": "final",
            "session": session,
            "seq": seq,
            "segment": segment,
            "text": text,
            "start_ms": start_ms,
            "end_ms": end_ms,
        }),
    }
}

/// True when the `Origin` header value names a loopback host (any
/// port). Browsers always send `Origin` on WebSocket upgrades to
/// foreign origins; native clients send none and are unaffected.
/// This stops a public web page from driving a loopback server
/// through the victim's browser; it is not authentication.
fn origin_is_loopback(origin: &str) -> bool {
    let hostport = origin
        .split("://")
        .nth(1)
        .unwrap_or(origin)
        .split('/')
        .next()
        .unwrap_or("");
    let host = if let Some(rest) = hostport.strip_prefix('[') {
        rest.split(']').next().unwrap_or("")
    } else {
        hostport.split(':').next().unwrap_or("")
    };
    is_loopback_host(host)
}

/// Validate one client `config` text frame into session options.
/// Every field is optional; unknown fields are ignored. Errors are
/// fatal wire errors with close code 1008.
fn parse_stream_config(frame: &Value) -> Result<StreamSttOpts, StreamOutbound> {
    let bad = |kind: &'static str, message: String| StreamOutbound::Error {
        kind,
        message,
        close_code: 1008,
    };
    let mut opts = StreamSttOpts::default();

    if let Some(rate) = frame.get("sample_rate")
        && rate.as_u64() != Some(16_000)
    {
        return Err(bad(
            "bad_sample_rate",
            format!("expected sample_rate 16000, got {rate}"),
        ));
    }
    if let Some(encoding) = frame.get("encoding")
        && encoding.as_str() != Some("pcm_s16le")
    {
        return Err(bad(
            "unsupported_encoding",
            format!("expected encoding \"pcm_s16le\", got {encoding}"),
        ));
    }
    if let Some(language) = frame.get("language") {
        let Some(language) = language.as_str() else {
            return Err(bad(
                "bad_config",
                format!("`language` must be a string, got {language}"),
            ));
        };
        let normalized = language.trim().to_ascii_lowercase();
        if !normalized.is_empty() {
            if !matches!(normalized.as_str(), "en" | "en-us" | "english") {
                return Err(bad(
                    "bad_config",
                    format!("unsupported language {language:?}: only English (en) is supported"),
                ));
            }
            opts.language = Some(normalized);
        }
    }
    for (field, slot) in [
        ("endpoint_silence_ms", &mut opts.endpoint_silence_ms),
        ("max_segment_ms", &mut opts.max_segment_ms),
    ] {
        if let Some(v) = frame.get(field) {
            let Some(v) = v.as_u64() else {
                return Err(bad(
                    "bad_config",
                    format!("`{field}` must be a non-negative integer, got {v}"),
                ));
            };
            *slot = u32::try_from(v).unwrap_or(u32::MAX);
        }
    }
    Ok(opts)
}

/// Forward session events to the socket task, counting segments and
/// partials and suppressing empty-text events (adapters already
/// suppress these; the wire contract is enforced here too). Returns
/// false when the socket task is gone (client disconnect).
fn emit_stream_events(
    outbound: &tokio::sync::mpsc::Sender<StreamOutbound>,
    events: Vec<StreamEvent>,
    segments: &mut u64,
    partials: &mut u64,
) -> bool {
    for ev in events {
        match &ev {
            StreamEvent::Partial { text, .. } => {
                if text.trim().is_empty() {
                    continue;
                }
                *partials += 1;
            }
            StreamEvent::Final { text, .. } => {
                if text.trim().is_empty() {
                    continue;
                }
                *segments += 1;
            }
        }
        if outbound.blocking_send(StreamOutbound::Event(ev)).is_err() {
            return false;
        }
    }
    true
}

/// Session thread: constructs the backend session, emits `ready`,
/// then drives `push`/`finish` from the inbound channel until
/// `stop`, disconnect, or the sample cap. Runs entirely on one
/// `spawn_blocking` thread; nothing per-session crosses threads
/// except owned chunks and event structs.
fn stream_session_thread(
    engine: Arc<dyn Engine>,
    mut inbound: tokio::sync::mpsc::Receiver<StreamInbound>,
    outbound: tokio::sync::mpsc::Sender<StreamOutbound>,
    max_seconds: u64,
) {
    let mut session = match engine.start_stt_stream(&StreamSttOpts::default()) {
        Ok(session) => session,
        Err(err) => {
            let _ = outbound.blocking_send(engine_error_outbound(err));
            return;
        }
    };
    if outbound.blocking_send(StreamOutbound::Ready).is_err() {
        return;
    }

    // Wall-clock expiry is handled by the socket task (it sends
    // `Stop`); this sample cap bounds burst clients that outrun it.
    let sample_cap = if max_seconds == 0 {
        usize::MAX
    } else {
        (max_seconds.saturating_mul(16_000)) as usize
    };
    let mut total_samples: usize = 0;
    let mut segments: u64 = 0;
    let mut partials: u64 = 0;

    while let Some(msg) = inbound.blocking_recv() {
        match msg {
            StreamInbound::Config(opts) => session.configure(&opts),
            StreamInbound::Audio(samples) => {
                total_samples += samples.len();
                match session.push(&samples) {
                    Ok(events) => {
                        if !emit_stream_events(&outbound, events, &mut segments, &mut partials) {
                            return;
                        }
                    }
                    Err(err) => {
                        let _ = outbound.blocking_send(engine_error_outbound(err));
                        return;
                    }
                }
                if total_samples >= sample_cap {
                    match session.finish() {
                        Ok(events) => {
                            if !emit_stream_events(&outbound, events, &mut segments, &mut partials)
                            {
                                return;
                            }
                        }
                        Err(err) => {
                            let _ = outbound.blocking_send(engine_error_outbound(err));
                            return;
                        }
                    }
                    let _ = outbound.blocking_send(StreamOutbound::Done {
                        segments,
                        audio_ms: (total_samples / 16) as u64,
                        partials,
                    });
                    return;
                }
            }
            StreamInbound::Stop => {
                match session.finish() {
                    Ok(events) => {
                        if !emit_stream_events(&outbound, events, &mut segments, &mut partials) {
                            return;
                        }
                    }
                    Err(err) => {
                        let _ = outbound.blocking_send(engine_error_outbound(err));
                        return;
                    }
                }
                let _ = outbound.blocking_send(StreamOutbound::Done {
                    segments,
                    audio_ms: (total_samples / 16) as u64,
                    partials,
                });
                return;
            }
        }
    }
    // Inbound dropped: client disconnect. Abandon the session; all
    // state is owned here and drops with the thread.
}

/// Write task for one streaming session: drains outbound events to
/// the socket in FIFO order, assigning `seq`, and closes the socket
/// (1000 after `done`, the error's code after an `error`).
async fn run_stream_write_task(
    mut sink: futures_util::stream::SplitSink<WebSocket, Message>,
    session_id: String,
    engine_name: String,
    mut outbound: tokio::sync::mpsc::Receiver<StreamOutbound>,
    stats: Arc<Stats>,
) {
    let mut seq: u64 = 0;
    let mut ready_sent = false;
    while let Some(out) = outbound.recv().await {
        match out {
            StreamOutbound::Ready => {
                if !ready_sent {
                    ready_sent = true;
                    let frame = json!({
                        "type": "ready",
                        "session": session_id,
                        "engine": engine_name,
                        "sample_rate": 16_000,
                    });
                    if sink
                        .send(Message::Text(frame.to_string().into()))
                        .await
                        .is_err()
                    {
                        return;
                    }
                }
            }
            StreamOutbound::Event(ev) => {
                seq += 1;
                if matches!(&ev, StreamEvent::Final { text, .. } if !text.trim().is_empty()) {
                    stats.record_transcription(None);
                }
                let frame = stream_event_json(&session_id, seq, &ev);
                if sink
                    .send(Message::Text(frame.to_string().into()))
                    .await
                    .is_err()
                {
                    return;
                }
            }
            StreamOutbound::Error {
                kind,
                message,
                close_code,
            } => {
                let frame = stream_error_json(&session_id, kind, &message);
                let _ = sink.send(Message::Text(frame.to_string().into())).await;
                let _ = sink.send(ws_close(close_code)).await;
                return;
            }
            StreamOutbound::Done {
                segments,
                audio_ms,
                partials,
            } => {
                let frame = json!({
                    "type": "done",
                    "session": session_id,
                    "segments": segments,
                    "audio_ms": audio_ms,
                    "partials": partials,
                });
                let _ = sink.send(Message::Text(frame.to_string().into())).await;
                let _ = sink.send(ws_close(1000)).await;
                return;
            }
        }
    }
}

/// Read task for one streaming session (the write half above runs
/// as its own task, so a full outbound queue can never wedge the
/// read side and vice versa): reads client frames, converts binary
/// s16le PCM to f32, validates text frames, and forwards to the
/// session thread. The wall-clock session deadline fires a `Stop`
/// here (flush, `done`, close 1000); the session thread's sample
/// cap covers burst clients. Owns the session-slot permit.
async fn run_stream_read_task(
    mut stream: futures_util::stream::SplitStream<WebSocket>,
    inbound: tokio::sync::mpsc::Sender<StreamInbound>,
    outbound: tokio::sync::mpsc::Sender<StreamOutbound>,
    max_seconds: u64,
    _permit: tokio::sync::OwnedSemaphorePermit,
) {
    let mut config_seen = false;
    let mut audio_started = false;
    let mut stop_sent = false;
    let mut deadline = Box::pin(tokio::time::sleep(Duration::from_secs(max_seconds.max(1))));

    loop {
        tokio::select! {
            msg = stream.next() => {
                match msg {
                    None => return,
                    Some(Err(_)) => return,
                    Some(Ok(Message::Close(_))) => return,
                    Some(Ok(Message::Ping(_))) => {}
                    Some(Ok(Message::Binary(bytes))) => {
                        if stop_sent {
                            continue;
                        }
                        audio_started = true;
                        let samples: Vec<f32> = bytes
                            .as_chunks::<2>()
                            .0
                            .iter()
                            .map(|c| f32::from(i16::from_le_bytes([c[0], c[1]])) / 32_768.0)
                            .collect();
                        if !samples.is_empty()
                            && inbound.send(StreamInbound::Audio(samples)).await.is_err()
                        {
                            return;
                        }
                    }
                    Some(Ok(Message::Text(text))) => {
                        let mut fatal: Option<StreamOutbound> = None;
                        match serde_json::from_str::<Value>(&text) {
                            Err(err) => {
                                fatal = Some(StreamOutbound::Error {
                                    kind: "bad_config",
                                    message: format!("malformed JSON frame: {err}"),
                                    close_code: 1008,
                                });
                            }
                            Ok(frame) => {
                                match frame.get("type").and_then(Value::as_str) {
                                    Some("config") => {
                                        if config_seen || audio_started {
                                            fatal = Some(StreamOutbound::Error {
                                                kind: "bad_config",
                                                message: "config frame must be the first \
                                                          frame, before any audio"
                                                    .to_string(),
                                                close_code: 1008,
                                            });
                                        } else {
                                            config_seen = true;
                                            match parse_stream_config(&frame) {
                                                Ok(opts) => {
                                                    if inbound
                                                        .send(StreamInbound::Config(opts))
                                                        .await
                                                        .is_err()
                                                    {
                                                        return;
                                                    }
                                                }
                                                Err(out) => fatal = Some(out),
                                            }
                                        }
                                    }
                                    Some("stop") => {
                                        if !stop_sent {
                                            stop_sent = true;
                                            let _ = inbound.send(StreamInbound::Stop).await;
                                        }
                                    }
                                    Some(other) => {
                                        fatal = Some(StreamOutbound::Error {
                                            kind: "bad_config",
                                            message: format!("unknown frame type `{other}`"),
                                            close_code: 1008,
                                        });
                                    }
                                    None => {
                                        fatal = Some(StreamOutbound::Error {
                                            kind: "bad_config",
                                            message: "text frame without a `type` field"
                                                .to_string(),
                                            close_code: 1008,
                                        });
                                    }
                                }
                            }
                        }
                        if let Some(out) = fatal {
                            // FIFO behind any queued events; the write
                            // task stops after an Error, so nothing is
                            // sent after it.
                            let _ = outbound.send(out).await;
                            return;
                        }
                    }
                    Some(Ok(_)) => {}
                }
            }
            _ = &mut deadline => {
                if !stop_sent {
                    stop_sent = true;
                    let _ = inbound.send(StreamInbound::Stop).await;
                }
                // Rearm far in the future; the session flushes on the
                // `Stop` above and the write task closes the socket.
                deadline = Box::pin(tokio::time::sleep(Duration::from_secs(86_400)));
            }
        }
    }
}

/// `GET /v1/audio/transcriptions/stream`: WebSocket streaming STT.
///
/// Binary frames in are raw little-endian s16le mono PCM at 16 kHz
/// (recommended 20-100 ms per frame); text frames out are JSON
/// `ready`/`partial`/`final`/`error`/`done` events. Pre-upgrade
/// failures reuse the HTTP error envelope: 503 not ready, 501 when
/// the engine has no streaming model, 503 when the session limit is
/// exhausted, 403 for a non-loopback `Origin`.
async fn stream_transcriptions(
    State(state): State<AppState>,
    ws: WebSocketUpgrade,
    headers: HeaderMap,
) -> Result<Response, ApiError> {
    match stream_transcriptions_inner(State(state.clone()), ws, headers).await {
        Ok(response) => Ok(response),
        Err(err) => {
            state.stats.record_error(err.status);
            Err(err)
        }
    }
}

async fn stream_transcriptions_inner(
    State(state): State<AppState>,
    ws: WebSocketUpgrade,
    headers: HeaderMap,
) -> Result<Response, ApiError> {
    if let Some(origin) = headers.get(header::ORIGIN).and_then(|v| v.to_str().ok())
        && !origin_is_loopback(origin)
    {
        return Err(ApiError::with_code(
            StatusCode::FORBIDDEN,
            "forbidden_origin",
            format!("Origin {origin:?} is not loopback; refusing WebSocket upgrade"),
        ));
    }
    if !state.ready.load(Ordering::SeqCst) {
        return Err(ApiError::with_code(
            StatusCode::SERVICE_UNAVAILABLE,
            "not_ready",
            "engine is not ready",
        ));
    }
    if !state.engine.info().streaming_stt {
        return Err(ApiError::with_code(
            StatusCode::NOT_IMPLEMENTED,
            "streaming_unavailable",
            format!(
                "streaming STT is not available on engine `{}`: \
                 no streaming model is loaded; use POST /v1/audio/transcriptions",
                state.engine_name
            ),
        ));
    }
    let permit = state
        .stream_sessions
        .clone()
        .try_acquire_owned()
        .map_err(|_| {
            ApiError::with_code(
                StatusCode::SERVICE_UNAVAILABLE,
                "session_limit",
                format!(
                    "streaming session limit reached ({} concurrent sessions)",
                    state.max_stream_sessions
                ),
            )
        })?;

    let session_id = format!(
        "s{}",
        state.stream_session_counter.fetch_add(1, Ordering::SeqCst) + 1
    );
    let engine = state.engine.clone();
    let engine_name = state.engine_name.clone();
    let max_seconds = state.stream_max_seconds;
    let stats = state.stats.clone();
    let write_stats = state.stats.clone();
    Ok(ws
        .max_message_size(STREAM_WS_MAX_MESSAGE_BYTES)
        .max_frame_size(STREAM_WS_MAX_FRAME_BYTES)
        .on_upgrade(move |socket| async move {
            stats.ws_upgrade();
            let (inbound_tx, inbound_rx) =
                tokio::sync::mpsc::channel::<StreamInbound>(STREAM_INBOUND_CAPACITY);
            let (outbound_tx, outbound_rx) =
                tokio::sync::mpsc::channel::<StreamOutbound>(STREAM_OUTBOUND_CAPACITY);
            let read_outbound = outbound_tx.clone();
            tokio::task::spawn_blocking(move || {
                stream_session_thread(engine, inbound_rx, outbound_tx, max_seconds);
            });
            let (sink, stream) = socket.split();
            tokio::task::spawn(run_stream_write_task(
                sink,
                session_id,
                engine_name,
                outbound_rx,
                write_stats,
            ));
            run_stream_read_task(stream, inbound_tx, read_outbound, max_seconds, permit).await;
            stats.ws_close();
        })
        .into_response())
}

/// Build the HTTP router. The 50 MiB body limit applies to every route;
/// keep the router free of a bound socket so tests can drive it with
/// `tower::ServiceExt::oneshot`. Request logging follows the
/// environment (`ORIS_LOG_REQUESTS`, see `request_log`); off by default.
/// (`run` uses [`build_router_with_request_log`] directly so it can
/// announce the resolved config; this wrapper is for tests/embedders.)
#[allow(dead_code)]
pub fn build_router(state: AppState) -> Router {
    build_router_with_request_log(state, crate::request_log::RequestLogConfig::from_env())
}

/// Build the HTTP router with an explicit request-logging config
/// (tests inject a capturing sink; `run` passes the env-resolved one).
/// The Host/Origin guard resolves from the environment with no bound
/// socket (loopback hosts on any port pass): `run` uses
/// [`build_router_with_request_log_and_guard`] to name the real bind.
pub fn build_router_with_request_log(
    state: AppState,
    request_log: crate::request_log::RequestLogConfig,
) -> Router {
    build_router_with_request_log_and_guard(
        state,
        request_log,
        HostGuardConfig::from_env(None, None),
    )
}

/// Build the HTTP router with an explicit request-logging config and
/// Host/Origin guard config (see [`HostGuardConfig`]).
pub fn build_router_with_request_log_and_guard(
    state: AppState,
    request_log: crate::request_log::RequestLogConfig,
    guard: HostGuardConfig,
) -> Router {
    Router::new()
        .route("/", get(demo_page))
        .route("/health", get(health))
        .route("/healthz", get(health))
        .route("/health/ready", get(ready))
        .route("/v1/models", get(list_models))
        .route("/v1/models/{id}", get(get_model))
        .route("/v1/capabilities", get(capabilities))
        .route("/v1/audio/voices", get(list_voices))
        .route("/v1/audio/transcriptions", post(transcriptions))
        .route(
            "/v1/audio/transcriptions/stream",
            get(stream_transcriptions),
        )
        .route("/v1/audio/speech", post(speech))
        .route("/v1/stats", get(get_stats))
        .route("/v1/transcribe", post(raw_transcribe))
        .route("/v1/synthesize", post(raw_synthesize))
        .fallback(not_found)
        .layer(DefaultBodyLimit::max(MAX_BODY_BYTES))
        .layer(axum::middleware::from_fn_with_state(
            guard,
            host_origin_guard,
        ))
        .layer(axum::middleware::from_fn_with_state(
            request_log,
            crate::request_log::log_request,
        ))
        .with_state(state)
}

/// Env var listing extra allowed `Host` values (`name[:port]`, comma
/// separated) beyond loopback and the bind host.
pub const ALLOWED_HOSTS_ENV: &str = "ORIS_ALLOWED_HOSTS";
/// Env var listing extra allowed `Origin` values (comma separated,
/// compared verbatim after lowercasing and stripping a trailing
/// slash) beyond loopback and the bind host.
pub const ALLOWED_ORIGINS_ENV: &str = "ORIS_ALLOWED_ORIGINS";

/// Configuration for [`host_origin_guard`]: the loopback posture for
/// the HTTP surface (plan D3, vox access pattern) — a DNS-rebinding /
/// browser-drive-by defence, not authentication.
///
/// `Host`, when present, must name a loopback host or the specific
/// bind host, on the server port (a missing port reads as 80); when
/// bound to a wildcard address (`0.0.0.0`/`::`) any IP-literal host
/// on the server port passes. `Origin`, when present, must be an
/// http(s) origin on a loopback/bind host at the server port, or
/// match `ORIS_ALLOWED_ORIGINS` verbatim. Absent headers pass
/// (non-browser clients send neither). The WebSocket upgrade route
/// is exempt: it keeps its existing stricter loopback-Origin check.
#[derive(Clone, Debug, Default)]
pub struct HostGuardConfig {
    /// Bind host as configured (lowercased, brackets stripped);
    /// `None` when no socket is bound (tests/embedders).
    pub bind_host: Option<String>,
    /// Server port, when known. `None` skips the port check.
    pub bind_port: Option<u16>,
    /// `ORIS_ALLOWED_HOSTS` entries, lowercased (`name[:port]`).
    pub allowed_hosts: Vec<String>,
    /// `ORIS_ALLOWED_ORIGINS` entries, normalized (lowercased,
    /// trailing slash stripped).
    pub allowed_origins: Vec<String>,
}

impl HostGuardConfig {
    /// Guard for a server bound at `bind_host`/`bind_port`, with the
    /// allow-lists resolved from the environment.
    pub fn from_env(bind_host: Option<String>, bind_port: Option<u16>) -> Self {
        Self::from_env_values(
            bind_host,
            bind_port,
            std::env::var_os(ALLOWED_HOSTS_ENV),
            std::env::var_os(ALLOWED_ORIGINS_ENV),
        )
    }

    /// [`Self::from_env`] over explicit values, for testing.
    pub fn from_env_values(
        bind_host: Option<String>,
        bind_port: Option<u16>,
        allowed_hosts: Option<std::ffi::OsString>,
        allowed_origins: Option<std::ffi::OsString>,
    ) -> Self {
        Self {
            bind_host: bind_host.map(|h| normalize_bind_host(&h)),
            bind_port,
            allowed_hosts: env_list(allowed_hosts.as_deref()),
            allowed_origins: env_list(allowed_origins.as_deref())
                .into_iter()
                .map(|o| normalize_allowed_origin(&o))
                .collect(),
        }
    }

    fn port_ok(&self, effective_port: u16) -> bool {
        self.bind_port.is_none_or(|p| p == effective_port)
    }

    /// True when `host` (lowercased, brackets stripped) passes the
    /// loopback/bind/wildcard rules at `effective_port`.
    fn host_passes(&self, host: &str, effective_port: u16) -> bool {
        if !self.port_ok(effective_port) {
            return false;
        }
        if let Some(bind) = &self.bind_host
            && is_wildcard_bind(bind)
        {
            return host.parse::<IpAddr>().is_ok();
        }
        if is_loopback_host(host) {
            return true;
        }
        self.bind_host
            .as_deref()
            .is_some_and(|bind| host_equals(host, bind))
    }

    /// True when a `Host` header value is allowed.
    pub fn host_is_allowed(&self, value: &str) -> bool {
        let Some((host, port)) = split_host_port(value) else {
            return false;
        };
        let effective = port.unwrap_or(80);
        for entry in &self.allowed_hosts {
            let Some((entry_host, entry_port)) = split_host_port(entry) else {
                continue;
            };
            if !host_equals(&host, &entry_host) {
                continue;
            }
            match entry_port {
                Some(p) if p == effective => return true,
                Some(_) => continue,
                None if self.port_ok(effective) => return true,
                None => continue,
            }
        }
        self.host_passes(&host, effective)
    }

    /// True when an `Origin` header value is allowed: a verbatim
    /// env-list match, else an http(s) loopback/bind origin at the
    /// server port. `null`, `file:` and non-http(s) origins fail.
    pub fn origin_is_allowed(&self, value: &str) -> bool {
        if self
            .allowed_origins
            .iter()
            .any(|o| o == &normalize_allowed_origin(value))
        {
            return true;
        }
        let Some((scheme, authority)) = value.trim().split_once("://") else {
            return false;
        };
        let scheme = scheme.to_ascii_lowercase();
        if scheme != "http" && scheme != "https" {
            return false;
        }
        let authority = authority.split('/').next().unwrap_or("");
        let Some((host, port)) = split_host_port(authority) else {
            return false;
        };
        let effective = port.unwrap_or(if scheme == "https" { 443 } else { 80 });
        self.host_passes(&host, effective)
    }
}

fn normalize_bind_host(host: &str) -> String {
    let host = host.trim().to_ascii_lowercase();
    match host.strip_prefix('[').and_then(|h| h.strip_suffix(']')) {
        Some(stripped) => stripped.to_string(),
        None => host,
    }
}

fn env_list(value: Option<&std::ffi::OsStr>) -> Vec<String> {
    value.and_then(|v| v.to_str()).map_or_else(Vec::new, |s| {
        s.split(',')
            .map(|item| item.trim().to_ascii_lowercase())
            .filter(|item| !item.is_empty())
            .collect()
    })
}

/// Normalized verbatim origin comparison form: trimmed, trailing
/// slashes stripped, whole value lowercased (vox pattern).
fn normalize_allowed_origin(value: &str) -> String {
    value.trim().trim_end_matches('/').to_ascii_lowercase()
}

/// Split a `host[:port]` authority (IPv6 in brackets) into a
/// lowercased host and optional port. `None` on malformed input
/// (empty host, unparseable port, junk after `]`).
fn split_host_port(value: &str) -> Option<(String, Option<u16>)> {
    let value = value.trim().to_ascii_lowercase();
    if value.is_empty() {
        return None;
    }
    if let Some(rest) = value.strip_prefix('[') {
        let end = rest.find(']')?;
        let host = &rest[..end];
        if host.is_empty() {
            return None;
        }
        let tail = &rest[end + 1..];
        if tail.is_empty() {
            return Some((host.to_string(), None));
        }
        return Some((host.to_string(), Some(parse_port(tail.strip_prefix(':')?)?)));
    }
    if value.matches(':').count() == 1 {
        let (host, port) = value.split_once(':')?;
        if host.is_empty() {
            return None;
        }
        return Some((host.to_string(), Some(parse_port(port)?)));
    }
    // No colon, or a bare IPv6 literal: the host with no port.
    Some((value, None))
}

fn parse_port(value: &str) -> Option<u16> {
    if value.is_empty() {
        return None;
    }
    value.parse().ok()
}

fn host_equals(a: &str, b: &str) -> bool {
    a == b
        || (a
            .parse::<IpAddr>()
            .is_ok_and(|ip| Some(ip) == b.parse::<IpAddr>().ok()))
}

fn is_wildcard_bind(host: &str) -> bool {
    host == "0.0.0.0" || host == "::"
}

fn add_nosniff(response: &mut Response) {
    response.headers_mut().insert(
        HeaderName::from_static("x-content-type-options"),
        HeaderValue::from_static("nosniff"),
    );
}

fn guard_reject(code: &'static str, message: String) -> Response {
    let mut response = ApiError::with_code(StatusCode::FORBIDDEN, code, message).into_response();
    add_nosniff(&mut response);
    response
}

/// Host/Origin guard middleware (see [`HostGuardConfig`]). Applied
/// to the HTTP routes only: the WebSocket upgrade path is skipped
/// here and keeps the handler's own Origin check. Every response
/// leaving the guard (pass or reject) carries
/// `X-Content-Type-Options: nosniff`.
async fn host_origin_guard(
    State(config): State<HostGuardConfig>,
    req: Request,
    next: axum::middleware::Next,
) -> Response {
    if req.uri().path() != "/v1/audio/transcriptions/stream" {
        if let Some(host) = req.headers().get(header::HOST) {
            let allowed = host.to_str().is_ok_and(|h| config.host_is_allowed(h));
            if !allowed {
                return guard_reject(
                    "host_not_allowed",
                    format!(
                        "Host {:?} is not allowed; expected a loopback or bind host \
                         on the server port (or list it in {ALLOWED_HOSTS_ENV})",
                        host.to_str().unwrap_or("<invalid>")
                    ),
                );
            }
        }
        if let Some(origin) = req.headers().get(header::ORIGIN) {
            let allowed = origin.to_str().is_ok_and(|o| config.origin_is_allowed(o));
            if !allowed {
                return guard_reject(
                    "origin_not_allowed",
                    format!(
                        "Origin {:?} is not allowed; expected an http(s) loopback \
                         or bind origin on the server port (or list it in \
                         {ALLOWED_ORIGINS_ENV})",
                        origin.to_str().unwrap_or("<invalid>")
                    ),
                );
            }
        }
    }
    let mut response = next.run(req).await;
    add_nosniff(&mut response);
    response
}

fn is_loopback_host(host: &str) -> bool {
    host == "localhost" || host.parse::<IpAddr>().is_ok_and(|ip| ip.is_loopback())
}

/// Usable CPUs for engine threads: `available_parallelism` (cgroup /
/// affinity aware), falling back to "unbounded" when the platform
/// cannot report it, so an unknown host is never clamped blindly.
fn usable_cpus() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(usize::MAX)
}

/// Pure clamp behind [`effective_threads`]: `(effective, was_clamped)`.
/// `requested == 0` passes through untouched so the existing
/// positive-value errors downstream still fire; `available == 0`
/// (unreportable) likewise never clamps.
fn clamp_threads(requested: u32, available: usize) -> (u32, bool) {
    if requested == 0 || available == 0 {
        return (requested, false);
    }
    let cap = u32::try_from(available).unwrap_or(u32::MAX);
    if requested > cap {
        (cap, true)
    } else {
        (requested, false)
    }
}

/// Effective engine thread count for `--threads requested`: clamped
/// to the usable CPU count, with a stderr WARNING when clamped.
/// Calling this on an already-clamped value is a no-op (no second
/// warning), so entry points and loaders can both apply it.
pub(crate) fn effective_threads(requested: u32) -> u32 {
    let available = usable_cpus();
    let (effective, clamped) = clamp_threads(requested, available);
    if clamped {
        eprintln!(
            "WARNING: --threads {requested} exceeds usable CPUs ({available}); \
             clamping engine threads to {effective}. Engine threads (sherpa \
             num_threads / rayon pool) run alongside tokio's worker pool \
             (one worker per CPU by default, running HTTP/IO) and \
             spawn_blocking tasks, so oversubscription starves the serving \
             path. Leaving a core free helps: on the 6-core benchmark host \
             --threads 4 was the sweet spot"
        );
    }
    effective
}

/// Text synthesized by [`warmup_engine`]: short enough to be cheap,
/// long enough to drive the full TTS path.
const WARMUP_TEXT: &str = "Hello.";

/// Duration of the noise clip transcribed by [`warmup_engine`].
const WARMUP_STT_SECONDS: u32 = 1;

/// Outcome of one warmup pass. `None` timings mean that step was
/// skipped (capability or voice absent) or failed; failures are
/// logged and never abort startup, because warmup is a latency
/// optimization, not a readiness requirement.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
struct WarmupReport {
    synth_ms: Option<u128>,
    synth_samples: usize,
    transcribe_ms: Option<u128>,
    transcript_chars: usize,
}

/// One second of deterministic white noise at `sample_rate` Hz,
/// amplitude at most 0.1. Deterministic (fixed-seed LCG) so warmup
/// cost and input are reproducible; noise rather than silence so the
/// STT path runs a real decode instead of an early empty-result exit.
fn warmup_noise(sample_rate: u32, seconds: u32) -> Audio16kMono {
    let mut state: u32 = 0x1234_5678;
    let samples = (0..sample_rate.saturating_mul(seconds))
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((state >> 8) as f32 / 16_777_215.0 - 0.5) * 0.2
        })
        .collect();
    Audio16kMono { samples }
}

/// Run one tiny synthesis ("Hello." with `default_voice`, else the
/// engine's first voice) and one short noise transcription against
/// `engine`, logging each step's wall time. Each step is attempted
/// independently: a failed or skipped synthesis still warms STT and
/// vice versa. Blocking; callers run it on a blocking thread.
fn warmup_engine(engine: &dyn Engine, default_voice: Option<&str>) -> WarmupReport {
    let mut report = WarmupReport::default();
    let info = engine.info();

    if info.tts_sample_rate.is_some() {
        let voice = default_voice
            .filter(|v| !v.is_empty())
            .map(str::to_string)
            .or_else(|| engine.voices().first().map(|v| v.id.clone()));
        match voice {
            Some(voice) => {
                let started = std::time::Instant::now();
                match engine.synthesize(WARMUP_TEXT, &voice, &SynthOpts::default()) {
                    Ok(audio) => {
                        report.synth_ms = Some(started.elapsed().as_millis());
                        report.synth_samples = audio.samples.len();
                        eprintln!(
                            "oris serve: warmup synth {WARMUP_TEXT:?} voice={voice} \
                             took {} ms ({} samples @ {} Hz)",
                            report.synth_ms.unwrap_or_default(),
                            audio.samples.len(),
                            audio.sample_rate
                        );
                    }
                    Err(e) => eprintln!(
                        "oris serve: WARNING: warmup synth failed ({e}); continuing startup"
                    ),
                }
            }
            None => eprintln!("oris serve: warmup synth skipped (engine has no voices)"),
        }
    }

    if info.stt_sample_rate > 0 {
        let audio = warmup_noise(info.stt_sample_rate, WARMUP_STT_SECONDS);
        let started = std::time::Instant::now();
        match engine.transcribe(&audio, &TranscribeOpts::default()) {
            Ok(transcript) => {
                report.transcribe_ms = Some(started.elapsed().as_millis());
                report.transcript_chars = transcript.text.len();
                eprintln!(
                    "oris serve: warmup transcribe {} s white noise took {} ms \
                     ({} transcript chars)",
                    WARMUP_STT_SECONDS,
                    report.transcribe_ms.unwrap_or_default(),
                    transcript.text.len()
                );
            }
            Err(e) => {
                eprintln!("oris serve: WARNING: warmup transcribe failed ({e}); continuing startup")
            }
        }
    }
    report
}

fn load_engine(
    engine_arg: EngineArg,
    threads: u32,
    models_dir: &std::path::Path,
) -> Result<Arc<dyn Engine>, String> {
    let threads = effective_threads(threads);
    let threads =
        i32::try_from(threads).map_err(|_| format!("--threads {threads} is too large"))?;
    match engine_arg {
        EngineArg::Sherpa => {
            #[cfg(feature = "sherpa")]
            {
                let engine = oris_sherpa::SherpaEngine::load_partial(models_dir, threads)
                    .map_err(|e| e.to_string())?;
                Ok(Arc::new(engine))
            }
            #[cfg(not(feature = "sherpa"))]
            {
                let _ = (models_dir, threads);
                Err("engine `sherpa` is not available in this build; \
                     rebuild with default features (`cargo build --release`)"
                    .to_string())
            }
        }
        EngineArg::Nspeech => {
            #[cfg(feature = "nspeech")]
            {
                let engine = oris_nspeech::NspeechEngine::load_partial(models_dir, threads)
                    .map_err(|e| e.to_string())?;
                Ok(Arc::new(engine))
            }
            #[cfg(not(feature = "nspeech"))]
            {
                let _ = (models_dir, threads);
                Err("engine `nspeech` is not available in this build (501); \
                     rebuild with `--features nspeech` \
                     (`cargo build --release --features nspeech`)"
                    .to_string())
            }
        }
    }
}

/// Registry models the sherpa engine needs to load: whisper STT, Kokoro
/// TTS, and the lexicon Kokoro requires alongside it. The streaming
/// Zipformer and silero VAD entries are optional and stay out.
const SHERPA_REQUIRED_MODELS: [&str; 3] = [
    "sherpa-whisper-tiny-en",
    "sherpa-kokoro-int8-en",
    "sherpa-lexicon-en-us",
];

fn validate_auto_offline(auto: bool, offline: bool) -> Result<(), String> {
    if auto && offline {
        return Err("--auto and --offline conflict: --auto downloads missing \
                    models, which requires network access; drop one of the flags"
            .to_string());
    }
    Ok(())
}

/// Registry models `engine` needs before it can load. For nspeech these
/// are every `nspeech-*` entry: the moonshine set, the kokoro set, the
/// phonemizer dictionaries, and the silero VAD pair, matching the files
/// the nspeech loader requires under `nspeech/`.
fn required_models(engine: EngineArg) -> Vec<&'static models::ModelInfo> {
    match engine {
        EngineArg::Sherpa => SHERPA_REQUIRED_MODELS
            .iter()
            .filter_map(|name| models::find(name))
            .collect(),
        EngineArg::Nspeech => models::REGISTRY
            .iter()
            .filter(|m| m.name.starts_with("nspeech-"))
            .collect(),
    }
}

fn missing_required_models(
    engine: EngineArg,
    models_dir: &std::path::Path,
) -> Vec<&'static models::ModelInfo> {
    required_models(engine)
        .into_iter()
        .filter(|info| !info.is_downloaded(models_dir))
        .collect()
}

/// Download one model with progress on stderr, mirroring
/// `oris models download`: percent updates in place while bytes arrive,
/// then a completion line. Errors keep the `oris_core::models::download`
/// wording, including the 404 assets-v1 hint.
fn download_model_with_progress(
    info: &models::ModelInfo,
    models_dir: &std::path::Path,
    offline: bool,
) -> Result<(), String> {
    let mut last_pct: Option<u64> = None;
    let mut progress = |downloaded: u64, total: u64| {
        let pct = downloaded
            .checked_mul(100)
            .and_then(|n| n.checked_div(total))
            .unwrap_or(0);
        if last_pct != Some(pct) {
            last_pct = Some(pct);
            eprint!("\r{}: {downloaded}/{total} bytes ({pct}%)", info.name);
            let _ = std::io::stderr().flush();
        }
    };
    models::download(info, models_dir, offline, &mut progress).map_err(|e| e.to_string())?;
    if last_pct.is_some() {
        eprintln!();
    }
    eprintln!("{}: downloaded ({} bytes)", info.name, info.bytes);
    Ok(())
}

/// Download every required model for `engine` that `is_downloaded`
/// reports missing, in registry order, returning the models fetched.
/// Offline downloads nothing. The download step is injected so tests
/// can stub it; production passes [`download_model_with_progress`].
fn auto_bootstrap<F>(
    engine: EngineArg,
    models_dir: &std::path::Path,
    offline: bool,
    mut download: F,
) -> Result<Vec<&'static models::ModelInfo>, String>
where
    F: FnMut(&models::ModelInfo, &std::path::Path, bool) -> Result<(), String>,
{
    if offline {
        return Ok(Vec::new());
    }
    let missing = missing_required_models(engine, models_dir);
    for info in &missing {
        eprintln!(
            "oris serve: --auto: downloading missing model `{}` ({} bytes) into {}",
            info.name,
            info.bytes,
            models_dir.display()
        );
        download(info, models_dir, offline)?;
    }
    Ok(missing)
}

/// Registry model loaded for offline (batch) STT by each engine.
fn valid_stt_model(engine: EngineArg) -> &'static str {
    match engine {
        EngineArg::Sherpa => "sherpa-whisper-tiny-en",
        EngineArg::Nspeech => "nspeech-moonshine",
    }
}

/// Registry model loaded for TTS by each engine.
fn valid_tts_model(engine: EngineArg) -> &'static str {
    match engine {
        EngineArg::Sherpa => "sherpa-kokoro-int8-en",
        EngineArg::Nspeech => "nspeech-kokoro",
    }
}

/// Sherpa streaming Zipformers: registry STT entries, but for the
/// streaming route only — never the offline/batch STT model `--stt-model`
/// selects.
const STREAMING_ONLY_STT_MODELS: [&str; 2] = [
    "sherpa-streaming-zipformer-en-20M-2023-02-17",
    "sherpa-streaming-zipformer-en-2023-06-26",
];

fn engine_arg_name(engine: EngineArg) -> &'static str {
    match engine {
        EngineArg::Sherpa => "sherpa",
        EngineArg::Nspeech => "nspeech",
    }
}

fn validate_named_model(
    flag: &'static str,
    kind: models::ModelKind,
    engine: EngineArg,
    name: &str,
) -> Result<(), String> {
    let valid = match kind {
        models::ModelKind::Stt => valid_stt_model(engine),
        _ => valid_tts_model(engine),
    };
    if name == valid {
        return Ok(());
    }
    let kind_label = kind.as_str();
    let engine_name = engine_arg_name(engine);
    let valid_list = format!("valid {kind_label} model(s) for engine `{engine_name}`: {valid}");
    if kind == models::ModelKind::Stt && STREAMING_ONLY_STT_MODELS.contains(&name) {
        return Err(format!(
            "{flag} `{name}` is a streaming-only STT model and cannot be used as the \
             offline/batch STT model for engine `{engine_name}`; {valid_list}; \
             run `oris models list`"
        ));
    }
    if let Some(info) = models::find(name) {
        // Known registry name, wrong selection: name the mismatch.
        let other_engine = match engine {
            EngineArg::Sherpa => EngineArg::Nspeech,
            EngineArg::Nspeech => EngineArg::Sherpa,
        };
        let other_valid = match kind {
            models::ModelKind::Stt => valid_stt_model(other_engine),
            _ => valid_tts_model(other_engine),
        };
        let same_engine_other_kind = match kind {
            models::ModelKind::Stt => valid_tts_model(engine),
            _ => valid_stt_model(engine),
        };
        let why = if name == other_valid {
            format!(
                "`{name}` is the {kind_label} model for engine `{}`, not `{engine_name}`",
                engine_arg_name(other_engine)
            )
        } else if name == same_engine_other_kind {
            format!(
                "`{name}` is a {} model, not a {kind_label} model (engine `{engine_name}`)",
                info.kind.as_str()
            )
        } else {
            format!(
                "`{name}` is a registry `{}` entry, not a loadable {kind_label} model \
                 for engine `{engine_name}`",
                info.kind.as_str()
            )
        };
        return Err(format!(
            "{flag} mismatch: {why}; {valid_list}; \
             run `oris models list`"
        ));
    }
    Err(format!(
        "unknown model `{name}` for {flag}: {valid_list}; run `oris models list`"
    ))
}

/// Validate `--stt-model`/`--tts-model` against the registry names each
/// engine actually loads. `None` keeps the engine default.
fn validate_named_models(
    engine: EngineArg,
    stt_model: Option<&str>,
    tts_model: Option<&str>,
) -> Result<(), String> {
    if let Some(name) = stt_model {
        validate_named_model("--stt-model", models::ModelKind::Stt, engine, name)?;
    }
    if let Some(name) = tts_model {
        validate_named_model("--tts-model", models::ModelKind::Tts, engine, name)?;
    }
    Ok(())
}

/// Bind first, then load the chosen engine (on a blocking task) and
/// serve until a shutdown signal (graceful shutdown). Binding before
/// loading means a port conflict fails fast, before any model work,
/// and `/health` answers (200) while `/health/ready` reports 503
/// until the load (and requested warmup) completes and the engine is
/// published into the slot; a load failure stops the listener and
/// returns the error without serving traffic.
pub async fn run(args: ServeArgs, models_dir: Option<PathBuf>) -> Result<(), String> {
    if args.max_stream_sessions == 0 {
        return Err("--max-stream-sessions must be positive, got 0".to_string());
    }
    if args.stream_max_seconds == 0 {
        return Err("--stream-max-seconds must be positive, got 0".to_string());
    }
    let env = crate::config::EnvConfig::from_env();
    let xdg = std::env::var_os("XDG_CONFIG_HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    let home = std::env::var_os("HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    let config_path = crate::config::discover_config_path(
        args.config.as_deref(),
        env.config.as_deref(),
        std::path::Path::new("."),
        xdg.as_deref(),
        home.as_deref(),
    )?;
    let file = match &config_path {
        Some(path) => {
            eprintln!("oris serve: using config file {}", path.display());
            crate::config::load_config_file(path)?
        }
        None => crate::config::FileConfig::default(),
    };
    if let (Some(path), Some(tune)) = (&config_path, &file.tune) {
        eprintln!(
            "oris serve: [tune] profile in {}: engine={:?} stt_model={:?} \
             stt_rtf={:?} stt_word_accuracy={:?} tts_model={:?} tts_rtf={:?} \
             measured_unix={:?} machine={:?} (from `oris tune`; informational only)",
            path.display(),
            tune.engine,
            tune.stt_model,
            tune.stt_rtf,
            tune.stt_word_accuracy,
            tune.tts_model,
            tune.tts_rtf,
            tune.measured_unix,
            tune.machine
        );
    }
    let resolved = resolve_serve_config(&args, models_dir, &env, &file)?;
    let models_dir = resolved.models_dir.clone();
    validate_named_models(
        resolved.engine,
        args.stt_model.as_deref(),
        args.tts_model.as_deref(),
    )?;
    if let Some(name) = &args.stt_model {
        eprintln!("oris serve: --stt-model {name}");
    }
    if let Some(name) = &args.tts_model {
        eprintln!("oris serve: --tts-model {name}");
    }

    #[cfg(not(feature = "nspeech"))]
    if resolved.engine == EngineArg::Nspeech {
        return Err("engine `nspeech` is not available in this build (501); \
             rebuild with `--features nspeech` \
             (`cargo build --release --features nspeech`)"
            .to_string());
    }
    validate_auto_offline(resolved.auto, args.offline)?;

    if !is_loopback_host(&resolved.host) {
        eprintln!(
            "WARNING: binding {}:{} (non-loopback): the server has no \
             authentication in v0.1.0; anyone who can reach it can use it",
            resolved.host, resolved.port
        );
    }

    let effective_threads = effective_threads(resolved.threads);
    eprintln!(
        "oris serve: loading {:?} engine from {} ({} thread(s))...",
        resolved.engine,
        models_dir.display(),
        effective_threads
    );
    let engine_kind = resolved.engine;
    let thread_count = effective_threads;
    let models_dir_path = models_dir.clone();

    // Bind first (see the doc comment): the listener serves health
    // probes with ready=false while the engine loads below.
    let addr = format!("{}:{}", resolved.host, resolved.port);
    let listener = tokio::net::TcpListener::bind(&addr)
        .await
        .map_err(|e| format!("binding {addr}: {e}"))?;
    eprintln!("oris serve: listening on http://{addr} (loading)");

    let ready = Arc::new(AtomicBool::new(false));
    let slot = Arc::new(EngineSlot::new(engine_kind));
    let mut state = AppState::new(slot.clone(), Arc::clone(&ready));
    state.default_voice = resolved.voice.clone();
    state.models_dir = models_dir_path;
    state.stream_sessions = Arc::new(tokio::sync::Semaphore::new(args.max_stream_sessions));
    state.max_stream_sessions = args.max_stream_sessions;
    state.stream_max_seconds = args.stream_max_seconds;

    let request_log = crate::request_log::RequestLogConfig::from_env();
    if request_log.enabled {
        eprintln!(
            "oris serve: request logging enabled ({}){}",
            crate::request_log::LOG_REQUESTS_ENV,
            if request_log.include_health {
                " including /health probes"
            } else {
                " (health probes excluded)"
            }
        );
    }

    let ready_shutdown = Arc::clone(&ready);
    let (shutdown_tx, mut shutdown_rx) = tokio::sync::oneshot::channel::<()>();
    let guard = HostGuardConfig::from_env(Some(resolved.host.clone()), Some(resolved.port));
    let serving = axum::serve(
        listener,
        build_router_with_request_log_and_guard(state, request_log, guard),
    )
    .with_graceful_shutdown(async move {
        shutdown_signal().await;
        ready_shutdown.store(false, Ordering::SeqCst);
        eprintln!("oris serve: shutdown signal received, shutting down");
        let _ = shutdown_tx.send(());
    });
    let mut serving_task = tokio::spawn(async move { serving.await });

    let load_result = async move {
        if resolved.auto {
            let auto_dir = models_dir.clone();
            let auto_engine = resolved.engine;
            let auto_offline = args.offline;
            tokio::task::spawn_blocking(move || {
                auto_bootstrap(
                    auto_engine,
                    &auto_dir,
                    auto_offline,
                    download_model_with_progress,
                )
            })
            .await
            .map_err(|e| format!("auto-bootstrap task failed: {e}"))??;
        }
        let engine = tokio::task::spawn_blocking(move || {
            load_engine(engine_kind, thread_count, &models_dir)
        })
        .await
        .map_err(|e| format!("engine load task failed: {e}"))??;

        if args.warmup {
            eprintln!("oris serve: warming up engine (--warmup)...");
            let warm_engine = Arc::clone(&engine);
            let warm_voice = resolved.voice.clone();
            let joined = tokio::task::spawn_blocking(move || {
                warmup_engine(&*warm_engine, warm_voice.as_deref())
            })
            .await;
            match joined {
                Ok(report) => eprintln!(
                    "oris serve: warmup done (synth_ms={:?}, transcribe_ms={:?})",
                    report.synth_ms, report.transcribe_ms
                ),
                Err(e) => {
                    eprintln!("oris serve: WARNING: warmup task failed ({e}); continuing startup")
                }
            }
        }
        Ok::<Arc<dyn Engine>, String>(engine)
    }
    .await;
    let engine = match load_result {
        Ok(engine) => engine,
        Err(err) => {
            serving_task.abort();
            let _ = serving_task.await;
            return Err(err);
        }
    };
    slot.set(engine);
    ready.store(true, Ordering::SeqCst);
    eprintln!("oris serve: listening on http://{addr} (ready)");

    // Bound only the graceful drain, starting when the shutdown
    // signal fires (signalled on `shutdown_rx` by the graceful
    // shutdown future above): idle exits stay prompt, but a stuck
    // connection must not hold the process open forever. The timeout
    // must not cover normal serving, or a healthy server would be
    // killed 30 seconds after becoming ready.
    tokio::select! {
        result = &mut serving_task => match result {
            Ok(Ok(())) => Ok(()),
            Ok(Err(e)) => Err(format!("serving: {e}")),
            Err(e) => Err(format!("serving task failed: {e}")),
        },
        _ = &mut shutdown_rx => {
            match tokio::time::timeout(Duration::from_secs(30), &mut serving_task).await {
                Ok(Ok(Ok(()))) => Ok(()),
                Ok(Ok(Err(e))) => Err(format!("serving: {e}")),
                Ok(Err(e)) => Err(format!("serving task failed: {e}")),
                Err(_) => {
                    eprintln!("oris serve: shutdown timeout; forcing exit");
                    std::process::exit(0);
                }
            }
        }
    }
}

/// Effective `oris serve` settings after applying flag > env > file >
/// default precedence to every key.
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedServeConfig {
    pub engine: EngineArg,
    pub host: String,
    pub port: u16,
    pub threads: u32,
    pub models_dir: PathBuf,
    pub voice: Option<String>,
    pub auto: bool,
}

fn parse_engine_name(value: &str, source: &str) -> Result<EngineArg, String> {
    match value.trim().to_ascii_lowercase().as_str() {
        "sherpa" => Ok(EngineArg::Sherpa),
        "nspeech" => Ok(EngineArg::Nspeech),
        other => Err(format!(
            "{source}: unknown engine `{other}` (expected `sherpa` or `nspeech`)"
        )),
    }
}

fn parse_bool_value(value: &str, source: &str) -> Result<bool, String> {
    match value.trim().to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" | "on" => Ok(true),
        "false" | "0" | "no" | "off" => Ok(false),
        other => Err(format!(
            "{source}: invalid boolean `{other}` (expected true/false)"
        )),
    }
}

/// Apply precedence flag > env > `oris.yaml` file > built-in default
/// for every serve key. `models_dir_flag` is the global `--models-dir`.
pub fn resolve_serve_config(
    args: &ServeArgs,
    models_dir_flag: Option<PathBuf>,
    env: &crate::config::EnvConfig,
    file: &crate::config::FileConfig,
) -> Result<ResolvedServeConfig, String> {
    let engine = match (args.engine, &env.engine, &file.engine) {
        (Some(v), _, _) => v,
        (None, Some(v), _) => parse_engine_name(v, "ORIS_ENGINE")?,
        (None, None, Some(v)) => parse_engine_name(v, "config `engine`")?,
        (None, None, None) => EngineArg::Sherpa,
    };
    let host = match (&args.host, &env.host, &file.host) {
        (Some(v), _, _) => v.clone(),
        (None, Some(v), _) => v.clone(),
        (None, None, Some(v)) => v.clone(),
        (None, None, None) => "127.0.0.1".to_string(),
    };
    if host.trim().is_empty() {
        return Err("host must not be empty".to_string());
    }
    let port = match (args.port, &env.port, file.port) {
        (Some(v), _, _) => v,
        (None, Some(v), _) => v
            .trim()
            .parse::<u16>()
            .map_err(|_| format!("ORIS_PORT: invalid port `{v}` (expected 1-65535)"))?,
        (None, None, Some(v)) => v,
        (None, None, None) => 18080,
    };
    if port == 0 {
        return Err("port must be in 1..=65535, got 0".to_string());
    }
    let threads = match (args.threads, &env.threads, file.threads) {
        (Some(v), _, _) => v,
        (None, Some(v), _) => v
            .trim()
            .parse::<u32>()
            .map_err(|_| format!("ORIS_THREADS: invalid thread count `{v}`"))?,
        (None, None, Some(v)) => v,
        (None, None, None) => 4,
    };
    if threads == 0 {
        return Err("threads must be positive, got 0".to_string());
    }
    let models_dir = match (models_dir_flag, &env.models_dir, &file.models_dir) {
        (Some(v), _, _) => v,
        (None, Some(v), _) => v.clone(),
        (None, None, Some(v)) => v.clone(),
        (None, None, None) => PathBuf::from("./models"),
    };
    let voice = args
        .voice
        .clone()
        .or_else(|| env.voice.clone())
        .or_else(|| file.voice.clone());
    let auto = match (args.auto, &env.auto, file.auto) {
        (Some(v), _, _) => v,
        (None, Some(v), _) => parse_bool_value(v, "ORIS_AUTO")?,
        (None, None, Some(v)) => v,
        (None, None, None) => false,
    };
    Ok(ResolvedServeConfig {
        engine,
        host,
        port,
        threads,
        models_dir,
        voice,
        auto,
    })
}

/// Resolve on Ctrl-C, and on SIGTERM where the platform has it.
async fn shutdown_signal() {
    #[cfg(unix)]
    {
        let mut sigterm =
            match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
                Ok(sigterm) => sigterm,
                Err(e) => {
                    eprintln!("oris serve: cannot install SIGTERM handler ({e}); Ctrl-C only");
                    let _ = tokio::signal::ctrl_c().await;
                    return;
                }
            };
        tokio::select! {
            result = tokio::signal::ctrl_c() => {
                let _ = result;
            }
            _ = sigterm.recv() => {}
        }
    }
    #[cfg(not(unix))]
    {
        let _ = tokio::signal::ctrl_c().await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clamp_threads_caps_at_available_and_reports_it() {
        assert_eq!(clamp_threads(99, 6), (6, true));
        assert_eq!(clamp_threads(7, 6), (6, true));
        assert_eq!(clamp_threads(6, 6), (6, false));
        assert_eq!(clamp_threads(4, 6), (4, false));
        assert_eq!(clamp_threads(1, 1), (1, false));
        assert_eq!(clamp_threads(2, 1), (1, true));
    }

    #[test]
    fn clamp_threads_passes_zero_and_unknown_availability_through() {
        // Zero must survive so callers keep their positive-value errors.
        assert_eq!(clamp_threads(0, 6), (0, false));
        // Unreportable availability (0 / huge) never clamps.
        assert_eq!(clamp_threads(99, 0), (99, false));
        assert_eq!(clamp_threads(99, usize::MAX), (99, false));
    }

    #[test]
    fn effective_threads_never_exceeds_usable_cpus() {
        let available = usable_cpus();
        for requested in [1, 4, 99, u32::MAX] {
            let effective = effective_threads(requested);
            assert!(
                effective <= u32::try_from(available).unwrap_or(u32::MAX),
                "requested {requested} gave effective {effective} above usable {available}"
            );
            assert!(effective >= 1);
        }
        // Idempotent: an already-effective value is not re-clamped.
        let once = effective_threads(99);
        assert_eq!(effective_threads(once), once);
    }
    use axum::body::Body;
    use axum::http::{Request, StatusCode};
    use oris_core::{EngineInfo, StreamingSttSession, SynthAudio, Transcript, VoiceInfo};
    use tower::ServiceExt;

    /// Fixed stub: transcribe echoes a fixed text (plus the language
    /// from `TranscribeOpts`, when one was forwarded), synthesize
    /// returns 0.1 s at 24 kHz; unknown voices get `UnknownVoice`.
    struct StubEngine;

    impl Engine for StubEngine {
        fn name(&self) -> &str {
            "stub"
        }
        fn info(&self) -> EngineInfo {
            EngineInfo {
                stt_sample_rate: 16_000,
                tts_sample_rate: Some(24_000),
                streaming_stt: false,
                stt_available: true,
                tts_available: true,
            }
        }
        fn voices(&self) -> Vec<VoiceInfo> {
            vec![
                VoiceInfo {
                    id: "voice-a".into(),
                    name: "Voice A".into(),
                },
                VoiceInfo {
                    id: "voice-b".into(),
                    name: "Voice B".into(),
                },
            ]
        }
        fn transcribe(
            &self,
            _audio: &Audio16kMono,
            opts: &TranscribeOpts,
        ) -> Result<Transcript, EngineError> {
            let text = match &opts.language {
                Some(language) => format!("hello from stub ({language})"),
                None => "hello from stub".to_string(),
            };
            Ok(Transcript {
                text,
                engine_ms: 1,
                words: Vec::new(),
                segments: Vec::new(),
            })
        }
        fn synthesize(
            &self,
            _text: &str,
            voice: &str,
            _opts: &SynthOpts,
        ) -> Result<SynthAudio, EngineError> {
            match voice {
                "voice-a" | "voice-b" => Ok(SynthAudio {
                    samples: (0..2_400).map(|i| ((i % 240) as f32) / 240.0).collect(),
                    sample_rate: 24_000,
                }),
                other => Err(EngineError::UnknownVoice(other.to_string())),
            }
        }
    }

    struct CountingEngine {
        synth_calls: std::sync::Mutex<Vec<(String, String)>>,
        transcribe_calls: std::sync::Mutex<Vec<usize>>,
        fail_synth: bool,
    }

    impl CountingEngine {
        fn new(fail_synth: bool) -> Self {
            Self {
                synth_calls: std::sync::Mutex::new(Vec::new()),
                transcribe_calls: std::sync::Mutex::new(Vec::new()),
                fail_synth,
            }
        }
    }

    impl Engine for CountingEngine {
        fn name(&self) -> &str {
            "counting"
        }
        fn info(&self) -> EngineInfo {
            EngineInfo {
                stt_sample_rate: 16_000,
                tts_sample_rate: Some(24_000),
                streaming_stt: false,
                stt_available: true,
                tts_available: true,
            }
        }
        fn voices(&self) -> Vec<VoiceInfo> {
            vec![
                VoiceInfo {
                    id: "voice-a".into(),
                    name: "Voice A".into(),
                },
                VoiceInfo {
                    id: "voice-b".into(),
                    name: "Voice B".into(),
                },
            ]
        }
        fn transcribe(
            &self,
            audio: &Audio16kMono,
            _opts: &TranscribeOpts,
        ) -> Result<Transcript, EngineError> {
            self.transcribe_calls
                .lock()
                .unwrap()
                .push(audio.samples.len());
            Ok(Transcript {
                text: "noise".to_string(),
                engine_ms: 1,
                words: Vec::new(),
                segments: Vec::new(),
            })
        }
        fn synthesize(
            &self,
            text: &str,
            voice: &str,
            _opts: &SynthOpts,
        ) -> Result<SynthAudio, EngineError> {
            self.synth_calls
                .lock()
                .unwrap()
                .push((text.to_string(), voice.to_string()));
            if self.fail_synth || !matches!(voice, "voice-a" | "voice-b") {
                return Err(EngineError::UnknownVoice(voice.to_string()));
            }
            Ok(SynthAudio {
                samples: vec![0.0; 2_400],
                sample_rate: 24_000,
            })
        }
    }

    #[test]
    fn warmup_synths_hello_with_default_voice_and_transcribes_noise() {
        let engine = CountingEngine::new(false);
        let report = warmup_engine(&engine, None);
        assert!(report.synth_ms.is_some(), "{report:?}");
        assert_eq!(report.synth_samples, 2_400);
        assert!(report.transcribe_ms.is_some(), "{report:?}");
        assert_eq!(report.transcript_chars, "noise".len());
        assert_eq!(
            engine.synth_calls.lock().unwrap().clone(),
            vec![("Hello.".to_string(), "voice-a".to_string())],
            "no CLI voice must fall back to voices()[0]"
        );
        assert_eq!(
            engine.transcribe_calls.lock().unwrap().clone(),
            vec![16_000],
            "warmup STT input must be 1 s at the engine STT rate"
        );
    }

    #[test]
    fn warmup_explicit_voice_overrides_first_voice() {
        let engine = CountingEngine::new(false);
        let report = warmup_engine(&engine, Some("voice-b"));
        assert!(report.synth_ms.is_some(), "{report:?}");
        assert_eq!(
            engine.synth_calls.lock().unwrap().clone(),
            vec![("Hello.".to_string(), "voice-b".to_string())]
        );
    }

    #[test]
    fn warmup_synth_failure_still_warms_stt_and_reports_none() {
        let engine = CountingEngine::new(true);
        let report = warmup_engine(&engine, Some("voice-a"));
        assert_eq!(report.synth_ms, None, "{report:?}");
        assert_eq!(report.synth_samples, 0);
        assert!(report.transcribe_ms.is_some(), "{report:?}");
        assert_eq!(engine.synth_calls.lock().unwrap().len(), 1);
        assert_eq!(
            engine.transcribe_calls.lock().unwrap().clone(),
            vec![16_000]
        );
    }

    #[test]
    fn warmup_noise_is_deterministic_bounded_and_nonconstant() {
        let a = warmup_noise(16_000, 1);
        let b = warmup_noise(16_000, 1);
        assert_eq!(a.samples.len(), 16_000);
        assert_eq!(a.samples, b.samples);
        assert!(
            a.samples.iter().all(|s| s.abs() <= 0.1),
            "noise amplitude must stay within 0.1"
        );
        assert!(
            a.samples.windows(2).any(|w| w[0] != w[1]),
            "noise must not be constant (that would be a tone/silence)"
        );
        assert_eq!(warmup_noise(16_000, 2).samples.len(), 32_000);
    }

    fn router(ready: bool) -> Router {
        build_router(AppState::new(
            Arc::new(StubEngine),
            Arc::new(AtomicBool::new(ready)),
        ))
    }

    fn stub_state() -> AppState {
        AppState::new(Arc::new(StubEngine), Arc::new(AtomicBool::new(true)))
    }

    struct AutoTempDir(PathBuf);

    impl AutoTempDir {
        fn new(tag: &str) -> Self {
            let dir =
                std::env::temp_dir().join(format!("oris-auto-test-{}-{tag}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            AutoTempDir(dir)
        }
        fn path(&self) -> &std::path::Path {
            &self.0
        }
    }

    impl Drop for AutoTempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn fake_downloaded(dir: &std::path::Path, info: &models::ModelInfo) {
        for file in info.files {
            let path = dir.join(file.path);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::File::create(&path)
                .unwrap()
                .set_len(file.bytes)
                .unwrap();
        }
    }

    fn required_names(engine: EngineArg) -> Vec<&'static str> {
        required_models(engine).iter().map(|m| m.name).collect()
    }

    #[test]
    fn sherpa_required_models_are_whisper_kokoro_and_lexicon() {
        assert_eq!(
            required_names(EngineArg::Sherpa),
            [
                "sherpa-whisper-tiny-en",
                "sherpa-kokoro-int8-en",
                "sherpa-lexicon-en-us",
            ]
        );
    }

    #[test]
    fn nspeech_required_models_are_the_full_nspeech_set() {
        assert_eq!(
            required_names(EngineArg::Nspeech),
            [
                "nspeech-moonshine",
                "nspeech-moonshine-config",
                "nspeech-moonshine-tokenizer",
                "nspeech-kokoro",
                "nspeech-kokoro-config",
                "nspeech-kokoro-voice-af-heart",
                "nspeech-us-gold",
                "nspeech-us-silver",
                "nspeech-silero-vad",
                "nspeech-silero-vad-config",
            ]
        );
    }

    #[test]
    fn missing_required_models_skips_downloaded_ones() {
        let dir = AutoTempDir::new("missing");
        assert_eq!(
            missing_required_models(EngineArg::Sherpa, dir.path()).len(),
            3,
            "empty dir: every sherpa requirement is missing"
        );
        let lexicon = models::find("sherpa-lexicon-en-us").unwrap();
        fake_downloaded(dir.path(), lexicon);
        let missing: Vec<&str> = missing_required_models(EngineArg::Sherpa, dir.path())
            .iter()
            .map(|m| m.name)
            .collect();
        assert_eq!(missing, ["sherpa-whisper-tiny-en", "sherpa-kokoro-int8-en"]);
    }

    #[test]
    fn auto_and_offline_together_are_a_conflict() {
        let err = validate_auto_offline(true, true).expect_err("conflict");
        assert!(err.contains("--auto"), "{err}");
        assert!(err.contains("--offline"), "{err}");
        assert!(err.contains("conflict"), "{err}");
        assert!(validate_auto_offline(true, false).is_ok());
        assert!(validate_auto_offline(false, true).is_ok());
        assert!(validate_auto_offline(false, false).is_ok());
    }

    #[test]
    fn auto_bootstrap_downloads_only_missing_models() {
        let dir = AutoTempDir::new("bootstrap");
        let lexicon = models::find("sherpa-lexicon-en-us").unwrap();
        fake_downloaded(dir.path(), lexicon);
        let mut calls: Vec<(String, bool)> = Vec::new();
        let fetched = auto_bootstrap(EngineArg::Sherpa, dir.path(), false, |info, _, offline| {
            calls.push((info.name.to_string(), offline));
            Ok(())
        })
        .expect("bootstrap ok");
        assert_eq!(
            calls,
            [
                ("sherpa-whisper-tiny-en".to_string(), false),
                ("sherpa-kokoro-int8-en".to_string(), false),
            ],
            "only the missing models are fetched, online"
        );
        let fetched_names: Vec<&str> = fetched.iter().map(|m| m.name).collect();
        assert_eq!(
            fetched_names,
            ["sherpa-whisper-tiny-en", "sherpa-kokoro-int8-en"]
        );
    }

    #[test]
    fn auto_bootstrap_offline_downloads_nothing() {
        let dir = AutoTempDir::new("offline");
        let fetched = auto_bootstrap(EngineArg::Sherpa, dir.path(), true, |_, _, _| {
            panic!("offline bootstrap must not download")
        })
        .expect("offline bootstrap ok");
        assert!(fetched.is_empty());
    }

    #[test]
    fn auto_bootstrap_propagates_download_errors() {
        let dir = AutoTempDir::new("error");
        let err = auto_bootstrap(EngineArg::Sherpa, dir.path(), false, |info, _, _| {
            Err(format!("download of {} failed: 404", info.name))
        })
        .expect_err("download failure must surface");
        assert!(err.contains("sherpa-whisper-tiny-en"), "{err}");
        assert!(err.contains("404"), "{err}");
    }

    #[tokio::test]
    async fn request_log_middleware_wires_into_build_router() {
        use std::sync::Mutex;
        let lines = Arc::new(Mutex::new(Vec::<String>::new()));
        let captured = Arc::clone(&lines);
        let config = crate::request_log::RequestLogConfig::new(
            true,
            false,
            Arc::new(move |line| captured.lock().unwrap().push(line)),
        );
        let app = build_router_with_request_log(stub_state(), config);
        let (status, _, _) = send(
            app.clone(),
            Request::builder()
                .uri("/v1/audio/voices?token=secret")
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        // Health probe: served, but not logged.
        let (status, _, _) = send(
            app,
            Request::builder()
                .uri("/health")
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let lines = lines.lock().unwrap();
        assert_eq!(lines.len(), 1, "{lines:?}");
        assert!(lines[0].contains("path=/v1/audio/voices"), "{}", lines[0]);
        assert!(lines[0].contains("status=200"), "{}", lines[0]);
        assert!(!lines[0].contains("secret"), "{}", lines[0]);
    }

    fn guard_config() -> HostGuardConfig {
        HostGuardConfig::from_env_values(Some("127.0.0.1".to_string()), Some(18112), None, None)
    }

    fn guard_router(config: HostGuardConfig) -> Router {
        build_router_with_request_log_and_guard(
            stub_state(),
            crate::request_log::RequestLogConfig::new(
                false,
                false,
                crate::request_log::RequestLogConfig::stderr_sink(),
            ),
            config,
        )
    }

    fn guarded_request(uri: &str, headers: &[(&str, &str)]) -> Request<Body> {
        let mut builder = Request::builder().uri(uri);
        for (name, value) in headers {
            builder = builder.header(*name, *value);
        }
        builder.body(Body::empty()).unwrap()
    }

    #[tokio::test]
    async fn host_origin_guard_matrix() {
        let app = guard_router(guard_config());
        // (headers, expected status, expected envelope code if any)
        type Case<'a> = (&'a [(&'a str, &'a str)], StatusCode, Option<&'a str>);
        let cases: &[Case] = &[
            (&[], StatusCode::OK, None),
            (&[("host", "localhost:18112")], StatusCode::OK, None),
            (&[("host", "127.0.0.1:18112")], StatusCode::OK, None),
            (&[("host", "[::1]:18112")], StatusCode::OK, None),
            (
                &[("host", "evil.example:18112")],
                StatusCode::FORBIDDEN,
                Some("host_not_allowed"),
            ),
            // Missing port reads as 80, which is not the server port.
            (
                &[("host", "localhost")],
                StatusCode::FORBIDDEN,
                Some("host_not_allowed"),
            ),
            (
                &[("host", "localhost:9999")],
                StatusCode::FORBIDDEN,
                Some("host_not_allowed"),
            ),
            (
                &[("host", "localhost:notaport")],
                StatusCode::FORBIDDEN,
                Some("host_not_allowed"),
            ),
            (
                &[("origin", "http://localhost:18112")],
                StatusCode::OK,
                None,
            ),
            (
                &[("origin", "https://127.0.0.1:18112")],
                StatusCode::OK,
                None,
            ),
            (
                &[("origin", "https://evil.example:18112")],
                StatusCode::FORBIDDEN,
                Some("origin_not_allowed"),
            ),
            (
                &[("origin", "null")],
                StatusCode::FORBIDDEN,
                Some("origin_not_allowed"),
            ),
            (
                &[("origin", "file:///tmp")],
                StatusCode::FORBIDDEN,
                Some("origin_not_allowed"),
            ),
            // Origin without a port defaults to the scheme port (80).
            (
                &[("origin", "http://localhost")],
                StatusCode::FORBIDDEN,
                Some("origin_not_allowed"),
            ),
        ];
        for (headers, expected, code) in cases {
            let (status, resp_headers, body) =
                send(app.clone(), guarded_request("/health", headers)).await;
            assert_eq!(status, *expected, "{headers:?} -> {body:?}");
            assert_eq!(
                resp_headers
                    .get("x-content-type-options")
                    .and_then(|v| v.to_str().ok()),
                Some("nosniff"),
                "{headers:?}"
            );
            if let Some(code) = code {
                let text = String::from_utf8_lossy(&body);
                assert!(text.contains(&format!("\"code\":\"{code}\"")), "{text}");
            }
        }
        // The WebSocket upgrade route is exempt from this guard (it
        // keeps its own Origin check in the handler): a bad Host
        // there must not surface as `host_not_allowed`.
        let (status, _, body) = send(
            app,
            guarded_request(
                "/v1/audio/transcriptions/stream",
                &[("host", "evil.example:18112")],
            ),
        )
        .await;
        let text = String::from_utf8_lossy(&body);
        assert_ne!(status, StatusCode::OK);
        assert!(!text.contains("host_not_allowed"), "{text}");
    }

    #[tokio::test]
    async fn host_origin_guard_env_extras_and_wildcard() {
        let config = HostGuardConfig::from_env_values(
            Some("127.0.0.1".to_string()),
            Some(18112),
            Some(" Desk.Local:18112 , plain.local ".into()),
            Some("https://App.Example.COM/".into()),
        );
        assert_eq!(config.allowed_hosts, ["desk.local:18112", "plain.local"]);
        assert_eq!(config.allowed_origins, ["https://app.example.com"]);
        let app = guard_router(config);
        for (headers, expected) in [
            (&[][..], StatusCode::OK),
            (&[("host", "desk.local:18112")][..], StatusCode::OK),
            (&[("host", "plain.local:18112")][..], StatusCode::OK),
            (&[("host", "plain.local:9999")][..], StatusCode::FORBIDDEN),
            (&[("origin", "https://app.example.com")][..], StatusCode::OK),
            (
                &[("origin", "HTTPS://APP.EXAMPLE.COM/")][..],
                StatusCode::OK,
            ),
        ] {
            let (status, _, _) = send(app.clone(), guarded_request("/health", headers)).await;
            assert_eq!(status, expected, "{headers:?}");
        }
        // Wildcard bind: any IP-literal host on the server port
        // passes; names still do not.
        let wildcard =
            HostGuardConfig::from_env_values(Some("0.0.0.0".to_string()), Some(18112), None, None);
        assert!(wildcard.host_is_allowed("203.0.113.9:18112"));
        assert!(wildcard.host_is_allowed("[2001:db8::1]:18112"));
        assert!(!wildcard.host_is_allowed("evil.example:18112"));
        assert!(!wildcard.host_is_allowed("203.0.113.9"));
        assert!(wildcard.origin_is_allowed("http://203.0.113.9:18112"));
        assert!(!wildcard.origin_is_allowed("http://evil.example:18112"));
    }

    /// Drive `req` through the router; returns (status, headers, body).
    async fn send(
        router: Router,
        req: Request<Body>,
    ) -> (StatusCode, axum::http::HeaderMap, Vec<u8>) {
        let resp = router.oneshot(req).await.unwrap();
        let status = resp.status();
        let headers = resp.headers().clone();
        let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap()
            .to_vec();
        (status, headers, body)
    }

    fn wav_bytes(sample_rate: u32, channels: u16, frames: usize) -> Vec<u8> {
        let spec = hound::WavSpec {
            channels,
            sample_rate,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut buffer = Cursor::new(Vec::new());
        {
            let mut w = hound::WavWriter::new(&mut buffer, spec).unwrap();
            for _ in 0..frames {
                for _ in 0..channels {
                    w.write_sample(1_000i16).unwrap();
                }
            }
            w.finalize().unwrap();
        }
        buffer.into_inner()
    }

    fn multipart_wav_with_fields(wav: &[u8], fields: &[(&str, &str)]) -> (String, Vec<u8>) {
        let boundary = "ORIS_TEST_BOUNDARY";
        let mut body = Vec::new();
        for (name, value) in fields {
            body.extend_from_slice(
                format!(
                    "--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n"
                )
                .as_bytes(),
            );
        }
        body.extend_from_slice(
            format!(
                "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; \
                 filename=\"test.wav\"\r\nContent-Type: audio/wav\r\n\r\n"
            )
            .as_bytes(),
        );
        body.extend_from_slice(wav);
        body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
        (boundary.to_string(), body)
    }

    fn transcribe_request(boundary: &str, body: Vec<u8>) -> Request<Body> {
        Request::builder()
            .method("POST")
            .uri("/v1/audio/transcriptions")
            .header(
                header::CONTENT_TYPE,
                format!("multipart/form-data; boundary={boundary}"),
            )
            .body(Body::from(body))
            .unwrap()
    }

    fn multipart_wav(wav: &[u8]) -> (String, Vec<u8>) {
        let boundary = "ORIS_TEST_BOUNDARY";
        let mut body = Vec::new();
        body.extend_from_slice(
            format!(
                "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; \
                 filename=\"test.wav\"\r\nContent-Type: audio/wav\r\n\r\n"
            )
            .as_bytes(),
        );
        body.extend_from_slice(wav);
        body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
        (boundary.to_string(), body)
    }

    #[tokio::test]
    async fn health_ok() {
        let (status, _, body) = send(
            router(true),
            Request::builder()
                .uri("/health")
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["status"], "ok");
    }

    #[tokio::test]
    async fn ready_reflects_flag() {
        for (flag, want) in [
            (true, StatusCode::OK),
            (false, StatusCode::SERVICE_UNAVAILABLE),
        ] {
            let (status, _, _) = send(
                router(flag),
                Request::builder()
                    .uri("/health/ready")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await;
            assert_eq!(status, want, "ready={flag}");
        }
    }

    #[tokio::test]
    async fn models_capabilities_and_voices() {
        let (status, _, body) = send(
            router(true),
            Request::builder()
                .uri("/v1/models")
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let v: Value = serde_json::from_slice(&body).unwrap();
        let models = v["models"].as_array().unwrap();
        assert!(!models.is_empty());
        assert!(models.iter().any(|m| m["name"] == "sherpa-whisper-tiny-en"));
        for field in ["name", "kind", "bytes", "url"] {
            assert!(models[0].get(field).is_some(), "models[0] missing {field}");
        }

        let (status, _, body) = send(
            router(true),
            Request::builder()
                .uri("/v1/capabilities")
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["engine"], "stub");
        let sherpa_onnx = v["sherpa_onnx"]
            .as_str()
            .unwrap_or_else(|| panic!("capabilities missing sherpa_onnx string: {v}"));
        assert!(!sherpa_onnx.is_empty());
        assert_eq!(v["info"]["stt_sample_rate"], 16_000);
        assert_eq!(v["voices"][0]["id"], "voice-a");
        // Additive manifest fields (Odio-style): service/capability
        // groups, per-engine models with downloaded flags, formats,
        // limits, and streaming detail. Existing fields above stay.
        assert_eq!(v["service"], "oris");
        assert_eq!(v["openai_compatible"], true);
        let caps = v["capabilities"].as_array().unwrap();
        assert!(caps.iter().any(|c| c == "audio.stt"), "{caps:?}");
        assert!(caps.iter().any(|c| c == "audio.tts"), "{caps:?}");
        let manifest_models = v["models"].as_array().unwrap();
        assert!(!manifest_models.is_empty());
        let find_model = |id: &str| {
            manifest_models
                .iter()
                .find(|m| m["id"] == id)
                .unwrap_or_else(|| panic!("models[] missing {id}"))
        };
        let whisper = find_model("sherpa-whisper-tiny-en");
        assert_eq!(whisper["name"], "sherpa-whisper-tiny-en");
        assert_eq!(whisper["engine"], "sherpa");
        assert_eq!(whisper["kind"], "stt");
        assert_eq!(whisper["capability"], "audio.stt");
        assert!(whisper["downloaded"].is_boolean());
        assert_eq!(whisper["streaming"], false);
        assert_eq!(
            find_model("sherpa-streaming-zipformer-en-20M-2023-02-17")["streaming"],
            true
        );
        let moonshine = find_model("nspeech-moonshine");
        assert_eq!(moonshine["engine"], "nspeech");
        assert_eq!(moonshine["streaming"], true);
        assert_eq!(
            find_model("sherpa-kokoro-int8-en")["capability"],
            "audio.tts"
        );
        assert!(find_model("sherpa-silero-vad-v5")["capability"].is_null());
        for m in manifest_models {
            assert!(m["downloaded"].is_boolean(), "{m}");
            assert!(!m["engine"].is_null(), "{m}");
        }
        assert!(
            v["models_by_capability"]["audio.stt"]
                .as_array()
                .unwrap()
                .iter()
                .any(|n| n == "sherpa-whisper-tiny-en")
        );
        assert!(
            v["models_by_engine"]["nspeech"]
                .as_array()
                .unwrap()
                .iter()
                .any(|n| n == "nspeech-moonshine")
        );
        assert_eq!(
            v["formats"]["stt"]["response_formats"],
            json!(["json", "verbose_json", "text", "srt", "vtt"])
        );
        assert_eq!(v["formats"]["stt"]["audio"]["sample_rate"], 16_000);
        assert_eq!(
            v["formats"]["tts"]["response_formats"],
            json!(["wav", "pcm"])
        );
        assert_eq!(v["formats"]["tts"]["stream_response_format"], "pcm");
        assert_eq!(v["formats"]["tts"]["sample_rate"], 24_000);
        assert_eq!(v["limits"]["max_body_bytes"], json!(MAX_BODY_BYTES));
        assert_eq!(
            v["limits"]["max_speech_input_chars"],
            json!(MAX_SPEECH_CHARS)
        );
        assert_eq!(v["limits"]["speed_min"], json!(0.25));
        assert_eq!(v["limits"]["speed_max"], json!(4.0));
        assert!(v["limits"]["max_audio_secs"].is_null());
        assert_eq!(v["streaming"]["stt_ws_available"], false);
        assert_eq!(v["streaming"]["tts_available"], true);
        assert_eq!(v["streaming"]["tts_stream_format"], "pcm");
        assert!(v["streaming"]["models"].as_array().unwrap().is_empty());
        assert!(
            v["endpoints"]
                .as_array()
                .unwrap()
                .iter()
                .any(|e| e == "/v1/audio/speech" || e.to_string().contains("speech"))
        );

        let (status, _, body) = send(
            router(true),
            Request::builder()
                .uri("/v1/audio/voices")
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["voices"][0], json!({"id": "voice-a", "name": "Voice A"}));
        assert_eq!(v["voices"][1]["id"], "voice-b");
    }

    #[tokio::test]
    async fn transcribe_16k_mono_wav() {
        let (boundary, body) = multipart_wav(&wav_bytes(16_000, 1, 1_600));
        let (status, _, resp) = send(
            router(true),
            Request::builder()
                .method("POST")
                .uri("/v1/audio/transcriptions")
                .header(
                    header::CONTENT_TYPE,
                    format!("multipart/form-data; boundary={boundary}"),
                )
                .body(Body::from(body))
                .unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let v: Value = serde_json::from_slice(&resp).unwrap();
        assert_eq!(v["text"], "hello from stub");
    }

    #[tokio::test]
    async fn transcribe_forwards_language_field() {
        let (boundary, body) =
            multipart_wav_with_fields(&wav_bytes(16_000, 1, 1_600), &[("language", "en")]);
        let (status, _, resp) = send(router(true), transcribe_request(&boundary, body)).await;
        assert_eq!(status, StatusCode::OK);
        let v: Value = serde_json::from_slice(&resp).unwrap();
        assert_eq!(
            v["text"], "hello from stub (en)",
            "the multipart language field must reach TranscribeOpts"
        );
    }

    #[tokio::test]
    async fn transcribe_unknown_multipart_field_rejected_400() {
        let (boundary, body) =
            multipart_wav_with_fields(&wav_bytes(16_000, 1, 1_600), &[("bogus_field", "x")]);
        let (status, _, resp) = send(router(true), transcribe_request(&boundary, body)).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let v: Value = serde_json::from_slice(&resp).unwrap();
        let msg = v["error"]["message"].as_str().unwrap();
        assert!(
            msg.contains("unknown multipart field `bogus_field`"),
            "message must name the unknown field: {msg}"
        );
    }

    #[tokio::test]
    async fn transcribe_drains_known_openai_fields() {
        let (boundary, body) = multipart_wav_with_fields(
            &wav_bytes(16_000, 1, 1_600),
            &[
                ("model", "whisper-tiny"),
                ("prompt", "some context"),
                ("temperature", "0.2"),
                ("timestamp_granularities[]", "word"),
                ("timestamp_granularities[]", "segment"),
            ],
        );
        let (status, _, resp) = send(router(true), transcribe_request(&boundary, body)).await;
        assert_eq!(status, StatusCode::OK);
        let v: Value = serde_json::from_slice(&resp).unwrap();
        assert_eq!(v["text"], "hello from stub");
    }

    #[tokio::test]
    async fn transcribe_verbose_json_and_text_formats() {
        let (boundary, body) = multipart_wav_with_fields(
            &wav_bytes(16_000, 1, 1_600),
            &[("response_format", "verbose_json")],
        );
        let (status, _, resp) = send(router(true), transcribe_request(&boundary, body)).await;
        assert_eq!(status, StatusCode::OK);
        let v: Value = serde_json::from_slice(&resp).unwrap();
        assert_eq!(v["text"], "hello from stub");
        assert_eq!(v["language"], "en");
        assert!((v["duration"].as_f64().unwrap() - 0.1).abs() < 1e-9);
        assert_eq!(v["words"], json!([]));
        assert_eq!(v["segments"], json!([]));

        let (boundary, body) =
            multipart_wav_with_fields(&wav_bytes(16_000, 1, 1_600), &[("response_format", "text")]);
        let (status, headers, resp) = send(router(true), transcribe_request(&boundary, body)).await;
        assert_eq!(status, StatusCode::OK);
        assert!(
            headers[header::CONTENT_TYPE]
                .to_str()
                .unwrap()
                .contains("text/plain"),
            "{headers:?}"
        );
        assert_eq!(resp, b"hello from stub");

        // `srt` is accepted as a format, but the plain stub supplies
        // no timings and no streaming fallback: honest 400.
        let (boundary, body) =
            multipart_wav_with_fields(&wav_bytes(16_000, 1, 1_600), &[("response_format", "srt")]);
        let (status, _, resp) = send(router(true), transcribe_request(&boundary, body)).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let v: Value = serde_json::from_slice(&resp).unwrap();
        let msg = v["error"]["message"].as_str().unwrap();
        assert!(
            msg.contains("`srt`") && msg.contains("no word/segment timestamps"),
            "{msg}"
        );
    }

    /// Stub whose batch transcript carries word timings.
    struct TimedStubEngine;

    impl Engine for TimedStubEngine {
        fn name(&self) -> &str {
            "timed-stub"
        }
        fn info(&self) -> EngineInfo {
            EngineInfo {
                stt_sample_rate: 16_000,
                tts_sample_rate: None,
                streaming_stt: false,
                stt_available: true,
                tts_available: false,
            }
        }
        fn voices(&self) -> Vec<VoiceInfo> {
            Vec::new()
        }
        fn transcribe(
            &self,
            _audio: &Audio16kMono,
            _opts: &TranscribeOpts,
        ) -> Result<Transcript, EngineError> {
            use oris_core::WordTiming;
            Ok(Transcript {
                text: "Hello world. Next cue".into(),
                engine_ms: 1,
                words: vec![
                    WordTiming {
                        word: "Hello".into(),
                        start_ms: 0,
                        end_ms: 400,
                    },
                    WordTiming {
                        word: "world.".into(),
                        start_ms: 400,
                        end_ms: 900,
                    },
                    WordTiming {
                        word: "Next".into(),
                        start_ms: 1_200,
                        end_ms: 1_500,
                    },
                    WordTiming {
                        word: "cue".into(),
                        start_ms: 1_500,
                        end_ms: 2_000,
                    },
                ],
                segments: Vec::new(),
            })
        }
        fn synthesize(
            &self,
            _text: &str,
            _voice: &str,
            _opts: &SynthOpts,
        ) -> Result<SynthAudio, EngineError> {
            Err(EngineError::Unsupported("timed stub is STT-only".into()))
        }
    }

    #[tokio::test]
    async fn transcribe_srt_and_vtt_from_word_timings() {
        let app = build_router(AppState::new(
            Arc::new(TimedStubEngine),
            Arc::new(AtomicBool::new(true)),
        ));
        let (boundary, body) =
            multipart_wav_with_fields(&wav_bytes(16_000, 1, 1_600), &[("response_format", "srt")]);
        let (status, headers, resp) = send(app.clone(), transcribe_request(&boundary, body)).await;
        assert_eq!(status, StatusCode::OK);
        assert!(
            headers[header::CONTENT_TYPE]
                .to_str()
                .unwrap()
                .contains("text/plain"),
            "{headers:?}"
        );
        assert_eq!(
            resp,
            b"1\n00:00:00,000 --> 00:00:00,900\nHello world.\n\n\
              2\n00:00:01,200 --> 00:00:02,000\nNext cue\n\n"
        );

        let (boundary, body) =
            multipart_wav_with_fields(&wav_bytes(16_000, 1, 1_600), &[("response_format", "vtt")]);
        let (status, headers, resp) = send(app, transcribe_request(&boundary, body)).await;
        assert_eq!(status, StatusCode::OK);
        assert!(
            headers[header::CONTENT_TYPE]
                .to_str()
                .unwrap()
                .contains("text/vtt"),
            "{headers:?}"
        );
        assert_eq!(
            resp,
            b"WEBVTT\n\n00:00:00.000 --> 00:00:00.900\nHello world.\n\n\
              00:00:01.200 --> 00:00:02.000\nNext cue\n\n"
        );
    }

    #[tokio::test]
    async fn transcribe_srt_falls_back_to_streaming_finals() {
        // StubStreamEngine's batch transcript has no timings, but its
        // streaming session finals do (0..100ms for the 0.1s fixture).
        let (boundary, body) =
            multipart_wav_with_fields(&wav_bytes(16_000, 1, 1_600), &[("response_format", "srt")]);
        let (status, _, resp) =
            send(stream_router(true), transcribe_request(&boundary, body)).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(
            resp,
            b"1\n00:00:00,000 --> 00:00:00,100\nhello from stub stream\n\n"
        );
    }

    #[tokio::test]
    async fn transcribe_verbose_json_populates_word_timings() {
        let app = build_router(AppState::new(
            Arc::new(TimedStubEngine),
            Arc::new(AtomicBool::new(true)),
        ));
        let (boundary, body) = multipart_wav_with_fields(
            &wav_bytes(16_000, 1, 1_600),
            &[("response_format", "verbose_json")],
        );
        let (status, _, resp) = send(app, transcribe_request(&boundary, body)).await;
        assert_eq!(status, StatusCode::OK);
        let v: Value = serde_json::from_slice(&resp).unwrap();
        assert_eq!(v["words"][0]["word"], "Hello");
        assert_eq!(v["words"][1]["end"], 0.9);
        assert_eq!(v["segments"].as_array().unwrap().len(), 2);
        assert_eq!(v["segments"][0]["text"], "Hello world.");
        assert_eq!(v["segments"][1]["start"], 1.2);
    }

    #[tokio::test]
    async fn transcribe_duration_cap_rejected_400() {
        let mut state = stub_state();
        state.max_audio_secs = Some(1);
        let app = build_router(state);
        let (boundary, body) = multipart_wav(&wav_bytes(16_000, 1, 32_000));
        let (status, _, resp) = send(app.clone(), transcribe_request(&boundary, body)).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let v: Value = serde_json::from_slice(&resp).unwrap();
        let msg = v["error"]["message"].as_str().unwrap();
        assert!(msg.contains("stub") && msg.contains("1s"), "{msg}");

        let (boundary, body) = multipart_wav(&wav_bytes(16_000, 1, 16_000));
        let (status, _, _) = send(app, transcribe_request(&boundary, body)).await;
        assert_eq!(status, StatusCode::OK, "exactly at the cap must pass");
    }

    #[tokio::test]
    async fn transcribe_oversize_multipart_413() {
        let wav = vec![0u8; MAX_BODY_BYTES + 1];
        let (boundary, body) = multipart_wav_with_fields(&wav, &[]);
        let (status, _, resp) = send(router(true), transcribe_request(&boundary, body)).await;
        assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);
        let v: Value = serde_json::from_slice(&resp).unwrap();
        let msg = v["error"]["message"].as_str().unwrap_or_default();
        assert!(
            msg.to_ascii_lowercase().contains("too large"),
            "413 message should say the payload is too large: {msg}"
        );
    }

    #[tokio::test]
    async fn transcribe_8k_wav_rejected_400() {
        let (boundary, body) = multipart_wav(&wav_bytes(8_000, 1, 800));
        let (status, _, resp) = send(
            router(true),
            Request::builder()
                .method("POST")
                .uri("/v1/audio/transcriptions")
                .header(
                    header::CONTENT_TYPE,
                    format!("multipart/form-data; boundary={boundary}"),
                )
                .body(Body::from(body))
                .unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let v: Value = serde_json::from_slice(&resp).unwrap();
        let msg = v["error"]["message"].as_str().unwrap();
        assert!(msg.contains("8000"), "message must name actual rate: {msg}");
        assert!(msg.contains("mono"), "message must name channels: {msg}");
    }

    #[tokio::test]
    async fn transcribe_empty_and_short_wav_rejected_400() {
        for (frames, want) in [(0usize, "no audio samples"), (1599, "audio too short")] {
            let (boundary, body) = multipart_wav(&wav_bytes(16_000, 1, frames));
            let (status, _, resp) = send(router(true), transcribe_request(&boundary, body)).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "frames={frames}");
            let v: Value = serde_json::from_slice(&resp).unwrap();
            let msg = v["error"]["message"].as_str().unwrap();
            assert!(msg.contains(want), "frames={frames}: {msg}");
        }
    }

    fn blank_args() -> ServeArgs {
        ServeArgs {
            config: None,
            engine: None,
            host: None,
            port: None,
            threads: None,
            voice: None,
            auto: None,
            stt_model: None,
            tts_model: None,
            max_stream_sessions: DEFAULT_MAX_STREAM_SESSIONS,
            stream_max_seconds: DEFAULT_STREAM_MAX_SECONDS,
            offline: false,
            warmup: false,
        }
    }

    fn full_env() -> crate::config::EnvConfig {
        crate::config::EnvConfig {
            engine: Some("nspeech".into()),
            threads: Some("7".into()),
            host: Some("192.0.2.10".into()),
            port: Some("17001".into()),
            models_dir: Some(PathBuf::from("/env/models")),
            voice: Some("env-voice".into()),
            auto: Some("true".into()),
            ..Default::default()
        }
    }

    fn full_file() -> crate::config::FileConfig {
        crate::config::parse_config_str(
            "engine: sherpa\nthreads: 9\nhost: 192.0.2.20\nport: 17002\n\
             models_dir: /file/models\nvoice: file-voice\nauto: false\n",
        )
        .unwrap()
    }

    #[test]
    fn resolve_defaults() {
        let r = resolve_serve_config(
            &blank_args(),
            None,
            &crate::config::EnvConfig::default(),
            &crate::config::FileConfig::default(),
        )
        .unwrap();
        assert_eq!(r.engine, EngineArg::Sherpa);
        assert_eq!(r.host, "127.0.0.1");
        assert_eq!(r.port, 18080);
        assert_eq!(r.threads, 4);
        assert_eq!(r.models_dir, PathBuf::from("./models"));
        assert_eq!(r.voice, None);
        assert!(!r.auto);
    }

    #[test]
    fn resolve_file_beats_defaults() {
        let r = resolve_serve_config(
            &blank_args(),
            None,
            &crate::config::EnvConfig::default(),
            &full_file(),
        )
        .unwrap();
        assert_eq!(r.engine, EngineArg::Sherpa);
        assert_eq!(r.threads, 9);
        assert_eq!(r.host, "192.0.2.20");
        assert_eq!(r.port, 17002);
        assert_eq!(r.models_dir, PathBuf::from("/file/models"));
        assert_eq!(r.voice.as_deref(), Some("file-voice"));
        assert!(!r.auto);
    }

    #[test]
    fn resolve_env_beats_file() {
        let r = resolve_serve_config(&blank_args(), None, &full_env(), &full_file()).unwrap();
        assert_eq!(r.engine, EngineArg::Nspeech);
        assert_eq!(r.threads, 7);
        assert_eq!(r.host, "192.0.2.10");
        assert_eq!(r.port, 17001);
        assert_eq!(r.models_dir, PathBuf::from("/env/models"));
        assert_eq!(r.voice.as_deref(), Some("env-voice"));
        assert!(r.auto);
    }

    #[test]
    fn resolve_flag_beats_env_and_file() {
        let mut args = blank_args();
        args.engine = Some(EngineArg::Sherpa);
        args.threads = Some(3);
        args.host = Some("127.0.0.1".into());
        args.port = Some(18099);
        args.voice = Some("flag-voice".into());
        args.auto = Some(false);
        let r = resolve_serve_config(
            &args,
            Some(PathBuf::from("/flag/models")),
            &full_env(),
            &full_file(),
        )
        .unwrap();
        assert_eq!(r.engine, EngineArg::Sherpa);
        assert_eq!(r.threads, 3);
        assert_eq!(r.host, "127.0.0.1");
        assert_eq!(r.port, 18099);
        assert_eq!(r.models_dir, PathBuf::from("/flag/models"));
        assert_eq!(r.voice.as_deref(), Some("flag-voice"));
        assert!(!r.auto);
    }

    #[test]
    fn resolve_per_key_mixed_sources() {
        let mut args = blank_args();
        args.port = Some(18099);
        let env = crate::config::EnvConfig {
            host: Some("192.0.2.10".into()),
            ..Default::default()
        };
        let file = crate::config::FileConfig {
            voice: Some("file-voice".into()),
            threads: Some(9),
            ..Default::default()
        };
        let r = resolve_serve_config(&args, None, &env, &file).unwrap();
        assert_eq!(r.port, 18099);
        assert_eq!(r.host, "192.0.2.10");
        assert_eq!(r.voice.as_deref(), Some("file-voice"));
        assert_eq!(r.threads, 9);
        assert_eq!(r.engine, EngineArg::Sherpa);
        assert_eq!(r.models_dir, PathBuf::from("./models"));
        assert!(!r.auto);
    }

    #[test]
    fn resolve_rejects_bad_env_and_file_values() {
        let blank = blank_args();
        for (env, needle) in [
            (
                crate::config::EnvConfig {
                    port: Some("abc".into()),
                    ..Default::default()
                },
                "ORIS_PORT",
            ),
            (
                crate::config::EnvConfig {
                    port: Some("0".into()),
                    ..Default::default()
                },
                "1..=65535",
            ),
            (
                crate::config::EnvConfig {
                    port: Some("70000".into()),
                    ..Default::default()
                },
                "ORIS_PORT",
            ),
            (
                crate::config::EnvConfig {
                    threads: Some("x".into()),
                    ..Default::default()
                },
                "ORIS_THREADS",
            ),
            (
                crate::config::EnvConfig {
                    engine: Some("bogus".into()),
                    ..Default::default()
                },
                "ORIS_ENGINE",
            ),
            (
                crate::config::EnvConfig {
                    auto: Some("maybe".into()),
                    ..Default::default()
                },
                "ORIS_AUTO",
            ),
        ] {
            let err = resolve_serve_config(&blank, None, &env, &Default::default()).unwrap_err();
            assert!(err.contains(needle), "{err}");
        }
        let bad_file = crate::config::parse_config_str("engine: bogus\n").unwrap();
        let err = resolve_serve_config(&blank, None, &Default::default(), &bad_file).unwrap_err();
        assert!(err.contains("bogus"), "{err}");
        let zero_file = crate::config::parse_config_str("threads: 0\n").unwrap();
        let err = resolve_serve_config(&blank, None, &Default::default(), &zero_file).unwrap_err();
        assert!(err.contains("positive"), "{err}");
        let zero_port = crate::config::parse_config_str("port: 0\n").unwrap();
        let err = resolve_serve_config(&blank, None, &Default::default(), &zero_port).unwrap_err();
        assert!(err.contains("1..=65535"), "{err}");
    }

    fn speech_request(payload: Value) -> Request<Body> {
        Request::builder()
            .method("POST")
            .uri("/v1/audio/speech")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(payload.to_string()))
            .unwrap()
    }

    #[tokio::test]
    async fn speech_wav_header_and_samples() {
        let (status, headers, body) = send(
            router(true),
            speech_request(json!({"input": "hello", "voice": "voice-a"})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(headers[header::CONTENT_TYPE], "audio/wav");
        let mut reader = hound::WavReader::new(Cursor::new(body)).unwrap();
        let spec = reader.spec();
        assert_eq!(spec.sample_rate, 24_000);
        assert_eq!(spec.channels, 1);
        assert_eq!(spec.bits_per_sample, 16);
        assert_eq!(reader.samples::<i16>().count(), 2_400);
    }

    #[tokio::test]
    async fn speech_pcm_raw_and_default_voice() {
        // No `voice` and no CLI default: serve falls back to voices()[0].
        let (status, headers, body) = send(
            router(true),
            speech_request(json!({"input": "hello", "response_format": "pcm"})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(headers[header::CONTENT_TYPE], "audio/L16");
        assert_eq!(body.len(), 2_400 * 2);
    }

    #[tokio::test]
    async fn speech_stream_pcm_concatenates_sentence_chunks() {
        // Stub synthesizes 2,400 samples per call regardless of text,
        // so three sentence chunks concatenate to 3 frames of PCM.
        let (status, headers, body) = send(
            router(true),
            speech_request(json!({
                "input": "One sentence is here now. Two sentence is here now. Three sentence is here.",
                "voice": "voice-a",
                "response_format": "pcm",
                "stream": true,
            })),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(headers[header::CONTENT_TYPE], "audio/L16");
        assert!(
            !headers.contains_key(header::CONTENT_LENGTH),
            "streaming body must not carry a length: {headers:?}"
        );
        assert_eq!(body.len(), 3 * 2_400 * 2);
    }

    #[tokio::test]
    async fn speech_stream_requires_pcm() {
        for payload in [
            json!({"input": "hello there friend", "voice": "voice-a", "stream": true}),
            json!({"input": "hello there friend", "voice": "voice-a", "stream": true, "response_format": "wav"}),
        ] {
            let (status, _, body) = send(router(true), speech_request(payload)).await;
            assert_eq!(status, StatusCode::BAD_REQUEST);
            let v: Value = serde_json::from_slice(&body).unwrap();
            let msg = v["error"]["message"].as_str().unwrap();
            assert!(msg.contains("pcm"), "{msg}");
        }
    }

    #[tokio::test]
    async fn speech_stream_unknown_voice_is_json_not_audio() {
        // First-chunk preflight: the failure must surface as JSON 404,
        // never as a truncated audio body.
        let (status, headers, body) = send(
            router(true),
            speech_request(json!({
                "input": "One sentence is here now. Two sentence is here now.",
                "voice": "nope",
                "response_format": "pcm",
                "stream": true,
            })),
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        assert_eq!(headers[header::CONTENT_TYPE], "application/json");
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["error"]["code"], "unknown_voice", "{v}");
    }

    #[tokio::test]
    async fn speech_unknown_voice_404() {
        let (status, _, body) = send(
            router(true),
            speech_request(json!({"input": "hello", "voice": "nope"})),
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert!(
            v["error"]["message"].as_str().unwrap().contains("nope"),
            "{v}"
        );
        assert_eq!(v["error"]["type"], "invalid_request_error", "{v}");
        assert_eq!(v["error"]["code"], "unknown_voice", "{v}");
        assert!(v["error"].get("param").is_some(), "{v}");
    }

    #[tokio::test]
    async fn speech_input_and_speed_caps_are_400() {
        let long = "a".repeat(5_000);
        let (status, _, body) = send(
            router(true),
            speech_request(json!({"input": long, "voice": "voice-a"})),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert!(
            v["error"]["message"].as_str().unwrap().contains("4096"),
            "{v}"
        );

        for speed in [0.0, 0.1, 4.5] {
            let (status, _, body) = send(
                router(true),
                speech_request(json!({"input": "hello", "voice": "voice-a", "speed": speed})),
            )
            .await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "speed={speed}");
            let v: Value = serde_json::from_slice(&body).unwrap();
            let msg = v["error"]["message"].as_str().unwrap();
            assert!(msg.contains("0.25") && msg.contains("4.0"), "{msg}");
        }

        let (status, _, _) = send(
            router(true),
            speech_request(json!({"input": "hello", "voice": "voice-a", "speed": 4.0})),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "boundary speed 4.0 must pass");
    }

    #[tokio::test]
    async fn speech_malformed_json_envelope_400() {
        let req = Request::builder()
            .method("POST")
            .uri("/v1/audio/speech")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from("{not json"))
            .unwrap();
        let (status, _, body) = send(router(true), req).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["error"]["code"], "invalid_json", "{v}");
        assert_eq!(v["error"]["type"], "invalid_request_error", "{v}");
    }

    #[tokio::test]
    async fn speech_engine_busy_429_when_no_permits() {
        let mut state = stub_state();
        state.semaphore = Arc::new(tokio::sync::Semaphore::new(0));
        let (status, _, body) = send(
            build_router(state),
            speech_request(json!({"input": "hello", "voice": "voice-a"})),
        )
        .await;
        assert_eq!(status, StatusCode::TOO_MANY_REQUESTS);
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["error"]["code"], "engine_busy", "{v}");
    }

    fn stats_request() -> Request<Body> {
        Request::builder()
            .uri("/v1/stats")
            .body(Body::empty())
            .unwrap()
    }

    #[tokio::test]
    async fn stats_counts_requests_errors_and_latency_not_itself() {
        let app = build_router(stub_state());

        let (status, _, body) = send(app.clone(), stats_request()).await;
        assert_eq!(status, StatusCode::OK);
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["requests"], 0, "{v}");
        assert_eq!(v["transcriptions"], 0, "{v}");
        assert_eq!(v["syntheses"], 0, "{v}");
        assert_eq!(v["client_errors"], 0, "{v}");
        assert_eq!(v["server_errors"], 0, "{v}");
        assert_eq!(
            v["latency"]["transcribe"],
            json!({"count": 0, "avg_ms": 0.0}),
            "{v}"
        );
        assert_eq!(v["inference_slots"], 8, "{v}");
        assert_eq!(v["inference_slots_free"], 8, "{v}");
        assert_eq!(v["ws_active"], 0, "{v}");
        assert_eq!(v["ws_total"], 0, "{v}");
        assert!(v["uptime_secs"].as_u64().is_some(), "{v}");

        let (status, _, _) = send(
            app.clone(),
            speech_request(json!({"input": "hello", "voice": "voice-a"})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);

        let (status, _, _) = send(
            app.clone(),
            speech_request(json!({"input": "hello", "voice": "nope"})),
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND);

        let (boundary, body) = multipart_wav(&wav_bytes(16_000, 1, 16_000));
        let (status, _, _) = send(app.clone(), transcribe_request(&boundary, body)).await;
        assert_eq!(status, StatusCode::OK);

        let (boundary, body) = multipart_wav(&wav_bytes(8_000, 1, 8_000));
        let (status, _, _) = send(app.clone(), transcribe_request(&boundary, body)).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);

        let (status, _, body) = send(app.clone(), stats_request()).await;
        assert_eq!(status, StatusCode::OK);
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["requests"], 4, "{v}");
        assert_eq!(v["transcriptions"], 1, "{v}");
        assert_eq!(v["syntheses"], 1, "{v}");
        assert_eq!(v["client_errors"], 2, "{v}");
        assert_eq!(v["server_errors"], 0, "{v}");
        assert_eq!(v["latency"]["transcribe"]["count"], 1, "{v}");
        assert_eq!(v["latency"]["transcribe"]["avg_ms"], 1.0, "{v}");
        assert_eq!(v["latency"]["synthesize"]["count"], 1, "{v}");
        assert!(
            v["latency"]["synthesize"]["avg_ms"].as_f64().is_some(),
            "{v}"
        );
        assert_eq!(v["inference_slots_free"], 8, "{v}");

        let (status, _, body) = send(app.clone(), stats_request()).await;
        assert_eq!(status, StatusCode::OK);
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["requests"], 4, "reading stats must not count itself: {v}");
    }

    fn raw_transcribe_request(wav: Vec<u8>) -> Request<Body> {
        Request::builder()
            .method("POST")
            .uri("/v1/transcribe")
            .header(header::CONTENT_TYPE, "application/octet-stream")
            .body(Body::from(wav))
            .unwrap()
    }

    #[tokio::test]
    async fn raw_transcribe_44k_stereo_and_short_rejection() {
        let (status, _, body) = send(
            router(true),
            raw_transcribe_request(wav_bytes(44_100, 2, 44_100)),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["text"], "hello from stub (en)", "{v}");
        assert_eq!(v["language"], "en", "{v}");
        assert_eq!(v["duration_ms"], 1_000, "{v}");
        assert_eq!(v["processing_time_ms"], 1, "{v}");

        let (status, _, body) = send(
            router(true),
            raw_transcribe_request(wav_bytes(44_100, 2, 100)),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["error"]["code"], "invalid_audio", "{v}");
    }

    #[test]
    fn decode_wav_generalized_downmixes_resamples_and_scales() {
        let decoded = decode_wav_generalized(&wav_bytes(44_100, 2, 44_100)).unwrap();
        assert_eq!(decoded.samples.len(), 16_000);
        let expected = 1_000.0f32 / 32_768.0;
        assert!(
            decoded.samples.iter().all(|s| (s - expected).abs() < 1e-6),
            "stereo downmix of identical channels must keep the level"
        );

        let decoded = decode_wav_generalized(&wav_bytes(8_000, 1, 8_000)).unwrap();
        assert_eq!(decoded.samples.len(), 16_000);

        let mut buffer = Cursor::new(Vec::new());
        {
            let spec = hound::WavSpec {
                channels: 1,
                sample_rate: 16_000,
                bits_per_sample: 24,
                sample_format: hound::SampleFormat::Int,
            };
            let mut w = hound::WavWriter::new(&mut buffer, spec).unwrap();
            for _ in 0..16_000 {
                w.write_sample(4_194_304i32).unwrap();
            }
            w.finalize().unwrap();
        }
        let decoded = decode_wav_generalized(&buffer.into_inner()).unwrap();
        assert!(
            decoded.samples.iter().all(|s| (s - 0.5).abs() < 1e-6),
            "24-bit half scale must decode to 0.5"
        );

        let mut buffer = Cursor::new(Vec::new());
        {
            let spec = hound::WavSpec {
                channels: 1,
                sample_rate: 16_000,
                bits_per_sample: 32,
                sample_format: hound::SampleFormat::Float,
            };
            let mut w = hound::WavWriter::new(&mut buffer, spec).unwrap();
            for _ in 0..16_000 {
                w.write_sample(0.25f32).unwrap();
            }
            w.finalize().unwrap();
        }
        let decoded = decode_wav_generalized(&buffer.into_inner()).unwrap();
        assert!(decoded.samples.iter().all(|s| (s - 0.25).abs() < 1e-6));

        let mut buffer = Cursor::new(Vec::new());
        {
            let spec = hound::WavSpec {
                channels: 1,
                sample_rate: 16_000,
                bits_per_sample: 8,
                sample_format: hound::SampleFormat::Int,
            };
            let mut w = hound::WavWriter::new(&mut buffer, spec).unwrap();
            for _ in 0..16_000 {
                w.write_sample(64i8).unwrap();
            }
            w.finalize().unwrap();
        }
        let decoded = decode_wav_generalized(&buffer.into_inner()).unwrap();
        assert!(decoded.samples.iter().all(|s| (s - 0.5).abs() < 1e-6));
    }

    #[test]
    fn decode_wav_generalized_rejects_over_30min_bad_rate_and_short() {
        let mut wav = wav_bytes(16_000, 1, 16_000);
        let data_bytes = (1_800u32 * 16_000 + 1) * 2;
        wav[40..44].copy_from_slice(&data_bytes.to_le_bytes());
        wav[4..8].copy_from_slice(&(36 + data_bytes).to_le_bytes());
        let err = decode_wav_generalized(&wav).unwrap_err();
        assert_eq!(err.status, StatusCode::PAYLOAD_TOO_LARGE);
        assert_eq!(err.code, "audio_too_long");

        let err = decode_wav_generalized(&wav_bytes(2_000, 1, 16_000)).unwrap_err();
        assert_eq!(err.status, StatusCode::BAD_REQUEST);
        assert_eq!(err.code, "invalid_audio");

        let err = decode_wav_generalized(&wav_bytes(16_000, 1, 100)).unwrap_err();
        assert_eq!(err.status, StatusCode::BAD_REQUEST);
        assert_eq!(err.code, "invalid_audio");

        let err = decode_wav_generalized(b"not a wav").unwrap_err();
        assert_eq!(err.code, "invalid_audio");
    }

    fn raw_synthesize_request(payload: Value) -> Request<Body> {
        Request::builder()
            .method("POST")
            .uri("/v1/synthesize")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(payload.to_string()))
            .unwrap()
    }

    #[tokio::test]
    async fn raw_synthesize_wav_pcm_and_f32_formats() {
        let (status, headers, body) = send(
            router(true),
            raw_synthesize_request(json!({"text": "hello", "voice": "voice-a", "seed": 42})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(headers[header::CONTENT_TYPE], "audio/wav");
        let mut reader = hound::WavReader::new(Cursor::new(body)).unwrap();
        let spec = reader.spec();
        assert_eq!(spec.sample_rate, 24_000);
        assert_eq!(spec.bits_per_sample, 16);
        assert_eq!(spec.sample_format, hound::SampleFormat::Int);
        assert_eq!(reader.samples::<i16>().count(), 2_400);

        let (status, headers, body) = send(
            router(true),
            raw_synthesize_request(json!({"text": "hello", "format": "pcm16"})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(headers[header::CONTENT_TYPE], "audio/L16");
        assert_eq!(headers["x-sample-rate"], "24000");
        assert_eq!(headers["x-channels"], "1");
        assert_eq!(body.len(), 2_400 * 2);

        let (status, _, body) = send(
            router(true),
            raw_synthesize_request(json!({"text": "hello", "voice": "voice-a", "format": "float"})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let mut reader = hound::WavReader::new(Cursor::new(body)).unwrap();
        let spec = reader.spec();
        assert_eq!(spec.sample_format, hound::SampleFormat::Float);
        assert_eq!(spec.bits_per_sample, 32);
        assert_eq!(reader.samples::<f32>().count(), 2_400);

        let (status, _, body) = send(
            router(true),
            raw_synthesize_request(json!({"text": "hello", "format": "mp3"})),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert!(
            v["error"]["message"].as_str().unwrap().contains("mp3"),
            "{v}"
        );

        let (status, _, body) = send(
            router(true),
            raw_synthesize_request(json!({"text": "a".repeat(4_097)})),
        )
        .await;
        assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["error"]["code"], "text_too_long", "{v}");
    }

    #[tokio::test]
    async fn models_list_get_and_unknown_model() {
        let (status, _, body) = send(
            router(true),
            Request::builder()
                .uri("/v1/models")
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["object"], "list");
        let data = v["data"].as_array().unwrap();
        assert!(!data.is_empty());
        let first = &data[0];
        assert_eq!(first["id"], first["name"]);
        assert_eq!(first["object"], "model");
        assert_eq!(first["created"], 0);
        assert_eq!(first["owned_by"], "oris");
        assert!(first["downloaded"].is_boolean(), "{first}");
        assert!(v["models"].as_array().is_some_and(|m| !m.is_empty()));

        let (status, _, body) = send(
            router(true),
            Request::builder()
                .uri("/v1/models/nspeech-moonshine")
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["id"], "nspeech-moonshine");
        assert_eq!(v["object"], "model");

        let (status, _, body) = send(
            router(true),
            Request::builder()
                .uri("/v1/models/no-such-model")
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["error"]["code"], "unknown_model", "{v}");
        assert_eq!(v["error"]["type"], "invalid_request_error", "{v}");
    }

    #[tokio::test]
    async fn demo_page_at_root_html_csp_and_ids() {
        let (status, headers, body) = send(
            router(true),
            Request::builder()
                .uri("http://127.0.0.1:18111/")
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let html = String::from_utf8(body).unwrap();
        assert!(html.contains("<title>Oris</title>"), "{html}");
        for id in [
            "transcribe-file",
            "transcribe-btn",
            "transcribe-result",
            "synth-text",
            "synth-voice",
            "synth-btn",
            "synth-audio",
            "stream-file",
            "stream-btn",
            "stream-log",
        ] {
            assert!(html.contains(&format!("id=\"{id}\"")), "missing #{id}");
        }
        for needle in [
            "/v1/audio/transcriptions",
            "/v1/audio/speech",
            "/v1/audio/voices",
            "/v1/audio/transcriptions/stream",
        ] {
            assert!(html.contains(needle), "missing {needle}");
        }
        // No external assets: no remote script/style/image loads.
        assert!(!html.contains("src=\"http"), "{html}");
        assert!(!html.contains("href=\"http"), "{html}");
        let ct = headers.get(header::CONTENT_TYPE).unwrap().to_str().unwrap();
        assert!(ct.starts_with("text/html"), "{ct}");
        let csp = headers
            .get(header::CONTENT_SECURITY_POLICY)
            .expect("CSP header")
            .to_str()
            .unwrap();
        assert!(csp.contains("default-src 'self'"), "{csp}");
        assert!(csp.contains("frame-ancestors 'none'"), "{csp}");
        assert!(csp.contains("ws://127.0.0.1:18111"), "{csp}");
        assert_eq!(
            headers.get(header::X_CONTENT_TYPE_OPTIONS).unwrap(),
            "nosniff"
        );
        assert_eq!(headers.get(header::CACHE_CONTROL).unwrap(), "no-store");

        // Origin-form requests (real HTTP/1.1) carry no URI
        // authority; the CSP host then comes from the Host header.
        let (status, headers, _) = send(
            router(true),
            Request::builder()
                .uri("/")
                .header(header::HOST, "127.0.0.1:18112")
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let csp = headers
            .get(header::CONTENT_SECURITY_POLICY)
            .expect("CSP header")
            .to_str()
            .unwrap();
        assert!(csp.contains("ws://127.0.0.1:18112"), "{csp}");
    }

    #[test]
    fn demo_connect_src_sanitizes_authority() {
        assert_eq!(
            demo_connect_src(Some("127.0.0.1:8080")),
            "'self' ws://127.0.0.1:8080"
        );
        assert_eq!(
            demo_connect_src(Some("[::1]:8080")),
            "'self' ws://[::1]:8080"
        );
        for bad in ["", "evil host", "a;b", "a'b", "a\"b", "a/b", "a\\b"] {
            assert_eq!(demo_connect_src(Some(bad)), "'self'", "{bad:?}");
        }
        assert_eq!(demo_connect_src(None), "'self'");
    }

    #[tokio::test]
    async fn unknown_route_fallback_envelope_404() {
        let (status, _, body) = send(
            router(true),
            Request::builder().uri("/nope").body(Body::empty()).unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["error"]["code"], "not_found", "{v}");
        assert_eq!(v["error"]["type"], "invalid_request_error", "{v}");
    }

    #[tokio::test]
    async fn oversize_body_413() {
        let oversize = "a".repeat(MAX_BODY_BYTES + 1);
        let req = Request::builder()
            .method("POST")
            .uri("/v1/audio/speech")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(oversize))
            .unwrap();
        let (status, _, _) = send(router(true), req).await;
        assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);
    }
    // -- Streaming STT WebSocket route --

    /// Fake session: one partial per push, one final on finish.
    struct FakeStreamSession {
        total_samples: usize,
    }

    impl StreamingSttSession for FakeStreamSession {
        fn push(&mut self, samples: &[f32]) -> Result<Vec<StreamEvent>, EngineError> {
            self.total_samples += samples.len();
            Ok(vec![StreamEvent::Partial {
                text: "partial".into(),
                segment: 1,
                start_ms: 0,
                end_ms: (self.total_samples / 16) as u64,
            }])
        }
        fn finish(&mut self) -> Result<Vec<StreamEvent>, EngineError> {
            Ok(vec![StreamEvent::Final {
                text: "hello from stub stream".into(),
                segment: 1,
                start_ms: 0,
                end_ms: (self.total_samples / 16) as u64,
            }])
        }
    }

    /// Stub engine that advertises streaming STT.
    struct StubStreamEngine;

    impl Engine for StubStreamEngine {
        fn name(&self) -> &str {
            "stub-stream"
        }
        fn info(&self) -> EngineInfo {
            EngineInfo {
                stt_sample_rate: 16_000,
                tts_sample_rate: Some(24_000),
                streaming_stt: true,
                stt_available: true,
                tts_available: true,
            }
        }
        fn voices(&self) -> Vec<VoiceInfo> {
            vec![VoiceInfo {
                id: "voice-a".into(),
                name: "Voice A".into(),
            }]
        }
        fn transcribe(
            &self,
            _audio: &Audio16kMono,
            _opts: &TranscribeOpts,
        ) -> Result<Transcript, EngineError> {
            Ok(Transcript {
                text: "hello from stub".into(),
                engine_ms: 1,
                words: Vec::new(),
                segments: Vec::new(),
            })
        }
        fn synthesize(
            &self,
            _text: &str,
            _voice: &str,
            _opts: &SynthOpts,
        ) -> Result<SynthAudio, EngineError> {
            Ok(SynthAudio {
                samples: vec![0.0; 2_400],
                sample_rate: 24_000,
            })
        }
        fn start_stt_stream(
            &self,
            _opts: &StreamSttOpts,
        ) -> Result<Box<dyn StreamingSttSession>, EngineError> {
            Ok(Box::new(FakeStreamSession { total_samples: 0 }))
        }
    }

    fn stream_router(ready: bool) -> Router {
        build_router(AppState::new(
            Arc::new(StubStreamEngine),
            Arc::new(AtomicBool::new(ready)),
        ))
    }

    // -- SSE batch streaming (`stream=true`) --

    /// Prefix-growing fake session for the SSE route: each push
    /// extends the segment text, finish commits the full sentence.
    struct SseStubSession {
        pushes: usize,
    }

    impl StreamingSttSession for SseStubSession {
        fn push(&mut self, _samples: &[f32]) -> Result<Vec<StreamEvent>, EngineError> {
            self.pushes += 1;
            let text = match self.pushes {
                1 => "hello",
                2 => "hello from",
                _ => "hello from stub",
            };
            Ok(vec![StreamEvent::Partial {
                text: text.into(),
                segment: 1,
                start_ms: 0,
                end_ms: 0,
            }])
        }
        fn finish(&mut self) -> Result<Vec<StreamEvent>, EngineError> {
            Ok(vec![StreamEvent::Final {
                text: "hello from stub stream".into(),
                segment: 1,
                start_ms: 0,
                end_ms: 0,
            }])
        }
    }

    /// Non-sherpa stub engine with a streaming session (the nspeech
    /// shape): SSE must come from its session events, not batch.
    struct SseStubEngine;

    impl Engine for SseStubEngine {
        fn name(&self) -> &str {
            "stub-sse"
        }
        fn info(&self) -> EngineInfo {
            EngineInfo {
                stt_sample_rate: 16_000,
                tts_sample_rate: Some(24_000),
                streaming_stt: true,
                stt_available: true,
                tts_available: true,
            }
        }
        fn voices(&self) -> Vec<VoiceInfo> {
            vec![VoiceInfo {
                id: "voice-a".into(),
                name: "Voice A".into(),
            }]
        }
        fn transcribe(
            &self,
            _audio: &Audio16kMono,
            _opts: &TranscribeOpts,
        ) -> Result<Transcript, EngineError> {
            Ok(Transcript {
                text: "batch should not be used".into(),
                engine_ms: 1,
                words: Vec::new(),
                segments: Vec::new(),
            })
        }
        fn synthesize(
            &self,
            _text: &str,
            _voice: &str,
            _opts: &SynthOpts,
        ) -> Result<SynthAudio, EngineError> {
            Ok(SynthAudio {
                samples: vec![0.0; 2_400],
                sample_rate: 24_000,
            })
        }
        fn start_stt_stream(
            &self,
            _opts: &StreamSttOpts,
        ) -> Result<Box<dyn StreamingSttSession>, EngineError> {
            Ok(Box::new(SseStubSession { pushes: 0 }))
        }
    }

    /// Sherpa-named stub: batch transcribe wins even though a
    /// streaming session exists (its text must never appear).
    struct SherpaStubEngine;

    impl Engine for SherpaStubEngine {
        fn name(&self) -> &str {
            "sherpa"
        }
        fn info(&self) -> EngineInfo {
            EngineInfo {
                stt_sample_rate: 16_000,
                tts_sample_rate: Some(24_000),
                streaming_stt: true,
                stt_available: true,
                tts_available: true,
            }
        }
        fn voices(&self) -> Vec<VoiceInfo> {
            vec![VoiceInfo {
                id: "voice-a".into(),
                name: "Voice A".into(),
            }]
        }
        fn transcribe(
            &self,
            _audio: &Audio16kMono,
            _opts: &TranscribeOpts,
        ) -> Result<Transcript, EngineError> {
            Ok(Transcript {
                text: "hello from sherpa stub".into(),
                engine_ms: 1,
                words: Vec::new(),
                segments: Vec::new(),
            })
        }
        fn synthesize(
            &self,
            _text: &str,
            _voice: &str,
            _opts: &SynthOpts,
        ) -> Result<SynthAudio, EngineError> {
            Ok(SynthAudio {
                samples: vec![0.0; 2_400],
                sample_rate: 24_000,
            })
        }
        fn start_stt_stream(
            &self,
            _opts: &StreamSttOpts,
        ) -> Result<Box<dyn StreamingSttSession>, EngineError> {
            Ok(Box::new(FakeStreamSession { total_samples: 0 }))
        }
    }

    /// Parse an SSE body into (event, data JSON) pairs.
    fn parse_sse(body: &[u8]) -> Vec<(String, Value)> {
        let text = String::from_utf8(body.to_vec()).unwrap();
        text.split("\n\n")
            .filter(|frame| !frame.is_empty())
            .map(|frame| {
                let mut event = String::new();
                let mut data = None;
                for line in frame.lines() {
                    if let Some(rest) = line.strip_prefix("event: ") {
                        event = rest.to_string();
                    } else if let Some(rest) = line.strip_prefix("data: ") {
                        data = Some(serde_json::from_str(rest).unwrap());
                    }
                }
                (event, data.expect("SSE frame without data"))
            })
            .collect()
    }

    async fn sse_request(
        engine: Arc<dyn Engine>,
        fields: &[(&str, &str)],
    ) -> (StatusCode, axum::http::HeaderMap, Vec<u8>) {
        let router = build_router(AppState::new(engine, Arc::new(AtomicBool::new(true))));
        // 4_800 frames at 1_600 samples/push = exactly 3 pushes.
        let wav = wav_bytes(16_000, 1, 4_800);
        let (boundary, body) = multipart_wav_with_fields(&wav, fields);
        send(router, transcribe_request(&boundary, body)).await
    }

    #[tokio::test]
    async fn transcriptions_sse_streaming_session_deltas_then_done() {
        let (status, headers, body) =
            sse_request(Arc::new(SseStubEngine), &[("stream", "true")]).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(
            headers.get(header::CONTENT_TYPE).unwrap(),
            "text/event-stream"
        );
        let events = parse_sse(&body);
        let types: Vec<&str> = events
            .iter()
            .map(|(_, data)| data["type"].as_str().unwrap())
            .collect();
        assert_eq!(
            types,
            [
                "transcript.text.delta",
                "transcript.text.delta",
                "transcript.text.delta",
                "transcript.text.delta",
                "transcript.text.done",
            ],
            "{events:?}"
        );
        for (event, data) in &events {
            assert_eq!(event, data["type"].as_str().unwrap(), "{data}");
        }
        let concatenated: String = events[..4]
            .iter()
            .map(|(_, data)| data["delta"].as_str().unwrap())
            .collect();
        assert_eq!(concatenated, "hello from stub stream");
        assert_eq!(events[4].1["text"], "hello from stub stream");
        assert!(!String::from_utf8_lossy(&body).contains("batch should not be used"));
    }

    #[tokio::test]
    async fn transcriptions_sse_sherpa_single_delta() {
        let (status, headers, body) =
            sse_request(Arc::new(SherpaStubEngine), &[("stream", "true")]).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(
            headers.get(header::CONTENT_TYPE).unwrap(),
            "text/event-stream"
        );
        let events = parse_sse(&body);
        assert_eq!(events.len(), 2, "{events:?}");
        assert_eq!(events[0].0, "transcript.text.delta");
        assert_eq!(events[0].1["delta"], "hello from sherpa stub");
        assert_eq!(events[1].0, "transcript.text.done");
        assert_eq!(events[1].1["text"], "hello from sherpa stub");
        assert!(!String::from_utf8_lossy(&body).contains("hello from stub stream"));
    }

    #[tokio::test]
    async fn transcriptions_sse_stream_false_stays_json_and_bad_value_400() {
        let (status, headers, body) =
            sse_request(Arc::new(SseStubEngine), &[("stream", "false")]).await;
        assert_eq!(status, StatusCode::OK);
        assert!(
            headers
                .get(header::CONTENT_TYPE)
                .unwrap()
                .to_str()
                .unwrap()
                .contains("application/json"),
            "{headers:?}"
        );
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["text"], "batch should not be used");

        let (status, _, body) =
            sse_request(Arc::new(SseStubEngine), &[("stream", "yesplease")]).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert!(
            v["error"]["message"]
                .as_str()
                .unwrap()
                .contains("yesplease"),
            "{v}"
        );
    }

    #[test]
    fn sse_mapper_segments_and_revision() {
        let ev = |text: &str, segment: u32, final_: bool| {
            if final_ {
                StreamEvent::Final {
                    text: text.into(),
                    segment,
                    start_ms: 0,
                    end_ms: 0,
                }
            } else {
                StreamEvent::Partial {
                    text: text.into(),
                    segment,
                    start_ms: 0,
                    end_ms: 0,
                }
            }
        };
        let mut mapper = SseDeltaMapper::default();
        let mut deltas = Vec::new();
        for event in [
            ev("ask not", 1, false),
            ev("ask not what", 1, true),
            ev("your country", 2, false),
            ev("your country can", 2, true),
        ] {
            if let Some(delta) = mapper.on_event(&event) {
                deltas.push(delta);
            }
        }
        assert_eq!(deltas, ["ask not", " what", " your country", " can"]);
        assert_eq!(mapper.finish_text(), "ask not what your country can");

        // A revised partial that no longer extends the emitted
        // prefix is emitted whole; finals stay authoritative.
        let mut mapper = SseDeltaMapper::default();
        assert_eq!(
            mapper.on_event(&ev("hello XYZ", 1, false)).as_deref(),
            Some("hello XYZ")
        );
        assert_eq!(
            mapper.on_event(&ev("hello from", 1, false)).as_deref(),
            Some("hello from")
        );
        assert_eq!(
            mapper.on_event(&ev("hello from stub", 1, true)).as_deref(),
            Some(" stub")
        );
        assert_eq!(mapper.finish_text(), "hello from stub");
    }

    #[test]
    fn sse_error_frame_shape() {
        let frame = sse_error_frame("inference", "boom");
        assert!(frame.starts_with("event: error\ndata: "), "{frame}");
        assert!(frame.ends_with("\n\n"), "{frame}");
        let data: Value = serde_json::from_str(
            frame
                .lines()
                .nth(1)
                .unwrap()
                .strip_prefix("data: ")
                .unwrap(),
        )
        .unwrap();
        assert_eq!(data["type"], "error");
        assert_eq!(data["error"]["kind"], "inference");
        assert_eq!(data["error"]["message"], "boom");
    }

    #[tokio::test]
    async fn capabilities_advertise_transcription_sse() {
        let (status, _, body) = send(
            router(true),
            Request::builder()
                .uri("/v1/capabilities")
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(
            v["streaming"]["stt_sse"],
            "POST /v1/audio/transcriptions with multipart stream=true"
        );
        assert_eq!(v["streaming"]["stt_sse_events"][0], "transcript.text.delta");
        assert_eq!(v["streaming"]["stt_sse_events"][1], "transcript.text.done");
    }

    /// Connect expecting the upgrade to be refused pre-upgrade;
    /// returns (HTTP status, parsed error body). Axum's
    /// `WebSocketUpgrade` extractor needs a real hyper upgrade, so
    /// these checks run over loopback TCP, not tower oneshot.
    async fn connect_refused(url: &str, headers: &[(&str, &str)]) -> (u16, Value) {
        // A hand-built request needs the handshake headers the
        // URL conversion would otherwise add.
        let host = url
            .split("://")
            .nth(1)
            .unwrap_or(url)
            .split('/')
            .next()
            .unwrap_or("");
        let mut req = axum::http::Request::builder()
            .uri(url)
            .header("Host", host)
            .header("Connection", "Upgrade")
            .header("Upgrade", "websocket")
            .header("Sec-WebSocket-Version", "13")
            .header("Sec-WebSocket-Key", "dGhlIHNhbXBsZSBub25jZQ==");
        for &(name, value) in headers {
            req = req.header(name, value);
        }
        let req = req.body(()).expect("valid client request");
        match tokio_tungstenite::connect_async(req).await {
            Ok(_) => panic!("upgrade unexpectedly succeeded"),
            Err(tokio_tungstenite::tungstenite::Error::Http(resp)) => {
                let status = resp.status().as_u16();
                let body = resp.into_body().unwrap_or_default();
                (status, serde_json::from_slice(&body).unwrap())
            }
            Err(err) => panic!("expected HTTP refusal, got {err}"),
        }
    }

    #[tokio::test]
    async fn stream_route_501_when_engine_has_no_streaming() {
        // The plain StubEngine reports streaming_stt=false (sherpa
        // without an online model behaves the same way).
        let (url, server) = spawn_stream_server(router(true)).await;
        let (status, v) = connect_refused(&url, &[]).await;
        assert_eq!(status, 501);
        assert_eq!(v["error"]["code"], "streaming_unavailable", "{v}");
        server.abort();
    }

    #[tokio::test]
    async fn stream_route_503_when_not_ready_and_session_limit() {
        let (url, server) = spawn_stream_server(stream_router(false)).await;
        let (status, v) = connect_refused(&url, &[]).await;
        assert_eq!(status, 503);
        assert_eq!(v["error"]["code"], "not_ready", "{v}");
        server.abort();

        let mut state = AppState::new(Arc::new(StubStreamEngine), Arc::new(AtomicBool::new(true)));
        state.stream_sessions = Arc::new(tokio::sync::Semaphore::new(0));
        state.max_stream_sessions = 0;
        let (url, server) = spawn_stream_server(build_router(state)).await;
        let (status, v) = connect_refused(&url, &[]).await;
        assert_eq!(status, 503);
        assert_eq!(v["error"]["code"], "session_limit", "{v}");
        server.abort();
    }

    #[tokio::test]
    async fn stream_route_403_for_non_loopback_origin() {
        let (url, server) = spawn_stream_server(stream_router(true)).await;
        let (status, v) = connect_refused(&url, &[("Origin", "https://evil.example")]).await;
        assert_eq!(status, 403);
        assert_eq!(v["error"]["code"], "forbidden_origin", "{v}");
        assert!(
            v["error"]["message"]
                .as_str()
                .unwrap()
                .contains("evil.example"),
            "{v}"
        );
        server.abort();
    }

    #[test]
    fn origin_loopback_classification() {
        for origin in [
            "http://localhost:18080",
            "http://127.0.0.1:18080",
            "http://[::1]:18080",
            "ws://localhost",
        ] {
            assert!(origin_is_loopback(origin), "{origin}");
        }
        for origin in ["https://evil.example", "http://192.168.1.5:18080"] {
            assert!(!origin_is_loopback(origin), "{origin}");
        }
    }

    #[test]
    fn stream_config_frame_validation() {
        // Defaults when every field is absent.
        let opts = parse_stream_config(&json!({"type": "config"})).unwrap();
        assert_eq!(opts, StreamSttOpts::default());

        let opts = parse_stream_config(&json!({
            "type": "config",
            "sample_rate": 16000,
            "encoding": "pcm_s16le",
            "language": "EN",
            "endpoint_silence_ms": 800,
            "max_segment_ms": 30000,
            "unknown_future_field": true,
        }))
        .unwrap();
        assert_eq!(opts.language.as_deref(), Some("en"));
        assert_eq!(opts.endpoint_silence_ms, 800);
        assert_eq!(opts.max_segment_ms, 30_000);

        let err = parse_stream_config(&json!({"sample_rate": 8000})).unwrap_err();
        let StreamOutbound::Error { kind, message, .. } = err else {
            panic!("expected wire error");
        };
        assert_eq!(kind, "bad_sample_rate");
        assert!(message.contains("8000"), "{message}");

        let err = parse_stream_config(&json!({"encoding": "opus"})).unwrap_err();
        let StreamOutbound::Error { kind, .. } = err else {
            panic!("expected wire error");
        };
        assert_eq!(kind, "unsupported_encoding");

        let err = parse_stream_config(&json!({"language": "fr"})).unwrap_err();
        let StreamOutbound::Error { kind, .. } = err else {
            panic!("expected wire error");
        };
        assert_eq!(kind, "bad_config");
    }

    /// Bind the router on an ephemeral loopback port; returns the
    /// base URL and the server task (abort to stop).
    async fn spawn_stream_server(router: Router) -> (String, tokio::task::JoinHandle<()>) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = tokio::task::spawn(async move {
            let _ = axum::serve(listener, router).await;
        });
        (
            format!("ws://{addr}/v1/audio/transcriptions/stream"),
            handle,
        )
    }

    type WsClient = tokio_tungstenite::WebSocketStream<
        tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>,
    >;
    use tokio_tungstenite::tungstenite::protocol::{
        Message as ClientMessage, frame::coding::CloseCode as ClientCloseCode,
    };

    /// Next text frame as JSON, with a timeout so a wedged server
    /// fails the test instead of hanging it.
    async fn next_json(ws: &mut WsClient) -> Value {
        let msg = tokio::time::timeout(Duration::from_secs(5), ws.next())
            .await
            .expect("timed out waiting for WS frame")
            .expect("WS stream ended")
            .expect("WS stream error");
        match msg {
            ClientMessage::Text(text) => serde_json::from_str(text.as_str()).unwrap(),
            other => panic!("expected text frame, got {other:?}"),
        }
    }

    /// Read frames until one has the given `type` (skipping others).
    async fn next_json_of_type(ws: &mut WsClient, want: &str) -> Value {
        loop {
            let v = next_json(ws).await;
            if v["type"] == want {
                return v;
            }
        }
    }

    /// Read until the server's closeframe; returns its code.
    async fn next_close_code(ws: &mut WsClient) -> ClientCloseCode {
        let msg = tokio::time::timeout(Duration::from_secs(5), ws.next())
            .await
            .expect("timed out waiting for WS close")
            .expect("WS stream ended before close")
            .expect("WS stream error");
        match msg {
            ClientMessage::Close(Some(frame)) => frame.code,
            other => panic!("expected close frame, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn stream_ws_config_audio_stop_roundtrip() {
        let (url, server) = spawn_stream_server(stream_router(true)).await;
        let (mut ws, _) = tokio_tungstenite::connect_async(&url).await.unwrap();

        let ready = next_json_of_type(&mut ws, "ready").await;
        assert_eq!(ready["engine"], "stub-stream");
        assert_eq!(ready["sample_rate"], 16_000);
        let session = ready["session"].as_str().unwrap().to_string();
        assert!(!session.is_empty());

        ws.send(ClientMessage::Text(
            json!({"type": "config", "sample_rate": 16000, "encoding": "pcm_s16le"})
                .to_string()
                .into(),
        ))
        .await
        .unwrap();
        // 100 ms of s16le PCM (1600 samples).
        let mut pcm = Vec::with_capacity(3_200);
        for i in 0..1_600i16 {
            pcm.extend_from_slice(&i.to_le_bytes());
        }
        ws.send(ClientMessage::Binary(pcm.into())).await.unwrap();

        let partial = next_json_of_type(&mut ws, "partial").await;
        assert_eq!(partial["session"], session);
        assert_eq!(partial["seq"], 1);
        assert_eq!(partial["segment"], 1);
        assert_eq!(partial["text"], "partial");
        assert_eq!(partial["end_ms"], 100);

        ws.send(ClientMessage::Text(
            json!({"type": "stop"}).to_string().into(),
        ))
        .await
        .unwrap();
        let fin = next_json_of_type(&mut ws, "final").await;
        assert_eq!(fin["text"], "hello from stub stream");
        assert_eq!(fin["seq"], 2);

        let done = next_json_of_type(&mut ws, "done").await;
        assert_eq!(done["segments"], 1);
        assert_eq!(done["audio_ms"], 100);
        assert_eq!(done["partials"], 1);

        assert_eq!(next_close_code(&mut ws).await, ClientCloseCode::Normal);
        server.abort();
    }

    #[tokio::test]
    async fn ws_session_counts_in_stats() {
        let state = AppState::new(Arc::new(StubStreamEngine), Arc::new(AtomicBool::new(true)));
        let stats = state.stats.clone();
        let (url, server) = spawn_stream_server(build_router(state)).await;
        let (mut ws, _) = tokio_tungstenite::connect_async(&url).await.unwrap();
        let _ = next_json_of_type(&mut ws, "ready").await;

        ws.send(ClientMessage::Text(
            json!({"type": "stop"}).to_string().into(),
        ))
        .await
        .unwrap();
        let _ = next_json_of_type(&mut ws, "final").await;
        let _ = next_json_of_type(&mut ws, "done").await;
        assert_eq!(next_close_code(&mut ws).await, ClientCloseCode::Normal);
        drop(ws);

        let deadline = Instant::now() + Duration::from_secs(5);
        while stats.ws_active.load(Ordering::Relaxed) != 0 && Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert_eq!(stats.ws_active.load(Ordering::Relaxed), 0);
        assert_eq!(stats.ws_total.load(Ordering::Relaxed), 1);
        assert_eq!(stats.requests.load(Ordering::Relaxed), 1);
        assert_eq!(
            stats.transcriptions.load(Ordering::Relaxed),
            1,
            "one WS final counts as one transcription"
        );
        server.abort();
    }

    #[tokio::test]
    async fn stream_ws_bad_sample_rate_config_fatal_1008() {
        let (url, server) = spawn_stream_server(stream_router(true)).await;
        let (mut ws, _) = tokio_tungstenite::connect_async(&url).await.unwrap();
        let _ = next_json_of_type(&mut ws, "ready").await;

        ws.send(ClientMessage::Text(
            json!({"type": "config", "sample_rate": 8000})
                .to_string()
                .into(),
        ))
        .await
        .unwrap();
        let err = next_json_of_type(&mut ws, "error").await;
        assert_eq!(err["error"]["kind"], "bad_sample_rate");
        assert!(
            err["error"]["message"].as_str().unwrap().contains("8000"),
            "{err}"
        );
        assert_eq!(next_close_code(&mut ws).await, ClientCloseCode::Policy);
        server.abort();
    }

    #[tokio::test]
    async fn stream_ws_config_after_audio_fatal_1008() {
        let (url, server) = spawn_stream_server(stream_router(true)).await;
        let (mut ws, _) = tokio_tungstenite::connect_async(&url).await.unwrap();
        let _ = next_json_of_type(&mut ws, "ready").await;

        ws.send(ClientMessage::Binary(vec![0u8; 3_200].into()))
            .await
            .unwrap();
        ws.send(ClientMessage::Text(
            json!({"type": "config", "sample_rate": 16000})
                .to_string()
                .into(),
        ))
        .await
        .unwrap();
        let err = next_json_of_type(&mut ws, "error").await;
        assert_eq!(err["error"]["kind"], "bad_config");
        assert_eq!(next_close_code(&mut ws).await, ClientCloseCode::Policy);
        server.abort();
    }

    /// Word-normalize for stream-vs-batch comparison: lowercase,
    /// punctuation stripped, whitespace-collapsed.
    fn smoke_words(text: &str) -> Vec<String> {
        text.split_whitespace()
            .map(|w| {
                w.trim_matches(|c: char| !c.is_alphanumeric())
                    .to_ascii_lowercase()
            })
            .filter(|w| !w.is_empty())
            .collect()
    }

    /// Live WebSocket smoke against a real engine: stream the
    /// fixture WAV as 100 ms s16le frames, collect events until
    /// `done`, and compare the joined finals (word-normalized)
    /// against the batch `transcribe` transcript of the same audio.
    ///
    /// Run on a host with models, e.g.:
    /// `ORIS_TEST_MODELS=<models-dir> ORIS_SMOKE_ENGINE=nspeech \
    ///  cargo test -p oris --features nspeech --bin oris \
    ///  stream_ws_live_smoke -- --ignored --nocapture`
    /// `ORIS_TEST_WAV` overrides the fixture (default:
    /// `benches/fixtures/stt/0.wav` in the workspace, else
    /// `<models-dir>/jfk.wav`). For `sherpa` without a streaming
    /// model loaded, the expected outcome is the pre-upgrade 501.
    #[tokio::test]
    #[ignore = "requires models: set ORIS_TEST_MODELS and run with --ignored"]
    async fn stream_ws_live_smoke_matches_batch() {
        let engine_kind =
            std::env::var("ORIS_SMOKE_ENGINE").unwrap_or_else(|_| "nspeech".to_string());
        let models_dir = PathBuf::from(
            std::env::var("ORIS_TEST_MODELS").expect("set ORIS_TEST_MODELS to the models dir"),
        );
        let threads: i32 = std::env::var("ORIS_TEST_THREADS")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|t: &i32| *t > 0)
            .unwrap_or(4);

        let engine: Arc<dyn Engine> = match engine_kind.as_str() {
            "nspeech" => {
                #[cfg(feature = "nspeech")]
                {
                    Arc::new(
                        oris_nspeech::NspeechEngine::load(&models_dir, threads)
                            .expect("load nspeech engine"),
                    )
                }
                #[cfg(not(feature = "nspeech"))]
                {
                    panic!("--features nspeech required for ORIS_SMOKE_ENGINE=nspeech")
                }
            }
            "sherpa" => {
                #[cfg(feature = "sherpa")]
                {
                    Arc::new(
                        oris_sherpa::SherpaEngine::load(&models_dir, threads)
                            .expect("load sherpa engine"),
                    )
                }
                #[cfg(not(feature = "sherpa"))]
                {
                    panic!("sherpa feature required for ORIS_SMOKE_ENGINE=sherpa")
                }
            }
            other => panic!("unknown ORIS_SMOKE_ENGINE {other:?}"),
        };

        let wav_path = std::env::var_os("ORIS_TEST_WAV")
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                let workspace_fixture = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                    .join("../../benches/fixtures/stt/0.wav");
                if workspace_fixture.exists() {
                    workspace_fixture
                } else {
                    models_dir.join("jfk.wav")
                }
            });
        let wav_bytes = std::fs::read(&wav_path)
            .unwrap_or_else(|e| panic!("read fixture {}: {e}", wav_path.display()));
        let audio = decode_wav(&wav_bytes).expect("fixture must decode as 16 kHz mono WAV");

        let batch = engine
            .transcribe(&audio, &TranscribeOpts::default())
            .expect("batch transcribe");
        eprintln!("batch transcript: {:?}", batch.text);

        let state = AppState::new(engine, Arc::new(AtomicBool::new(true)));
        let (url, server) = spawn_stream_server(build_router(state)).await;
        let mut ws = match tokio_tungstenite::connect_async(&url).await {
            Ok((ws, _)) => ws,
            Err(tokio_tungstenite::tungstenite::Error::Http(resp))
                if engine_kind == "sherpa" && resp.status().as_u16() == 501 =>
            {
                eprintln!(
                    "sherpa streaming unavailable pre-upgrade (501) as expected \
                     without a streaming model: {resp:?}"
                );
                server.abort();
                return;
            }
            Err(err) => panic!("connect to stream endpoint: {err}"),
        };

        let ready = next_json_of_type(&mut ws, "ready").await;
        assert_eq!(ready["engine"], engine_kind);
        assert_eq!(ready["sample_rate"], 16_000);
        eprintln!("ready: {ready}");

        ws.send(ClientMessage::Text(
            json!({
                "type": "config",
                "sample_rate": 16000,
                "encoding": "pcm_s16le",
                "endpoint_silence_ms": 1200,
            })
            .to_string()
            .into(),
        ))
        .await
        .unwrap();
        for chunk in audio.samples.chunks(1_600) {
            let mut pcm = Vec::with_capacity(chunk.len() * 2);
            for &s in chunk {
                pcm.extend_from_slice(&to_i16(s).to_le_bytes());
            }
            ws.send(ClientMessage::Binary(pcm.into())).await.unwrap();
        }
        ws.send(ClientMessage::Text(
            json!({"type": "stop"}).to_string().into(),
        ))
        .await
        .unwrap();

        let mut finals: Vec<String> = Vec::new();
        let mut partials: u64 = 0;
        let mut done: Option<Value> = None;
        let collect = async {
            loop {
                let msg = ws.next().await.expect("WS stream ended")?;
                match msg {
                    ClientMessage::Text(text) => {
                        let v: Value = serde_json::from_str(text.as_str())?;
                        eprintln!("event: {v}");
                        match v["type"].as_str().unwrap_or_default() {
                            "partial" => partials += 1,
                            "final" => {
                                finals.push(v["text"].as_str().unwrap_or_default().to_string())
                            }
                            "error" => panic!("server error event: {v}"),
                            "done" => {
                                done = Some(v);
                                break;
                            }
                            _ => {}
                        }
                    }
                    ClientMessage::Close(frame) => {
                        panic!("socket closed before done: {frame:?}")
                    }
                    _ => {}
                }
            }
            Ok::<(), Box<dyn std::error::Error>>(())
        };
        tokio::time::timeout(Duration::from_secs(600), collect)
            .await
            .expect("timed out collecting stream events")
            .expect("collect events");
        assert_eq!(next_close_code(&mut ws).await, ClientCloseCode::Normal);
        server.abort();

        let done = done.expect("done event");
        eprintln!("done: {done} (partials seen by client: {partials})");
        assert_eq!(
            done["segments"].as_u64().unwrap(),
            finals.len() as u64,
            "done.segments must equal the number of finals"
        );
        let streamed = finals.join(" ");
        eprintln!("streamed finals joined: {streamed:?}");
        assert_eq!(
            smoke_words(&streamed),
            smoke_words(&batch.text),
            "streamed finals must match the batch transcript word-for-word \
             (normalized); batch={:?} streamed={streamed:?}",
            batch.text
        );
    }

    #[test]
    fn named_models_none_and_engine_defaults_accepted() {
        assert!(validate_named_models(EngineArg::Sherpa, None, None).is_ok());
        assert!(validate_named_models(EngineArg::Nspeech, None, None).is_ok());
        assert!(
            validate_named_models(
                EngineArg::Sherpa,
                Some("sherpa-whisper-tiny-en"),
                Some("sherpa-kokoro-int8-en"),
            )
            .is_ok()
        );
        assert!(
            validate_named_models(
                EngineArg::Nspeech,
                Some("nspeech-moonshine"),
                Some("nspeech-kokoro"),
            )
            .is_ok()
        );
    }

    #[test]
    fn named_models_streaming_only_stt_rejected_for_sherpa() {
        for name in [
            "sherpa-streaming-zipformer-en-20M-2023-02-17",
            "sherpa-streaming-zipformer-en-2023-06-26",
        ] {
            let err = validate_named_models(EngineArg::Sherpa, Some(name), None).unwrap_err();
            assert!(err.contains(name), "{err}");
            assert!(err.contains("streaming-only"), "{err}");
            assert!(err.contains("sherpa-whisper-tiny-en"), "{err}");
        }
    }

    #[test]
    fn named_models_cross_engine_rejected_naming_mismatch() {
        let err =
            validate_named_models(EngineArg::Sherpa, Some("nspeech-moonshine"), None).unwrap_err();
        assert!(err.contains("nspeech-moonshine"), "{err}");
        assert!(err.contains("engine `nspeech`"), "{err}");
        assert!(err.contains("sherpa-whisper-tiny-en"), "{err}");

        let err = validate_named_models(EngineArg::Nspeech, None, Some("sherpa-kokoro-int8-en"))
            .unwrap_err();
        assert!(err.contains("sherpa-kokoro-int8-en"), "{err}");
        assert!(err.contains("engine `sherpa`"), "{err}");
        assert!(err.contains("nspeech-kokoro"), "{err}");

        let err = validate_named_models(EngineArg::Nspeech, Some("sherpa-whisper-tiny-en"), None)
            .unwrap_err();
        assert!(err.contains("nspeech-moonshine"), "{err}");
    }

    #[test]
    fn named_models_unknown_and_wrong_kind_rejected_listing_valid() {
        let err = validate_named_models(EngineArg::Sherpa, Some("bogus-model"), None).unwrap_err();
        assert!(err.contains("unknown model `bogus-model`"), "{err}");
        assert!(err.contains("sherpa-whisper-tiny-en"), "{err}");
        assert!(err.contains("oris models list"), "{err}");

        let err = validate_named_models(EngineArg::Nspeech, None, Some("bogus-model")).unwrap_err();
        assert!(err.contains("unknown model `bogus-model`"), "{err}");
        assert!(err.contains("nspeech-kokoro"), "{err}");

        // Right engine, wrong kind.
        let err = validate_named_models(EngineArg::Sherpa, Some("sherpa-kokoro-int8-en"), None)
            .unwrap_err();
        assert!(err.contains("not a stt model"), "{err}");
        assert!(err.contains("sherpa-whisper-tiny-en"), "{err}");

        let err = validate_named_models(EngineArg::Sherpa, None, Some("sherpa-whisper-tiny-en"))
            .unwrap_err();
        assert!(err.contains("not a tts model"), "{err}");
        assert!(err.contains("sherpa-kokoro-int8-en"), "{err}");

        // Registry companion entry is not a loadable model selection.
        let err = validate_named_models(EngineArg::Nspeech, None, Some("nspeech-kokoro-config"))
            .unwrap_err();
        assert!(err.contains("nspeech-kokoro-config"), "{err}");
        assert!(err.contains("nspeech-kokoro"), "{err}");
    }
}
