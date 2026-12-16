//! HTTP server (`oris serve`): axum router over a shared [`Engine`].
//!
//! All engine calls run on `tokio::task::spawn_blocking` (engines are
//! blocking), as do WAV decode/encode and the startup engine load.
//! The STT route enforces the 16 kHz mono WAV contract here, in the
//! HTTP layer, and rejects anything else with 400 naming the actual
//! rate/channels.

use std::io::Cursor;
use std::net::IpAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, Multipart, State},
    http::{StatusCode, header},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use clap::{Args, ValueEnum};
use oris_core::{Audio16kMono, Engine, EngineError, SynthOpts, TranscribeOpts, models};
use serde::Deserialize;
use serde_json::{Value, json};

/// Hard request-body cap for every route (413 beyond this).
const MAX_BODY_BYTES: usize = 50 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum EngineArg {
    Sherpa,
    Nspeech,
}

/// `oris serve` flags. The models directory is the global `--models-dir`
/// on `Cli` (see `run`): precedence CLI flag > env `ORIS_MODELS_DIR` >
/// default `./models`.
#[derive(Debug, Args)]
pub struct ServeArgs {
    /// Inference backend.
    #[arg(long, value_enum, default_value_t = EngineArg::Sherpa)]
    pub engine: EngineArg,
    /// Address to bind. Loopback by default; non-loopback warns (no auth).
    #[arg(long, default_value = "127.0.0.1")]
    pub host: String,
    #[arg(long, default_value_t = 18080)]
    pub port: u16,
    /// Engine thread count (positive).
    #[arg(long, default_value_t = 4)]
    pub threads: u32,
    /// Default TTS voice when a speech request omits `voice`.
    #[arg(long)]
    pub voice: Option<String>,
    /// Custom STT model selection (not supported; see `run`).
    #[arg(long)]
    pub stt_model: Option<String>,
    /// Custom TTS model selection (not supported; see `run`).
    #[arg(long)]
    pub tts_model: Option<String>,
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
}

impl AppState {
    pub fn new(engine: Arc<dyn Engine>, ready: Arc<AtomicBool>) -> Self {
        let engine_name = engine.name().to_string();
        Self {
            engine,
            engine_name,
            ready,
            default_voice: None,
        }
    }
}

/// Error body: `{"error": {"message": ...}}` with the status mapped from
/// the engine error kind.
struct ApiError {
    status: StatusCode,
    message: String,
}

impl ApiError {
    fn bad_request(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            message: message.into(),
        }
    }

    fn internal(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            message: message.into(),
        }
    }

    fn payload_too_large(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::PAYLOAD_TOO_LARGE,
            message: message.into(),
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
        let status = match err {
            EngineError::UnknownVoice(_) => StatusCode::NOT_FOUND,
            EngineError::InvalidAudio(_) => StatusCode::BAD_REQUEST,
            EngineError::Unsupported(_) => StatusCode::NOT_IMPLEMENTED,
            EngineError::Model(_) | EngineError::Inference(_) => StatusCode::INTERNAL_SERVER_ERROR,
        };
        Self {
            status,
            message: err.to_string(),
        }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (
            self.status,
            Json(json!({ "error": { "message": self.message } })),
        )
            .into_response()
    }
}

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

async fn list_models() -> Json<Value> {
    Json(json!({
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

async fn capabilities(State(state): State<AppState>) -> Json<Value> {
    let info = state.engine.info();
    Json(json!({
        "engine": state.engine_name,
        "info": {
            "stt_sample_rate": info.stt_sample_rate,
            "tts_sample_rate": info.tts_sample_rate,
            "streaming_stt": info.streaming_stt,
        },
        "voices": voices_json(&state),
        "endpoints": [
            "GET /health",
            "GET /health/ready",
            "GET /v1/models",
            "GET /v1/capabilities",
            "GET /v1/audio/voices",
            "POST /v1/audio/transcriptions",
            "POST /v1/audio/speech",
        ],
    }))
}

async fn list_voices(State(state): State<AppState>) -> Json<Value> {
    Json(json!({ "voices": voices_json(&state) }))
}

/// Decode a 16 kHz mono 16-bit WAV into the STT input contract.
fn decode_wav(bytes: &[u8]) -> Result<Audio16kMono, ApiError> {
    let mut reader = hound::WavReader::new(Cursor::new(bytes))
        .map_err(|e| ApiError::bad_request(format!("invalid WAV: {e}")))?;
    let spec = reader.spec();
    if spec.sample_rate != 16_000 || spec.channels != 1 {
        return Err(ApiError::bad_request(format!(
            "expected 16000 Hz mono WAV, got {} Hz, {} channel(s)",
            spec.sample_rate, spec.channels
        )));
    }
    if spec.sample_format != hound::SampleFormat::Int || spec.bits_per_sample != 16 {
        return Err(ApiError::bad_request(format!(
            "expected 16-bit integer WAV samples, got {:?} {}-bit",
            spec.sample_format, spec.bits_per_sample
        )));
    }
    let samples: Vec<f32> = reader
        .samples::<i16>()
        .map(|s| s.map(|v| f32::from(v) / 32_768.0))
        .collect::<Result<_, _>>()
        .map_err(|e| ApiError::bad_request(format!("invalid WAV samples: {e}")))?;
    Ok(Audio16kMono { samples })
}

async fn transcriptions(
    State(state): State<AppState>,
    mut multipart: Multipart,
) -> Result<Json<Value>, ApiError> {
    let mut file_bytes: Option<Vec<u8>> = None;
    let mut language: Option<String> = None;
    while let Some(field) = multipart.next_field().await.map_err(multipart_error)? {
        let name = field.name().map(str::to_string);
        match name.as_deref() {
            Some("file") => {
                file_bytes = Some(field.bytes().await.map_err(multipart_error)?.to_vec());
            }
            Some("language") => {
                language = Some(field.text().await.map_err(multipart_error)?);
            }
            Some(other) => {
                return Err(ApiError::bad_request(format!(
                    "unknown multipart field `{other}`: expected `file` and `language`"
                )));
            }
            None => {
                return Err(ApiError::bad_request("multipart field without a name"));
            }
        }
    }
    let bytes =
        file_bytes.ok_or_else(|| ApiError::bad_request("missing multipart `file` field"))?;
    let decoded = tokio::task::spawn_blocking(move || decode_wav(&bytes))
        .await
        .map_err(|e| ApiError::internal(format!("decode task failed: {e}")))?;
    let audio = decoded?;

    let engine = state.engine.clone();
    let opts = TranscribeOpts { language };
    let transcript = tokio::task::spawn_blocking(move || engine.transcribe(&audio, &opts))
        .await
        .map_err(|e| ApiError::internal(format!("transcription task failed: {e}")))?
        .map_err(ApiError::from)?;
    Ok(Json(json!({ "text": transcript.text })))
}

#[derive(Debug, Deserialize)]
struct SpeechRequest {
    input: String,
    voice: Option<String>,
    response_format: Option<String>,
    speed: Option<f32>,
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

async fn speech(
    State(state): State<AppState>,
    Json(req): Json<SpeechRequest>,
) -> Result<Response, ApiError> {
    if req.input.trim().is_empty() {
        return Err(ApiError::bad_request("`input` must not be empty"));
    }
    let format = req.response_format.as_deref().unwrap_or("wav");
    if format != "wav" && format != "pcm" {
        return Err(ApiError::bad_request(format!(
            "unsupported response_format `{format}`: expected `wav` or `pcm`"
        )));
    }
    let speed = req.speed.unwrap_or(1.0);
    if !speed.is_finite() || speed <= 0.0 {
        return Err(ApiError::bad_request(format!(
            "speed must be a positive finite number, got {speed}"
        )));
    }
    let voice = req
        .voice
        .clone()
        .or_else(|| state.default_voice.clone())
        .or_else(|| state.engine.voices().first().map(|v| v.id.clone()))
        .unwrap_or_default();

    let engine = state.engine.clone();
    let input = req.input;
    let audio = tokio::task::spawn_blocking(move || {
        engine.synthesize(&input, &voice, &SynthOpts { speed })
    })
    .await
    .map_err(|e| ApiError::internal(format!("synthesis task failed: {e}")))?
    .map_err(ApiError::from)?;

    if format == "pcm" {
        let mut bytes = Vec::with_capacity(audio.samples.len() * 2);
        for &s in &audio.samples {
            bytes.extend_from_slice(&to_i16(s).to_le_bytes());
        }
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

/// Build the HTTP router. The 50 MiB body limit applies to every route;
/// keep the router free of a bound socket so tests can drive it with
/// `tower::ServiceExt::oneshot`.
pub fn build_router(state: AppState) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/health/ready", get(ready))
        .route("/v1/models", get(list_models))
        .route("/v1/capabilities", get(capabilities))
        .route("/v1/audio/voices", get(list_voices))
        .route("/v1/audio/transcriptions", post(transcriptions))
        .route("/v1/audio/speech", post(speech))
        .layer(DefaultBodyLimit::max(MAX_BODY_BYTES))
        .with_state(state)
}

fn is_loopback_host(host: &str) -> bool {
    host == "localhost" || host.parse::<IpAddr>().is_ok_and(|ip| ip.is_loopback())
}

fn load_engine(
    engine_arg: EngineArg,
    threads: u32,
    models_dir: &std::path::Path,
) -> Result<Arc<dyn Engine>, String> {
    let threads =
        i32::try_from(threads).map_err(|_| format!("--threads {threads} is too large"))?;
    match engine_arg {
        EngineArg::Sherpa => {
            #[cfg(feature = "sherpa")]
            {
                let engine = oris_sherpa::SherpaEngine::load(models_dir, threads)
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
                let engine = oris_nspeech::NspeechEngine::load(models_dir, threads)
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

/// Load the chosen engine (on a blocking task), bind, and serve
/// until a shutdown signal (graceful shutdown). The engine loads
/// before binding and the ready flag is set only after a successful
/// load.
pub async fn run(args: ServeArgs, models_dir: Option<PathBuf>) -> Result<(), String> {
    if args.threads == 0 {
        return Err("--threads must be positive, got 0".to_string());
    }
    if args.stt_model.is_some() || args.tts_model.is_some() {
        return Err(
            "custom `--stt-model`/`--tts-model` selection is not supported: \
                    the engine loads the registry models from --models-dir"
                .to_string(),
        );
    }
    let models_dir = models_dir
        .or_else(|| std::env::var_os("ORIS_MODELS_DIR").map(PathBuf::from))
        .unwrap_or_else(|| PathBuf::from("./models"));

    if !is_loopback_host(&args.host) {
        eprintln!(
            "WARNING: binding {}:{} (non-loopback): the server has no \
             authentication in v0.1.0; anyone who can reach it can use it",
            args.host, args.port
        );
    }

    eprintln!(
        "oris serve: loading {:?} engine from {} ({} thread(s))...",
        args.engine,
        models_dir.display(),
        args.threads
    );
    let engine_kind = args.engine;
    let thread_count = args.threads;
    let engine =
        tokio::task::spawn_blocking(move || load_engine(engine_kind, thread_count, &models_dir))
            .await
            .map_err(|e| format!("engine load task failed: {e}"))??;

    let ready = Arc::new(AtomicBool::new(false));
    let mut state = AppState::new(engine, Arc::clone(&ready));
    state.default_voice = args.voice.clone();
    ready.store(true, Ordering::SeqCst);

    let addr = format!("{}:{}", args.host, args.port);
    let listener = tokio::net::TcpListener::bind(&addr)
        .await
        .map_err(|e| format!("binding {addr}: {e}"))?;
    eprintln!("oris serve: listening on http://{addr} (ready)");

    axum::serve(listener, build_router(state))
        .with_graceful_shutdown(async move {
            shutdown_signal().await;
            ready.store(false, Ordering::SeqCst);
            eprintln!("oris serve: shutdown signal received, shutting down");
        })
        .await
        .map_err(|e| format!("serving: {e}"))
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
    use axum::body::Body;
    use axum::http::{Request, StatusCode};
    use oris_core::{EngineInfo, SynthAudio, Transcript, VoiceInfo};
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
            Ok(Transcript { text, engine_ms: 1 })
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

    fn router(ready: bool) -> Router {
        build_router(AppState::new(
            Arc::new(StubEngine),
            Arc::new(AtomicBool::new(ready)),
        ))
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
        assert_eq!(v["info"]["stt_sample_rate"], 16_000);
        assert_eq!(v["voices"][0]["id"], "voice-a");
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
            multipart_wav_with_fields(&wav_bytes(16_000, 1, 1_600), &[("model", "whisper-tiny")]);
        let (status, _, resp) = send(router(true), transcribe_request(&boundary, body)).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let v: Value = serde_json::from_slice(&resp).unwrap();
        let msg = v["error"]["message"].as_str().unwrap();
        assert!(
            msg.contains("unknown multipart field `model`"),
            "message must name the unknown field: {msg}"
        );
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
}
