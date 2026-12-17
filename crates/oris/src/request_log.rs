//! Per-request latency logging middleware (`oris serve`).
//!
//! Off by default (bench runs stay quiet); enable with
//! `ORIS_LOG_REQUESTS=1`. When enabled, one structured line is
//! written to stderr per request — [`format_request_log`] defines
//! the format:
//!
//! ```text
//! request method=GET path=/v1/audio/voices status=200 elapsed_ms=1.23 bytes_in=- bytes_out=87
//! ```
//!
//! Only the path is logged, never the query string (which may carry
//! secrets). `bytes_in` comes from the `Content-Length` header;
//! `bytes_out` from the response `Content-Length` header or, failing
//! that, the body's exact size hint (axum `Json`/bytes bodies have
//! one; chunked/streaming bodies do not). Unknown lengths are `-`.
//! Health probes (`/health` and `/health/...`) are skipped unless
//! `ORIS_LOG_HEALTH_REQUESTS=1`.
//! For a WebSocket upgrade the line records the handshake (status
//! 101), not the session duration.
//!
//! The sink is injected ([`RequestLogConfig::with_sink`]) so tests
//! capture lines into a `Vec` instead of scraping stderr.

use std::ffi::OsString;
use std::sync::Arc;
use std::time::Instant;

use axum::{
    body::Body,
    extract::{Request, State},
    http::{HeaderMap, StatusCode, header},
    middleware::Next,
    response::Response,
};
use futures_util::Stream as _;

/// Env var enabling request logging (value `1`/`true`/`on`/`yes`,
/// case-insensitive). Unset or anything else means off.
pub const LOG_REQUESTS_ENV: &str = "ORIS_LOG_REQUESTS";
/// Env var additionally logging `/health` probes when request
/// logging is enabled (same accepted values as [`LOG_REQUESTS_ENV`]).
pub const LOG_HEALTH_ENV: &str = "ORIS_LOG_HEALTH_REQUESTS";

/// Destination for one formatted log line.
pub type LogSink = Arc<dyn Fn(String) + Send + Sync + 'static>;

/// Configuration for [`log_request`]. Cloneable; the sink is shared.
#[derive(Clone)]
pub struct RequestLogConfig {
    pub enabled: bool,
    pub include_health: bool,
    sink: LogSink,
}

impl RequestLogConfig {
    /// Default sink: stderr, next to the other `oris serve` output.
    pub fn stderr_sink() -> LogSink {
        Arc::new(|line| eprintln!("{line}"))
    }

    pub fn new(enabled: bool, include_health: bool, sink: LogSink) -> Self {
        Self {
            enabled,
            include_health,
            sink,
        }
    }

    /// Resolve from the process environment (stderr sink).
    pub fn from_env() -> Self {
        Self::from_env_values(
            std::env::var_os(LOG_REQUESTS_ENV),
            std::env::var_os(LOG_HEALTH_ENV),
        )
    }

    /// [`Self::from_env`] over explicit values, for testing.
    pub fn from_env_values(log_requests: Option<OsString>, log_health: Option<OsString>) -> Self {
        Self::new(
            env_flag_enabled(log_requests.as_deref()),
            env_flag_enabled(log_health.as_deref()),
            Self::stderr_sink(),
        )
    }

    fn emit(&self, line: String) {
        (self.sink)(line);
    }
}

/// True when an env value enables a flag: `1`, `true`, `on`, or
/// `yes` (ASCII case-insensitive, surrounding whitespace ignored).
pub fn env_flag_enabled(value: Option<&std::ffi::OsStr>) -> bool {
    let Some(value) = value else { return false };
    let Some(value) = value.to_str() else {
        return false;
    };
    matches!(
        value.trim().to_ascii_lowercase().as_str(),
        "1" | "true" | "on" | "yes"
    )
}

/// True for `/health` and everything under it (`/health/ready`).
pub fn is_health_path(path: &str) -> bool {
    path == "/health" || path.starts_with("/health/")
}

/// The one structured log line for a finished request. `path` must
/// already be query-free (the middleware passes `uri.path()`).
pub fn format_request_log(
    method: &str,
    path: &str,
    status: StatusCode,
    elapsed_ms: f64,
    bytes_in: Option<u64>,
    bytes_out: Option<u64>,
) -> String {
    let show = |n: Option<u64>| match n {
        Some(n) => n.to_string(),
        None => "-".to_string(),
    };
    format!(
        "request method={method} path={path} status={} elapsed_ms={elapsed_ms:.2} \
         bytes_in={} bytes_out={}",
        status.as_u16(),
        show(bytes_in),
        show(bytes_out),
    )
}

/// Response length without consuming the body: `Content-Length`
/// header first, else the body's exact size hint (re-wrapped
/// unchanged). `None` for chunked/streaming bodies.
fn response_content_length(response: &mut Response) -> Option<u64> {
    if let Some(len) = content_length(response.headers()) {
        return Some(len);
    }
    let stream = std::mem::take(response.body_mut()).into_data_stream();
    let (lower, upper) = stream.size_hint();
    *response.body_mut() = Body::new(stream);
    match upper {
        Some(upper) if upper == lower => u64::try_from(lower).ok(),
        _ => None,
    }
}

fn content_length(headers: &HeaderMap) -> Option<u64> {
    headers
        .get(header::CONTENT_LENGTH)?
        .to_str()
        .ok()?
        .trim()
        .parse()
        .ok()
}

/// Tower/axum middleware: times `next`, then (when enabled and not
/// an excluded health probe) emits one line via the config sink.
/// Attach with `axum::middleware::from_fn_with_state(config, log_request)`.
pub async fn log_request(
    State(config): State<RequestLogConfig>,
    req: Request,
    next: Next,
) -> Response {
    if !config.enabled {
        return next.run(req).await;
    }
    // Path only: the query string may carry secrets and is never logged.
    let path = req.uri().path().to_string();
    if !config.include_health && is_health_path(&path) {
        return next.run(req).await;
    }
    let method = req.method().to_string();
    let bytes_in = content_length(req.headers());
    let start = Instant::now();
    let mut response = next.run(req).await;
    let bytes_out = response_content_length(&mut response);
    config.emit(format_request_log(
        &method,
        &path,
        response.status(),
        start.elapsed().as_secs_f64() * 1000.0,
        bytes_in,
        bytes_out,
    ));
    response
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    use axum::{Json, Router, routing::get};
    use serde_json::json;
    use tower::ServiceExt;

    fn capturing_sink() -> (LogSink, Arc<Mutex<Vec<String>>>) {
        let lines = Arc::new(Mutex::new(Vec::new()));
        let captured = Arc::clone(&lines);
        (
            Arc::new(move |line| captured.lock().unwrap().push(line)),
            lines,
        )
    }

    fn test_router(config: RequestLogConfig) -> Router {
        Router::new()
            .route(
                "/v1/models",
                get(|| async { Json(json!({ "models": [] })) }),
            )
            .route("/health", get(|| async { Json(json!({ "status": "ok" })) }))
            .route(
                "/health/ready",
                get(|| async { Json(json!({ "ready": true })) }),
            )
            .layer(axum::middleware::from_fn_with_state(config, log_request))
    }

    async fn fetch(router: Router, uri: &str) -> (StatusCode, Vec<u8>) {
        let resp = router
            .oneshot(
                axum::http::Request::builder()
                    .uri(uri)
                    .body(axum::body::Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let status = resp.status();
        let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap()
            .to_vec();
        (status, body)
    }

    #[test]
    fn env_flag_values() {
        let on = |v: &str| env_flag_enabled(Some(std::ffi::OsStr::new(v)));
        assert!(on("1") && on("true") && on("TRUE") && on(" On ") && on("yes"));
        assert!(!on("0") && !on("") && !on("junk") && !on("2"));
        assert!(!env_flag_enabled(None));
        let cfg =
            RequestLogConfig::from_env_values(Some(OsString::from("1")), Some(OsString::from("0")));
        assert!(cfg.enabled && !cfg.include_health);
        let cfg = RequestLogConfig::from_env_values(None, None);
        assert!(!cfg.enabled && !cfg.include_health);
    }

    #[test]
    fn format_line_and_health_paths() {
        assert_eq!(
            format_request_log("GET", "/v1/models", StatusCode::OK, 1.234, None, Some(42)),
            "request method=GET path=/v1/models status=200 elapsed_ms=1.23 \
             bytes_in=- bytes_out=42"
        );
        assert!(is_health_path("/health") && is_health_path("/health/ready"));
        assert!(!is_health_path("/healthz") && !is_health_path("/v1/health"));
    }

    #[tokio::test]
    async fn enabled_logs_without_query_secrets() {
        let (sink, lines) = capturing_sink();
        let router = test_router(RequestLogConfig::new(true, false, sink));
        let (status, body) = fetch(router, "/v1/models?api_key=hunter2").await;
        assert_eq!(status, StatusCode::OK);
        let lines = lines.lock().unwrap();
        assert_eq!(lines.len(), 1, "{lines:?}");
        let line = &lines[0];
        assert!(line.contains("method=GET"), "{line}");
        assert!(line.contains("path=/v1/models"), "{line}");
        assert!(line.contains("status=200"), "{line}");
        assert!(
            line.contains(&format!("bytes_out={}", body.len())),
            "{line}"
        );
        assert!(
            !line.contains("hunter2"),
            "query must never be logged: {line}"
        );
        assert!(!line.contains("api_key"), "{line}");
    }

    #[tokio::test]
    async fn disabled_logs_nothing() {
        let (sink, lines) = capturing_sink();
        let router = test_router(RequestLogConfig::new(false, false, sink));
        let (status, _) = fetch(router, "/v1/models").await;
        assert_eq!(status, StatusCode::OK);
        assert!(lines.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn health_excluded_unless_included() {
        let (sink, lines) = capturing_sink();
        let router = test_router(RequestLogConfig::new(true, false, sink));
        fetch(router.clone(), "/health").await;
        fetch(router, "/health/ready").await;
        assert!(lines.lock().unwrap().is_empty());

        let (sink, lines) = capturing_sink();
        let router = test_router(RequestLogConfig::new(true, true, sink));
        fetch(router, "/health").await;
        let lines = lines.lock().unwrap();
        assert_eq!(lines.len(), 1, "{lines:?}");
        assert!(lines[0].contains("path=/health"), "{}", lines[0]);
    }

    #[tokio::test]
    async fn unknown_route_and_request_length_logged() {
        let (sink, lines) = capturing_sink();
        let router = test_router(RequestLogConfig::new(true, false, sink));
        let resp = router
            .oneshot(
                axum::http::Request::builder()
                    .method("POST")
                    .uri("/nope")
                    .header(header::CONTENT_LENGTH, "7")
                    .body(axum::body::Body::from("1234567"))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);
        let lines = lines.lock().unwrap();
        assert_eq!(lines.len(), 1, "{lines:?}");
        assert!(lines[0].contains("method=POST"), "{}", lines[0]);
        assert!(lines[0].contains("path=/nope"), "{}", lines[0]);
        assert!(lines[0].contains("status=404"), "{}", lines[0]);
        assert!(lines[0].contains("bytes_in=7"), "{}", lines[0]);
    }
}
