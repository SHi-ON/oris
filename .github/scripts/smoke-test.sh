#!/usr/bin/env bash
# Extracted-archive smoke test for a release tarball binary.
#
# Usage: smoke-test.sh <binary-path> <expected-version-string>
#   e.g. smoke-test.sh ./oris/oris 'oris 0.1.0 (engines: sherpa)'
#
# Checks (each prints a PASS/FAIL line; exit code aggregates failures):
#   1. `--version` output exactly equals the expected string, so a
#      tarball built from the wrong tree/version is caught.
#   2. `--help` exits 0 for the bare binary and every subcommand path.
#   3. `models list` exits 0 against an empty models dir (in a temp
#      dir) and lists the expected number of registry rows
#      (ORIS_SMOKE_MODEL_ROWS, default 16; bump when REGISTRY grows).
#   4. `serve` bound to loopback on a free port with an empty models
#      dir answers GET /health with 200 {"status":"ok"} within 30s,
#      and /health/ready answers 200 or 503 with a JSON status shape
#      (both halves are missing model files here, so readiness is
#      expected to be 503; only the shape is asserted, not the code).
#   5. SIGTERM stops the server cleanly within 10s (exit code 0 on
#      Unix; not asserted on Windows, where the YAML runner's bash
#      cannot deliver a POSIX SIGTERM to the native binary).
set -euo pipefail
set -f # subcommand words below are split intentionally; never globbed

if [[ $# -ne 2 ]]; then
  echo "usage: $0 <binary-path> <expected-version-string>" >&2
  exit 2
fi

BIN="$1"
EXPECTED_VERSION="$2"
case "${BIN}" in
  /*) ;;
  *) BIN="${PWD}/${BIN}" ;;
esac

if [[ ! -x "${BIN}" ]]; then
  echo "FAIL: binary not executable: ${BIN}" >&2
  exit 1
fi

FAILURES=0
pass() { printf 'PASS: %s\n' "$*"; }
fail() {
  printf 'FAIL: %s\n' "$*" >&2
  FAILURES=$((FAILURES + 1))
}

WORK="$(mktemp -d "${TMPDIR:-/tmp}/oris-smoke.XXXXXX")"
MODELS_DIR="${WORK}/models-empty"
mkdir -p "${MODELS_DIR}"
SERVER_PID=""

cleanup() {
  if [[ -n "${SERVER_PID}" ]] && kill -0 "${SERVER_PID}" 2>/dev/null; then
    kill -TERM "${SERVER_PID}" 2>/dev/null || true
    kill -KILL "${SERVER_PID}" 2>/dev/null || true
    wait "${SERVER_PID}" 2>/dev/null || true
  fi
  rm -rf "${WORK}"
}
trap cleanup EXIT

# --- 1. exact --version -------------------------------------------------
actual_version=""
if actual_version="$("${BIN}" --version 2>/dev/null)"; then
  # Tolerate CRLF/trailing blanks from the Windows runner only; the
  # rest of the string must match byte for byte.
  actual_version="$(printf '%s' "${actual_version}" | tr -d '\r' | sed 's/[[:space:]]*$//')"
  if [[ "${actual_version}" == "${EXPECTED_VERSION}" ]]; then
    pass "--version exact: ${actual_version}"
  else
    fail "--version mismatch: got '${actual_version}', expected '${EXPECTED_VERSION}'"
  fi
else
  fail "--version exited non-zero"
fi

# --- 2. --help exits 0 on every subcommand path -------------------------
for subcmd in "" "serve" "models" "models list" "models download" \
  "models path" "bench" "bench engine" "bench server"; do
  # Word splitting of ${subcmd} is intentional (fixed literal list).
  # shellcheck disable=SC2086
  if "${BIN}" ${subcmd} --help >/dev/null 2>&1; then
    pass "--help exits 0: oris${subcmd:+ ${subcmd}} --help"
  else
    fail "--help failed: oris${subcmd:+ ${subcmd}} --help"
  fi
done

# --- 3. models list against an empty models dir -------------------------
expected_rows="${ORIS_SMOKE_MODEL_ROWS:-16}"
list_out="${WORK}/models-list.txt"
if ORIS_MODELS_DIR="${MODELS_DIR}" "${BIN}" --models-dir "${MODELS_DIR}" \
  models list >"${list_out}" 2>"${WORK}/models-list.err"; then
  rows="$(grep -Ec ' (yes|no)$' "${list_out}" || true)"
  if [[ "${rows}" =~ ^[0-9]+$ ]] && [[ "${rows}" -eq "${expected_rows}" ]]; then
    pass "models list with empty models dir: exit 0, ${rows} rows"
  else
    fail "models list row count: got ${rows:-?}, expected ${expected_rows}"
  fi
else
  fail "models list with empty models dir exited non-zero:"
  sed 's/^/  /' "${WORK}/models-list.err" >&2 || true
fi

# --- 4+5. serve loopback smoke, then SIGTERM ----------------------------
if ! command -v curl >/dev/null 2>&1; then
  fail "curl is required for the serve smoke but was not found on PATH"
else
  port=""
  for py in python3 python; do
    if command -v "${py}" >/dev/null 2>&1; then
      port="$("${py}" -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1]); s.close()' 2>/dev/null || true)"
      if [[ "${port}" =~ ^[0-9]+$ ]]; then
        break
      fi
      port=""
    fi
  done
  if [[ -z "${port}" ]]; then
    port="19180"
  fi
  base="http://127.0.0.1:${port}"

  # Run from the empty scratch dir so a stray ./oris.yaml or ./models
  # in the caller's cwd cannot leak in; CLI flags beat config anyway.
  (
    cd "${WORK}"
    unset ORIS_CONFIG ORIS_AUTO
    export ORIS_MODELS_DIR="${MODELS_DIR}"
    exec "${BIN}" --models-dir "${MODELS_DIR}" serve \
      --host 127.0.0.1 --port "${port}" --auto=false
  ) >"${WORK}/serve.log" 2>&1 &
  SERVER_PID=$!

  health_ok=0
  deadline=$((SECONDS + 30))
  while ((SECONDS < deadline)); do
    if ! kill -0 "${SERVER_PID}" 2>/dev/null; then
      break
    fi
    if body="$(curl -fsS --max-time 2 "${base}/health" 2>/dev/null)" \
      && printf '%s' "${body}" | grep -Eq '"status"[[:space:]]*:[[:space:]]*"ok"'; then
      health_ok=1
      break
    fi
    sleep 1
  done
  if [[ "${health_ok}" -eq 1 ]]; then
    pass "serve /health 200 {\"status\":\"ok\"} on ${base} (empty models dir)"
  else
    fail "serve /health did not answer 200 {\"status\":\"ok\"} within 30s on ${base}"
    tail -20 "${WORK}/serve.log" >&2 || true
  fi

  ready_code="$(curl -sS --max-time 5 -o "${WORK}/ready.json" \
    -w '%{http_code}' "${base}/health/ready" 2>/dev/null || true)"
  if [[ "${ready_code}" == "200" || "${ready_code}" == "503" ]] \
    && grep -Eq '"status"[[:space:]]*:[[:space:]]*"[a-z_]+"' "${WORK}/ready.json"; then
    pass "serve /health/ready HTTP ${ready_code} with JSON status shape: $(cat "${WORK}/ready.json")"
  else
    fail "serve /health/ready shape: HTTP ${ready_code:-?}, body: $(cat "${WORK}/ready.json" 2>/dev/null || echo '<none>')"
  fi

  if kill -0 "${SERVER_PID}" 2>/dev/null; then
    kill -TERM "${SERVER_PID}" 2>/dev/null || true
    deadline=$((SECONDS + 10))
    while ((SECONDS < deadline)) && kill -0 "${SERVER_PID}" 2>/dev/null; do
      sleep 1
    done
  fi
  if kill -0 "${SERVER_PID}" 2>/dev/null; then
    fail "serve did not exit within 10s of SIGTERM"
    kill -KILL "${SERVER_PID}" 2>/dev/null || true
    wait "${SERVER_PID}" 2>/dev/null || true
    SERVER_PID=""
  else
    exit_code=0
    wait "${SERVER_PID}" || exit_code=$?
    SERVER_PID=""
    case "$(uname -s)" in
      MINGW* | MSYS* | CYGWIN*)
        pass "serve exited after SIGTERM on Windows runner (exit ${exit_code}; code not asserted)"
        ;;
      *)
        if [[ "${exit_code}" -eq 0 ]]; then
          pass "serve exits cleanly (0) on SIGTERM within 10s"
        else
          fail "serve exit code on SIGTERM: got ${exit_code}, expected 0"
        fi
        ;;
    esac
  fi
fi

if [[ "${FAILURES}" -eq 0 ]]; then
  echo "SMOKE PASS: all checks passed for ${BIN}"
  exit 0
fi
echo "SMOKE FAIL: ${FAILURES} check(s) failed for ${BIN}" >&2
exit 1
