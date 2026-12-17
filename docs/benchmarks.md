# Benchmarks

This page summarizes the canonical benchmark runs. The engine-mode runs
are committed as JSON files under [`benches/results/`](../benches/results/),
and every engine-mode number below is taken from those files. The
server-mode tables summarize additional runs whose raw JSON files are not
published in this repository (except the sherpa long-fixture server file
linked in that section), because the server runs were measured under the
shared-host conditions described below.

RTF (real-time factor) is processing time divided by audio duration. Lower
is better. An RTF below 1.0 means the work runs faster than realtime. For
speech-to-text, RTF is latency divided by input audio duration. For
text-to-speech, RTF is synthesis time divided by output audio duration.

## Host

All canonical cells were measured on one shared host with the following
recorded properties (from each JSON file's `host` object):

- CPU: AMD Ryzen 5 3600X 6-Core Processor (12 logical CPUs, AVX2 class)
- RAM: 62.7 GiB recorded in the JSON files
- Tool version: `oris bench` 0.1.0 (schema version 1)

Shared host caveat: the host was not dedicated to these runs. Other work
could run at the same time, so absolute latencies carry extra variance.
Read the results as a comparison on this machine class, not as a promise
for other hardware. Per-cell load averages and the pollution flag described
below are recorded in the JSON files so this effect stays visible.

## Protocol

- Fresh engine load (engine mode) or fresh server process (server mode)
  per cell. Cold start is recorded separately and excluded from latency.
- 3 warmup repetitions per cell, discarded.
- 20 measured repetitions per cell for the standard fixtures. The long
  text fixture uses 5 measured repetitions.
- Engine thread sweep: 1, 2, 4, 6 threads. This run was capped at 6
  threads. The server runs used 4 engine threads.
- Server concurrency sweep: 1, 2, 4, and 6 concurrent client threads over
  fixed-length throughput windows (the CLI default window is 30 s).
- Latency statistics are mean, p50, and p95 (nearest-rank) over valid
  repetitions. RTF is reported at p50 and p95.
- STT fixture `0` is a 6.625 s, 16 kHz mono clip. Its provenance and
  pinned hash are documented in
  [`benches/fixtures/stt/PROVENANCE.md`](../benches/fixtures/stt/PROVENANCE.md).
- TTS fixtures are the texts in
  [`benches/fixtures/tts.json`](../benches/fixtures/tts.json): `short`,
  `medium`, `numbers`, and `voxline`, plus the separate `long` fixture
  (354 characters) measured in the long files.
- `host_polluted` is true when the 1-minute load average recorded before
  or after a cell exceeded 6.0 on this 12-logical-CPU host. It is a
  warning flag, not a filter. Polluted cells are kept in the tables below
  and marked, because discarding them would leave almost no server data:
  in the server files, 25 of 25 cells in each standard server file and
  9 of 10 cells in each long server file are flagged. Engine cells are
  flagged less often (for example, 0 of 4 nspeech STT cells and 2 of 4
  sherpa STT cells).

## Speech-to-text, engine mode

Source files:
[`stageA-engine-sherpa-stt.json`](../benches/results/stageA-engine-sherpa-stt.json)
and
[`stageA-engine-nspeech-stt.json`](../benches/results/stageA-engine-nspeech-stt.json).
Fixture `0`, 20 measured repetitions per cell.

| Backend | Threads | RTF p50 | RTF p95 | Latency mean (ms) | Latency p50 (ms) | Latency p95 (ms) | Audio throughput (audio s/s) | n | host_polluted |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sherpa | 1 | 0.1180 | 0.1251 | 790.0 | 781.6 | 828.6 | 8.39 | 20 | false |
| sherpa | 2 | 0.0804 | 0.0870 | 542.7 | 532.6 | 576.3 | 12.21 | 20 | false |
| sherpa | 4 | 0.0703 | 0.0818 | 470.7 | 465.9 | 541.7 | 14.08 | 20 | true |
| sherpa | 6 | 0.0741 | 0.0820 | 496.2 | 491.1 | 543.2 | 13.35 | 20 | true |
| nspeech | 1 | 0.2941 | 0.3035 | 1955.2 | 1948.6 | 2010.6 | 3.39 | 20 | false |
| nspeech | 2 | 0.2202 | 0.2290 | 1460.1 | 1458.7 | 1517.1 | 4.54 | 20 | false |
| nspeech | 4 | 0.1898 | 0.2034 | 1268.2 | 1257.6 | 1347.5 | 5.22 | 20 | false |
| nspeech | 6 | 0.1877 | 0.2011 | 1247.7 | 1243.6 | 1332.2 | 5.31 | 20 | false |

Best configurations in this table:

- sherpa STT is fastest at 4 threads (RTF p50 0.0703, mean latency
  470.7 ms for 6.625 s of audio). 6 threads is slightly slower, so the
  gain saturates before the cap.
- nspeech STT is nominally fastest at 6 threads (RTF p50 0.1877), but
  4 threads is within about 1 percent (0.1898). Treat 4 to 6 threads as
  a plateau for this backend.
- On this host and fixture, sherpa STT at its best is about 2.7 times
  faster than nspeech STT at its best by RTF p50 (0.0703 against 0.1877).

## Text-to-speech, engine mode

Source files:
[`stageA-engine-sherpa-tts.json`](../benches/results/stageA-engine-sherpa-tts.json),
[`stageA-engine-nspeech-tts.json`](../benches/results/stageA-engine-nspeech-tts.json),
[`stageA-engine-sherpa-tts-long.json`](../benches/results/stageA-engine-sherpa-tts-long.json),
and
[`stageA-engine-nspeech-tts-long.json`](../benches/results/stageA-engine-nspeech-tts-long.json).

RTF p50 by fixture and thread count. The best thread count for each
backend and fixture is shown in bold. The standard fixtures use 20
measured repetitions per cell. The `long` fixture uses 5.

| Backend | Fixture | 1 thread | 2 threads | 4 threads | 6 threads | Best |
| --- | --- | --- | --- | --- | --- | --- |
| sherpa | short | 2.4128 | 1.9306 | **1.7699** | 1.8006 | 4 |
| sherpa | medium | 1.7116 | 1.3591 | **1.2191** | 1.2452 | 4 |
| sherpa | numbers | 1.6890 | 1.3530 | **1.2171** | 1.2281 | 4 |
| sherpa | voxline | 1.7431 | 1.3816 | **1.2466** | 1.2608 | 4 |
| sherpa | long | 1.7960 | 1.4319 | **1.2845** | 1.3680 | 4 |
| nspeech | short | 1.2019 | 0.9430 | 0.8579 | **0.8209** | 6 |
| nspeech | medium | 1.3900 | 1.0793 | 0.9575 | **0.9229** | 6 |
| nspeech | numbers | 1.6024 | 1.2614 | 1.1202 | **1.1015** | 6 |
| nspeech | voxline | 1.3474 | 1.0299 | 0.9179 | **0.8907** | 6 |
| nspeech | long | 2.1439 | 1.6199 | 1.3856 | **1.2774** | 6 |

Best configurations in this table:

- sherpa TTS is fastest at 4 threads for every fixture. At 6 threads it
  is slightly slower than at 4.
- nspeech TTS improves all the way to the 6-thread cap for every
  fixture, so its best measured configuration here is 6 threads. This
  run did not measure higher thread counts, so no claim is made above
  the cap.
- The `short` fixture (12 characters) sits at opposite ends of the RTF
  range on the two backends. On sherpa it has the worst (highest) RTF of
  any fixture at every thread count (best case 1.7699 at 4 threads),
  consistent with fixed per-request overhead spread over very little
  output audio. On nspeech it has the lowest RTF of any fixture (best
  case 0.8209 at 6 threads), while the `long` fixture (354 characters)
  has the highest (1.2774 at 6 threads), so the fixed-overhead pattern
  does not describe the nspeech numbers.
- On the `voxline` fixture (44 characters), best-case RTF p50 is 1.2466
  for sherpa at 4 threads and 0.8907 for nspeech at 6 threads. Mean
  latency for that fixture is 3559.8 ms (sherpa, 4 threads) and
  3017.0 ms (nspeech, 6 threads).

TTS is not streaming in these runs (`streaming: false`), so time to
first audio equals total latency. There is no streaming TTS number in
these files.

## Server mode and HTTP overhead

Source files:
[`stageB-server-sherpa-long.json`](../benches/results/stageB-server-sherpa-long.json).
The raw result files for the other server runs are not published in this
repository; the tables in this section summarise them.

Server runs used 4 engine threads. The `http_overhead_ms` field is the
mean server latency minus the mean latency of a paired in-process engine
run with the same fixture and thread count. The paired engine run is
not reported as a cell. Overhead is therefore a difference between two
separate runs on a shared host, not a direct measurement inside one
request.

| Backend | Kind | Fixture | Server latency mean (ms) | http_overhead_ms (ms) | n |
| --- | --- | --- | --- | --- | --- |
| sherpa | stt | 0 | 458.5 | 39.3 | 20 |
| sherpa | tts | short | 1796.4 | 41.3 | 20 |
| sherpa | tts | medium | 4631.7 | 50.6 | 20 |
| sherpa | tts | numbers | 9371.5 | 51.3 | 20 |
| sherpa | tts | voxline | 3449.0 | 3.4 | 20 |
| sherpa | stt | 0 (long file) | 442.0 | 25.8 | 5 |
| sherpa | tts | long | 27223.8 | 135.8 | 5 |
| nspeech | stt | 0 | 1275.3 | 5.1 | 20 |
| nspeech | tts | short | 1435.0 | 18.0 | 20 |
| nspeech | tts | medium | 4519.3 | -0.4 | 20 |
| nspeech | tts | numbers | 9759.7 | -205.7 | 20 |
| nspeech | tts | voxline | 3150.8 | 27.8 | 20 |
| nspeech | stt | 0 (long file) | 1302.4 | 11.3 | 5 |
| nspeech | tts | long | 30175.8 | 273.9 | 5 |

Reading this table:

- On the standard fixtures, measured HTTP overhead is small next to
  engine latency. For sherpa it ranges from 3.4 ms to 51.3 ms. For
  nspeech it ranges from -205.7 ms to 27.8 ms.
- A negative value does not mean the server is faster than the engine
  in any absolute sense. It means the paired engine run happened to be
  slower than the server run, which is expected noise on a shared host
  when the true overhead is near zero. The `numbers` nspeech cell
  (-205.7 ms against a 9759.7 ms server mean) is the clearest case.
- The long-file values (135.8 ms for sherpa TTS and 273.9 ms for
  nspeech TTS) come from 5-repetition cells and should be weighted
  accordingly. Even there, overhead is about 0.5 to 0.9 percent of
  server latency.
- Almost every server cell is flagged `host_polluted`. Treat the exact
  overhead values as estimates under load, not as isolated-host
  measurements.

## Concurrency throughput

Source: the server-mode runs summarised above (raw files not published
in this repository).

Concurrency window cells ran the server at 4 engine threads with 1, 2,
4, and 6 simultaneous clients. Total throughput rises with concurrency
but with diminishing returns, and per-request latency rises at the same
time. Two examples from the window cells:

- sherpa STT: audio throughput rises from 15.22 audio s/s at
  concurrency 1 to 23.47 audio s/s at concurrency 6, while mean latency
  rises from 435.3 ms to 1672.2 ms. Most of the gain is already present
  at concurrency 4 (23.16 audio s/s).
- nspeech STT: audio throughput rises from 5.22 audio s/s at
  concurrency 1 to 10.50 audio s/s at concurrency 6, while mean latency
  rises from 1269.2 ms to 3777.3 ms.
- sherpa TTS on `voxline`: audio throughput rises from 0.809 audio s/s
  at concurrency 1 to 2.633 audio s/s at concurrency 6, while mean
  latency rises from 3435.7 ms to 5869.6 ms.
- nspeech TTS on `voxline`: audio throughput rises from 1.078 audio s/s
  at concurrency 1 to 2.337 audio s/s at concurrency 6, while mean
  latency rises from 3129.9 ms to 8390.9 ms.

Concurrency buys throughput, not latency. If single-request latency
matters more than aggregate throughput, run at concurrency 1. The full
per-fixture window cells are in the server-mode result files (only the
sherpa long-fixture file is published in this repository).

In the canonical windows above (concurrency 1 to 6 at 4 engine threads), most of the throughput gain is already present by concurrency 4 (for example sherpa STT: 23.16 of 23.47 audio s/s). No claim is made above concurrency 6.

## Memory and cold start

Cold start (model load, excluded from latency) and peak resident memory
differ a lot between backends in these files. Examples at 4 threads,
from the engine files linked above:

- STT cold start is about 384.8 ms for sherpa and 2966.4 ms for
  nspeech. Peak RSS is about 291.6 MiB for sherpa and 1478.7 MiB for
  nspeech.
- TTS cold start on the standard fixtures is about 1.3 s for sherpa
  and about 2.6 to 3.0 s for nspeech, depending on fixture cell.

These are single-cell values from the JSON files, not averages over the
sweep. Consult the `cold_start_ms`, `idle_rss_mib`, and `peak_rss_mib`
fields in each cell for the full picture.

## Reproducing these runs

The STT fixture WAV is not committed. Fetch it first using the contract
in [`benches/fixtures/stt/PROVENANCE.md`](../benches/fixtures/stt/PROVENANCE.md),
and download the models with `oris models download --all` (see the
README). Then, from the repository root:

```sh
cargo build --release
./target/release/oris bench engine --engine sherpa --threads 1,2,4,6 --out bench-engine-sherpa.json
./target/release/oris bench server --engine sherpa --out bench-server-sherpa.json
cargo build --release --features nspeech
./target/release/oris bench engine --engine nspeech --threads 4 --out bench-engine-nspeech.json
./target/release/oris bench server --engine nspeech --out bench-server-nspeech.json
```

Notes:

- Stop any running `oris serve` before `bench server` (both default to port 18080; `bench server` refuses to start while the port is in use), or pass `--port <n>` to `bench server`.
- The nspeech runs need a binary built with `--features nspeech` (see
  the README; the second build above). For nspeech engine benchmarks,
  run one process per `--threads` value: its rayon thread pool is
  built once per process at the first load, so a second thread count
  in the same process is rejected. Repeat the nspeech engine command
  once per thread count (4 in the example) in separate invocations.
- The long TTS fixture is not selected by a CLI flag. To measure it on
  its own, create a fixtures directory whose `tts.json` contains only
  the `long` entry and pass it with `--fixtures-dir <dir>` together
  with `--reps 5`, as in the long JSON files linked above. The bench
  reads `<fixtures-dir>/tts.json`, so the subset directory is what
  selects the fixture.
- Your numbers will differ on different hardware and under different
  host load. Compare the `host_polluted` flags and load averages in
  your output before comparing latencies.

## Reading these results

A few details of the recorded files are worth knowing when interpreting
the tables above:

- Erratum (server-mode nspeech TTS): the stageB server-mode nspeech
  TTS figures did not reproduce at their published values. Two clean
  reruns measured about 15% slower (voxline p50 3590 ms, RTF 1.064 at
  n=20; 3573 ms, RTF 1.059 at n=5) than the published p50 of 3119 ms
  (RTF 0.924), while the paired engine-mode figure reproduced within
  +1.3%. Treat the published server-mode nspeech TTS numbers as
  optimistic by roughly 15%. The rerun result files are not committed in this repository; the figures above are from unpublished local reruns on the same host.
- Each server file contains two cells at concurrency 1 for the same
  fixture: a latency cell, which carries an `http_overhead_ms` value,
  and a concurrency-window cell, which does not. The presence of the
  overhead field distinguishes them.
- The long-fixture server concurrency cells rest on only 2 to 6 valid
  repetitions each, so their throughput and latency figures are much
  less steady than the standard cells.
- In the merged nspeech engine files, `git_sha` is recorded as
  `unknown`, and the `threads_sweep` metadata lists only `[1]` even
  though the cells cover 1, 2, 4, and 6 threads. Read the per-cell
  thread counts, not that metadata field, for those files.
- Transcripts are not stored in the result files. Only character
  counts are recorded: 106 characters for the sherpa STT fixture run
  and 107 for nspeech, each unanimous across repetitions.
- `engine_ms` is populated only on the speech-to-text engine cells.
  Its absence elsewhere means it was not recorded there, not that it
  was zero.
- Treat `http_overhead_ms` as a noise-level estimate: it is the
  difference between two separate runs on a shared host, so small
  values (including negative ones) indicate only that overhead is
  small relative to inference time.
