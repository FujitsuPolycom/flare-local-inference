# Native inference APIs

Helios serves the loaded runtime core through generation, tokenization,
classification, and discovery endpoints. The endpoints share the core's
tokenizer, prompt encoder, and image processor. Generation also uses the
core's sampling contract, scheduler, prefix cache, and CUDA graph catalog.
Clients execute tools and return results in subsequent turns.

| Route | Input | Output |
| --- | --- | --- |
| `POST /v1/chat/completions` | Chat messages | Assistant message or chat SSE chunks |
| `POST /tokenize` | Raw text or chat messages | Token IDs, count, model context limit, optional vocabulary strings |
| `POST /v1/completions` | Raw text or token IDs (optionally batched) | Text choices or completion SSE chunks |
| `POST /v1/messages` | Anthropic messages and system blocks | Content blocks or named SSE events |
| `POST /v1/messages/count_tokens` | Anthropic message request | Exact prepared input token count |
| `POST /v1/responses` | Responses input items, optional `previous_response_id`, `store` (default `false`), and `instructions` | Ordered output items or named SSE events |
| `GET /v1/responses/{id}` / `DELETE /v1/responses/{id}` | Stored response ID (`store: true`) | Stored `response` object or `response.deleted` confirmation |
| `GET /v1/responses` | WebSocket upgrade (`response.create`, `response.cancel`) | Named Responses JSON events over the persistent socket |
| `POST /v1/systemone` / `POST /v1/decisions` | Structured classification questions | Exact-ID logprob probabilities and scores |
| `POST /v1/embeddings` | String, string array, or (when `allow_pretokenized` is enabled) token-ID array(s), optional `encoding_format` (`float` or `base64`), Matryoshka `dimensions`, `core_parameters` | OpenAI-compatible embedding list with float32 or base64 vectors and token usage |
| `POST /v1/rerank` / `POST /rerank` | Query string, document strings or `{"text": ...}` objects, optional `top_n`, `return_documents` (default `true`), `instruct`, `core_parameters` | Relevance-sorted document scores with optional document echo and token usage |
| `GET /v1/adapters` | — | Discovered compatible signed weight-patching adapters and active cohort |
| `POST /v1/images/generations` | Text prompt, `size` (`WxH` snapped to nearest prepared resolution or `auto`), steps, seed, format, optional `adapters`, `stream` + `partial_images` (`0..=3`) | Base64 PNG/JPEG/WebP JSON or progress/partial-image/completion SSE |
| `POST /v1/images/edits` | Multipart (`image`/`image[]`) or JSON (`image`/`images`) input images plus text prompt, `size` (defaults to nearest prepared resolution to the first input image), steps, seed, format, optional `adapters`, `stream` + `partial_images` (`0..=3`); rejects `mask` | Base64 PNG/JPEG/WebP JSON or progress/partial-image/completion SSE |
| `POST /v1/videos` | JSON or multipart text prompt, optional `input_reference` image (I2V), `size` (`WxH` or `auto`), `seconds`, steps, seed, `core_parameters`, optional `adapters` | Asynchronous `video` job object (`queued`) |
| `GET /v1/videos` / `GET /v1/videos/{id}` | Video job list or single job ID lookup | List of `video` job records or single job status/progress |
| `GET /v1/videos/{id}/content` | Completed video ID and optional HTTP `Range` header | Streamed fast-start `video/mp4` (`200` / `206` / `416`) |
| `DELETE /v1/videos/{id}` | Active or completed video ID | Cancels in-flight job and removes stored record/MP4 (`video.deleted`) |
| `POST /v1/audio/speech` | Text `input`, registered `voice` (ID or name) or inline `ref_audio`, optional `language`, `instructions`, `ref_text`, `response_format` (`wav`, `pcm`, `flac`), `stream`, `stream_format` (`audio`, `sse`), sampling parameters, `core_parameters` | Buffered or streamed WAV/PCM/FLAC audio or SSE `speech.audio.delta` / `speech.audio.done` events |
| `GET /v1/audio/voices` / `POST /v1/audio/voices` / `DELETE /v1/audio/voices/{id}` | Registered reference voice listing, multipart reference WAV upload (`name`, `audio` or `audio_sample`, optional `ref_text`), or voice deletion by ID or name | Speech capability metadata plus stored `audio.voice` records (`audio.voice.deleted` on delete) |
| `POST /v1/audio/transcriptions` / `POST /v1/audio/translations` | Multipart WAV `file` (bounded to `audio_input.max_samples`), optional `model`, `language`, `prompt`, `response_format` (`json`, `text`, `verbose_json`), `temperature`, `stream` | JSON, plain text, `verbose_json`, or SSE `transcript.text.delta` / `transcript.text.done` events |
| `flare.continuations.v1.ContinuationService` (HTTP/2 gRPC on the same port) | Turn-boundary continuation CRUD, streaming zero-decode `Append`, bidirectional single-branch `Session` (`StartTurn`, `CancelTurn`) | Capability negotiation, in-memory turn continuations, and streamed turn events (see [transactional-continuations.md](transactional-continuations.md)) |
| `flare.prefill.v1.PrefillService` (HTTP/2 gRPC on the same port) | Disaggregated prefill scope verification (`GetPrefillScope`) and token-level zero-decode handoff (`PrefillHandoff`) | Internal Decode-to-Prefill handoff over centralized Selene (see [disaggregated-serving.md](disaggregated-serving.md)) |

## Tokenization

`POST /tokenize` accepts exactly one non-null `prompt` (string) or `messages`
(chat array), an optional `model`, and `return_token_strs` (default false).
The response contains `tokens`, `count`, `max_model_len`, and `token_strs`
(null unless requested). `max_model_len` is the combined prompt and generation
context limit. The route can count longer inputs than generation admits so
clients can decide how much to trim, rejecting counts strictly greater than
four times the context limit. `token_strs` entries are null for input-only
vision IDs that have no vocabulary string.
Raw text defaults to `add_special_tokens: true`. An empty raw prompt returns
the IDs produced by the tokenizer for an empty string. Chat rejects
`add_special_tokens: true`: the loaded core's prompt encoder owns chat special
tokens and Chat Completions never runs the tokenizer post-processor, so a
second pass could only diverge from what generation would submit. Chat
defaults to `add_special_tokens: false` and uses the loaded core's prompt
encoder. Pass the same prompt options as Chat Completions, including `tools`,
`tool_choice`, `reasoning_effort`, `response_format`, `max_tokens` or
`max_completion_tokens`, template-context keys (`documents`,
`enable_thinking`), and continuation options, to include their effect on the
input; fields the pipeline parses but only echoes in the response, such
as `metadata`, are accepted and never change the count. Chat uses the loaded
template and image processor. Fields outside the honoured set are rejected by
name on both input shapes, including prompt truncation (`truncation` values
other than `false`, non-null `max_length`, `truncate_prompt_tokens`, or
`truncation_side`), vLLM tokenization options the route cannot honour
(`tokenization_kwargs`, `return_offsets_mapping`,
`chat_template_content_format`, `tools_in_user_message`), request-supplied
templates, non-empty overrides for multimodal processing or media loading
(an empty map counts as omitted), response- and sampling-side fields that
cannot affect the input (`logprobs`, `top_logprobs`, `logprob_token_ids`),
and fields belonging to the other API protocols (`thinking`, `include`,
`max_output_tokens`); explicit `null` values for omitted fields are accepted
as absent. The route follows the generation routes' authentication, wake, and
admission rules, counts every request that reaches it toward
`flare_http_requests_total{api="tokenize"}`, and submits no generation.

## Model discovery

- **OpenAI (`GET /v1/models`, `GET /v1/models/{model}`, `GET /v1/model/info`).**
  Authenticated when a serving key is configured. Returns one vLLM-compatible
  card (`id` is first nonempty alias or checkpoint ID, `root` is loaded model
  ID, `parent: null`, `owned_by: "local"`, `max_model_len` is effective
  prompt+output limit, `architecture` declares `modality`, `input_modalities`,
  and `output_modalities`, `allow_logprobs` reflects prepared logprob outputs;
  slashes supported on `{model}`; unknown names return HTTP 404
  `model_not_found`). `GET /v1/model/info` (also at `/model/info`) serves
  LiteLLM-compatible `mode` (`chat`, `image_generation`, `video_generation`,
  `audio_speech`, `audio_transcription`, `embedding`, or `rerank`),
  `supported_endpoints`, `supports_vision`, `max_input_tokens`, and prepared
  image size metadata derived from `CoreCapabilities`. The `flare` sub-object
  exposes `vocab_size`, `max_concurrency`, `core_parameters`,
  `input_modalities`, `output_modalities`, `embedding_dim` / `score_dim` on
  stateless encoder cores, plus text-model limits/sampling
  fields or image `resolutions`, `default_resolution`, `image_editing`, and
  `steps` (`helios/src/server/models.rs`). Generation requests always run on the
  loaded model and echo its advertised `id`.
- **Ollama (`GET /api/tags`, `POST /api/show`).** Authenticated with the serving
  key (`Authorization: Bearer KEY` and/or `x-api-key: KEY`; auth errors use
  OpenAI JSON; discovery errors use `{"error": "message"}`).
  `/api/show` accepts uncompressed `application/json` `{"model": "NAME",
  "verbose": bool?}` bounded to `64 KiB` and a `15 s` body-read timeout
  (`400` malformed, `404` unknown, `408` timeout, `413` oversized, `415`
  unsupported media type), reporting contract-derived capabilities
  (`completion`, `vision`, `tools`, `thinking`, `image_generation`,
  `video_generation`, `audio_speech`, `audio_transcription`,
  `audio_translation`, `embedding`, `rerank`),
  `model_info` (`general.name`, `flare.context_length`, `flare.vocab_size`),
  `details.format: "flare"`, and a SHA-256 discovery cache key as `digest`.
  `/api/chat` and `/api/generate` are unsupported.

## Generation log probabilities

Logprobs report raw full-vocabulary `logit(token) - logsumexp(logits)` in FP32
before temperature, penalties, grammar masks, or filters (using the target
distribution at each committed speculative position; non-finite values serialize
as `-9999.0`). The chosen token is always included; natural alternatives sort by
decreasing logprob, then increasing token ID. Cores provide up to 20
alternatives (`flare.max_top_logprobs`; requesting more returns HTTP 400).

- **Chat Completions.** `logprobs: true`, optional `top_logprobs: 0..20`
  (positive requires `logprobs: true`). One entry per returned generated token
  (including reasoning, tool-call, and control tokens). SSE chunks may carry
  entries with empty text deltas across multi-token UTF-8; concatenate in
  order. Terminating EOS and token-ID stops omit entries (EOS under `ignore_eos`
  keeps its entry); string-stop-clipped tokens keep their entry and full
  `bytes`, tokens beyond the stop omit entries.
- **Completions.** Integer `logprobs: 0..20` returns parallel `tokens`,
  `token_logprobs`, `top_logprobs`, and Unicode-character `text_offset` arrays.
- **Responses.** `include: ["message.output_text.logprobs"]` + optional
  `top_logprobs: 0..20` attaches Chat-shaped entries to `output_text` parts and
  `response.output_text.delta` events only for tokens whose first text byte is
  output text (tokens starting on a delimiter are excluded even if their suffix
  is answer text; delimiters spelled in answer text are included).
- **Token-ID formatting & explicit candidate IDs.** On Chat, Completions, and
  Responses, `return_tokens_as_token_ids: true` formats strings as
  `token_id:<id>` while keeping `bytes` exact. `logprob_token_ids` (<=128 valid
  vocab IDs, deduplicated in first-occurrence order; null/empty omits; requires
  generation logprobs) replaces natural alternatives in caller order, appending
  the sampled token only when absent (<=129 entries; unaffected by numeric
  top-k). Completions `top_logprobs` keeps the first entry on decoded-string
  collision unless `return_tokens_as_token_ids: true`. Cores without explicit-ID
  inputs reject nonempty selections with HTTP 400. `/v1/messages` rejects all
  logprob fields (HTTP 400).
- **Chat token observation (`return_token_ids`, `return_token_timestamps`).**
  Flags accept boolean or null (`null == false`). `return_token_ids: true` adds
  top-level `prompt_token_ids` and per-choice `choices[i].token_ids` in JSON,
  and in SSE emits `prompt_token_ids` on the first chunk plus one metadata-only
  chunk (`delta: {}`, `choices[0].index: i`, `choices[0].token_ids: [id]`) per
  generated token (including EOS and stop-omitted tokens).
  `return_token_timestamps: true` (requires `return_token_ids: true`) adds
  per-choice `choices[i].token_timestamps_ns` (monotonic nanoseconds since
  native startup, recorded immediately after `scheduler.complete` before
  grammar/stop/parsing; unobserved requests read no per-token clock) and
  top-level `performance` (`ingress_ns`, `enqueue_ns`, `reused_prompt_tokens`;
  observed terminal responses also carry `reused_prompt_tokens` from choice 0's
  prompt admission lookup). `stream_options.include_usage: true` emits a final
  usage-only chunk (`choices: []`) before `[DONE]` (preceding chunks carry
  `usage: null`); without it, the final observed terminal chunk before `[DONE]`
  keeps usage details.

### Prompt log probabilities

Requires a core exported with `--prompt-logprobs` (else HTTP 400). Chat and
Completions accept non-streaming integer `prompt_logprobs: 0..20` (streaming
rejected even for `0`), placing a prompt-aligned list at top-level
`prompt_logprobs` (Chat) or `choices[i].prompt_logprobs` (Completions). Index 0
and image positions are `null`; others map token ID strings to `{logprob, rank,
decoded_token}` (`rank` = 1 + count of strictly greater logprobs; non-finite as
`-9999.0`; `decoded_token` stays decoded text under `return_tokens_as_token_ids`).
Completions `echo: true` + integer `logprobs: 0..20` enables prompt scoring
(streaming echo emits one logprob frame per prompt chunk) and supports
`max_tokens: 0` (`finish_reason: "length"`); Chat requires positive
`max_tokens`. Scoring starts uncached and may publish checkpoints. Responses
and Messages reject `prompt_logprobs`.

## Transport and admission

Generation uses HTTP JSON, `stream: true` SSE, or persistent WebSockets on
`GET /v1/responses`. Non-WebSocket `GET /v1/responses` returns HTTP 400
`invalid_request_error`; background execution, `conversation`, and hosted tools
are unsupported. Anthropic requires `anthropic-version: 2023-06-01`.
When a serving key is configured (`--api-key-file` overrides `[server]
api_key`), every authenticated route accepts `Authorization: Bearer KEY` and/or
`x-api-key: KEY` (every presented credential header must be valid and match the
serving key; non-Bearer `Authorization` values are rejected even if `x-api-key`
matches). `/health`, `/metrics`, and `/v1/worker` are unauthenticated.

Browser origin validation (`helios/src/server.rs`,
`helios/src/server/websocket.rs`) rejects cross-origin browser requests with
HTTP `403` `permission_error` unless the request is same-origin (matching
`Origin` against `Host`, or HTTP/2 `:authority` when `Host` is absent) or
matches an exact `http://host[:port]` / `https://host[:port]` entry configured
via `--allow-origin` / `[server] allowed_origins` (wildcards and `"null"` are
rejected). Duplicate, coalesced, or non-UTF-8 `Origin` or `Sec-Fetch-Site`
headers fail closed, and non-`same-origin`/`none` `Sec-Fetch-Site` values
require an explicitly allowlisted `Origin`. On HTTP routes, this check runs on
non-safe methods (methods other than `GET`, `HEAD`, and `OPTIONS`) when no
serving API key is configured; on `GET /v1/responses` WebSocket upgrades, origin
validation runs unconditionally regardless of API key configuration.

The single-port listener multiplexes HTTP/1.1 (with WebSocket upgrades) and
HTTP/2 prior knowledge (including gRPC `ContinuationService`) with a `15 s`
initial protocol-detection and HTTP/1.1 header-read / idle keep-alive timeout,
and HTTP/2 server keep-alive PINGs every `30 s` with a `15 s` acknowledgment
timeout (`helios/src/server/listener.rs`). On shutdown, `serve_http` closes the
listening socket before notifying active connections, closes connections still
in protocol detection without a response, and grants each active HTTP connection
a `4 s` grace period (within the server's `5 s` HTTP drain timeout) before
dropping the connection and releasing its permit; upgraded WebSocket tasks run
independently and observe the server shutdown signal.

Generation bodies accept `identity`, `gzip`, `deflate`, `br`, and `zstd`
bounded to `max_body_bytes` (default `32 MiB`) encoded and decoded, with a 60 s
body-read timeout (`helios/src/server/http.rs`). Audio routes
(`POST /v1/audio/speech`, `POST /v1/audio/voices`, `POST /v1/audio/transcriptions`,
and `POST /v1/audio/translations`) enforce
the same 60 s body-read deadline (`helios/src/server/audio.rs`). Control routes
(`/v1/sleep`, `/v1/wake_up`, `/v1/cache/capacity`, `/v1/cache/reset`, and
`/api/show`) bound request bodies to `64 KiB` and a `15 s` read timeout.
OpenAI/Responses errors use
`{"error": {"type", "message", "param": null, "code"}}`; Messages uses
`{"type": "error", "error": {"type", "message"}}`. Submitted requests return
`x-request-id`. Status codes: `400` `invalid_request_error` (typed
`error.code`: `context_length_exceeded`—including when `max_tokens` or
`max_completion_tokens` is omitted or `null` and zero context remains, while
explicit `max_tokens: 0` keeps the output-limit range error—`unsupported_feature`,
`invalid_grammar`, `invalid_image`), `401` `authentication_error`, `403`
`permission_error` (cross-origin browser or `Sec-Fetch-Site` rejection, including
on unmatched non-GET routes), `404` `not_found_error` (`unknown route <path>` on
unmatched non-gRPC paths after `authorize`; unmatched `application/grpc` paths
return HTTP 200 with `grpc-status: 12` `UNIMPLEMENTED` when authenticated or
`16` `UNAUTHENTICATED`), `408`
`REQUEST_TIMEOUT` (60 s body-read timeout on generation/image/video/audio
routes, 15 s on control routes), `413` `request_too_large` (or
`invalid_request_error` on control and audio routes), `415` unsupported
`Content-Encoding` or media type (including non-JSON `/api/show` or compressed
System One multipart), `429` `rate_limit_error` (HTTP admission slots or
concurrent WebSocket connection limit reached), `500` `server_error` /
`api_error` (execution or tool/grammar validation failure), `503` (queue full,
admission paused, or runtime unavailable).

Streaming returns HTTP 200 after validation and bounded enqueue (post-enqueue
admission failures emit terminal SSE errors under HTTP 200). Chat emits its
initial `{"role":"assistant","content":""}` delta only after the first
generated token arrives (including hidden/buffered tokens); prefill/restore
emits no chat chunks, pre-first-token failures emit no role chunk or `[DONE]`,
and keepalive comments appear on waits >15 s. Batched completions reserve one
admission slot per choice and validate all children before submission. Client
disconnect cancels all unfinished children and drains native work before
reclamation. Slow readers pause without dropping output up to allowed output
length while making socket write progress; finished unread responses hold
admission slots (but no model slots or live KV pages) until drained. If a
stalled socket write makes no progress for 60 s, or if Unix TCP keepalive or
Linux `TCP_USER_TIMEOUT` detects an unresponsive peer
(`helios/src/server/listener.rs`), Helios closes the connection, cancels any
unfinished generation, and releases its HTTP admission, model capacity, and
connection slots.

## Health and metrics

`/health`, `/metrics`, and `/v1/worker` are unauthenticated and expose aggregate
state only:

- `GET /health`: `{"status":"ok"}` when healthy and awake,
  `{"status":"sleeping","level":1|2}` (HTTP 200; readiness probes that route
  generation traffic should inspect `status == "ok"` or `GET /v1/sleep`) while
  in VMM sleep, else HTTP 503.
- `GET /v1/worker`: persistent-worker telemetry JSON when configured, else HTTP
  404 `not_found_error` (`helios/src/server.rs`).
- `GET /metrics`: Prometheus text 0.0.4 by default, or JSON via `?format=json`
  or `Accept` ranking `application/json` ahead of `text/plain` (`?format=prometheus`
  forces text; invalid `format` returns HTTP 400). JSON responses include the
  fields deserialized by `flare_helios::server::Snapshot` alongside
  `first_response`, input/image/video preparation metrics, `websocket`
  connection and continuation-cache metrics, optional `media`, optional `videos`
  job-store metrics (when video generation is supported), optional
  `persistent_worker`, and
  `sleep: {"is_sleeping": bool, "level": 1 | 2 | null}`;
  `flare_helios::server::view` keeps rate history. Prometheus text includes the
  `flare_sleeping` gauge (`1` while VMM physical backing is released for sleep,
  `0` while awake).

For multimodal cores, JSON metrics include a `media` object. Its `layout` is
`vision_chat`, `omni`, `diffusion`, `speech`, or `transcription`. The input and
output flags describe the routes available after startup probes. Per-request
identifiers, geometry, and content stay local to the serving process.

- `images_in`, `clips_in`, `frames_in`, and `audio_in_ns` count admitted input
  work, including cached prompt spans. `prepared_images` and `payload_hits`
  count preprocessing and prepared-input cache hits independently.
  `vision_gpu_ns` and `audio_encode_gpu_ns` report the slowest rank's GPU time
  for the last corresponding graph. Zero means no timing is available.
- `queued` counts diffusion outputs awaiting model admission.
  `oldest_wait_seconds` measures the longest such wait. `running` includes
  admitted diffusion outputs and enqueued speech and transcription requests.
  `finalizing` counts decoded diffusion outputs awaiting encoding or publication.
  `denoise_steps` sums successful iterations across outputs since startup.
- `images_ready` counts final encoded images individually and excludes previews.
  `videos_ready` advances after the store publishes both MP4 and metadata.
  An attached soundtrack belongs to the video. `audio_ready` counts standalone
  diffusion audio, `speech_ready` counts autoregressive speech responses, and
  `transcripts_ready` counts completed transcription and translation responses.
  These counters measure server-side readiness since startup. Client receipt
  can occur later.

See `helios/src/server/metrics.rs` and
[tiered prefix cache offload](prefix-cache-offload.md) for full counter, gauge,
offload, and async-transfer series. Key invariants:

- **Histograms.** Prometheus-only, cumulative since server start, each with
  `# HELP`, `# TYPE`, `_bucket`, `_sum`, and `_count` lines:
  - *Host prefix-store:* `flare_host_cache_retirement_seconds`,
    `flare_host_cache_missing_tokens`, `flare_host_cache_estimated_transfer_ns`,
    and `flare_host_cache_estimated_prefill_ns`.
  - *HTTP and WebSocket delivery (excluding `/v1/messages/count_tokens` and
    `generate: false` WebSocket warmups):* `flare_request_e2e_seconds` (once per
    successful generation response that delivers at least one choice; HTTP SSE
    on body drain, non-streaming when the body is ready, and WebSocket
    `GET /v1/responses` turns immediately after writing the terminal
    `response.completed` or `response.incomplete` frame; includes completed
    `/v1/audio/transcriptions` and `/v1/audio/translations` text responses),
    `flare_request_choices` and `flare_request_max_choice_generated_tokens` (per
    prompt across delivered choices; a choice stopped at the
    `parallel_tool_calls: false` tool limit is counted as cancelled even if
    generation completed naturally before delivery stopped, so it enters neither
    choice histogram), and `flare_time_to_first_response_seconds` (server-side
    generation admission to first offered answer, transcript, or reasoning text
    on HTTP or WebSocket, including streams that later fail).
  - *Audio input and `/v1/audio/speech` synthesis:*
    `flare_audio_input_duration_seconds` (decoded and resampled input audio
    duration in seconds recorded once at first `audio_encode` graph submission
    across `/v1/audio/transcriptions`, `/v1/audio/translations`, chat
    `input_audio`, and `/v1/audio/speech` voice references; in `?format=json`,
    `media.audio_in_ns` instead counts input audio duration at request
    admission), `flare_time_to_first_audio_seconds` (server-side
    `/v1/audio/speech` admission to first offered audio chunk or completed
    buffered payload), `flare_audio_speech_e2e_seconds` (admission to completed
    `/v1/audio/speech` delivery), `flare_audio_output_duration_seconds`
    (synthesized non-empty output audio duration in seconds for completed
    `/v1/audio/speech` responses),
    `flare_audio_speech_rtf` (`elapsed / audio_duration` over buckets starting
    at `0.01` for non-empty synthesized audio; `< 1` denotes faster than real
    time), and
    `flare_audio_stream_underrun_seconds` (cumulative simulated client audio
    playback buffer deficit across completed multi-chunk streaming
    `/v1/audio/speech` responses; bucket `le="0"` counts continuous
    zero-underrun streams).
  - *Diffusion, image, and `/v1/videos` generation:*
    `flare_diffusion_queue_seconds` (arrival to first submitted diffusion or
    conditioning vision graph), `flare_diffusion_inference_seconds` (first
    submitted graph to completed `diffusion_decode`),
    `flare_diffusion_e2e_seconds` (arrival to completed `diffusion_decode`),
    `flare_diffusion_decode_seconds` (rank-max GPU duration of the terminal
    `diffusion_decode` graph), `flare_diffusion_denoise_step_seconds` (mean
    rank-max GPU duration per completed `diffusion_denoise` step over buckets
    from `1 ms` to `2.5 s`, matching `flare_time_per_output_token_seconds`),
    `flare_diffusion_steps` (completed denoising steps per completed diffusion
    generation over integer buckets `1..100`), and `flare_video_mux_seconds`
    (wall-clock `tinymp4` MP4 container muxing and persistence duration for
    completed `/v1/videos` jobs over buckets from `1 ms` to `2.5 s`, excluding
    storage failures and background directory sweeps).
    Cancelled and failed diffusion generations never enter these completion
    histograms.
  - *Runtime per-request (recorded on the same completion transition as
    `flare_requests_completed_total`, so cancelled and failed requests—including
    deferred output-validation failures, unread stream drops, and event-budget
    overflows—never enter them):* `flare_request_queue_seconds` (arrival to the
    first model step once its inputs are packed; a pre-token park or requeue
    resets this instant so park/restore wait stays in queue time, whereas a
    post-token requeue preserves it), `flare_request_prefill_seconds`,
    `flare_request_inference_seconds`, `flare_time_to_first_token_seconds`,
    `flare_request_decode_seconds`, `flare_time_per_output_token_seconds`
    (decode and TPOT require a committing step after the first token; forced
    reasoning-close tokens are excluded from the TPOT denominator),
    `flare_inter_token_latency_seconds` (one interval per committing step after
    the first token, absorbed at completion), `flare_request_prompt_tokens`,
    `flare_request_prefill_computed_tokens` (excluding preemption recomputation),
    `flare_request_generated_tokens` (including forced reasoning close),
    `flare_request_max_tokens` (including deferred reasoning-budget tokens,
    omitted for zero-limit prompt-scoring requests), and
    `flare_request_preemptions`. A zero-token prompt-scoring completion enters
    `flare_request_queue_seconds`, token-count, and preemption histograms (and
    not `flare_request_max_tokens`).
  - *Model steps:* `flare_model_step_tokens` (computed prompt tokens plus
    committed generated tokens for each progressing prefill, resume, decode,
    speculative, or mixed graph; idle/failed steps and init/restore/vision/snapshot
    graphs excluded) and `flare_model_step_requests` (distinct progressing
    request lanes in `[1, 64]` over buckets `[1, 2, 4, 8, 12, 16, 32, 64, +Inf]`
    for the same completed steps, so
    `flare_model_step_requests_count == flare_model_step_tokens_count`).
    `flare_graph_padding_tokens_total` (`Snapshot::graph_padding_tokens`)
    accumulates unused target-model forward token positions
    (`packed_token_capacity - unpadded_forward_tokens`) across completed
    progressing target-model forward graphs (`prefill`, `terminal_prefill`,
    `scored_prefill`, `decode`, `speculative`, and `mixed`).
- **Transport, media input, and output counters/gauges.**
  `flare_http_requests_total{api}` counts ingress requests before validation
  across `chat`, `completions`, `messages`, `responses`, `count_tokens`,
  `images_generations`, `images_edits`, `tokenize`, `videos`, `embeddings`,
  `rerank`, `audio_speech`, `audio_transcriptions`, and `audio_translations`.
  `flare_websocket_active_connections`, `flare_websocket_connection_capacity`,
  `flare_websocket_connections_total`, `flare_websocket_rejections_total`,
  `flare_websocket_cache_bytes`, and `flare_websocket_cache_capacity_bytes`
  expose concurrent WebSocket session and connection-local `store: false`
  continuation-cache utilization (mirrored under `websocket` in
  `?format=json`). Input preparation series add
  `flare_input_decoded_videos_total`,
  `flare_input_decoded_video_frames_total`, and
  `flare_input_prepared_video_chunks_total` alongside
  `flare_input_decoded_images_total` and `flare_input_prepared_images_total`.
  Prometheus diffusion output counters track `flare_generated_images_total`,
  `flare_generated_image_previews_total`, `flare_generated_videos_total`, and
  `flare_generated_video_frames_total` at `diffusion_decode` graph completion
  (whereas in `?format=json`, `media.images_ready` and `media.videos_ready`
  advance upon final HTTP image encoding and store MP4 publication). When the
  `/v1/videos` store is active, `/metrics` exports `flare_video_jobs_active`,
  `flare_video_jobs_total{status="completed"|"failed"|"deleted"}` (where
  `status="deleted"` counts any `DELETE /v1/videos/{id}` that cancels an active
  job or removes an on-disk `.mp4` or `.json` artifact, including orphaned
  files), `flare_video_store_bytes` (decremented immediately on non-active
  `DELETE /v1/videos/{id}` calls between directory sweeps and reconciled via
  rescan if a delete races an in-progress sweep), and
  `flare_video_store_capacity_bytes` (mirrored under `videos` in
  `?format=json`).
- **Process metrics (Prometheus text only).** Linux scrapes export the standard
  `process_cpu_seconds_total`, `process_resident_memory_bytes`,
  `process_open_fds`, and `process_start_time_seconds` series. Open-descriptor
  counts exclude the descriptor used to read procfs. Each series is omitted when
  its source is unavailable; the JSON metrics snapshot has no process fields.
- **Queue, lookup, and admission metrics.**
  `flare_cache_lookups_total` counts GPU prefix lookups at scheduler slot
  assignment, including readmissions and assignments rolled back during
  input setup. `flare_cache_hits_total` includes one-token matches.
  `flare_cache_lookup_tokens_total` and `flare_cache_reused_tokens_total`
  count the tokens offered and matched across those assignments.
  The Prometheus histogram `flare_admission_gpu_prefix_tokens` records the
  GPU-resident match once at the first successful text admission with a
  lookup, excluding any pending host extension. Prompt scoring bypasses
  lookup. Bucket `le="0"` counts misses and `le="1"` includes one-token
  matches. Subtract the latter from `_count` to count longer matches.

  Other admission metrics include
  `flare_host_cache_lookup_tokens_total` (uncached prompt tokens above each
  admission's resident GPU prefix offered to host prefix store lookups, paired
  with `flare_host_cache_reused_tokens_total`),
  `flare_active_requests` (live physical model slots; decrements when the
  scheduler retires the slot on generation
  completion, before `flare_http_inflight_requests` releases its ingress
  permit when the HTTP delivery stream finishes or drops),
  `flare_pending_requests` (waiting for first admission),
  `flare_parked_requests` (live RAII count of requests waiting for readmission
  after preemption, reasoning budget cut, speculative-grammar transition, TML
  frame guard transition, or failed/retried host restore;
  `flare_swapped_requests` is its KV-page preemption subset, so do not sum
  `parked + swapped`), and `flare_admission_rejections_total{reason}`
  (`http_slots`, `generation_capacity`, `request_queue`). `/metrics` is the
  canonical live telemetry surface (engine stdout logs startup lines only and
  does not print periodic stats lines).
- **Prompt accounting.** `flare_prompt_tokens_cached_total` adds GPU reuse at
  admission (`flare_cache_reused_tokens_total`) and host reuse on successful
  restore (`flare_host_cache_reused_tokens_total`). These counts are disjoint
  within each admission, and every readmission counts separately.
  `flare_prompt_tokens_total` adds this cached total to
  `flare_prefill_tokens_total`, which accrues as prefill steps finish, including
  scored prefill. The ratio `delta(flare_prompt_tokens_cached_total) /
  delta(flare_prompt_tokens_total)` measures the cached share of tokens counted
  in a scrape window. Cancellation before prefill can leave reuse without any
  corresponding prefill, and reuse and prefill can fall in different windows.
  For the admission lookup reuse ratio, divide `delta(flare_prompt_tokens_cached_total)`
  by `delta(flare_cache_lookup_tokens_total)`; this denominator excludes
  `prompt_logprobs` requests. For successfully completed requests, use
  `flare_request_prompt_tokens_sum` for total prompt tokens and
  `flare_request_prefill_computed_tokens_sum` for prompt tokens not supplied
  by prefix reuse at first admission.
- **Generation accounting.** `flare_generated_tokens_total` counts tokens
  committed by model steps, already clipped at EOS on the GPU, plus host-forced
  reasoning-close tokens. `flare_emitted_tokens_total` equals
  `flare_request_generated_tokens_sum`, the sum of `usage.completion_tokens`
  across completed text generations. It excludes in-flight, cancelled
  (including choices whose worker is cancelled by `parallel_tool_calls: false`
  even when the HTTP response succeeds with `usage.completion_tokens`), and
  failed requests. When a string stop, token stop, or TMLv0 frame guard cuts a
  burst on the host, only the generated counter includes the discarded tail.
  Usage can include EOS and matched stop tokens withheld from visible text.
- **Terminal counters.** Every request increments at most one of
  `flare_requests_completed_total`, `flare_requests_cancelled_total`, or
  `flare_requests_failed_total`.
  In Prometheus text, `flare_requests_finished_total{finish_reason}` counts
  each text generation once at the same terminal transition. Successful reasons
  are `stop` (EOS), `length` (output or capacity limit), `stop_sequence`
  (a matched string or token sequence), `protocol_stop` (a framing guard), and
  `tool_calls` (validated tool output). HTTP and Decisions successes count only
  after output validation; direct native generations count at worker completion.
  `abort` covers cancellation, including unread streams and tool limits that
  cancel the worker, and `error` covers admission, execution, or output failure.
  The labels never contain request text. Image generations contribute only to
  the aggregate counters.
- **Preemption (Prometheus text only).** `flare_swapped_requests` counts requests
  waiting for readmission after KV page preemption, not physical copies to host
  memory. It excludes first admissions, restore retries, and continuations parked
  solely for grammar or reasoning transitions. `flare_preemptions_total` counts
  preemption events, including repeat preemptions of the same request.
- **Engram readiness and gathers.** `flare_replay_readiness_wait_nanoseconds_total`
  measures how long replay waited across ranks. The last rank to arrive and the
  last rank to become ready can differ, so this delay has no storage-tier label.
  `flare_engram_gather_source_nanoseconds_total` instead measures host time before
  signaling readiness. Its `source` label separates resident copies (`ram`),
  cache lookup and hit staging (`cache`), and foreground fetch and miss staging
  (`disk`). Padding-only gathers use `ram` without a row cache and `cache` with one.
  `flare_engram_gather_outcomes_total` counts lanes by `outcome`: `ram`, `cache`,
  `disk`, or `mixed`. A coalesced batch with both hits and misses counts each lane
  as `mixed` but records the shared elapsed time once. Within each scrape, the
  breakdowns sum exactly to `flare_engram_gather_nanoseconds_total` and
  `flare_engram_gathers_total` (derived from the same counter snapshot). All
  `flare_engram_*` series are Prometheus-text only (omitted from `?format=json`
  snapshots). Counts cover local tables only, counting shared stores once. They exclude
  advisory warming and deferred insertion. Do not subtract disk worker times
  from graph or gather times: workers run concurrently and also serve warming.
- **First-response window (`first_response`).** `median_seconds` (null when
  empty), `samples`, `window_seconds` (60 s), `capacity` (4,096), `truncated`
  (HTTP admission to first offered answer or reasoning text).
- **Configured draft length and vLLM speculative-decoding aliases (Prometheus text only).**
  `flare_speculative_draft_tokens` reports the maximum proposal depth of the
  selected speculative graphs before any requests run, or zero with speculation
  disabled. The `depth` series of `flare_speculative_drafts_total` cover
  completion storage capacity, which may exceed the configured depth. When
  speculative decoding is active (`flare_speculative_draft_tokens > 0` or
  `flare_draft_request_rounds_total > 0`), `/metrics` emits five aliases for
  `vllm bench serve`:

  - `vllm:spec_decode_num_drafts_total` (`flare_draft_request_rounds_total`)
  - `vllm:spec_decode_num_draft_tokens_total` (`flare_verification_draft_tokens_total`)
  - `vllm:spec_decode_num_accepted_tokens_total` (`flare_accepted_draft_tokens_total`)
  - `vllm:spec_decode_num_verified_tokens_total` (`flare_verification_draft_tokens_total`)
  - `vllm:spec_decode_num_accepted_tokens_per_pos_total{position}` (accepted drafts
    by zero-based position)

  Each scrape reads all five aliases from one snapshot. They count live lanes
  that advance generation in speculative and mixed graphs. They exclude retired
  lanes, device errors and terminal no-ops. Offers are capped at the lane's
  token budget minus one; accepted drafts are capped at that offer. The
  per-position counts sum to the accepted token total. Non-speculative cores
  omit all `vllm:spec_decode_*` series.

  `/metrics` omits `vllm:spec_decode_num_draft_tokens_per_pos_total` because
  `vllm bench serve` releases before [vLLM PR #67610](https://github.com/vllm-project/vllm/pull/67610)
  match `"num_draft_tokens"` by substring. They count offered tokens twice if
  both the scalar and per-position series are present. These releases divide
  each position's accepted count by `vllm:spec_decode_num_drafts_total`, which
  understates later positions when draft lengths vary. Clients with PR #67610
  report exact scalar totals, acceptance rate and acceptance length, but report
  `NaN` for per-position rates without the per-position offered series.
  `flare_speculative_drafts_total` provides offered and accepted counts by
  one-based depth and source for raw speculative graph outcomes, including
  lanes retired after submission.
- **Dashboard `DEPTH`.** `Δverification_drafts / Δverification_rounds` over the
  window (planned per-request draft lengths including zero-draft rounds,
  excluding prefill, resume sampling, padding, failed lanes, and non-progressing
  terminal rounds).
- **Grammar metrics.** `flare_mixed_grammar_decode_steps_total` (successful
  decode/speculative submissions mixing constrained and unconstrained lanes),
  `flare_constrained_max_inflight` (max outstanding executor frames right after
  a constrained submission: `0` before any constrained submission, `1` under
  synchronous host-uploaded masks, up to `2` under asynchronous mid-graph
  grammar delivery), and `flare_grammar_readiness_wait_nanoseconds_total`
  (cumulative GPU nanoseconds spent waiting on `Execution.grammar_delivery`
  readiness events when `readiness_interval` is declared).
- **Two-tier online KV metrics.** `flare_device_kv_pages` and
  `flare_host_kv_pages` report configured page counts in the device-only
  (`[0..device_pages)`) and host-extended (`[device_pages..total_pages)`, where
  unpinned KV planes reside in host-backed CUDA VMM while any
  `Sizing.pin_in_device` planes remain in device VRAM) tiers; `flare_free_device_kv_pages` and
  `flare_free_host_kv_pages` report free pages in each tier;
  `flare_device_kv_pages_demoted_total` and
  `flare_device_kv_pages_promoted_total` count checkpoint KV pages migrated
  between tiers.
- **Active KV cache usage and checkpoint pin breakdown.**
  `flare_request_kv_pages` reports distinct KV pages currently held by active
  requests (private pages, in-flight inbound restore ticket destination pages
  with active waiters, and deduplicated shared prefix pages, each physical page
  counted once, excluding reserved pages); `flare_request_kv_tokens` reports
  its logical token capacity (`flare_request_kv_pages * page_tokens`).
  `flare_reserved_kv_pages` reports KV pages set aside for active requests'
  upcoming prefill, decode, and draft writes that are not yet held by a request
  and not in `flare_cached_kv_pages`. `flare_kv_cache_usage_ratio` reports
  `(flare_request_kv_pages + flare_reserved_kv_pages) / flare_total_kv_pages`
  in `[0, 1]` across the full configured KV pool (including host-backed VMM
  pages when enabled; 0 when `flare_total_kv_pages` is 0, and derivable
  identically from JSON `(request_kv_pages + reserved_kv_pages) / total_pages`),
  matching vLLM `kv_cache_usage_perc` active-block semantics where idle
  unreferenced prefix-cache pages count as free (and retiring-slot or snapshot
  backing pages are excluded, so this ratio is not
  `1 - flare_free_kv_pages / flare_total_kv_pages`). All four active-usage
  gauges are published and read atomically as one pair so a single scrape never
  tears across `flare_request_kv_pages`, `flare_request_kv_tokens`,
  `flare_reserved_kv_pages`, and `flare_kv_cache_usage_ratio`.
  `flare_cached_kv_pages_pinned` and `flare_cached_kv_pages_idle` atomically
  partition `flare_cached_kv_pages` into pages of checkpoints with at least one
  pin vs zero pins ("idle" means unpinned; descendants, unready fences, or
  pending GPU reads can still delay reclamation). Shared prefix pages
  referenced by active requests appear in both `flare_request_kv_pages` and
  `flare_cached_kv_pages_pinned`.

## Administration: VMM sleep, wake, KV cache capacity, and cache reset

Administration routes require `Authorization: Bearer KEY` and/or
`x-api-key: KEY` when a serving key is configured, enforce browser origin
validation on unauthenticated `POST` requests, bound request bodies to `64 KiB`
and a `15 s` read timeout (`408` on
timeout, `413` on oversize), and bypass generation admission limits so operators
can manage a paused or sleeping server (`helios/src/server.rs`,
`helios/src/runtime_core/sleep.rs`):

- `GET /v1/sleep`: returns
  `{"is_sleeping", "level", "reclaimed_bytes", "kept_mapped_bytes", "host_backup_bytes", "warm_sleep_prefixes"}`
  (HTTP 503 if the runtime is unavailable). `warm_sleep_prefixes` is a
  lower-bound count of host-stored prefix checkpoints confirmed at sleep entry
  with `warm_index` enabled (host-store drops or expirations clear local
  host-stored markers without re-offering already stored checkpoints). The count
  persists across a level change and is zero while awake or when sleep records
  no checkpoints. The count is independent of support for live KV cache resizing.
  While Host-VMM chunks remain, the response also includes
  `"progressive": {"active", "total_chunks", "device_chunks", "host_chunks", "total_bytes", "device_bytes", "host_bytes"}`.
  `active` is false if promotion has halted. `progressive` is omitted once all
  chunks reside in device memory.
- `POST /v1/sleep`: accepts optional `level` (`1` or `2`, default `1`),
  `timeout_seconds` (`1..=3600`, default `30`), `backing` (`"host_ram"` default
  or `"host_vmm"` for single-host level 1), `warm_index` (boolean), and
  `chunk_bytes` (positive byte granularity up to `isize::MAX` when
  `backing="host_vmm"`, default `16777216`,
  rounded up to `lcm(device_granularity, host_granularity)` when partitioning
  chunks, which determines `total_chunks`) in query parameters or JSON body.
  A parameter given in both places must agree.
  `backing="host_vmm"` stores level-1 weight backups in granule-aligned
  `CU_MEM_LOCATION_TYPE_HOST` VMM handles, probing Host-VMM support during
  pre-validation and failing closed with HTTP 400 (`unsupported_feature`) before
  pausing admission or evicting prefix-cache checkpoints if any rank lacks CUDA
  Host-VMM support or on multi-host clusters or diffusion runtimes (and HTTP 400
  for `level=2`).
  Re-sleeping at level 1 with a different `backing` while already sleeping at
  level 1 returns HTTP 409 Conflict; re-sleeping with the matching `backing`
  remains idempotent.
  Pauses HTTP admission, waits up to `timeout_seconds` for
  in-flight requests and any attached Selene offload transfers to drain
  (returning HTTP 409 Conflict and resuming admission on drain timeout or
  pinned-checkpoint conflict). Omitting `warm_index` allows up to 75% of the
  native sleep timeout for a best-effort flush of pending Selene publications
  without counting preserved checkpoints. With `warm_index` set to false, or
  without a host store, sleep discards publications not yet submitted to the
  host store and records a count of zero. With `warm_index` true and a Selene host
  store attached, sleep first submits pending prefix checkpoints to the host
  store, refuses new exports, and waits within the same timeout until no store
  transfer or export remains in flight (HTTP 409 Conflict on timeout);
  publications the host store keeps deferring once no transfer is in flight
  (for example, while the store is full) are discarded rather than awaited.
  It then counts only ready checkpoints the host store has confirmed storing.
  `--sleep-on-idle` and `flare orbit sleep` use the `warm_index`
  default. After the drain, sleep evicts
  GPU prefix-cache checkpoints, pauses persistent workers and
  `Execution.async_transfers` channels, synchronizes CUDA contexts across ranks,
  and unmaps unpinned CUDA VMM physical allocations while preserving fixed
  device virtual address reservations, captured `CUgraphExec` instances,
  mapped-host buffers (including RoCE RDMA memory regions and async-transfer
  control regions), pinned host pools, and RoCE device counters. Returns
  `{"is_sleeping": true, "level", "reclaimed_bytes", "kept_mapped_bytes", "host_backup_bytes", "evicted_checkpoints", "evicted_pages", "warm_preserved_checkpoints", "elapsed_ms"}`,
  where `warm_preserved_checkpoints` is the count reported by `GET /v1/sleep`
  as `warm_sleep_prefixes`.
  Level `1` backs up payload-backed fixed device slabs (excluding reloadable
  `Capacity::DEVICE_POOL` / async-transfer device pools) to host RAM for H2D
  restore on wake, preflighting available host RAM plus service headroom and
  returning HTTP 503 if host memory is insufficient or cannot be verified
  (rolling back if allocation fails); level `1` is rejected with HTTP 400
  (`unsupported_feature`) on unified-memory integrated GPUs
  (`CU_DEVICE_ATTRIBUTE_INTEGRATED != 0`) because host backups share the same
  physical DRAM. Use `level=2` there. Level `2` drops weight backing without
  host backups and reloads from local core files on wake. Transitioning from
  level `1` to level `2` while sleeping drops the host backup without waking;
  level `2` to level `1` returns HTTP 400. Cores using non-VMM device
  allocations (`cuMemAlloc_v2`) and cores declaring `Execution.async_transfers`
  without resolvable referenced `Execution.tuning_graphs` reject sleep with
  HTTP 400 (`unsupported_feature`). While sleeping, generation routes
  (including `GET /v1/responses` WebSocket `response.create` frames) return
  HTTP 503 (`server is sleeping`) unless `--wake-on-request` (`[server]
  wake_on_request`) is enabled; when enabled, concurrent arriving requests
  coalesce onto one serialized wake before admission without overriding an
  explicit `Server::pause_admission()`. Automatic idle sleep can be configured
  with `--sleep-on-idle` and `--sleep-on-idle-level` ([CLI design](cli-design.md)).
- `POST /v1/wake_up`: accepts optional `mode` (`"blocking"` default or
  `"progressive"` for single-host level-1 wakes; empty body or `{}` remains
  valid, unknown query or JSON fields return HTTP 400) and `upgrade_chunk_bytes`
  (positive byte granularity up to `isize::MAX` when `mode="progressive"`,
  default `16777216`, rounded up to `lcm(device_granularity, host_granularity)`
  when partitioning chunks, which determines `total_chunks`) in query parameters
  or JSON body. `mode="progressive"` is
  rejected with HTTP 400 when sleeping at level 2 and fails closed with HTTP 400
  (`unsupported_feature`) if any rank lacks CUDA Host-VMM support or on
  multi-host clusters or diffusion runtimes. With `mode="progressive"` on
  level-1 sleep, weights backed by Host-VMM (or upgraded from host RAM backups
  after host-memory headroom preflight) are mapped zero-copy across their
  retained fixed device virtual addresses so serving resumes immediately, while
  the worker incrementally promotes `max(64 MiB, aligned_chunk_bytes)` per rank
  (`DEFAULT_IDLE_PROMOTION_BUDGET_BYTES = 64 MiB`, always promoting at least one
  chunk per fence so larger aligned chunks make forward progress) per quiesced
  idle pause/sync fence back into local Device VRAM. Before pausing workers,
  each rank preflights `cuMemGetInfo_v2` free VRAM for its next chunk so obvious
  VRAM shortfalls skip worker teardown/respawn; each committed fence executes
  `pause_workers`, `cuCtxSynchronize`, and `resume_workers` across ranks,
  exposing `"progressive"` progress in the wake response and `GET /v1/sleep`
  until complete. On consecutive no-progress VRAM OOM failures, the worker
  applies capped exponential backoff (1s, 2s, 4s, 8s, 16s), logs a warning, and
  halts background promotion retries on the 6th consecutive no-progress failure
  (reporting `"progressive": {"active": false, ...}` with the remaining
  `host_chunks`/`host_bytes` on `GET /v1/sleep` while continuing to serve safely
  from remaining Host-VMM chunks). After freeing GPU memory, call
  `POST /v1/wake_up?mode=progressive` while awake to re-arm background promotion
  for the remaining Host-VMM chunks (resetting the consecutive OOM failure
  counter), or run a full `POST /v1/sleep` + `POST /v1/wake_up` cycle. Re-sleeping with `backing="host_vmm"` while promotion is still
  active reuses already-resident Host-VMM chunks on ranks with pending
  promotion (preserving their active chunk geometry) while any rank whose
  promotion already finished partitions freshly using `chunk_bytes`. Recreates VMM physical handles across the retained fixed
  virtual addresses (preserving multi-VA physical aliasing in shared KV/state
  pools and cross-GPU P2P access grants) and restores model state. On level `1`
  wake, Helios remaps fixed allocations and shared KV/state pools and restores
  weights and startup tuning outputs verbatim from host RAM backups without
  re-running early tuning graphs. On level `2` wake, Helios remaps and zeroes
  fixed allocations, reloads weights via direct I/O and reapplies relocations,
  replays any early-completed startup tuning graphs (reloading exclusive
  stateless cubins on demand and tearing them down immediately) **before**
  remapping shared KV/state pools so the startup cache budget fits without VRAM
  growth, then remaps and zeroes shared KV/state/`DEVICE_POOL` allocations and
  restores any remaining non-replayed tuning outputs. On both levels, Helios
  then zeroes async-transfer `device_completions`, resets paused
  `Execution.async_transfers` command rings, cancellation epochs,
  `active_inflight` gauges, and host completion tables while preserving startup
  geometry and cumulative lifetime telemetry counters, restarts async-transfer
  channels and replays retained referenced `Execution.tuning_graphs` (verifying
  terminal status `0` under an aggregate 540 s per-rank deadline; on multi-host
  clusters, rank zero coordinates per-graph `TUNE`/`TUNED` replay across all
  hosts with collective and async-transfer health polling after every host
  finishes VMM remap and channel startup) before restarting persistent workers,
  and resumes HTTP admission if sleep paused it (preserving any explicit
  `Server::pause_admission()`). If CUDA memory allocation fails with OOM during
  wake and rollback drains and unmaps newly staged ranges cleanly, backups stay
  intact so `POST /v1/wake_up` can be retried once VRAM is free; if rollback
  drain or unmap fails, the rank is poisoned (with staged mappings retained on
  an unconfirmed drain) and the server must be restarted. Returns
  `{"is_sleeping": false, "level": null, "restored_bytes", "warm_preserved_checkpoints", "elapsed_ms"}`,
  reporting and then clearing the prefix count recorded at sleep. Idempotent
  when already awake. Device KV chunks unmapped by a cache shrink stay
  unmapped across sleep and wake.
- `GET /v1/cache/capacity`: returns the live KV cache capacity
  `{"supported", "active_device_pages", "max_device_pages", "active_device_bytes", "max_device_bytes", "reclaimed_bytes", "page_bytes", "granule_pages"}`
  (HTTP 503 if the runtime is unavailable). Byte fields sum over all serving
  ranks (local ranks on a single host, or every rank across a multi-host
  cluster); `page_bytes` is the device KV bytes of one page across all ranks
  and planes; `granule_pages` is the widest device VMM chunk, in pages, that a
  resize maps or unmaps as a unit. `supported` is true when every rank's VMM
  controller agrees on the resizable page band and can unmap at least one
  common device KV chunk boundary across all ranks. It is false, with zero
  page and byte fields, on diffusion and stateless encode runtimes, integrated
  GPUs, clusters where any host lacks a compatible resizable chunk band, cores
  without such a chunk, and after a CUDA or peer-coordination failure poisons
  the VMM controller or executor.
- `POST /v1/cache/capacity`: shrinks or grows the device VRAM backing the KV
  page pool while generation continues, without pausing HTTP admission or
  recapturing CUDA graphs. Accepts exactly one of `target_kv_bytes` (absolute
  device KV bytes across all ranks), `delta_bytes` (signed change; negative
  shrinks, positive grows), or `target_device_pages` (absolute active device
  page count), plus optional `timeout_seconds` (`1..=3600`, default `30`), in
  query parameters or JSON body (a parameter given in both places must agree;
  zero or several targets return HTTP 400). Byte targets select the smallest
  common VMM chunk boundary across all ranks whose physical mapped KV bytes is
  at least the requested byte target, and page targets round up to the next VMM
  chunk boundary that is valid on every rank. Page `0`, which captured
  graphs use as the padded
  page-table target, the lowest chunk granule, device chunks that cannot be
  unmapped, and the device pages above them stay mapped
  ([scheduling runtime](scheduling-runtime-design.md#live-vmm-kv-cache-resizing)).
  A shrink withholds the pages to unmap (the hole) and any snapshot rows
  aliasing those pages from new allocations. While serving continues, the runtime
  migrates idle checkpoints out of the hole to lower device or host-VMM pages,
  evicts idle checkpoints that cannot move (including checkpoints whose
  snapshot rows alias the hole), and waits for active requests holding hole
  pages to release them. Once the hole is empty, it waits for submitted graph
  steps, KV migrations, and host-store transfers to finish, pauses persistent
  workers and async-transfer channels, and unmaps the hole's physical
  allocations on every rank (coordinating peer hosts over the tensor-parallel
  control channel on multi-host clusters). A grow maps, grants local peer
  access to, and zeroes new physical allocations on every rank before returning
  the pages to the pool.
  Returns
  `{"previous_device_pages", "active_device_pages", "max_device_pages", "active_device_bytes", "max_device_bytes", "reclaimed_bytes", "restored_bytes", "migrated_pages", "evicted_pages", "elapsed_ms"}`.
  A shrink that does not empty the hole within `timeout_seconds` returns HTTP
  409 Conflict and restores the previous pool; a shutdown during the drain
  returns HTTP 503. Resizing while asleep returns HTTP 409 Conflict.
  Diffusion and stateless encode runtimes, integrated GPUs, clusters where any
  host lacks a compatible resizable chunk band, and cores without a device KV
  chunk eligible for resizing return HTTP 400 (`unsupported_feature` or
  `invalid_request`), as do targets above the startup device KV capacity. A
  grow that runs out of device memory unmaps what it had mapped on every rank
  (rolling back already-grown peers when another peer or rank zero runs out of
  memory), keeps the previous pool, and returns HTTP 503 (`capacity_exhausted`);
  a failed rollback or any other CUDA or control-channel failure while
  unmapping or mapping poisons the VMM controller or cluster executor (with
  staged peer mappings retained on an unconfirmed drain) and returns HTTP 500.
  Resize requests serialize with sleep, wake, and other
  administration requests. As with `POST /v1/sleep`, a body read failure
  (HTTP 400), read timeout (HTTP 408), or oversized body (HTTP 413) returns
  `{"error": {"message": "...", "type": "invalid_request_error"}}` without
  `param` or `code`. Parameter validation and runtime errors from
  `/v1/cache/capacity` use the body
  `{"error": {"message", "type", "param": null, "code"}}`, where `type` is
  `invalid_request_error` for HTTP 4xx and `server_error` for HTTP 5xx, and
  `code` is `invalid_request` or `unsupported_feature` (HTTP 400), `conflict`
  (HTTP 409), `capacity_exhausted` or `server_unavailable` (HTTP 503), or
  `server_error` (HTTP 500).
- `POST /v1/cache/reset`: evicts all unpinned GPU prefix-cache checkpoints,
  notifies any attached host store, and returns
  `{"reset": true, "evicted_checkpoints", "evicted_pages", "evicted_snapshots", "remaining_checkpoints"}`.

## mDNS advertisement

Serving processes advertise one `_ai-gateway._tcp.local.` instance
([`draft-su-ai-gateway-discovery-00`](https://datatracker.ietf.org/doc/html/draft-su-ai-gateway-discovery-00/),
not IANA-registered): single-process `flare run` and multi-host rank 0 by
default, desktop client only when `[server] advertise = true`; peer ranks and
`ignition debug-serve` never advertise. Clients read `/v1/models` for model IDs.

| Bind address | Advertised addresses |
| --- | --- |
| Loopback (`127.0.0.1`, `::1`) | That loopback address strictly on the loopback interface (same-machine discovery only; never announced on LAN interfaces) |
| `0.0.0.0` | IPv4 addresses of up, non-loopback, non-point-to-point interfaces |
| `::` | Non-link-local (`fe80::/10` excluded) IPv6, plus IPv4 when dual-stack (Linux unless `bindv6only=1`; never Windows) |
| Specific address | That address on its owning interface |

Wildcard listeners exclude IPv6 link-local addresses and track interface
changes (`--no-advertise` or `[server] advertise = false` disables on
`flare run`). Instance name is `<hostname>:<port>` (host up to first dot, max
57 bytes; conflicts append ` (N)`, so key on TXT `id`). SRV targets
`flare-<id>.local.` on the bound port without publishing `<hostname>.local.`.

| TXT key | Value |
| --- | --- |
| `txtvers` / `path` / `tls` | `1` / `/` / `0` (plain HTTP) |
| `auth` | `1` when API key is configured, else `0` |
| `protocols` | Capability-derived route tokens: `chat-completions,responses,messages,completions,count-tokens,continuations-grpc` for text-output cores, `images-generations` for image-output cores, `videos` for video-output cores, `audio-speech` for streaming speech cores, `embeddings` for `EMBEDDING_F32` encoder cores, `rerank` for scalar `SCORE_F32` encoder cores, or combinations for multimodal output cores |
| `product` / `id` | `flare` / 16 lowercase hex digits (random 64-bit server-start ID, shared with request IDs like `chatcmpl-<id>-<n>`) |

Per-protocol DNS-SD subtypes (`_responses._sub._ai-gateway._tcp`) are not
published. Registers after listener and runtime readiness and sends mDNS
goodbye on stop/failure (killed processes leave SRV/address cached up to 120 s
and PTR/TXT up to 75 min). Startup failures (UDP 5353, no multicast interface,
hostname error) log `Could not advertise over mDNS: REASON` once without
delaying serving. mDNS does not cross routers or Docker bridge networks.

### Orbit agent advertisement (`_flare-agent._tcp.local.`)

A resident Orbit agent (`flare agent`) advertises `_flare-agent._tcp.local.` on
non-loopback listener addresses using the same interface-scoping rules above,
unless `--no-mdns` (or `flare agent install --no-mdns`) is specified. Unlike
`flare run`, whose default bind address is `127.0.0.1`, `flare agent` defaults
to `0.0.0.0:29900`, so agent advertisement is active by default on non-loopback
interfaces.

The instance name is `<hostname>:<port>`, the SRV target is
`flare-agent-<fp_prefix>.local.` (using up to 16 alphanumeric characters of the
node fingerprint, or the port if empty), and the TXT record carries these five
keys:

| Key | Value |
| --- | --- |
| `v` | Agent wire protocol version (currently `7`) |
| `fp` | Node public-key fingerprint (64 lowercase hex characters) |
| `paired` | `1` when an authorized controller set is present, otherwise `0` |
| `gpu` | First GPU product name read without creating a CUDA context, or empty |
| `rails` | RoCE endpoints as `name address/prefix` per IPv4 device, or `name -` otherwise |

The agent refreshes the live TXT record after `PAIR` and `CONTROLLERS` updates
and sends an mDNS goodbye when it exits cleanly. `flare orbit discover` browses
`_flare-agent._tcp.local.` (default 3 seconds) and filters discovered addresses
to attached local interface subnets (rejecting off-subnet, loopback,
unspecified, multicast, broadcast, unscoped `fe80::/10`, and IPv4
network/directed-broadcast addresses while preserving `/31` and `/32`,
preferring IPv4 deterministically). `flare orbit pair` and `flare agent pair`
resolve bare advertised names against discovered fingerprints and require
interactive terminal confirmation or `--accept-mdns` when pairing an uncoded
bare name over mDNS, failing closed in non-interactive mode.

## Conversation and tool semantics

`helios/src/server/inference.rs` holds neutral conversation parts,
`server/request.rs` lowers directly into the prepared template/native encoder,
and `server/output.rs` accumulates neutral output events for JSON and SSE.

- **System instructions & control-token re-encoding.** Developer messages merge
  with system instructions into one leading system message preserving role
  labels and order; if a one-time template probe shows inline system messages
  are unsupported, noninitial system messages convert to user messages wrapped
  in `<system>...</system>`. Request text, instructions, schemas, and arguments
  spelling control tokens (special tokens, template/default markers,
  reasoning/tool/image syntax markers) tokenize as ordinary characters so only
  template-emitted controls keep control IDs (non-control added tokens such as
  GLM `/nothink` or FIM stay lexical). Exception: RADIO image layout (Nemotron
  C-RADIO) lets text `<image>` place attached images when spelled plus template
  placeholders match total attached images. Re-encoding increases token counts,
  changes prefix keys, and prevents Jinja continuation prefills from entering
  reasoning/tool mode via raw `<think>` or DSML text; native DeepSeek/Inkling
  encoders likewise treat request text as ordinary text.
- **Tool IDs, DSML, tagged parsers, and missing-closer recovery.** Missing tool
  IDs synthesize a 37-char `call_<32 lowercase hex>` hashed from request ID,
  choice index, and call index (within OpenAI's 40-char limit and
  `[a-zA-Z0-9_-]+`, distinct across calls/choices/requests/restarts/hosts).
  General tool arguments cap at `8 MiB`. DeepSeek DSML (`deepseek-recipe` state
  machine) streams function arguments once the name completes, buffers custom
  calls until complete, buffers `string="false"` privately and falls back to
  JSON string on parse failure or >126-level nesting, discards parameter tags
  closing before `string`, caps UTF-8 name+arguments at `1 MiB` (enforced on
  the crossing append without retracting streamed fragments), discards text
  after the closing calls block, and switches to verbatim structured answers
  once answer content starts. Tagged parsers emit only complete envelopes;
  truncated announced calls omit from buffered bodies (except natural EOS) and
  report `incomplete` on Responses (empty input for custom calls), failing
  required/named `tool_choice` with HTTP 500 or terminal SSE error. At natural
  completion only, non-strict calls omitting their wrapper closer recover when
  arguments are self-delimited with no trailing non-whitespace: GLM (≥1 closed
  `<arg_key>...</arg_key><arg_value>...</arg_value>` without `</tool_call>`),
  function-tag (≥1 closed `<parameter=...>...</parameter>` without `</function>`
  or closed by `</tool_call>`), Gemma 4 (balanced `{...}` without `<tool_call|>`),
  MiniMax XML (≥1 closed parameter without `</invoke>` or closed by
  `</tool_call>`), and `TAGGED_JSON` (complete JSON object, `arguments`
  object/JSON-object string/null/omitted `{}`). Bare headers, undecided openers,
  unclosed args, strict calls, and limit/stop-truncated calls never recover.
  Literal outer closers inside non-JSON values stay argument text under the
  `1 MiB` bound. Qwen strips one leading/trailing wrapping newline from
  parameter values; MiMo keeps values verbatim. `XML_FUNCTION_ELEMENTS` parses
  `<function name="..."><param name="...">...</param></function>` calls, keeps
  `<![CDATA[...]]>` parameter bodies verbatim, unescapes XML named and numeric
  character entities (`&lt;`, `&gt;`, `&amp;`, `&quot;`, `&apos;`, `&#...;`,
  `&#x...;`) in non-CDATA string parameters, rejects duplicate `<param>` names,
  and never recovers unclosed `</function>` calls at EOS. `HY_ARGUMENT_TAGS`
  parses wrapped `<tool_calls:opensource><tool_call:opensource>NAME<arg_key:opensource>K</arg_key:opensource><arg_value:opensource>V</arg_value:opensource></tool_call:opensource></tool_calls:opensource>`
  and bare `<tool_call:opensource>...</tool_call:opensource>` calls using the
  same schema-aware container and scalar argument coercion as `GLM_ARGUMENT_TAGS`,
  rejecting duplicate or empty keys and requiring `<tool_call:opensource>` for
  unclosed non-strict EOS recovery. XTML retains the
  original text
  of a typed argument (`number`, `boolean`, `object`, `array`, or `null`) that
  is not valid JSON as a string, while rejecting unknown `type` attributes,
  valid JSON values mismatching their declared `type`, duplicate keys, and
  invalid JSON in a whole argument document (including XTML `<|open|>json`).
  In an XTML response channel, any genuine control-token sequence other than
  `<|close|>response<|sep|>` (and a dropped stray `<|close|>think<|sep|>`)
  fails output parsing without emitting control bytes, natural EOS rejects
  trailing incomplete control sequences, and output limits or user stops
  discard partial trailing control prefixes; literal marker text without
  control tokens stays ordinary content.
- **Delimiters & termination.** Single-token reasoning delimiters (`<think>`,
  `</think>`, `</mm:think>`, `<channel|>`, contract tokens) toggle only on that
  token ID (never ordinary text pieces, including under grammars); multi-token
  delimiters (`<|channel>thought`, DeepSeek) match as text. Qwen `<tool_call>`,
  `HY_ARGUMENT_TAGS` `<tool_calls:opensource>`, and `XML_FUNCTION_ELEMENTS`
  `<function` (when listed in `reasoning.terminal_markers`) implicitly end
  reasoning; Qwen `<tool_call>`/`<function=`, GLM `<tool_call>`,
  `HY_ARGUMENT_TAGS` `<tool_calls:opensource>`/`<tool_call:opensource>`, and
  `XML_FUNCTION_ELEMENTS` `<function` open a call only with a valid header +
  parameter/closer (Gemma 4
  `<|tool_call>`, MiniMax, and `TAGGED_JSON` always open; missing `</parameter>`
  closes at the next parameter/function boundary). Output limits report `length`
  (Chat/Completions), `max_tokens` (Messages), or `incomplete`/`max_output_tokens`
  (Responses), overriding completed tool calls; otherwise completed calls
  report `tool_calls`/`tool_use`, string stops report Messages `stop_sequence`,
  and other stops/EOS report `stop`/`end_turn`/`completed`. Stops/EOS on the
  final allowed token win over output limit; `ignore_eos` or page exhaustion
  reports the limit reason. When a string stop matches inside a protocol
  control token, the clipped control prefix and its logprob entry are omitted
  instead of emitted as ordinary text.
- **`tool_choice`, parallelism, and result ordering.** Supports `"auto"`
  (returns parseable undeclared tool calls), `"none"`, `"required"` (Anthropic
  `{"type":"any"}`), and named function/custom/namespace tools. Named selection
  shows only that tool, hides answer text (keeping reasoning and usage), fails
  on wrong-tool calls, and requires ≥1 completed call. `"required"` adds a
  system instruction on Jinja/TMLv0, and both required and named choices
  require a completed declared call (missing -> HTTP 500 or terminal SSE
  error). DeepSeek V4/V4.1 renders named choices like `"auto"`; `"required"`
  opens the DSML block only in non-thinking mode.
  DeepSeek V4/V4.1 DSML (when the prompt does not pre-open the DSML block),
  Qwen/ChatML, GLM, `HY_ARGUMENT_TAGS`, `XML_FUNCTION_ELEMENTS`, TMLv0, ATEM, and
  `DELIMITED_ARGS_JSON` constrain required
  and named calls during generation even for non-strict tools. Non-strict
  arguments still stream without schema validation (ATEM enforces closed
  `<atem:parameter>` tags while leaving parameter values unconstrained). With
  DSML and `DELIMITED_ARGS_JSON`, optional reasoning and whitespace may precede
  a forced call, but prose and EOS cannot. In `"auto"` mode, prose may
  introduce a call without an answer constraint; with `DELIMITED_ARGS_JSON`,
  Lark-constrained prose may also precede a call (as well as tool-only and
  answer-only turns), while JSON answers (`json_object` or `json_schema`)
  remain terminal. A forced choice alone does not add a grammar for assistant
  continuations, custom token stops, `ignore_eos`, non-frame TMLv0 or ATEM
  starts (`OutputStart::Content` or `OutputStart::ToolBody`), pre-opened DSML
  blocks (`OutputStart::ToolBody`), Lark answers on DSML, Qwen/ChatML, GLM,
  `HY_ARGUMENT_TAGS`, and `XML_FUNCTION_ELEMENTS`,
  or DSML selected tool names outside the wire identifier set (quotes, angle
  brackets, `&`, `\`, `｜`, whitespace, control characters, or >256 bytes),
  which fall back to unconstrained generation with post-completion validation.
  Responses maps text custom tools via `{"input": string}` (with Lark/regex
  grammars enforced during generation on DSML, Qwen/ChatML, GLM,
  `HY_ARGUMENT_TAGS`, and `XML_FUNCTION_ELEMENTS`, regex
  enforced during generation on TMLv0 and `DELIMITED_ARGS_JSON`, and
  post-completion validation across all syntaxes), hoists `input` items with
  `type: "additional_tools"` into the request tool catalog before validation,
  flattens namespaces to unique `namespace__name` (400 on collision/duplicate;
  empty wrappers omitted), and resolves a bare emitted tool name to a declared
  namespaced tool when no exact `native_name()` matches and the bare match is
  unique (leaving exact matches preferred and ambiguous or unknown names
  unresolved). Empty `logit_bias: {}` and `logit_bias: null` are accepted as
  absent across protocols; nonempty `logit_bias` returns HTTP 400
  `unsupported_feature` and non-object values return HTTP 400
  `invalid_request_error`. `parallel_tool_calls: false` / `disable_parallel_tool_use:
  true` discards any second call (before name check) and cancels at submission
  boundaries, completing normally with the first call (reader-paced cancel;
  may increment `flare_requests_cancelled_total` and include opening tokens in
  token IDs/logprobs). Parallel tool results with unique IDs matching the
  preceding assistant message reorder to call order with their images.
  Named standalone results stay in place. An anonymous result without an ID,
  a missing call ID, a duplicate ID or an unknown ID preserves arrival order
  for the batch. Results never cross another assistant message.
- **Strict function tools (`strict: true`) and custom tool grammars.**
  `strict: true` is supported on Chat Completions, Responses function tools, and
  Anthropic Messages client tools across DSML, Qwen/ChatML, GLM,
  `HY_ARGUMENT_TAGS`, `XML_FUNCTION_ELEMENTS`, TMLv0, and
  `DELIMITED_ARGS_JSON` (rejected on Responses `type: "custom"` tools,
  `TAGGED_JSON` and other unsupported tool syntaxes, and with Lark answer
  grammars on DSML/Qwen/GLM/`HY_ARGUMENT_TAGS`/`XML_FUNCTION_ELEMENTS`). Active Responses
  `type: "custom"` tools with
  `format: {type: "grammar"}` compile into the same whole-generation tool
  grammar (Lark and regex on DSML/Qwen/GLM/`HY_ARGUMENT_TAGS`/`XML_FUNCTION_ELEMENTS`; regex on
  TMLv0 and
  `DELIMITED_ARGS_JSON`), while standalone Lark custom tools on
  TMLv0/`DELIMITED_ARGS_JSON` and custom tool grammars on other syntaxes remain
  post-validated after completion. All declared strict schemas
  validate at admission even when unselected: root/nested objects require
  `"type": "object"`, `"additionalProperties": false`, every property in
  `"required"`, no mixed `"string"` + non-string top-level types on
  function-tag/GLM/`HY_ARGUMENT_TAGS`/`XML_FUNCTION_ELEMENTS`, property names excluding `<`, `>`, whitespace (plus control
  chars, `"`, `'`, `&`, `\`, `｜` at top level), `enum`/`const` combinable only
  with a compatible `type`, and numeric `enum`/`const` strictly `< 2^53`
  (`±9,007,199,254,740,991`). **Exact decimal range bounds:**
  `minimum`/`maximum`/`exclusiveMinimum`/`exclusiveMaximum` validate against
  the exact decimal value in the HTTP request JSON before grammar compilation.
  Every admitted bound of either sign is enforced at its exact decimal value;
  any bound that binary64 conversion, integer exclusive-bound adjustment, or
  the grammar compiler cannot represent and enforce exactly (including
  unrepresentable `integer` endpoints at `>= 2^53`, fractional `number` bounds
  beyond binary64 formatting, bounds outside compiler range such as `2^60` on
  `number`, or sub-unit exclusive integer-boundary ranges like
  `exclusiveMinimum: 0` with `maximum: 0.5`) returns HTTP 400
  (`invalid_grammar`, or `invalid_request_error` on binary64 JSON overflow such
  as `1e400`). Admitted bounded `number` schemas retain `llguidance` decimal
  spelling rules (no scientific notation; fixed-prefix fractional spellings
  like `0.20` for `maximum: 0.25`). Under active strict tools, TMLv0 and
  `DELIMITED_ARGS_JSON` recognize declared tool names only.
  Reserved delimiters in top-level raw string parameters are rejected in
  `const`/`enum` and excluded by generation grammars, including
  generation-compiled custom tool regex and Lark terminals (`%import` aliases
  and `%ignore` spans included):

| Tool syntax | Reserved delimiters in top-level raw string parameters |
| --- | --- |
| DeepSeek DSML | `｜DSML｜` control token (schema literals and custom tool regex/Lark terminals also exclude literal `｜DSML｜` text) |
| Qwen function tags | `</parameter>`, `<parameter=`, `</function>`, `</tool_call>` |
| GLM argument tags | `</arg_value>`, `</tool_call>` |
| `HY_ARGUMENT_TAGS` | `</arg_value:opensource>`, `</tool_call:opensource>`, `</tool_calls:opensource>` |
| `XML_FUNCTION_ELEMENTS` | `<` and `&` in unescaped plain `<param>` bodies; `]]>` in `<![CDATA[...]]>` `<param>` bodies (`const`/`enum` literals containing `<` or `&` without `]]>` emit `<![CDATA[...]]>`, literals containing `]]>` without `<` or `&` emit plain `<param>`, and literals containing both `]]>` and `<` or `&` emit `&amp;`/`&lt;`-escaped plain `<param>` bodies; open regex/free string schemas admit unescaped plain bodies without `<`/`&` and CDATA bodies without `]]>`, while custom tool grammars exclude `]]>` in their CDATA branch and `<`/`&` in their plain branch) |

  Standalone admission pre-validation compiles raw custom tool grammars
  directly (`compile_text`) for all syntaxes. On DSML, Qwen/ChatML, GLM,
  `HY_ARGUMENT_TAGS`, and `XML_FUNCTION_ELEMENTS`,
  generation-compiled custom tool Lark grammars are additionally rewritten so
  the right frontier of `start` consumes the closing parameter delimiter;
  syntaxes that only post-validate custom tool grammars keep full `llguidance`
  Lark compilation. Constructs outside that rewrite subset—`@subgrammar`
  references, `<special_token>` references, rule attributes (`[stop=...]`,
  `[suffix=...]`, `[max_tokens=...]`, `[capture]`),
  `%json`/`%llguidance`/`%override`/`%regex`/`%lark`/`%if` directives,
  non-identifier `%declare` arguments, parametric rules or templates, nesting
  deeper than 64 levels, rewritten grammars exceeding the 256 KiB composed
  grammar budget, or grammars exceeding overlap analysis limits—return HTTP
  400 (`invalid_grammar`).

  Strict calls buffer until validated (no partial SSE; limit/stop omits
  incomplete calls, EOS inside errors). Active strict tools, generation-constrained
  tool choices, compiled custom tool grammars and structured output constraints
  attach a whole-generation grammar enforced across both
  reasoning and answer spans: cores declaring `Execution.grammar_delivery`
  evaluate conditional bitmasks asynchronously mid-graph at full speculative
  widths with up to 2 steps in flight on participating graphs, while cores
  without `Execution.grammar_delivery` enforce device grammars synchronously at
  MTP width 1 with 1 step in flight across both reasoning and answer spans for
  any batch containing the request (re-export with `Execution.grammar_delivery`
  to recover speculative decode width inside reasoning and answer spans)
  ([execution manifest](../helios/manifest.md)).
  Unconstrained TMLv0 chat requests (without a request grammar or raw prompt)
  attach an always-on O(1) lazy frame guard (`TmlFrameGuard`) with zero
  common-path device masking; on a frame violation, Helios rolls back and either
  injects the unique legal control token (without logprobs) or parks for a
  single width-1 masked step (`one_shot_mask`), terminating cleanly via
  `Termination::ProtocolStop` on empty-frame spin or intervention-cap overflow.
- **Multi-window vision, video, chat audio inputs, & Anthropic specifics.**
  Accepts base64 PNG, JPEG, static WebP, and non-animated GIF (no remote
  fetch/animation). On text-outputting chat cores using a Jinja text chat
  template and declaring `ModelContract.audio_input`, a non-empty
  `FrontendContract.transcription.prompt_template`, an `AUDIO_ENCODE` graph,
  and a `Prefill` `AudioFeatureSlot` binding, user messages on
  `/v1/chat/completions`, `/v1/responses` (HTTP and `GET /v1/responses`
  WebSocket), `/v1/messages`, `/v1/messages/count_tokens`, `/tokenize` (which
  decodes `messages` through the Chat schema and accepts `input_audio` and
  `audio_url` parts), and gRPC `ContinuationService` (`MessagePart.audio_url`)
  also accept up to one base64 WAV clip per conversation (nested
  `{"type": "input_audio", "input_audio": {"data": "<base64>", "format": "wav"}}`,
  flat `{"type": "input_audio", "data": "<base64>", "format": "wav"}`,
  `audio_url` with `data:audio/wav;base64,...`, `audio/x-wav`, `audio/wave`, or
  `audio/vnd.wave`, or on `/v1/messages` and `/v1/messages/count_tokens` native
  Anthropic `{"type": "audio", "source": {"type": "base64", "media_type": "audio/wav" | "audio/x-wav" | "audio/wave" | "audio/vnd.wave", "data": "<base64>"}}`,
  up to 64 MiB decoded WAV subject to `server.max_body_bytes`, resampled to
  `audio_input` geometry within `16..=audio_input.max_samples`), expanding the
  chat template's audio placeholder into the core's audio soft-token span and
  encoding the waveform through `AUDIO_ENCODE` alongside images (isolated in
  prefix-cache hashing by resampled PCM SHA-256 under `flare-speech-v1:` and
  excluded from disaggregated prefill handoff; non-WAV formats, non-base64
  sources, non-user/tool-result audio parts, multiple clips across a
  conversation, and unsupported cores fail closed with HTTP 400 or gRPC
  `FAILED_PRECONDITION` / `INVALID_ARGUMENT`). Multi-turn `RenderedPrefix`
  chaining (`previous_response_id` over HTTP and WebSocket, `ChatPrefixCache`,
  and `ContinuationService`) stores post-splice token offsets, the decoded
  audio payload, and the derived `flare-speech-v1:` cache salt so follow-up
  turns skip WAV decoding and re-splicing on unchanged prefixes; full-span KV
  prefix hits covering the audio soft-token span skip `AudioFeatureSlot`
  allocation and `AUDIO_ENCODE`, while prefix-cache misses re-encode the
  retained waveform cleanly. On
  vision cores declaring `image_tokens.video_feature_token` and video
  preprocessing settings whose host passes hardware NVDEC H.264 probing at
  startup, `video_url` content parts also accept base64 MP4
  (`data:video/mp4;base64,...`, H.264, no remote fetch) and advertise `"video"`
  in `input_modalities`; when NVDEC is unavailable, servers fail closed by
  omitting `"video"` from `input_modalities` and rejecting `video_url` requests
  with HTTP 400 `unsupported_feature` (or HTTP 503 `server_unavailable` if an
  unconfirmed NVDEC stream drain disables the decoder). Admission demuxes MP4
  container metadata without invoking GPU decode and splits each clip into
  per-chunk conditioned vision inputs packed through existing `VISION` graphs
  alongside images; frames are decoded lazily on demand through a bounded
  sliding window during vision preparation, so full-span prefix hits and
  over-budget rejections perform zero NVDEC decode. Images and video chunks
  encode sequentially into bounded feature windows reused across chunked
  prefill via private snapshot/restore (not counted as cached tokens).
  Admission costs all images and video clips before rejecting (never
  downscaling for history); framing tokens count in `prompt_tokens` not
  `multimodal_tokens.image`. Full-span prefix hits skip vision graphs; partial
  hits recompute; host cache skips decode/preprocess without persistent GPU
  embeddings. On Messages: `context_management` accepts `clear_thinking_20251015`
  with `keep: "all"` only; `cache_control` on the first four user-message
  `text`/`image`/`audio`/`input_audio`/`audio_url`/`tool_result` blocks marks
  advisory checkpoint candidates without overriding anchor priority
  ([exact endpoint capture](gpu-prefix-cache.md#exact-endpoint-capture));
  thinking blocks carry a `flare-thinking-v1:` local round-trip check (readable
  thinking from other providers replays normally); deferred tool loading honors
  `defer_loading: true` on client tool declarations (requiring at least one
  non-deferred tool), omits deferred schemas from the initial prompt until
  referenced by `{"type": "tool_reference", "tool_name": "..."}` inside a
  `tool_result` or `{"type": "tool_addition", "tool": {"type": "tool_reference",
  "name": "..."}}` inside a `messages[]` `system` message (or explicitly
  selected by a named `tool_choice`), renders activated schemas at the point of reference in the
  active prompt encoder's format (native mid-conversation system tool blocks on
  DeepSeek V4.1 and TMLv0, inline system or `<system>`/`<system-reminder>`
  blocks on Jinja and DeepSeek V4), and activates their output parsing and
  strict-schema grammars only once loaded. Non-custom hosted tool declarations
  remain rejected with HTTP 400 (`unsupported_feature`).

## Responses storage, chaining, and WebSocket mode

`store` defaults to `false` (explicit `null` normalizes to `false`);
`conversation`, background requests, and automatic truncation are rejected.
Responses receive 128-bit cryptographically random identifiers in the format
`resp-<32 lowercase hex digits>`. Setting `store: true` on HTTP `POST /v1/responses` (buffered JSON, streaming
SSE, or `generate: false` warmup) or WebSocket `response.create` retains the
completed or incomplete response in a bounded, process-local in-memory LRU and
idle-TTL store (`1,024` entries, `256 MiB` estimated total bytes, `3,600 s`
idle TTL, refreshed on lookup; `helios/src/server/responses.rs`). Entries are
dropped on process restart, eviction, or expiration, and responses whose
estimated size exceeds `256 MiB` are not retained. Failed and cancelled
requests are never stored.

Stored entries hold canonical conversation items (excluding per-request
top-level `instructions`), a verified rendered-prompt prefix handle, and the
serialized `response` object. `POST /v1/responses` and WebSocket
`response.create` resolve `previous_response_id` (checking the WebSocket
connection-local entry first when on a socket, then the server-wide store),
splice only the delta `input` items, and reuse verified rendered token prefixes
without re-tokenizing unchanged prior turns. Multiple responses may chain from
the same `previous_response_id` to branch a conversation. A request with
`store: false` may chain from a stored response without retaining its own
output. Unresolved, expired, evicted, or deleted IDs fail with HTTP 400
(`status: 400` WebSocket error event), `code: "previous_response_not_found"`,
and `param: "previous_response_id"`.

`GET /v1/responses/{id}` returns the stored `response` object (omitting the
transient `timings` extension) or HTTP 404 `not_found_error`.
`DELETE /v1/responses/{id}` removes the entry and returns
`{"id": "...", "object": "response.deleted", "deleted": true}` (or HTTP 404
`not_found_error`). Both routes require the configured serving API key and
bypass generation admission slots.

`GET /v1/responses` accepts WebSocket upgrades (enforcing browser origin
validation unconditionally and API key authentication when configured, bounded
by `max_body_bytes` per frame/message). Concurrent WebSocket connections are
capped at `(max_connections / 2).clamp(16, 256)` (`429` `rate_limit_error` when
full), idle sockets send a WebSocket `Ping` after `60 s` (bounded by `30 s` to
send and `30 s` to receive a `Pong` or client frame before closing), ordinary
outbound writes rely on the listener's lazy `60 s` write timeout
(`TrackedStream`), post-terminal delivery drain waits up to `30 s` before
closing a stalled socket, and `Close` frame writes and flushes use a `1 s`
bound (`helios/src/server/websocket.rs`).
Clients send `{"type": "response.create",
...}` JSON text frames sequentially and receive the standard `Protocol::Responses`
JSON event stream (`response.created` through `response.completed`,
`response.incomplete`, `response.failed`, or `response.cancelled`). Setting
`stream: false` in a WebSocket `response.create` frame is rejected (`status: 400`).
Each `response.create` turn acquires an HTTP generation admission slot only while
running (idle sockets hold no generation slots). Sending a second
`response.create` while a response is already running emits a `status: 400`
WebSocket error event while leaving the active turn and socket open. For
`store: false` turns, each WebSocket connection retains at most one
connection-local response entry (capped at `64 MiB` per socket and `256 MiB`
combined across all active WebSocket connections, dropped on disconnect, and
never visible to other sockets or HTTP). The connection-local entry updates only
after the terminal `response.completed` or `response.incomplete` event is sent.
If a `store: false` entry exceeds `64 MiB` or the `256 MiB` global WebSocket
cache budget, the connection-local entry is cleared so a subsequent chained turn
returns `previous_response_not_found`.
Completing a `store: true` turn also clears the connection-local entry; those
entries live exclusively in the server-wide store so deletion, expiration, and
eviction invalidate chaining on the originating socket as well. Setting
`generate: false` validates and tokenizes the request (updating retained state)
without submitting GPU decode, completing with `output: []`. Sending `{"type": "response.cancel"}` while a
turn is active cancels the active generation immediately, drains native work
without modifying retained state, and emits `{"type": "response.cancelled",
"sequence_number": N, "response": {"id": "...", "object": "response",
"status": "cancelled"}}`; sending `response.cancel` when no response is active
emits a `status: 400` WebSocket error event. Closing the socket cancels active
generation immediately and drops connection-local state. Pre-generation
WebSocket rejections emit `{"type": "error", "status": <HTTP status>,
"error": {...}}`.

Output items keep stable IDs across SSE and WebSocket events
(`response.completed`, `response.incomplete`/`max_output_tokens`,
`response.failed`, and WebSocket `response.cancelled`; no `[DONE]`). Responses
echo `store`, `previous_response_id`, `tools`, and `text.format` (default
`{"type":"text"}`); `function_call_output` / `custom_tool_call_output` honor
optional boolean `is_error`. A standalone `function_call_output` can omit
`call_id` when it supplies a nonblank `name`. It remains a tool result without
a matching call. A nonblank `namespace` qualifies the standalone name as
`namespace__name`. Blank namespaces are rejected. An explicit `call_id`
must be a string and pairs the result by ID regardless of `name`.
Native DeepSeek renders the result content without a separate name field.
For mixed standalone and paired results on Kimi K3 and K3.1, update the
chat template in previously exported Cores to preserve paired tool names.
Readable reasoning emits as `reasoning_text` with
empty summary; opaque encrypted-only reasoning histories are rejected. Plaintext
`agent_message` input items decode as user turns; `agent_message` items carrying
`encrypted_content` are rejected.

### Remote compaction (`compaction_trigger` and `compaction`)

`POST /v1/responses` (buffered JSON and SSE) and WebSocket `response.create`
support Codex Remote Compaction V2 through a single terminal
`{"type": "compaction_trigger"}` input item. Duplicate or non-terminal
triggers, `generate: false`, `continue_final_message`, and non-`true`
`add_generation_prompt` values (including template defaults that disable a new
assistant generation turn) are rejected with HTTP 400 (`status: 400`
WebSocket error event).

On a compaction pass, Helios preserves `instructions`, `tools`,
`parallel_tool_calls`, `reasoning`, `text.format`, `cache_salt`,
`core_parameters`, and verified `RenderedPrefix` handles while appending a
server-owned summarization user turn so GPU and Selene prefix caches hit the
preceding history (`usage.input_tokens_details.cached_tokens`). Declared tool
schemas and `text.format` schemas still validate at admission, while summary
generation runs unconstrained by task output schemas or forced tool choices. A
completed compaction response emits exactly one
`{"id": "cmp_<hex>", "type": "compaction", "encrypted_content": "flare-compaction-v1:..."}`
output item (and no normal assistant message, reasoning, or tool-call output
items) over the standard `response.output_item.added`,
`response.output_item.done`, and `response.completed` (or `response.incomplete`
on `max_output_tokens`) lifecycle. Completing without summary text fails the
response.

`encrypted_content` carries a versioned (`flare-compaction-v1:`) JSON envelope
authenticated with a process-local HMAC-SHA256 key. Replayed
`{"type": "compaction", "encrypted_content": "..."}` input items verify and
decode into model-visible context across stateless (`store: false`) requests;
foreign opaque payloads and unknown envelope versions fail closed with HTTP 400
(`unsupported_feature`), and malformed, tampered, or cross-process local
envelopes fail closed with HTTP 400 (`invalid_request_error`). For `store: true`
entries and WebSocket connection-local state, a compaction turn that produces a
summary replaces the retained conversation with the compacted summary context
and clears the pre-compaction `RenderedPrefix` so subsequent
`previous_response_id` continuations tokenize identically to stateless
`compaction` replay; an incomplete compaction turn that hits `max_output_tokens`
before emitting summary text retains the pre-compaction conversation (without
the ephemeral summarization turn) and clears `RenderedPrefix` so the returned
response ID remains addressable. Standalone `POST /v1/responses/compact` and
threshold-driven `context_management` compaction on `/v1/responses` are not
supported.

## Reasoning, sampling, and usage

- **Sampling & `core_parameters`.** Core defaults fill omitted fields; numeric
  sampling fields clamp to core-declared inclusive ranges (range-free fields
  stay fixed; `temperature > 0`; integer `top_k` with `-1`/`0` disabled; `seed`
  request-controlled; per-recipe defaults in
  [`local-inference-lab/hyperflare-recipes`](https://github.com/local-inference-lab/hyperflare-recipes)).
  `GET /v1/models` lists the loaded core's `flare.sampling_defaults` and
  `flare.sampling_ranges`. Clamping keeps the request at HTTP 200, and the
  response carries neither the effective values nor a clamp notice: a client
  that sends `temperature: 0` to a core fixed at `1.0` or declared as
  `[0.7, 1.0]` is served at `1.0` or `0.7` with no response signal. Operators
  observe clamps through the Prometheus exposition of `GET /metrics`:
  `flare_sampling_parameter_clamped_total{parameter="temperature"}` has one
  series per parameter (`temperature`, `top_p`, `top_k`, `min_p`,
  `repetition_penalty`, `presence_penalty`, `frequency_penalty`) and counts
  requests whose explicit finite value changed at the core's precision due to
  clamping, once per parameter per admitted generation request regardless
  of its choice count. Omitted or `null` fields, values inside the declared
  bound, requests that generate nothing (token counts, `generate: false`
  warmups, zero-limit completions), and requests rejected during validation
  or admission leave it unchanged.
  Optional top-level `core_parameters` maps declared FP32 names (`flare.core_parameters`)
  to finite FP32 values (400 on undeclared/non-numeric/boolean/non-finite/
  `> f32::MAX`/nonzero underflow to zero), clamps to declared `range`,
  canonicalizes `-0.0` to `+0.0`, and hashes name + FP32 bits in declaration
  order into the prefix root so distinct values never share checkpoints (cores
  without declared core parameters hash only domain tag and core identity;
  qualified on pre-exported SM120 cores via `tests/server/test_core_parameters.py`
  and on SM121 (GB10) across `ignition export`, `tests/server/test_core_parameters.py`,
  and live `flare run` serving with co-batched mixed-parameter `batch >= 2` waves
  and prefix-cache isolation; SM103 is not yet qualified). Starting `flare run` (or
  `flare orbit run`) with repeatable `--core-parameter NAME=VALUE` replaces the
  default applied when a request omits `NAME` (and reported by
  `flare.core_parameters[].default`); explicit per-request values still win and
  clamp to the declared `range`.
- **Prefix-cache write control (`Cache-Control`).** Generation endpoints that
  use the prefix-cache scheduler (`POST /v1/chat/completions`,
  `POST /v1/completions`, `POST /v1/messages`, `POST /v1/responses`,
  `GET /v1/responses` WebSocket upgrade, `POST /v1/audio/speech`,
  `POST /v1/audio/transcriptions`, `POST /v1/audio/translations`,
  `POST /v1/decisions`, and `POST /v1/systemone`; `POST /v1/messages/count_tokens`
  does not generate and ignores `Cache-Control`) honor the standard
  case-insensitive, argument-less RFC 9111 `Cache-Control: no-store` request
  directive (multiple header values combine; non-ASCII `obs-text` bytes and
  other directives including `no-cache` are ignored so reverse proxies or
  extension parameters do not reject requests or disable prefix-cache reads):
  - `no-store`: reads existing GPU VRAM prefixes, skips host/pool inbound
    restores (avoiding VRAM eviction and new checkpoint creation), skips
    interior and terminal GPU checkpoint publication, skips shared checkpoint
    anchor/boundary promotion and host-offload offers/re-offers, skips
    CPU chat-prefix cache insertion, and does not elect a fan-out leader. A
    `no-store` request arriving in the same batch behind an identical
    unrestricted request may still join as a fan-out follower while the leader
    captures its prompt-end checkpoint for shared reading.
- **Prefix-cache namespace isolation (`cache_salt`).** Optional top-level
  `cache_salt` accepts a UTF-8 string across Chat, Completions, Messages, and
  Responses requests (HTTP 400 on non-string; `null` and `""` normalize to
  absent). A non-empty value mixes a domain-separated tag and length-prefixed
  salt bytes into the prefix-cache root digest and intra-batch fan-out
  identity so requests with distinct salts never share GPU checkpoints,
  host-store lookups ([prefix-cache offload](prefix-cache-offload.md)), or
  fan-out prefill leaders, while unsalted, `null`, and empty-string requests
  retain the exact unsalted root digest.
- **Grammars & stops.** JSON Schema (`response_format`, `text.format`,
  `output_config.format`) and Lark `grammar` constrain final answers while
  permitting reasoning and tool calls (conversational JSON forwards
  `json_schema`, an OpenAI `response_format` JSON-schema mapping for object
  schemas, or `response_format = "json_object"` natively when a Jinja template
  renders it—or `response_format = "json_object"` on native DeepSeek
  encoders—and otherwise injects schema + JSON-only instruction into the system
  prompt). Schema nodes may be booleans or objects whose keys belong to the
  closed allowlist in `helios/src/grammar.rs` (`validate_schema_nodes`), with
  same-document `#` `$ref` only, `<= 262,144` bytes, depth `<= 64`, and
  `<= 8,192` nodes (HTTP 400 on violation). Accepted object keywords are:
  references and definitions (`$ref`, `$defs`, `definitions`), subschemas and
  composition (`anyOf`, `oneOf`, `allOf`, `properties`, `patternProperties`,
  `additionalProperties`, `items`, `prefixItems`, `additionalItems`), metadata
  annotations (`$anchor`, `$schema`, `$id`, `id`, `$comment`, `title`,
  `description`, `default`, `readOnly`, `writeOnly`, `examples`,
  `contentMediaType`, `contentEncoding`), and validation assertions (`const`,
  `enum`, `type`, `minItems`, `maxItems`, `required`, `minProperties`,
  `maxProperties`, `minLength`, `maxLength`, `pattern`, `format`, `minimum`,
  `maximum`, `exclusiveMinimum`, `exclusiveMaximum`, `multipleOf`); any other
  keyword (such as `deprecated`, `nullable`, or `uniqueItems`) is rejected with
  HTTP 400. Response schemas and strict tools accept the `Decimal` string
  patterns emitted by Pydantic 2.12 and 2.13. The `max_digits` variants have
  an integer alternative that can match an empty prefix. Under JSON Schema
  search semantics they exclude only empty strings and strings made entirely
  of `+`, `-` and `.`. Validate digit limits in the application. Other regex
  look-around remains unsupported.
  Active tools, thinking, and string stops (`stop`, `stop_sequences`)
  stay available under output constraints; assistant continuation, custom token
  stops (`stop_token_ids`, `stop_token_sequences`), and `ignore_eos` cannot be
  combined with output constraints.
  String stops (`stop`, `stop_sequences`): `<= 4` nonempty strings totaling
  `<= 4,096` UTF-8 bytes. Token stops (`stop_token_ids`, `stop_token_sequences`):
  explicit vocab IDs, `<= 16` nonempty sequences of `<= 64` tokens; matched
  tokens omit from presentation, pending prefixes buffer, and host stop cancels
  remaining scheduling and discards unpublished private candidate tokens without
  rewriting consumed history or freeing in-flight storage. String and token
  stops are mutually exclusive.
- **`thinking_token_budget` & reasoning effort.** Positive 32-bit integer on
  Chat, Responses, and Messages (defaultable via `[server] thinking_token_budget`;
  raw Completions rejects it). At the cap, if reasoning is open with remaining
  budget and grammar allows, Helios trims incomplete UTF-8 tail tokens from the
  re-prefilled continuation context and injects the single-token close
  delimiter (counted in usage, omitted from logprobs); on TMLv0 `ContentHeaders`
  with no active tools/grammar and remaining capacity, it also emits
  `<|message_model|><|content_text|>` after `<|end_message|>`. The cap also
  applies when output starts as content and the model opens reasoning itself;
  it is skipped only when there is no reasoning format or the prompt already
  closed reasoning in the open assistant turn. If the close delimiter is not a
  single token, a `thinking_token_budget` (request or server default) rejects
  the request instead of being ignored; Messages `thinking.budget_tokens` alone
  does not reject. On Messages,
  `thinking.budget_tokens` enforces the same hard cap on supported formats
  (must match `thinking_token_budget` if both present; `<= 5,000` -> low,
  `<= 20,000` -> high, `> 20,000` -> max unless `output_config.effort` wins).
  Named levels (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`) map
  per encoder: Qwen `low/medium/xhigh`, GLM/Kimi `low/high/max` (Kimi K3 ignores
  thinking-off, default `max`), TMLv0 `medium=0.7` on Chat vs `high=0.9` on
  Responses `medium`, DeepSeek V4/V4.1 `low/high/xhigh/max` (default thinking
  on, high; V4.1 also accepts integer `1..100` via `reasoning_effort` or
  `chat_template_kwargs` with `low=50`, `high/xhigh=75`, `max=100`; both reject
  `drop_thinking`, continuation, `add_generation_prompt=false`). Chat assistant
  messages accept prior reasoning via `reasoning_content`, `thinking`, or
  `reasoning` (in precedence order) and nested `reasoning.effort` when top-level
  `reasoning_effort` is absent/null. A core that declares a reasoning-effort
  vocabulary replaces the encoder-level defaults above: its `values` are the
  accepted names, its `default_value` is what a request that names no effort is
  served, an explicit `reasoning_effort` outside `values` fails admission, and
  abstract levels (`minimal` through `max`, and Messages `thinking.budget_tokens`)
  select the first name of their preference ladder that appears in `values`, so
  `max` takes the highest declared level. The continuation service's
  `GetCapabilities` RPC reports the vocabulary as `reasoning_efforts` and
  `default_reasoning_effort`; a core that declares none reports the levels its
  prompt encoder or prepared chat template implements, and both fields are empty
  when it implements no level. A turn names its own level through
  `StartTurn.reasoning_effort`. No OpenAI route carries the vocabulary.
- **Multiple chat choices (`n`).** `POST /v1/chat/completions` accepts positive
  integer `n` (`best_of`, when present, must equal `n`), returning `choices[0..n]`
  with advancing seed (`seed + choice_index`, wrapping on `u64` overflow),
  independent per-choice `parallel_tool_calls: false` stop enforcement, and
  independent per-choice streaming role-header chunks
  (`delta: {"role": "assistant", "content": ""}`).
  Prompt preparation runs once per prompt entry (cloning across `n` choices),
  and when the scheduler has snapshot capacity, intra-batch shared-prompt
  siblings wait for choice 0's prompt prefill and prompt-end checkpoint before
  restoring directly into generation (`prompt_logprobs` runs only on choice 0
  for Chat so siblings reuse its scored prompt checkpoint). `/v1/messages` and
  `/v1/responses` require `n == 1`.
- **Usage.** Counts native prompt and generated tokens including controls:
  Chat/Completions count each input prompt once (even when `n > 1`), report
  `prompt_tokens_details.cached_tokens` from each prompt's first choice
  admission lookup (plus `multimodal_tokens.image`), and sum generated tokens
  across all choices. Chat adds `completion_tokens_details.reasoning_tokens`,
  Responses includes `input_tokens_details.cached_tokens` and
  `output_tokens_details.reasoning_tokens`, and Anthropic splits prompt across
  `cache_read_input_tokens` + `input_tokens` (`cache_creation_input_tokens: 0`;
  SSE `message_start` starts at 0 cache reads, `message_delta` reports finals;
  string stops set `stop_sequence`). Chat/Completions SSE
  `stream_options: {"include_usage": true, "continuous_usage_stats": true}`
  emits cumulative usage on every chunk plus the final usage chunk.
- **Request timings.** Successful single-prompt, single-choice text generations
  with both forward submission and first-token runtime measurements unconditionally
  include `timings` (a non-standard llama.cpp-compatible extension outside the
  OpenAI/Anthropic schemas) on the final HTTP, SSE, or `/v1/responses` WebSocket
  response (including `parallel_tool_calls: false` and
  `disable_parallel_tool_use: true` tool-limit stops; zero-token completions,
  multi-prompt or `n > 1` Chat/Completions requests, cancelled/failed responses,
  and runtime-unobserved responses omit `timings`). Chat and Completions streams
  carry it on the usage chunk if requested, otherwise on the finish chunk.
  Messages uses `message_delta`; Responses HTTP SSE and WebSocket use
  `response.completed` / `response.incomplete` beside `response`. `cache_n` counts
  reused prompt tokens and `prompt_n` counts the remaining uncached prompt tokens
  (gateways must not subtract `cache_n` from `prompt_n` again). `prompt_ms` spans
  the first forward graph submission (prefill/vision) to the first committed
  token. `predicted_n` counts generated tokens; `predicted_ms` spans the first to
  last committed token. The `_per_token_ms` and `_per_second` fields use uncached
  prompt tokens and generated-token intervals (`predicted_n - 1`) respectively
  and return zero for zero denominators. `draft_n` and `draft_n_accepted` appear
  only when speculative drafts were offered.

## Raw completions

`POST /v1/completions` accepts string, string array, token-ID array, or array
of token-ID arrays (empty text needs BOS; empty token arrays fail) without chat
templates or parsers. `n` generates choices indexed `prompt_index * n +
choice_index` with advancing seed (`seed + choice_index`, wrapping on `u64`
overflow; `best_of == n`; rejects `suffix`, `tools`, `tool_choice`,
`thinking_token_budget`), preparing each prompt entry once across its `n`
choices and sharing intra-batch prompt prefill across identical multi-token
prompts when the scheduler has snapshot capacity. `max_tokens: 0`
tokenizes/echoes without GPU submission unless prompt scoring is requested.

## Image generation and editing

- **`POST /v1/images/generations`.** Enabled on cores whose `CoreCapabilities`
  declare `image` output (`IMAGE_RGB_U8` or `IMAGE_RGBA_U8`). Accepts JSON
  requests with a nonempty `prompt`, optional `size` (`WxH` snapped to the
  nearest prepared resolution, or `"auto"` for the core default), `n`,
  `response_format` (`"b64_json"`; `"url"` returns HTTP 400
  `unsupported_feature`), `output_format` (`png`, `jpeg`, `webp`; PNG and WebP
  preserve RGBA alpha when the core emits `IMAGE_RGBA_U8`, while JPEG drops
  alpha), `output_compression` (`1..=100`), `stream` (progress/completion SSE),
  `partial_images` (`0..=3`, requires `stream: true` and a core advertising
  `flare.preview_images`, emitting `image_generation.partial_image` SSE frames
  carrying `type`, `index`, `partial_image_index`
  (`0..min(partial_images, num_inference_steps)`), `step`, `total_steps`,
  `b64_json`, `created_at`, `size` (the preview `WxH` dimensions), and
  `output_format`), `seed`,
  `num_inference_steps`, and core-declared `core_parameters` (plus top-level
  numeric aliases for any declared parameter name, such as `guidance_scale` and
  `true_cfg_scale`). Unsupported OpenAI Images fields (`quality`, `style`,
  `background`, `moderation`, `input_fidelity`) return HTTP 400
  `unsupported_feature`; `partial_images > 0` returns HTTP 400
  `unsupported_feature` on cores without `flare.preview_images` and HTTP 400
  `invalid_request` when `stream` is not `true` or the value is outside
  `0..=3`.
- **`POST /v1/images/edits`.** Enabled when `flare.image_editing` is `true`
  (structural vision support paired with a `DIFFUSION_ENCODE` graph binding
  `IMAGE_FEATURE_SLOT` populated by `VISION` graphs; cores binding direct
  `IMAGE_TENSOR` on `DIFFUSION_ENCODE` are rejected at runtime startup;
  otherwise returns HTTP 400 `unsupported_feature`). Accepts
  `multipart/form-data` (`image` / `image[]` parts plus form fields) or
  `application/json` (`image` or `images` as base64 / data URIs, or
  `{"image_url": "..."}` objects) with PNG, JPEG, static WebP, or non-animated
  GIF inputs. When `size` is omitted or `"auto"`, output dimensions snap to the
  prepared resolution nearest the first input image's dimensions. Input images
  exceeding prepared vision patch capacity or the remaining diffusion prompt
  token budget are bicubically downscaled while preserving aspect ratio.
  Supports `partial_images` (`0..=3`) under the same streaming and
  `flare.preview_images` rules as `/v1/images/generations`, emitting
  `image_edit.partial_image` SSE frames. Nonempty `mask` inputs and unsupported
  OpenAI Images fields (`quality`, `style`, `background`, `moderation`,
  `input_fidelity`) return HTTP 400 `unsupported_feature`.
- **Dynamic adapters (`GET /v1/adapters` and per-request `adapters`).**
  Text, encode, and diffusion servers (single-host and multi-host tensor
  parallel) attach an adapter controller scanning explicit `--adapter-dir`
  paths, configured `[paths].adapter_dirs`, and `<core_cache>/adapters` in
  priority order. `GET /v1/adapters` returns the compatible signed adapters
  (`id`, `adapter_name`, `core_id`, `base_model_identity`, `default_scale`,
  `phases`, `touched_bytes`, `weight_bytes`, `loaded`, `active`,
  `active_scale`) together with the active cohort (`active_cohort`).
  `POST /v1/chat/completions`, `POST /v1/completions`, `POST /v1/responses`,
  `POST /v1/messages`, `POST /v1/embeddings`, `POST /v1/rerank`,
  `POST /v1/images/generations`, `POST /v1/images/edits`, and `POST /v1/videos`
  (JSON array or multipart JSON-encoded `adapters` field) accept an optional
  `adapters` list of `{"id": "<id-or-name-or-core-id>", "scale": <finite float>}`
  objects (omitted `scale` uses the adapter's `default_scale`; an omitted or
  empty list selects the unpatched base core). Duplicate adapter IDs,
  non-finite scales, unknown adapters, or requests targeting a server without
  an attached adapter controller return HTTP 400. On text cores, non-base
  cohorts fold `AdapterCohort::digest()` into prefix-cache salt derivation
  under `flare.adapter.prefix.v1:` so GPU and Selene KV caches remain warm and
  isolated across cohorts. When a request requires a cohort different from the
  active cohort, the runtime quiesces in-flight work, coordinates multi-host
  peer ranks via the idle `APPLY_ADAPTER` RPC when tensor parallel spans hosts,
  pauses persistent workers and async-transfer channels during weight mutation,
  selectively restores only the union of dirtied base-weight virtual-address
  ranges from core storage when leaving a non-base cohort, and executes the
  target cohort's captured patch graphs while holding adapter VMM allocations
  transiently only for the switch.
- **Negative prompts.** User-supplied `negative_prompt` is intentionally
  unsupported on both `/v1/images/generations` and `/v1/images/edits`. Omitted,
  `null`, or empty-string (`""`) `negative_prompt` values are accepted; a
  nonempty `negative_prompt` returns HTTP 400 `unsupported_feature`.
  Guidance-distilled models run a single conditioning pass, and undistilled
  classifier-free guidance (CFG) cores synthesize their unconditional baseline
  internally inside `DIFFUSION_ENCODE` while exposing guidance strength through
  declared `core_parameters` such as `guidance_scale`.
- **Sleep and cache reset.** Both multimodal omni cores (`ServingRuntime::Text`)
  and pure-diffusion cores (`ServingRuntime::Diffusion`) support `POST /v1/sleep`,
  `POST /v1/wake_up`, `--sleep-on-idle`, `--sleep-on-idle-level`, and
  `--wake-on-request`, draining in-flight diffusion steps, image preprocessing,
  streaming image responses, and background video jobs before releasing VMM
  physical backing and waking transparently on arriving `/v1/images/generations`,
  `/v1/images/edits`, `/v1/videos`, and `/v1/audio/speech` requests.
  Pure-diffusion cores accept only the default `backing="host_ram"` sleep and
  `mode="blocking"` wake. They return HTTP 400 `unsupported_feature` for
  `backing="host_vmm"` or `mode="progressive"`. When no VMM sleep controller
  is attached, `POST /v1/sleep` returns HTTP 400 on both
  runtimes, `POST /v1/wake_up` returns HTTP 400 on `ServingRuntime::Diffusion`
  and is an idempotent HTTP 200 no-op (`restored_bytes: 0`) on
  `ServingRuntime::Text`, and `GET /v1/sleep` remains a status query.
  `POST /v1/cache/reset` is supported on multimodal omni cores and returns HTTP
  400 on pure-diffusion cores because they do not allocate a prefix KV cache.
- **Scheduler policy.** Configuring `--scheduler-policy throughput` selects
  both `PolicyConfig::throughput()` for autoregressive text and
  `DiffusionPolicyConfig::throughput()` for iterative diffusion.

## Video generation

Enabled on cores whose `CoreCapabilities` declare `video` output
(`VIDEO_NV12_U8`, optionally co-emitting `AUDIO_PCM_F32` on the same
`DIFFUSION_DECODE` graph). Video-capable cores advertise `"/v1/videos"` in
`model_info.supported_endpoints`, `"video_generation"` in Ollama
`capabilities`, and `flare.video_variants` (`size`, `width`, `height`,
`frames`, `fps`, `seconds`, `has_audio`, `default`), `flare.default_video_size`,
`flare.default_video_seconds`, and `flare.video_i2v` on `/v1/models`.

- **`POST /v1/videos`.** Creates an asynchronous video generation job with a
  128-bit cryptographically random identifier (`vid_<32 lowercase hex digits>`)
  and returns the initial `video` job object (`id`, `object: "video"`, `model`,
  `status: "queued"`, `progress: 0`, realized `size`, realized `seconds`,
  `created_at`). Accepts `application/json` or `multipart/form-data` with a
  nonempty `prompt`, optional `model`, `size` (`WxH` or `"auto"`), `seconds`
  (positive number or numeric string), `seed`, `num_inference_steps`,
  core-declared `core_parameters` (plus top-level numeric aliases), optional
  `adapters` (JSON array or multipart JSON-encoded `adapters` field), and
  optional `input_reference` for image-to-video conditioning (file upload in
  multipart, or base64 / data URI / `{"image_url": "..."}` in JSON; requires
  `flare.video_i2v == true`, otherwise returns HTTP 400 `unsupported_feature`).
  Requested `(size, seconds)` snap to the nearest prepared `(W, H, T, fps)`
  variant; for image-to-video requests with omitted or `"auto"` `size`,
  dimensions snap to the reference image's dimensions. Nonempty
  `negative_prompt` returns HTTP 400 `unsupported_feature`.
- **`GET /v1/videos` and `GET /v1/videos/{id}`.** Lists all retained jobs
  (newest first) or returns a single job's status (`queued`, `in_progress`,
  `completed`, `failed`), percentage `progress`, `completed_at`, and `error`.
- **`GET /v1/videos/{id}/content`.** Streams the completed fast-start MP4
  (`video/mp4`, H.264 High 4:2:0 BT.709 limited-range via hardware NVENC plus
  verbatim 16-bit FLAC when the core co-emits `AUDIO_PCM_F32`), supporting
  single HTTP byte-range requests (`Accept-Ranges: bytes`, `206 Partial
  Content`, and `416 Range Not Satisfiable`). Returns `409 Conflict` while the
  job is still queued or running.
- **`DELETE /v1/videos/{id}`.** Cancels an active job if still running and
  deletes its on-disk metadata and MP4 file, returning
  `{"id": "...", "object": "video.deleted", "deleted": true}`.
- **Filesystem index and retention.** Jobs and completed MP4 files are indexed
  on disk under `--video-dir` (`[paths].video_dir`, default
  `~/.cache/flare/videos`) as `<id>.json` and `<id>.mp4`. Direct Rust embedders
  calling `Server::start` with `ServerConfig.video_dir == None` receive a
  per-process temporary directory (`std::env::temp_dir()/flare-videos-<pid>-<run>`)
  instead of `~/.cache/flare/videos`. On startup, any
  persisted `queued` or `in_progress` job from a prior process is marked
  `failed` (`server_restarted`). Completed clips are bounded by a 4 GiB total
  size cap and a 24-hour TTL via LRU sweep.

## Audio speech

Enabled on cores whose `CoreCapabilities::serves_audio_speech()` is true:
either autoregressive cores declaring at least one streaming `AUDIO_PCM_F32`
output on a non-diffusion graph, or diffusion cores declaring a standalone
`AUDIO_PCM_F32` output on `DIFFUSION_DECODE` (without a co-emitted
`VIDEO_NV12_U8` track). Speech-capable cores advertise `"/v1/audio/speech"` and
`"/v1/audio/voices"` in `model_info.supported_endpoints`, `"audio_speech"` in
Ollama `capabilities`, and `"audio-speech"` in mDNS `protocols`.

- **`POST /v1/audio/speech`.** Synthesizes speech from nonempty `input` text.
  Supports `response_format` `"wav"` (default), `"pcm"` (signed 16-bit
  little-endian), and `"flac"` (RFC 9639 verbatim 16-bit FLAC); `"mp3"`,
  `"opus"`, and `"aac"` return HTTP 400 `unsupported_feature`. Responses carry
  `X-Audio-Sample-Rate` and `X-Audio-Channels` headers. Setting `stream: true`
  with `stream_format: "audio"` (default) streams chunked binary audio; setting
  `stream_format: "sse"` streams `speech.audio.delta` (base64 audio chunks)
  followed by `speech.audio.done` (with token usage) or `error`. On
  autoregressive cores, `language` values are validated against
  `FrontendContract.speech.languages` (rejected with HTTP 400 when unknown);
  voice conditioning uses reference audio via `AUDIO_ENCODE` and
  `AudioInputCapacity` (inline base64/data-URI `ref_audio` or registered
  `voice`, mutually exclusive; when a default reference voice is configured via
  `[paths].audio_default_voice` or uploaded under the name `"default"`, requests
  that omit `ref_audio` and `voice` or pass `"voice": "default"` use the
  uploaded `"default"` voice when present or `[paths].audio_default_voice`
  otherwise, whereas unconfigured voice-cloning cores require `ref_audio` or a
  registered `voice`);
  sampling parameters are clamped to core-declared ranges (`max_tokens: 0` is
  rejected); and prefix-cache keys isolate requests by `language_index` and a
  SHA-256 digest of the prepared `audio_reference` PCM. On standalone diffusion
  `AUDIO_PCM_F32` cores, requests run the core's `DIFFUSION_ENCODE` ->
  `DIFFUSION_DENOISE` (`default_steps`) -> `DIFFUSION_DECODE` schedule with
  optional `seed` (defaulting to OS entropy) and `core_parameters` (including
  `"speed"` when declared; conflicting top-level `speed` and
  `core_parameters.speed` or unknown/non-finite `core_parameters` return HTTP
  400), delivering the decoded buffer in one shot or as a single streamed/SSE
  payload; autoregressive-only parameters (`temperature`, `top_p`, `top_k`,
  `repetition_penalty`, `max_tokens`), `language`, `instructions`, `ref_audio`,
  `ref_text`, and `voice` return HTTP 400, and non-unit `speed` returns HTTP 400
  when the core declares no `"speed"` core parameter. On standalone diffusion
  audio cores without an autoregressive streaming audio output,
  `GET /v1/audio/voices` reports `voice_cloning: false`,
  `supports_instructions: false`, `supports_ref_text: false`, and empty
  `languages`/`default_language`, and `POST /v1/audio/voices` returns HTTP 400.
- **`GET /v1/audio/voices`, `POST /v1/audio/voices`, and
  `DELETE /v1/audio/voices/{id}`.** `GET` returns registered reference `voices`
  (stored under `--audio-voices-dir`), `default_voice` (`true` when an uploaded
  `"default"` voice or `[paths].audio_default_voice` is active), `languages`,
  `default_language`, `supports_instructions`, `supports_ref_text`, and
  `voice_cloning`. `POST`
  accepts `multipart/form-data` with required unique `name` and `audio` (or
  `audio_sample`) WAV, optional `ref_text` (when `audio_input.supports_ref_text`
  is true), and optional UTF-8 `type`/`consent` fields, rejecting unknown
  multipart fields and oversized bodies. Uploaded references are resampled to
  the core's `audio_input` geometry and stored under `--audio-voices-dir`
  (`[paths].audio_voices_dir`, default `~/.cache/flare/voices`) as `<id>.json`
  and `<id>.wav` (bounded by 256 voices and 1 GiB aggregate WAV bytes). `DELETE`
  accepts a voice ID or name, removes both files, and returns
  `{"id": "...", "object": "audio.voice.deleted", "deleted": true}` or HTTP 404.

## Audio transcription and translation

Enabled on single-clip text-outputting cores declaring `FrontendContract.transcription`
alongside `ModelContract.audio_input` and an `AUDIO_ENCODE` graph (mutually
exclusive with `AUDIO_PCM_F32` / `FrontendContract.speech` on the shared
`audio_input`; chat-capable cores with a non-empty `prompt_template` and a
`Prefill` `AudioFeatureSlot` binding also accept single-clip WAV `input_audio`
and `audio_url` parts on user turns across `/v1/chat/completions`,
`/v1/responses`, `/tokenize`, and gRPC `ContinuationService`, plus native
Anthropic `audio` blocks on `/v1/messages` and `/v1/messages/count_tokens`). Cores with non-empty `prompt_template` advertise
`"/v1/audio/transcriptions"` in `model_info.supported_endpoints`,
`"audio_transcription"` in Ollama `capabilities`, and `"audio-transcriptions"`
in mDNS `protocols`; cores with non-empty `translation_prompt_template`
similarly advertise `"/v1/audio/translations"`, `"audio_translation"`, and
`"audio-translations"`. Dedicated non-chat ASR cores (empty `assistant_marker`,
no tools, reasoning, or `prefix_boundary`) report
`model_info.mode = "audio_transcription"`, omit all chat, completions, and gRPC
continuation routes from discovery, skip grammar compilation, and reject
`/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/messages`, and
`ContinuationService` with `unsupported_feature`.

- **`POST /v1/audio/transcriptions` and `POST /v1/audio/translations`.** Accepts
  `multipart/form-data` with required WAV `file` (or `audio`), optional `model`,
  `language` (defaults to `default_language` when set, auto-detects when empty
  unless `LANGUAGE_INDEX` is bound with multiple languages), `prompt` (accepted
  when the compiled template consumes `prompt` for the active request context;
  ignored prompts return HTTP 400 `unsupported_feature`),
  `response_format` (`"json"` default, `"text"`, or `"verbose_json"` reporting
  `task`, `language`, `duration`, and `text`; `"srt"`, `"vtt"`,
  `"diarized_json"`, `timestamp_granularities[]`, and `chunking_strategy` return
  HTTP 400 `unsupported_feature`), `temperature` (resolved through the shared
  `sampling_defaults` and `sampling_ranges` clamping path; omitted inherits core
  defaults), and `stream` (`true` streams OpenAI SSE `transcript.text.delta` and
  `transcript.text.done` events and requires `response_format` `"json"` or
  omitted; generation is validated and enqueued before returning HTTP `200`).
  Multipart uploads enforce the shared `audio_input` `max_body_bytes` budget
  (HTTP `413` `request_too_large`) and a 60 s body-read deadline (HTTP `408`).
  Input WAVs are resampled to `audio_input` geometry and bounded strictly to
  `16..=audio_input.max_samples` (longer clips return HTTP `400`). Prompts are
  rendered by the core's sandboxed Jinja `prompt_template` or
  `translation_prompt_template`, keeping untrusted `prompt` text encoded as
  ordinary tokens so it cannot inject control tokens.

## Clients and tests

OpenAI SDK uses `base_url="http://127.0.0.1:8000/v1"`; Anthropic SDK uses
`base_url="http://127.0.0.1:8000"`. Client configs:
[Claude Code](clients/claude-code.json), [Codex](clients/codex.toml), and
[Codex catalog](clients/codex-models.json).

The Responses and Messages routes are qualified with Codex 0.162.1 and Claude
Code 2.1.296; other client versions are not qualified. Update this declaration
and rerun `tests/server/test_coding_clients.py` when qualifying other versions:

```sh
FLARE_API_TEST_URL=http://127.0.0.1:8000 .venv/bin/python -m pytest tests/server/test_protocols.py -q
FLARE_API_TEST_URL=http://127.0.0.1:8000 FLARE_RUN_CLIENT_TESTS=1 .venv/bin/python -m pytest tests/server/test_coding_clients.py -q
cargo test --manifest-path helios/Cargo.toml --features server,runtime-core --lib
```

Use `FLARE_API_TEST_KEY` for authenticated endpoints, and `FLARE_RUN_CUDA_TESTS=1`
with `FLARE_SCHEDULER_TEST_URL` for `tests/server/test_scheduler.py` (idle
service with 4 slots and 4,096-token prefill chunk).

## System One decisions

`POST /v1/systemone` implements the
[TypeSafe System One schema](https://api.typesafe.ai/openapi.json) for `noul`,
`choice` (1–128 criteria), and `score` (1–10 nonnull levels) across 1–64 named
questions over a string/object/array `state`, returning `model`, `answers`
(confidence via [Jev formulas](https://docs.typesafe.ai/confidence), first-option
tie break, singleton confidence 1; uncalibrated), and `usage: {input_tokens,
output_tokens}` (HTTP 422 `detail` on schema errors; 400 on malformed JSON or
unsupported cores). Decision scoring requires explicit-ID generation logprobs:
a core whose manifest declares `logprob_token_ids` (non-zero
`logprob_token_id_capacity`). Standard exported text cores include
`logprob_token_ids` by default. `--prompt-logprobs` is not required; it only
adds prompt-scoring graphs and buffers. Cores without `logprob_token_ids` return
HTTP 400.
Questions run sequentially after a shared state message (reusing prefix) with
thinking disabled where supported, an `Answer:` cue, and verified single-token
labels (`A`..`Z`, `AA`..`ZZ`, no leading space) read via one-token
`logprob_token_ids`. PNG/JPEG image assets require
`TypeSafe-Danger-Zone-Images: true`, a vision core, and
base64 or uncompressed `multipart/form-data` (`request` JSON part first,
uniquely named image parts each referenced once; `part` takes precedence over
`data_base64`; unused assets are rejected; compressed multipart returns
415). Box, audio/video, and custom question types are unsupported.

## Decisions

`POST /v1/decisions` adapts the shared System One scorer to the text-only vLLM
Decisions protocol (`model`, text `input` or user text/`input_text` messages,
nullable `safety_identifier` `<= 128` chars, 1–64 ordered `questions`:
`predicate`, `choice` with 2–128 distinct string/boolean values, `score` with
2–10 labeled levels; optional non-null `name`; 400 on unknown fields, images,
non-user roles, or multipart). Choice/Score `confidence` is the winning label's
full-vocabulary probability (uncalibrated). Usage sums logical prompt and
generated read tokens (`input_tokens_details.cached_tokens`,
`output_tokens_details.reasoning_tokens: 0`, `total_tokens`). Input/instruction
text spelling control tokens tokenizes as ordinary text, and every label is
verified against the rendered prompt suffix to encode as one additional
non-special token. Decision scoring requires the same explicit-ID generation
logprob capability as `POST /v1/systemone`: a core whose manifest declares
`logprob_token_ids` (non-zero `logprob_token_id_capacity`), which standard
exported text cores include by default. `--prompt-logprobs` is not required,
and cores without `logprob_token_ids` return HTTP 400.

## Transactional continuations (HTTP/2 gRPC)

Helios multiplexes `flare.continuations.v1.ContinuationService`
([helios/proto/continuations.proto](../helios/proto/continuations.proto)) onto
the serving listener port alongside HTTP/1.1 routes, using the same API key
authentication middleware (`Authorization: Bearer KEY` and/or `x-api-key: KEY`,
returning gRPC `UNAUTHENTICATED` on invalid or missing credentials) and
advertising `"continuations-grpc"` in mDNS discovery. User `ConversationMessage`
turns support `MessagePart.image_url` on vision cores and `MessagePart.audio_url`
(`data:audio/wav;base64,...`, field tag `6`) on chat-audio cores under the same
single-clip soft-token expansion and `flare-speech-v1:` prefix-cache isolation
invariants as HTTP routes.
See [transactional-continuations.md](transactional-continuations.md) for the
service contract, zero-decode `Append` anchoring, and `flare-code` client
behavior.

## Disaggregated prefill handoff (HTTP/2 gRPC)

Helios mounts `flare.prefill.v1.PrefillService`
([helios/proto/prefill.proto](../helios/proto/prefill.proto)) on the same
HTTP/2 `tonic` router and Bearer authentication middleware as
`ContinuationService`:

- `GetPrefillScope` returns `model_id`, 32-byte `model_identity`, 32-byte
  `offload_identity`, 16-byte `layout_fingerprint`, Selene attachment and
  readiness flags, 32-byte `selene_scope_id`, `compression` (`off`, `cpu`, or
  `gpu`), and `is_sleeping`. Read-only Selene scope metadata (`attached`,
  `ready`, hex `scope_id` or `null`, hex `offload_identity` or `null`, and
  `compression`) is also reported under `data[0].flare.selene` in
  `GET /v1/model/info`.
- `PrefillHandoff` accepts prepared token IDs, `PromptData`, conditioning
  events, optional encoded vision images, core parameters, derived `cache_salt`,
  `handoff_lease_ms`, and `ephemeral`; runs zero-decode `prefill_only`; pushes
  the prompt-end checkpoint to the shared Selene pool; and returns once Selene
  confirms `Stored` or `Present`.

Helios text-serving instances emit the following Prometheus series on
`GET /metrics`:

- `flare_handoff_prefill_total{outcome="ok|error",ephemeral="true|false"}`
- `flare_handoff_store_wait_seconds` (histogram)
- `flare_handoff_rpc_seconds` (histogram)
- `flare_handoff_restore_total{outcome="hit|gpu_resident|fallback|strict_failed"}`
- `flare_handoff_fallback_total{reason="rpc_failed|claim_failed|scope_mismatch|unsupported_media"}`

See [disaggregated-serving.md](disaggregated-serving.md) for topology,
configuration, and privacy invariants.
