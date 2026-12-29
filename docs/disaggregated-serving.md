# Disaggregated Prefill and Decode Serving

Disaggregated prefill and decode separates long-prompt prefill execution from
active token decode across separate `flare run` processes on a single Linux
host, using one centralized `flare selene` (`selene-manager`) process as the
shared DRAM prefix-transfer plane.

## Topology and process model

A disaggregated deployment consists of three OS process roles on the same host
sharing `/dev/shm`:

1. **Centralized Selene manager (`flare selene`):** One `flare selene` process
   provides the shared DRAM arena (`--memory`) and staging pool (`--staging`)
   over a local Unix domain socket (`--socket`).
2. **Prefill instances (`1..N` `flare run` processes):** Standard `flare run`
   processes attached to the shared Selene socket with
   `--lossless-kv-compression off` (the default) and `--no-advertise`. Each
   process runs all of its local tensor-parallel ranks (TP1, TP2, TP4, TP8) in
   one process via `ThreadedExecutor`.
3. **Decode instance (`1` `flare run` process):** The sole client-facing
   endpoint for HTTP, WebSocket, gRPC, and mDNS discovery, attached to the same
   Selene socket and configured with one or more `--prefill-server URL` flags.

```sh
# 1. Centralized Selene manager (DRAM arena + staging over /dev/shm)
flare selene --socket /run/selene/pool.sock --memory 16G --staging 2G --metrics 127.0.0.1:9108

# 2. Prefill instance (standard flare run, no special role flag)
CUDA_VISIBLE_DEVICES=0 flare run <CORE> --port 8001 \
  --prefix-cache-pool unix:/run/selene/pool.sock --no-advertise

# 3. Decode instance (client-facing endpoint)
CUDA_VISIBLE_DEVICES=1 flare run <CORE> --port 8000 \
  --prefix-cache-pool unix:/run/selene/pool.sock \
  --prefill-server http://127.0.0.1:8001
```

Equivalent `config.toml` keys live under `[server]` (`prefill_servers`,
`prefill_handoff_policy`, `prefill_api_key_file`) and `[prefix_cache]`
(`pool`). Because same-host Prefill and Decode processes share the default
`~/.config/flare/config.toml`, place `[server] prefill_servers` in a
Decode-specific `--config` file or pass `--no-prefill-server` on Prefill and
standalone runs. `[server] prefill_handoff_policy` and `prefill_api_key_file`
apply only when disaggregated prefill delegation is active, so omitting
`--prefill-server` preserves single-instance zero-argument `flare run <CORE>`
behavior without overhead.

## Request flow and protocol coverage

All serving protocols enter the Decode instance and execute frontend template
rendering, `ResponseStore`/`ContinuationStore` resolution, tool/grammar
compilation, and tokenization once on Decode CPU:

- OpenAI `/v1/chat/completions` (JSON, SSE, and `n > 1` choice deduplication)
- OpenAI `/v1/completions` (raw text, token-ID arrays, and batched prompts)
- OpenAI `/v1/responses` (stateless, `store: true`, and `previous_response_id`)
- WebSocket `GET /v1/responses`
- Anthropic `/v1/messages`
- gRPC `flare.continuations.v1.ContinuationService` (`CreateContinuation` with
  `prefill = true`, streaming `Append`, and bidirectional `Session`
  `StartTurn`/`CancelTurn`)

Decode delegates prepared prompts to a Prefill server over the internal HTTP/2
gRPC service `flare.prefill.v1.PrefillService`
([helios/proto/prefill.proto](../helios/proto/prefill.proto)), mounted on the
same port and Bearer authentication middleware as `ContinuationService`:

1. **Startup validation (`GetPrefillScope`):** Before binding its client
   listener, Decode queries every `--prefill-server` and fails startup closed
   unless Decode and every Prefill server have Selene attached and ready,
   `compression == "off"`, and byte-identical `(model_identity,
   offload_identity, selene_scope_id)`.
2. **Local GPU hit bypass:** If the full prompt already has a GPU-ready
   checkpoint on Decode (`has_ready_prefix`), Decode skips the Prefill RPC and
   restores directly from local VRAM.
3. **Zero-decode prefill and leased Selene write (`PrefillHandoff`):** Prefill
   executes `prefill_only` (`max_new_tokens = 0`) publishing a prompt-end
   `Anchor` checkpoint (containing complete KV pages and the final continuation
   row with the final hidden vector), then pushes uncompressed delta pages and
   the row directly via raw `PutSource::Gpu` (`HostStore::store_handoff`) with
   a bounded DRAM eviction-protection lease (`handoff_lease_ms`, default
   `30_000 ms`, cap `60_000 ms`). `PrefillHandoff` returns only after Selene
   acknowledges `Stored` or `Present`.
4. **Direct manager claim and token-0 decode:** Decode verifies the returned
   `(PrefixKey, scope_id)` and issues a direct `Claim(SourceId::Manager)`
   (`HostStore::direct_manager_hit`), bypassing `Lookup` and `worth_restore`
   (including 0-page row-only records where `prompt_tokens < page_tokens`).
   Decode validates every granted record key against its local `PrefixHistory`
   before H2D DMA, transitions `Inbound -> Restore -> Resume` to sample token 0
   with the request's sampling parameters, seed, grammar, logprobs, and stop
   state, and streams output to the client.
5. **Prefill-only continuation anchoring:** `CreateContinuation(prefill = true)`
   and `Append` with `PrefixCacheWritePolicy::Default` delegate directly to
   Prefill and record the `ContinuationRecord` on Decode with zero Decode GPU
   work.

While Decode awaits `PrefillHandoff`, it holds no GPU scheduler slots, no KV
pages, no `ModelRuntime` capacity permits, and no `frontend_slots` permits;
active Decode generations plus in-flight handoffs are coupled by a pipeline
semaphore (`max_active + clamp(max_active / 8, 4, 16)`) so saturated Decode
slots apply backpressure before over-prefilling Selene DRAM, while an internal
RPC concurrency semaphore (`PrefillPool::slots`, sized `max(64, 4 * max_active)`)
bounds total concurrent `PrefillHandoff` RPCs across both generation delegation
and standalone prefill-only anchoring.

### Local execution exceptions

Decode skips remote prefill delegation and executes locally for:

- `prompt_logprobs` / `echo + logprobs` scoring requests and `/v1/systemone` /
  `/v1/decisions` decision endpoints.
- Non-encoded media inputs (`VideoClip`/`VideoChunk`, pre-decoded RGB images,
  and `/v1/audio/speech` voice-cloning `audio_reference`), incrementing
  `flare_handoff_fallback_total{reason="unsupported_media"}`. Standard encoded
  still images (PNG, JPEG, WebP, GIF) transfer their raw encoded bytes in
  `PrefillHandoffRequest` so Prefill runs vision encoding and prefill.
- `Append` prefill-only anchors marked `ephemeral_prefix_cache = true` (which
  have no immediate Decode consumer).

## Privacy and ephemeral semantics

- **`Cache-Control: no-store`:** Decode mints a per-request random 128-bit
  `ephemeral_salt` under the reserved namespace prefix `flare-ephemeral-v1:`
  (escaped if supplied by callers in `cache_salt`) and sends `ephemeral = true`.
  Selene stores the record strictly in DRAM (never queued for NVMe write-back or
  shutdown drain), hides it from general `Lookup` replies, requires
  `Claim.consume_ephemeral = true`, and removes it immediately on first
  `COPIED` completion or lease expiry. Prefill evicts the transient GPU branch
  immediately after `Stored`, and Decode admits the `NoStore` inbound restore
  with `offloadable = false` and evicts the transient GPU branch immediately
  after the last choice sharing the salt completes or cancels.
- **`ephemeral_prefix_cache = true` (`ContinuationService` `Session` forks):**
  Sends `ephemeral = true` under the conversation's real `PrefixHistory` so
  Prefill and Selene transfer only the fork delta beyond the shared cached
  base. Prefill evicts only checkpoints strictly beyond the reused base
  immediately after `Stored`, Selene deletes the fork record upon first claim,
  and Decode publishes the restored checkpoint with `offloadable = false`.

## Failure policy and load balancing

- When multiple `--prefill-server` URLs are configured, Decode selects the
  untried backend with the lowest in-flight count, rotates round-robin across
  equal-load ties (with separate cursors for primary and retry selection), and
  fails over across remaining untried backends on transient gRPC failures
  (`Unavailable`, `DeadlineExceeded`, `ResourceExhausted`, `Aborted`).
- `--prefill-handoff-policy fallback` (default): RPC failures, scope
  mismatches, or Selene claim misses fall back to local prefill on Decode and
  increment `flare_handoff_fallback_total` and
  `flare_handoff_restore_total{outcome="fallback"}`.
- `--prefill-handoff-policy strict`: RPC failures, scope mismatches, or Selene
  claim misses fail closed with HTTP `503` (gRPC `UNAVAILABLE`) and increment
  `flare_handoff_restore_total{outcome="strict_failed"}`.
- Client disconnects drop the async `PrefillHandoff` RPC and cancel the
  in-flight prefill or pending handoff put on Prefill.

## Sizing `/dev/shm` and observability

Selene enforces a strict reference-counted lease cap of 80% of `--memory`
(accounting for both committed and in-flight leased puts, refusing overflow
with `BUDGET` so Prefill backs off instead of storing unprotected records, and
leaving 20% always open for ordinary best-effort cache churn). Size `flare
selene --memory` to at least twice the peak in-flight prefill KV working set
plus desired multi-turn prefix reuse headroom, and `--staging` to cover concurrent
put and claim windows (up to `16` concurrent puts and `4` active claims per
client session on same-host UDS/SHM). Ensure `/dev/shm` has sufficient free
space for `--memory + --staging`.

Monitor disaggregated health via:

- **Prefill `/metrics`:** `flare_handoff_prefill_total{outcome,ephemeral}`,
  `flare_handoff_store_wait_seconds`.
- **Decode `/metrics`:** `flare_handoff_rpc_seconds`,
  `flare_handoff_restore_total{outcome}`,
  `flare_handoff_fallback_total{reason}`.
- **Selene `/metrics`:** `selene_handoff_leases_active`,
  `selene_handoff_leases_bytes`, `selene_handoff_leases_expired_total`,
  `selene_ephemeral_records`, `selene_ephemeral_consumed_total`,
  `selene_ephemeral_expired_total`, `selene_pool_quarantined_bytes`.

## Implementation status and qualification boundaries

- **Implemented and verified on CPU/loopback:** Selene lease/ephemeral/direct
  claim wire protocol and manager integration suites (`handoff_lease`,
  `ephemeral_handoff`, `direct_claim`), Helios scheduler and runtime handoff
  unit tests, two-server loopback integration tests with real in-process
  `selene-manager` over UDS/SHM covering Chat, Completions, Responses,
  WebSocket `/v1/responses`, Anthropic Messages, `ContinuationService`,
  `Cache-Control: no-store`, `ephemeral_prefix_cache`, `fallback`/`strict`
  policies, and `N = 2` Prefill retry, plus CLI/configuration tests.
- **Verified on live 8-GPU SM120 hardware (TP4 P + TP4 D, prior to dispatcher
  hardening and rebase onto `8b41e5f59`):** Verified with
  `DeepSeek-V4.1-Flash-1214-8108c1f4-raw` (`gb202-tp4`, 4x RTX PRO 6000
  Blackwell SM120 for Prefill on GPUs 4–7 and 4x SM120 for Decode on GPUs 0–3,
  centralized `flare selene --memory 16G --staging 2G` over UDS/SHM,
  `--prefill-handoff-policy strict`, `--embedding-table-storage disk
  --embedding-table-cache-size 16G`). Across 24 live requests totaling
  `143,574` prompt tokens — covering `< 128`-token row-only, 3,300-token,
  25,300-token needle-in-a-haystack, multi-turn Chat, `n = 2`,
  `/v1/completions`, `/v1/responses` (`previous_response_id`), WebSocket
  `/v1/responses`, Anthropic `/v1/messages`, vision PNG
  (`/v1/chat/completions`), `Cache-Control: no-store`, local GPU hit bypass,
  and 4 concurrent 25,300-token prefill bursts during active streaming decode —
  Decode reported `flare_prefill_tokens_total = 0`,
  `flare_handoff_restore_total{outcome="hit"} = 22`, `gpu_resident = 2`,
  `fallback = 0`, `strict_failed = 0`, and `flare selene` reported `571.8 MiB`
  pages + `255.7 MiB` rows transferred with `selene_handoff_leases_active = 0`,
  `selene_ephemeral_records = 0`, `selene_ephemeral_consumed_total = 2`, and
  `selene_pool_quarantined_bytes = 0`. During 4 concurrent 25,300-token prefill
  bursts, streaming decode ran at `360.0 tok/s` with `p95 = 10.28 ms`,
  `p99 = 11.51 ms`, `max = 12.72 ms` ITL (vs. `427.5 tok/s`, `p95 = 6.36 ms`,
  `max = 6.64 ms` quiet decode). Graceful `SIGTERM` shutdown drained Decode
  (`10.6 s`), Prefill (`13.5 s`), and `flare selene` to exit code `0` with
  `selene_pool_quarantined_bytes = 0`. Heavy-load live re-verification after
  the Selene dispatcher hardening and rebase remains to be run.
- **Remaining live GPU qualification:** Heavy-load 8-GPU re-verification of the
  hardened dispatcher, colocated A/B greedy token parity and ITL baseline
  comparison, live `ContinuationService` gRPC over GPUs, and TP1/TP2 deployments
  remain tracked in [TODO.txt](TODO.txt).
- **Explicitly rejected configurations:** Compressed pool handoff
  (`--lossless-kv-compression cpu|gpu`) and multi-host serving (`--rank`,
  `--hosts`, `--rendezvous`, or multi-host cores) are rejected during CLI and
  core validation; diffusion-only and encode-only cores reject `prefill_servers`
  at server bootstrap.
- **Unimplemented scope (not implemented):** Cross-host RDMA `Put`, multi-Decode
  (`M > 1`) front-end routing, and Orbit disaggregated-group supervision
  (`designed, not implemented`; tracked in [TODO.txt](TODO.txt)).
