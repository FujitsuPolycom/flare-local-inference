# Ignition preparation and Flare serving commands

For environment setup and model-specific launch workflows, see
[model preparation and serving](model-preparation.md). For HTTP APIs, metrics,
and mDNS records, see [native inference APIs](api.md).

## 1. Principles

- **Zero-argument serving (`flare run <CORE>`).** Standard single-host and
  paired multi-host launches require zero optional flags. Hardware placement,
  deployment/TP selection, KV limits and online extension, auxiliary embedding
  tiering, idle sleep wake-on-request, and RoCE fabric topology derive through
  the pure serving policy engine (`helios/src/runtime_core/policy.rs`), paired
  with multi-deployment manifest capability and memory-feasibility selection in
  `helios/src/runtime_core/deployment_select.rs`, from the signed core manifest,
  probed machine/fabric state, and host or Orbit configuration.
- **Intent, not mechanism.** Flags name user decisions (GPUs, concurrency,
  storage, listener, scheduler policy); execution geometry (context, pages,
  snapshots, buckets, workers, body limits) derives from the recipe, host, and
  capacities. Raw scheduler utility weights, verification alpha schedules, and
  experimental switches are tuned in code and `scripts/scheduling_sim/`, never
  exposed as CLI flags on `flare run`.
- **Recipe-owned models.** Checkpoints, pinned revisions, TP sizes, cost
  models, sampling defaults, and `RecipeParameters` live in external recipe
  packages ([`local-inference-lab/hyperflare-recipes`](https://github.com/local-inference-lab/hyperflare-recipes)),
  never in core `ignition`.
- **Two-level precedence, no settings env layer.** Flags > `~/.config/flare/config.toml`
  > recipe/core defaults. Flare reads environment variables only for:
  `CUDA_VISIBLE_DEVICES` (`--gpus` ordinals); `CUDA_DEVICE_MAX_CONNECTIONS`
  (preserved when set to a non-empty value; `flare` defaults it to `32` before
  CUDA initialization when selecting one or more local GPUs); non-Windows
  CUDA toolkit fallback
  when `[paths] cuda` is unset (`ignition/cli/environment.py`: non-empty
  `CUDA_HOME`, else `/usr/local/cuda`, unsetting blank `CUDA_HOME`; keeps
  pre-set `TRITON_PTXAS_PATH` and prepends `<toolkit>/include` to `CPATH`);
  Hub auth when `--token-file` is omitted (`HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`,
  `HF_TOKEN_PATH`, `HF_HOME` — never `HF_HUB_CACHE` or `HF_ENDPOINT`);
  `TERM=dumb` (disables styling/animation); `TMPDIR` (fallback scratch,
  including `kv_codec` cubins when `[paths] kernel_cache` is unset/unwritable);
  `LD_PRELOAD`, `LD_LIBRARY_PATH` (`PATH` on Windows), `CUDA_HOME`, and
  `CUDA_PATH` solely to locate `libnvJitLink` for export-time fat-cubin linking
  ([core format](core-format-design.md)); `PYTORCH_CUDA_ALLOC_CONF` and
  `PYTORCH_ALLOC_CONF` solely for rejecting `expandable_segments:True` before
  native core export or rebuild (`ignition export`, `ignition rebuild`, and
  exporting `ignition join` peer handshakes) and attaching a diagnostic note in
  `RuntimeCore._capture` when capture rejects a null-context VMM pointer
  (VMM-backed PyTorch allocator pointers carry a null
  `CU_POINTER_ATTRIBUTE_CONTEXT` during native core capture);
  and on Unix, `HOME` solely as a home-directory fallback when the running UID
  has no system user-database entry (validated as a non-empty absolute path
  without `..` components; see
  [serving container](packaging-and-release.md#serving-container)).
- **Estimate before load, size from the device.** Preparation estimates GPU
  memory to pick GPUs and reject infeasible plans pre-load; page pools size
  from free device memory at load time.

## 2. Commands

This repository installs recipe-free `ignition` and console script
`ignition-core` (`python -m ignition`); `ignition` with bundled official
recipes comes from [`local-inference-lab/hyperflare-recipes`](https://github.com/local-inference-lab/hyperflare-recipes).
Subcommands (`ignition/cli/__init__.py`): `export`, `rebuild`, `debug-serve`,
`bench`, `join`, `convert`, `edit`, `keygen`, `key-password`, `sign`,
`relocate-weights`. `MODEL` is a recipe alias, Hub ID (`org/name[@revision]`),
or local checkpoint directory; when omitted, `export`, `debug-serve`, and
`bench` all call `resolve_model()` (`defaults.model`, else `UsageError`;
`bench` has no hardcoded fallback). `MODEL --help` generates that recipe's
`RecipeParameters` offline without importing PyTorch, probing GPUs, or reading
`config.toml`. `ignition rebuild CORE [options]` authenticates a signed payload
core (file, directory, or local cache entry), hydrates baseline preparation
parameters from its `PreparationManifest`, overlays explicit CLI serving-profile
overrides (`--max-concurrency`, `--prefill-chunk-size`, `--autotune-effort`,
`--no-compile`, and recipe-declared parameters), validates compatibility against
the source core's weight semantics, tensor-parallel size, and GPU architecture,
and invokes `Recipe.rebuild(importer, plan, ...)` to export a new signed core
without reading the original checkpoint. Multi-host rebuild (`--ranks > 1` with
`--rendezvous`, `--checkpoint-token-file`, `--transfer-streams`, `--roce-ring`,
`--roce-chain`) streams verified per-rank weight spans and frontend assets from
rank zero to peers over authenticated fabric TCP channels. Unified multi-TP
rebuild (`--tp N[,N...]`, `--fail-on-divergence`) rebuilds each listed
tensor-parallel deployment from the matching source deployment and assembles one
signed core sharing canonical LCM weight shards. Single-deployment rebuild also
supports `--reuse-weights` to reuse the cached default version's signed weight
hashes and mappings without rehashing live weight bytes.

`ignition join --local-checkpoint [require|prefer]` lets a peer read verified
`.safetensors` shards from a pinned Hub commit in its local `hub_cache`.
Without the flag, the peer reads checkpoint ranges from rank zero.

See `flare-cli/src/cli.rs` for the full `flare` subcommand and flag grammar:

- Serving & diagnostics: `run`, `plan`, `download`, `inspect`, `doctor`, `parallax`
  (alias `worker`).
- Prefix-cache pool server (Linux only; non-Linux platforms reject it): `selene`
  (visible alias `cache-server`). Runs the centralized Selene KV-cache pool
  manager (`selene-manager`) with shared-memory arenas, optional local NVMe
  store, and optional TCP/TLS/mTLS/RDMA listeners without requiring `HOME` or
  `config.toml` (explicit `--config` is rejected). See
  [Selene manager](../selene-manager/README.md).
- Standalone host updates: `update [--check] [--version VERSION] [--force]`
  updates an installation created by `install.sh` or `install.ps1` (identified by
  `install.json`) against official GitHub Releases verified with `SHA256SUMS`;
  package-managed, Orbit-agent, container, and source builds are rejected.
  Installer-managed hosts also run opportunistic background updates (controlled
  by `[updates] auto`) and report a completed swap on next startup as an
  `[    OK    ] Updated Flare.  <from> -> <to>` row.
- Coding agent (Linux only; non-Linux platforms reject it): `code` (interactive
  TUI) and `code exec` (single non-interactive turn). Requires unprivileged
  user namespaces and `overlayfs`. Accepts `--url`, `--api-key`,
  `--allow-unsafe`, `--no-agents-md`, `--repo`, `--resume`,
  `--reasoning-effort` (a level the connected server reports; the server default
  applies when omitted), and on `exec` `--json`, `--output-schema`,
  `--output-lark`. The composer wraps input at the terminal width and grows up to
  six text rows, scrolling once the caret passes that height, so long input is
  never clipped at the right edge. `--resume` and the session picker display the
  stored transcript and take input immediately, resolving the session's server
  continuation in the background; the footer shows `Resuming…` until it does and
  a prompt submitted before then is sent as soon as it resolves. The TUI footer
  names the effort each turn is served, shows the whole model id while the row
  has room for it, and elides the id only when the row is full; the `/effort`
  command lists the reported levels or selects another for the rest of the
  session, which is not written to `config.toml`. Discovers
  Flare servers via `_ai-gateway._tcp.local.` mDNS unless `--url` is passed
  (never probing a fixed localhost port), inherits `[server]` authentication
  defaults (`api_key`, `api_key_file`) from `~/.config/flare/config.toml` or
  `--config` through the shared Flare configuration loader, stores interactive
  TUI preferences in
  `~/.config/flare-code/config.toml`, and persists per-repository session
  transcripts in `~/.local/share/flare-code/sessions/`.
- Use `trust revoke` to manage publisher trust. The `models` commands are
  `search` (alias `discover`), `list`, `inspect`, `download` (alias for
  `flare download`), `downloads`, `select`, `remove`, and `gc`.
  `--core-cache` accepts aliases `--model-cache` and `--package-cache`.
- Multi-host (Unix only; Windows rejects them): `agent` (`install` with
  mutually exclusive `--join-code` / `--accept-first`, `pair [--accept-mdns]`,
  `reset`; `--no-mdns` suppresses `_flare-agent._tcp.local.` broadcast), `orbit`
  (`discover`, `pair [--accept-mdns]`, `controllers`, `check`, `prepare`, `apply`, `update`,
  `status`, `run`, `attach`, `stop`, `sleep`, `wake`, `resize`, `rm`, `forget`, `push`,
  `cores` aliasing `packages`, `ls`, `dashboard`); see [multi-host serving](multi-host.md) and
  [Orbit](orbit.md).
- `flare orbit resize [--cluster NAME] (--target-kv-bytes BYTES | --delta-bytes
  BYTES | --target-device-pages PAGES) [--timeout SECS] [GROUP]` resizes the
  live KV cache of each matching running group. Rank zero's agent must advertise
  `Hello.cache_capacity` to receive `frame::CACHE_CAPACITY` (frame 29) and forward
  `POST /v1/cache/capacity` ([API](api.md#administration-vmm-sleep-wake-kv-cache-capacity-and-cache-reset)).
  Exactly one target flag is required; `--delta-bytes` accepts negative values
  to shrink, and `--timeout` (`1..=3600`, default `30`) bounds the drain before
  rollback. The command prints each group's resulting active and maximum
  device pages ([Orbit](orbit.md#gpus-and-groups)).

`flare run --hosts` runs rank 0 locally and forwards resolved options (excluding
rank 0's local `[memory] limit` and `[memory] reserve`) to paired peers; when `--hosts` is omitted on
a multi-host core, `flare run` auto-targets a sole matching saved Orbit cluster
or paired peer set. `flare orbit run` applies serving flags to all ranks and
rank-0 flags (`--host`, `--port`, `--served-model-name`, `--core-parameter`, `--no-advertise`,
`--scheduler-policy`, `--sleep-on-idle`, `--sleep-on-idle-level`,
`--wake-on-request`, `--no-wake-on-request`, and `--api-key-file` read on rank
0) to rank 0. Retired scheduler/MTP flags found in saved `orbit.toml` groups are
warned and dropped on load/apply.
`--transfer-streams N` (`1..=64`, default `8` or saved group value) sets
parallel fabric TCP streams per destination file on `orbit push`/`orbit run`
(`flare-cli/src/orbit/controller.rs` also forwards it to serving ranks) and per
peer on `flare run` / multi-host `ignition export`.

### GPU graph latency benchmark

`ignition bench [MODEL]` prepares target/draft checkpoints, captures the
selected graph catalog, and times complete speculative rounds (or one exact
prefill chunk with `--prefill`) using CUDA events, with no HTTP listener or
export. TP runs report the slowest rank's duration. See `ignition/cli/bench.py`
for all flags (`--prefill`, `--batches`, `--contexts`, `--verify-width`,
`--verify-prefixes`, `--speculation-study`, `--study-widths`, `--warmup`,
`--repetitions`, `--seeds`, `--output`).

- **Timed boundary and `ignore_eos`.** Speculative timing covers proposals,
  target verification, vocabulary projection, sampling, and state commit
  (`--prefill` times the final chunk after an untimed `context`-token prefix,
  Inductor-compiled unless `--no-compile`). Preparation, prefix prefill,
  same-device mutable-state snapshot/restore, scheduling, and HTTP stay outside
  timing. Requests use `ignore_eos: true` so sampled EOS tokens stay real
  pending/accepted tokens without ending the request, preserving fixed widths.
- **`--speculation-study` and `--study-widths`.** Prepares private single-request
  graphs (`--batches 1 --max-concurrency 1`, widths from `8,13,16`, overriding
  checkpoint nominal block size) omitting native completion publication and
  export. `--study-widths` shares one tuning session, weights, prefill graph,
  and restored state across widths to isolate depth. JSON records
  `cuda_graph_speculation_study_latency_ms`, `native_completion_publication=false`,
  untimed per-seed diagnostic `acceptance` observations, `emitted_counts`, and
  `useful_tokens_per_gpu_second` (not serving throughput).
- **Status.** Equal-weight mean of case medians in milliseconds (lower is
  better), separate per GPU class. `--output` updates after each seed:
  completed runs record `status: complete`, failed runs preserve partial
  samples with `status: incomplete` and no aggregate score.

## 3. Parameters

### 3.1 Ignition command-line flags

Core `ignition` owns universal `RecipeParameters` (`--max-concurrency`,
`--prefill-chunk-size`, `--autotune-effort`, `--compile-workers`,
`--lock-gpu-clocks`, `--no-compile`, `--roce-ring`, `--roce-chain`) and the
four Helios `GraphOperation` ABI groups (`SpeculationParameters`,
`VisionParameters`, `PromptLogprobsParameters`, `MixedPrefillParameters`).
Recipes declare model-specific groups directly; undeclared flags raise usage
errors, and resolved values serialize into `PreparationManifest`.

- **Weight caching (`--no-weights` vs `--reuse-weights`, `export` and single-deployment `rebuild`).**
  Mutually exclusive on `export`, and both are rejected during unified
  multi-deployment (`--tp` or recipe-declared multi-variant) export or rebuild. Normal export hashes live
  weights and reuses matching cached blobs; `--no-weights` keeps live hashing
  and fails on any missing or changed weight payload (state and executable
  payloads still write fresh). `--reuse-weights` reuses the cached default
  version's signed weight hashes and mappings (including Engram/PLE tables and
  TP partitions) without reading live weight bytes or rehashing cached blobs,
  requiring matching recipe, checkpoint revision, GPU architecture, TP size,
  named weight views, shapes, strides, packing, and checkpoint mappings. Cached
  allocations that disappear or hold only omitted views are skipped, and
  retained views may move to different offsets or allocations (including
  splitting, merging, reordering, or untying aliased views) without requiring a
  single allocation-wide offset shift; adjacent spans contiguous in both
  destination and source coalesce, and zero-elided ranges stay elided. Missing
  payloads, incompatible metadata, overlap with cached non-weight or strided
  initializers, conflicting destination aliases (including zero-versus-stored
  overlaps), or declared weight-group spans lacking a matching retained view
  fail export.
- **Unified multi-TP export and rebuild (`--tp`, `--fail-on-divergence`).**
  `--tp N[,N...]` exports or rebuilds comma-separated tensor-parallel sizes into one signed
  core sharing canonical LCM weight shards (defaulting to a single deployment
  sized by `--gpus`, or `--ranks` on multi-host exports). When `--tuning-gpus`
  is also supplied across multiple `--tp` sizes on single-host exports, each
  child deployment places its serving GPUs first, truncates the remaining pool
  to complete `tp`-sized replicas within any explicit `--compile-workers` limit,
  and omits `--tuning-gpus` when at most one replica fits. On multi-host exports
  (`--ranks N --rendezvous ADDR:PORT --tp ...`), the checkpoint must already be
  cached locally on rank zero, multiple `--tp` entries require
  `max(tp) <= N`, while a single `--tp` entry without multi-variant recipe
  entries must equal `--ranks`; rank zero coordinates peers once and spawns
  fresh per-TP child exports on the participating subset `0..tp-1`,
  deduplicating peer LCM atoms into rank zero's atom store before assembling one
  unified core. `--fail-on-divergence` fails export if any shared or partitioned
  view produces distinct SHA-256 bytes across deployments instead of routing
  diverged views per-TP. `--max-concurrency` accepts either a single positive
  integer `N` or a per-TP schedule `TP:N,...` (for example `1:32,2:64`, with
  unlisted `--tp` sizes retaining their default); per-TP schedules require
  `--tp`, reject TP keys absent from `--tp`, resolve and validate each `--tp`
  size independently, and rewrite to plain integers on each child deployment.
  Unified export variants apply their declared `strip_flags` and `extra_args`
  to each child deployment's `explicit_flags` during planning and
  `adjust_resolved` as well as child argv rewriting.
- **Speculative catalogs.** Complete programs are identified by `(B, D, W, P)`
  (request capacity, actual proposal draws, per-request width, aggregate target
  rows); standalone proposal/verification graphs are not loadable. `--no-mtp`
  omits draft weights/state; `--include-no-mtp` adds ordinary graphs so
  `flare run --mtp-draft-tokens 0` can disable speculation at load time.
  `--speculative-token-capacity` caps physical target rows;
  `--speculative-graph-budget` caps packed round graphs (excluding width-one
  and ordinary graphs) and must cover both physical-row endpoints per eligible
  bucket in `BATCH_CAPACITIES` (at least 14 at concurrency 32 / 128 rows, or 16
  at concurrency 64).
- **Prompt scoring & tuning resources.** `--prompt-logprobs` captures scored
  prefill graphs ([prompt scoring](logprobs-design.md#prompt-scoring)).
  `--tuning-gpus`, `--compile-gpus`, `--compile-workers`, `--autotune-effort`,
  and `--lock-gpu-clocks` are documented in
  [preparation resources](model-preparation.md#preparation-resources).

#### Development without core export

`ignition debug-serve` is strictly for diagnosing model and preparation faults;
do not use its native, `--direct`, or `--eager` modes for serving or
apples-to-apples performance comparisons (use `ignition export` + `flare run`).
Native `debug-serve` hands captured graphs to Helios in-process, retains
bounded preparation cache backing, and requires Heliopause built with
`--features=qualification` (`uv pip install --python .venv/bin/python --no-deps
./heliopause --config-settings 'build-args=--features=qualification'`).
`--direct` (with `--eager`, `--graph-times PATH`) schedules in Python without
Helios or `qualification` ([direct execution](direct-execution.md)).
`--prefix-cache-states N` is `debug-serve`-only.

### 3.2 Native serving flags

`flare run CORE` reads `~/.config/flare/config.toml` (`--config PATH` overrides)
with flags winning. `flare-cli/src/cli.rs` is authoritative for the complete
flag set (including `--roce-switch-only`); `flare run --help` works before or
after `CORE` without opening the core or initializing CUDA (exit 0 help, 2
usage). For containers, see [serving container](packaging-and-release.md#serving-container).

- **Deployment pinning (`--deployment ID`) and automatic GPU/TP selection.**
  `flare run`, `flare orbit run`, and `flare orbit push` accept
  `--deployment ID` to select one authenticated deployment directly by signed
  `deployment_id` from a payload-format core (rejected on legacy cores or with a
  conflicting `--tensor-parallel` size), skipping automatic capability selection
  and cluster re-negotiation. When `--gpus` and `--tensor-parallel` are omitted,
  `flare run` filters out incompatible GPU architectures within
  `CUDA_VISIBLE_DEVICES`, fails closed if a compatible lower-ordinal GPU is
  occupied, evaluates resident deployments before offloaded deployments inside
  `--memory-limit`, and selects the largest feasible TP across compatible GPUs
  (preferring full pairwise NVLink P2P subsets). Hub downloads pass compatible
  per-platform GPU counts and fall back across `<platform>-tp<K>` revisions on
  HTTP 404; cached verified Hub-origin cores warn and serve locally when Hugging
  Face is unreachable (still rejecting HTTP 401/403/404 and reachable key
  revocation).
- **Scheduler controls.** `--scheduler-policy balanced|throughput|interactive`
  (`[server] scheduler_policy`, default `balanced`) preserves token-service
  fairness; `interactive` uses a `50 ms` first-token wait target
  (`ttft_target_ms = 50`) with a bounded-integral soft-knee decode waiting
  barrier (`decode_age_price = 0`, `decode_age_knee_ms = 360`,
  `decode_age_cap_ms = 640`, `decode_age_excess_price = 24`, linear tail above
  `640 ms`; see [scheduling runtime design](scheduling-runtime-design.md#policy-preferences)). Internal scheduler utility,
  TTFT, and prefill-merge coefficients live in code and
  `scripts/scheduling_sim/` rather than CLI flags. `--cuda-stream-priority
  normal|high|low` (`[server] cuda_stream_priority`, default `normal`) sets the
  CUDA stream priority hint passed to `cuStreamCreateWithPriority` for the
  executor's critical-path `model`, `copy`, `engram`, and `grammar_delivery`
  streams (`normal` keeps default `cuStreamCreate`); background offload and
  KV-migration copy streams remain at the lowest driver priority (while the
  async-transfer worker independently opens its demand H2D stream at greatest
  priority and its D2H stream at least priority). `[server]
  scheduler_checkpoint_extra_work_fraction` (default `0.05`, finite `[0,1]`)
  remains accepted in `config.toml` for backward compatibility, and
  `--no-scheduler-cost-cache` stays hidden for profiling runs.
- **Load-time capacity reductions.** `--max-concurrency` and `--mtp-draft-tokens`
  must fit prepared capacities (concurrency 3 uses batch-4). Actual `D` is
  never inferred from `W`; a positive draft limit must leave an eligible graph
  catalog that satisfies the generation geometry described under
  [`flare inspect`](#53-flare-inspect), or it fails before GPU allocation.
  `--mtp-draft-tokens 0` disables draft execution/maintenance while retaining
  draft weights (freeing weights needs `--no-mtp` export).
  `--[no-]mtp-adaptive-verification` stays hidden for live test compatibility;
  verification token budget and alpha curves are calibrated in code and
  `scripts/scheduling_sim/`. Execution ABI labels do not gate loading, and
  `COPY_DRAFT` graphs are ignored.
- **Dynamic pools & online KV extension.** `--pool-vram` caps
  `Capacity::DEVICE_POOL` per GPU; `--pool-ram` caps pinned
  `Execution.async_transfers` per host (split evenly across local discrete
  ranks). Both accept `0`, size (`12G`), reserve (`-8G`), or fraction (`0.25`)
  and are ignored when undeclared. `--kv-cache-extend off|auto|ram|<TOKENS>`
  (for example `512k`, `2M`; default `auto`, or `[memory] kv_cache_extend`)
  extends unpinned online `KV_PAGES` beyond device VRAM via host-backed CUDA
  VMM (`[0, device_pages)` in device VRAM and `[device_pages, total_pages)` in
  host RAM, with parked continuation snapshots aliasing the host tail; planes
  declaring `Sizing.pin_in_device = true` stay VRAM-resident across `[0,
  total_pages)` and can cap growth with `"pinned device KV VRAM"`). Under
  `auto`, discrete GPUs engage host-backed VMM spill only when post-`DEVICE_POOL`
  VRAM KV falls below the KV floor (`max(128K, 1 × max_sequence_tokens + draft
  pages)`, clamped by ceiling and virtual extent): when VRAM already meets the
  floor, `auto` commits zero host VMM pages, pays zero `HostPtBudget` VRAM
  overhead, and leaves `DEVICE_POOL` and `HOST_POOL` untouched. When VRAM falls
  below the floor (including under a tight explicit `--memory-limit`), `auto`
  spills up to the floor within WDDM non-local/host-RAM bounds while keeping
  device VRAM plus page tables strictly within `--memory-limit`. `auto` is a
  clean no-op on integrated, unsupported, all-pinned, and `zero_kv` cores.
- **Auxiliary embedding tables (PLE / Engram).** `--embedding-table-storage
  auto|disk|ram` (`[defaults]`/`[models.<name>] embedding_table_storage`,
  default `auto`) selects storage tiering automatically from core table bytes
  and available RAM: on discrete GPUs, after fixed `MappedHost`, guarded host-KV
  spill, and `HOST_POOL`, `auto` picks `ram` when all tables fit, or `disk` with
  a whole-table promotion budget or bounded row cache; on unified-memory GPUs,
  KV cache receives strict priority up to `concurrency * max_sequence_tokens`
  inside `--memory-limit` first, and only surplus DRAM promotes tables to `ram`
  or whole-table-promoted `disk` (deferring anonymous row-cache allocation past
  `cuMemAlloc`). In `disk` mode, complete logical tables promote into host RAM
  in ascending layer order (atomically across local rank groups on single-host
  multi-rank cores) while they fit inside `--embedding-table-cache-size`, and
  any remaining budget backs the disk row cache for tables left on disk (with
  startup progress reporting promoted counts and the next promotion threshold).
  When `--embedding-table-resident-scales` is active, scales are budgeted
  separately and only weight planes count against `--embedding-table-cache-size`;
  `--embedding-table-cache-size 0` promotes no tables and serves all tables
  uncached from disk. Low-level `--[no-]embedding-table-resident-scales`,
  `--no-embedding-table-prefetch`, and `--embedding-table-workers` stay hidden
  until auto-derivation is qualified across all hardware.
  On Linux with discrete GPUs, `--embedding-table-share-directory PATH` with
  `--embedding-table-storage ram` (or `embedding_table_storage = "ram"` in
  `[defaults]` or `[models.<name>]`) shares immutable weight and scale planes
  across serving processes that load the same signed core from the same
  source inodes. The explicit flag is fail-closed: the load rejects it unless
  the model has an embedding table catalog and storage is explicitly `ram` on
  discrete GPUs. The host key `[paths] embedding_table_share` in `config.toml`
  is advisory: loads that cannot share — catalog-less models, `disk`/`auto`
  storage, integrated GPUs, non-Linux hosts, an unprovisioned directory — print one
  startup note and use private tables, so a provisioned host key never breaks
  unrelated models or per-invocation overrides; `--no-embedding-table-share-directory`
  opts a single launch out. Use a node-local directory and mount it into participating
  containers on that node. Multi-host launches and Orbit forward the path
  verbatim to each rank and preserve it in saved groups. Provision the same
  absolute path as a separate node-local directory on each rank host.
  Use only with a serving UID trusted by all participants. The UID owns the
  directory with mode `0700` and is checked on both ends of each Unix socket.
  All processes running as that UID can publish descriptors. Use a short path
  such as `/run/flare-tables` for Unix sockets. The canonical directory path
  must fit the Linux Unix socket path budget, which also includes a
  plane-specific subdirectory and socket filename: with the 108-byte
  `sun_path`, 38 bytes remain for the directory itself.
  One replica populates each sealed memory file. Every attached replica can
  pass its descriptor to later starters, including after the first replica
  exits. The final replica releases the memory. Inactive plane directories
  and locks can be removed while all replicas are stopped. A loader waits up
  to five minutes for another process to release a plane population lock.
  During a mixed-version rollout with publishers that unlink their sockets
  before releasing the table, keep a responsive publisher for both planes
  throughout each replacement.
  The publisher remaps the plane after sealing it against writes across
  processes and populates page tables for its read-only view. Attached replicas
  prepare their own page tables. For a core with multiple deployments, the
  host RAM feasibility check budgets a full resident table per process. A
  later replica can fail that check even when it would reuse a resident copy.
  Allow the first loader's memory cgroup to hold the table.
  A rolling change to a different core can temporarily hold both tables.
- **Served names, listener, video/audio storage, and mDNS.** Cores embed the
  recipe's canonical name; `--served-model-name` (`[models.<name>]
  served_model_name`) replaces advertised aliases while keeping the canonical ID
  accepted and exposed as `root`. `--core-parameter NAME=VALUE` (repeatable;
  last occurrence per name wins) overrides the default FP32 value of a
  core-declared parameter for requests that omit it across all generation
  endpoints and in `/v1/models` `flare.core_parameters[].default`. Values are
  parsed as finite FP32 numbers (canonicalizing `-0.0` to `+0.0`), validated
  against the core's declared names and inclusive ranges before loading GPU
  resources (rejecting undeclared names and out-of-range values), and remain
  overridden by explicit per-request `core_parameters`. `--host` accepts numeric IPv4 or unbracketed
  IPv6 (`::1`). `--api-key-file` (`[server] api_key_file`, exclusive with
  `[server] api_key`) loads the bearer key from a file. `--allow-origin ORIGIN`
  (repeatable; overrides `[server] allowed_origins`) permits exact
  `http://host[:port]` or `https://host[:port]` browser origins for
  cross-origin WebSocket upgrades and unauthenticated state-changing HTTP
  requests (wildcards and `"null"` are rejected); `flare orbit run` forwards
  `--allow-origin` to rank zero. `--video-dir PATH` sets
  the directory storing `/v1/videos` job records and completed MP4 files
  (default: `[paths].video_dir`, else `~/.cache/flare/videos`).
  `--audio-voices-dir PATH` sets the directory storing `/v1/audio/voices`
  uploaded reference metadata and WAV files (default: `[paths].audio_voices_dir`,
  else `~/.cache/flare/voices`). `--adapter-dir PATH` (repeatable on `flare run`
  and `flare orbit run`; additive with `[paths].adapter_dirs` and
  `<core_cache>/adapters`) adds extra non-cache-managed directories of prepared
  adapter cores scanned alongside `<core_cache>/adapters` across single-host
  and multi-host serving ranks, with explicit CLI directories checked before
  configured directories and the managed cache. Cached adapters under
  `<core_cache>/adapters` can be listed and removed with
  `flare models adapters [ls|rm]`. Non-loopback listeners
  advertise `_ai-gateway._tcp.local.` unless `--no-advertise` or `[server]
  advertise = false` ([mDNS advertisement](api.md#mdns-advertisement)).
- **Idle sleep and wake-on-request.** `--sleep-on-idle DURATION|off`
  (`[server] sleep_on_idle`, default `off`) accepts `off` or a positive
  whole-second duration of at least `1s` (for example `5m`, `300s`, `1h`) and
  puts a VMM-sleep-capable server (autoregressive, multimodal, or
  pure-diffusion) to sleep automatically after that idle duration with no
  active HTTP, WebSocket, or background video generation requests.
  `--sleep-on-idle-level 1|2|auto` (`[server] sleep_on_idle_level`, default
  `auto`) selects level 2 on integrated unified-memory GPUs and level 1 on
  discrete GPUs. Enabling `--sleep-on-idle` (or `[server] sleep_on_idle`)
  implies `wake_on_request = true` by default unless `--no-wake-on-request` or
  `[server] wake_on_request = false` is explicitly set (used by Orbit
  multi-standby GPU sharing). `flare orbit run` forwards these flags to rank
  zero.
- **Host prefix cache and pool.** See
  [tiered prefix cache offload](prefix-cache-offload.md) and
  `flare-cli/src/cli.rs` for `--lossless-kv-compression off|cpu|gpu`,
  `--prefix-cache-memory`, `--prefix-cache-disk`, `--prefix-cache-disk-limit`,
  `--prefix-cache-max-age`, `--prefix-cache-drain-on-shutdown[=VAL]` (bare
  means `on`; value requires `=`), `--prefix-cache-pool ADDRESS` (`[prefix_cache]
  pool`: `unix:PATH`, `HOST:PORT`, or `tls:HOST:PORT`),
  `--prefix-cache-pool-ca FILE` (`[prefix_cache] pool_ca`, requires `tls:`),
  paired `--prefix-cache-pool-cert FILE` / `--prefix-cache-pool-key FILE`
  (`[prefix_cache] pool_cert`, `pool_key`, mTLS, requires `tls:`), and
  `--prefix-cache-pool-token-file FILE` (`[prefix_cache] pool_token_file`,
  bearer token, requires a network pool address).
  `--prefix-cache-background-batch-bytes` (`1M..=16M`, default `4M`) stays
  hidden until auto-derivation is qualified. Derived automatic host prefix-cache
  defaults (centralized `~/.cache/flare/prefix-cache`, discrete single-host warm
  DRAM, `compression = auto`, bounded shutdown drain, graceful degradation under
  `--memory-limit`) remain gated on Section 4 isolation qualification
  ([TODO.txt](TODO.txt)).
- **Disaggregated prefill delegation.** `--prefill-server URL` (repeatable,
  `[server] prefill_servers`) configures a Decode instance to delegate prompt
  prefill to one or more sibling Prefill `flare run` instances sharing the same
  centralized `flare selene` pool (`--prefix-cache-pool` with
  `--lossless-kv-compression off`, single-host serving). Pass
  `--no-prefill-server` on Prefill or standalone launches when `[server]
  prefill_servers` is configured in a shared `config.toml`, or place
  `prefill_servers` in a Decode-specific `--config` file. Optional
  `--prefill-handoff-policy fallback|strict` (`[server] prefill_handoff_policy`,
  default `fallback`) controls whether RPC or Selene claim failures fall back to
  local prefill or return HTTP `503`. Optional `--prefill-api-key-file PATH`
  (`[server] prefill_api_key_file`) sends a Bearer token when Prefill enforces
  `--api-key-file`. In `config.toml`, `prefill_handoff_policy` and
  `prefill_api_key_file` apply only when disaggregated prefill servers are
  active, leaving single-instance zero-argument `flare run <CORE>` unchanged.
  See [disaggregated serving](disaggregated-serving.md).

### Runtime memory limits

Hardware discovery classifies each visible GPU into one of three device memory
classes outside the serving policy engine:

- `discrete`: dedicated accelerator VRAM with separate host system RAM. Automatic
  serving budgets all free VRAM after the `64 MiB` driver margin and core
  `reserve_bytes`, allows automatic concurrency up to the core's prepared
  `max_active`, and resolves `--kv-cache-limit auto` to `memory`.
- `unified_dedicated`: dedicated unified-DRAM inference hosts (such as Linux
  DGX Spark or Jetson). Automatic serving budgets available unified DRAM after
  the `64 MiB` driver margin, core `reserve_bytes`, and scaled host service
  reserve (`min(2 GiB, total / 32) + 5%` above `16 GiB`), caps automatic
  concurrency at `min(max_active, 8)` (matching unified-DRAM bandwidth
  saturation while bounding continuation state, uploaded batch graphs, and
  unified Engram KV priority reservation), and resolves `--kv-cache-limit auto`
  to `memory`.
- `unified_shared`: unified-DRAM workstations shared with an interactive
  desktop (Windows integrated SM121, such as RTX Spark). When `--memory-limit`
  is omitted, the combined GPU and host budget starts at half of installed
  RAM, capped at 80% of initially free unified memory. Available unified
  DRAM after reserves and obtainable Windows commit bound every budget. Flare caps
  automatic concurrency at `min(max_active, 4)` and resolves
  `--kv-cache-limit auto` to `shared`
  (`max_sequence_tokens + (active - 1) * min(max_sequence_tokens, 32,768)`
  tokens plus private draft pages) so small models do not pin the entire
  budget at startup. Passing `--memory-limit greedy` or a numeric
  `--memory-limit` promotes concurrency and `--kv-cache-limit auto` resolution
  to `unified_dedicated` (`min(max_active, 8)` and `memory`).

`--kv-cache-limit auto` (default, `[memory] kv_cache_limit`) is a clean no-op
on `zero_kv` cores. `--kv-cache-limit memory` uses
remaining memory for KV; `context` caps useful
KV history (prompt + generated tokens) at one prepared context; `concurrency`
caps it at one context per selected active request (concurrency 3 uses three
contexts even on batch-4 graphs). Short requests share the pool in `context` mode. History caps round each context up
to logical pages plus required private draft-page storage using the prepared
ceiling before fitting physical memory, bounded by available memory and virtual
extents. Minimum floors: one history page plus draft storage per active request
in explicit capped modes, and `8,192` tokens/request (clamped to
`max_sequence_tokens` in `shared` mode) in `memory` and `auto` modes; smaller pools
fail startup. A positive integer, such as `--kv-cache-limit 262144`, targets
that many total tokens across the shared physical KV pool, including private
draft storage. It rounds down to complete logical pages and uses fewer pages
when memory or a prepared extent limits capacity. A value too small for the
selected requests and their draft pages fails startup. A numeric limit below the
prepared prefill chunk size is rejected before GPU allocation.

When `--max-concurrency` is omitted, automatic concurrency fitting sheds
concurrency from the device-class ceiling down to `min(2, ceiling)` before
cutting sequence length: above concurrency 2, resident deployments require
`max_sequence_tokens + (active - 1) * min(max_sequence_tokens, 8,192)` KV
tokens (clamped to any active ceiling and virtual extent) and `DEVICE_POOL`
deployments require `min(max_sequence_tokens, 131,072)` KV tokens (unless an
explicit `--pool-vram` is set). At concurrency 2, Flare holds two slots while
allowing KV capacity to shrink down to the `8,192`-token/slot floor (and
engaging guarded `--kv-cache-extend auto` on discrete GPUs), dropping from 2 to
1 only if two slots cannot fit their minimum state rows, pool minima, and KV
floor. Multi-deployment selection likewise prefers a resident deployment that
fits `min(max_sequence_tokens, 131,072)` KV tokens at concurrency `>= 2` over
falling back to weight offloading (`DEVICE_POOL`, `AsyncTransfer`, or
`MappedHost` weights), while ranking 1-slot survival retries behind multi-slot
deployments.

When sizing device pools automatically, Flare first budgets for 131,072 shared
KV tokens (128 Ki), up to the selected mode and prepared extent. Mandatory pool
staging and execution storage take precedence when VRAM is tight. Additional
VRAM grows the device pools, and any remainder can grow KV up to its limit.
An explicit token count replaces the 128 Ki preference. With a numeric target,
an explicit `--pool-vram` remains an upper bound on the device pool. With a
named KV mode, an explicit `--pool-vram` retains its existing sizing policy.
When the full expert pool and 128 Ki KV fit together, both retain their
usual allocation and remaining space can grow KV. CLI and configuration values
for `max_concurrency` fix the request count. On a single discrete GPU, Flare can
estimate the starting count from the core's graph records and compiled kernels,
then verify the fit on the GPU while reusing resident weights as it adds graph
variants. A graph set that exceeds the available budget can require a cold
retry. Prefix checkpoints borrow shared KV backing under shared eviction
policy in all modes.

On RTX Spark workstations running Windows (`unified_shared`, integrated SM121),
the initial budget is `min(50% of installed RAM, 80% of free unified memory)`.
Flare measures free memory before CUDA context creation and bounds it by
CUDA-visible capacity and available Windows commit. All integrated ranks on
the host share this budget. If Windows cannot report installed RAM, Flare
starts at 50% of free unified memory.

With 32 GiB installed, the initial budget stays at 16 GiB while at least
20 GiB is free. With 16 GiB free, the 80% ceiling limits Flare to 12.8 GiB.

Automatic single-host selection retries at the next multiple of 5% of free
memory above the initial budget, then in five-point steps through 80%.
If the initial choice offloads weights, Flare keeps that plan unless a
resident deployment meets the preferred KV target without a single-request
retry. For an explicit token target, the preferred fit includes up to 1 GiB
for the automatic disk embedding row cache. The minimum fit still allows a
smaller cache. Explicit embedding cache sizes take precedence.

If nothing fits initially, Flare tries both resident and offload
deployments. It keeps the first usable budget for each deployment while
looking for a multi-request fit at the preferred context. A resident plan
meeting that target ends the search. Pinning a deployment with
`--deployment` skips the comparison.

`--memory-limit greedy` uses available memory after the usual reserves without
the shared-workstation ceiling and promotes automatic concurrency and KV
policy to `unified_dedicated`. This is the default on discrete GPUs and
dedicated Linux unified-memory hosts, including DGX Spark. Set
`limit = "greedy"` under `[memory]` to persist that choice. The command line
overrides both `[memory] limit` and `[memory] reserve`.

`--memory-limit 30g` caps Flare at `30 GiB` per selected GPU (weights, graphs,
scratch, state, caches); `-30g` leaves `30 GiB` free at startup; `0.8` budgets
80% of CUDA-visible total memory (not free memory; other processes still limit
supply). Occupied sizes must be positive. Both occupied sizes and reserves
require a suffix, with no space after `-`. Bare fractions must lie in `(0, 1]`.
Both `--memory-limit -30g` and `--memory-limit=-30g` work. The separate
`[memory] reserve` setting also accepts an integer byte count without a suffix.

`B` denotes whole bytes. `K`, `M`, `G`, and `T` denote successive powers of
1024 and accept an optional `B` or `iB`. These larger units allow decimals
with digits on either or both sides of the point (`.5kB`, `1.mIb`). Sizes
round down to whole bytes. A positive size below one byte, a decimal point
in a byte count with `B` or no suffix, or a result outside the unsigned 64-bit
range is invalid. Suffixes and the keywords `greedy`, `auto`, `memory`,
`context`, and `concurrency` are ASCII case-insensitive.

A numeric `--memory-limit`, numeric `[memory] limit`, or configured `[memory]
reserve` replaces the workstation ceiling, default serving reserve, `64 MiB`
driver margin, and integrated-GPU reserves. An explicit `0.5` therefore allows
more memory under pressure than the automatic RTX Spark budget on Windows.
Integrated GPUs charge resident host tables,
embedding row caches, and prefix-cache host pools once per host against the
same physical budget. Occupied caps below fixed resources fail pre-load; the
loader reconciles observed footprint post-graph-upload (NVML on discrete GPUs;
Linux `MemAvailable` on integrated GPUs). Pools stay fixed during serving. On
Linux integrated GPUs, `Plan cache` appends `/proc/meminfo` `MemFree /
MemAvailable / Cached`, warns on stderr when memory-limited with `MemAvailable
- MemFree > 10 GiB`, and attaches those counts (with a `drop_caches` hint above
`4 GiB`) to `CUDA_ERROR_OUT_OF_MEMORY` during CUDA context creation. On Linux
hosts holding RAM-resident embedding tables (private anonymous or
`--embedding-table-share-directory` `memfd` mappings) or a nonzero embedding
row cache, startup inspects swap after catalog load and host prefix-cache
allocations complete: when swapped resident table pages are found in
`/proc/self/smaps`, Helios re-faults those mappings via `MADV_POPULATE_READ`
if cgroup-clamped host RAM retains at least `512 MiB` of headroom beyond the
swapped resident bytes, and warns on stderr if resident embedding tables or
process `VmSwap` (with a nonzero row cache) remain at or above `1 MiB`.
TP ranks agree on a shared backable capacity. Runtime memory flags are absent
from `ignition export` and `debug-serve`.

### Searching for published cores

```sh
flare models search
flare models search qwen --platform gb10
flare models search --platform gb202 --tp 2
flare models search --platform gb202 --tp 2 --topology multi-host
flare models search --platform gb300 --tp 2 --topology single-host
flare models search --gpus 1,2
flare models search --platform gb10 --tensor-parallel 4
flare models search qwen --all --json
```

`flare models search [QUERY]` (alias `flare models discover`) searches the
public Hugging Face catalog used by the Windows app. The catalog searches
repository names for `flare` and `hyperflare` and queries each
[model card tag](signing.md#make-a-core-discoverable-on-hugging-face)
separately. Each search returns up to 500 repositories. Flare combines
successful searches, removes duplicates and matches the query against any
part of the repository ID, ignoring case. Use `flare models list` for the
local cache.

A missing or null Hub download count appears as `Downloads not tracked`
(`"downloads": null` in JSON). Flare treats a reported zero as measured only
when the repository root lists one of Hugging Face's default tracking files
(`config.json`, `config.yaml`, `hyperparams.yaml`, `params.json` or
`meta.yaml`). Otherwise the zero also appears as untracked. Measured counts,
including `Downloads 0`, are numbers in JSON.

Before GPU filtering, search selects up to 50 matches. It lists positive counts
in descending order, then untracked repositories, then measured zeros. Within
these groups, search breaks ties by repository update time (most recent first)
and then by repository ID (ascending). If positive and untracked matches
together exceed 50, search reserves up to 25 places for untracked repositories.
Positive counts take the remaining places, and untracked repositories fill
any places left over.

By default, search uses the GPU platform detection from `flare download`
and shows single-GPU deployments. Use `--platform` to choose a target
without probing the host or `--gpus` to select visible GPU ordinals on one
platform. If detection cannot select one platform, browsing shows all
matches. An explicit TP request requires a detected or selected platform.

`--tensor-parallel N` (alias `--tp N`) requests exactly N ranks. With
`--gpus`, N defaults to the number of selected GPUs. An explicit N overrides
that count. Selecting multiple local GPUs requests a single-host deployment.
With one or no GPU indices and N greater than one, the platform sets the
default layout. Use `--topology single-host` or `--topology multi-host` to
choose a layout explicitly. Multi-host searches require at least two ranks
and accept at most one local GPU index.

| Selected platform | Default TP2 search target |
|---|---|
| `gb10`, `ga10b`, `gb10b` | Two hosts with one integrated GPU each |
| `gb300` | Two hosts with one GB300 each, including DGX Station searches |
| Other platforms, including `gb202` RTX cards | Two GPUs on one host |

For example, on a DGX Station with GB300 at ordinal 0 and two GB202 cards
at ordinals 1 and 2, `--gpus 1,2` searches for local TP2. `--gpus 0 --tp 2`
searches for a two-host GB300 deployment. On a host with two GB300 GPUs,
`--gpus 0,1` searches for local TP2. Search does not check peer
availability, transport support, local capacity or memory fit.

For TP1, search checks the platform revision or its `-tp1` fallback. For
larger N, it checks the platform revision and, if no matching deployment
is listed, the exact `<platform>-tp<N>` revision when present. To download
a match on a separate revision, select it with `ORG/MODEL@REVISION`.
Search checks each deployment's rank files against the
[exporter's naming convention](signing.md#make-a-core-discoverable-on-hugging-face).
Use `--all` to include other matches and see why they were excluded. If
neither revision confirms a match, the CLI favors a revision listing the
requested rank count with uncertain layout or platform. An unreadable
revision leaves availability unknown even if the other revision lists
only incompatible builds.

`--json` reports `platform`, `tensor_parallel` and `topology` (null without a
target), whether results are `filtered`, whether `single_gpu_only` is active,
the number of matches `hidden` and a `models` array. Each entry gives the
repository `id`, the target's `published_build` status (`single_gpu`,
`single_host`, `multi_host`, `unavailable` or `unknown`), a `reason` and the
`deployments` observed on the target revision. Each deployment lists
its ID, rank count, platform and topology. An unknown platform or topology
is null. A different platform's `revision` may supply display metadata.
When the Hub reports an update time for the displayed revision, the terminal
shows its UTC date as `Hub updated YYYY-MM-DD`. JSON preserves the full
timestamp in `revision_updated_at` or an empty string if unavailable.
`revision_bytes` sums the sizes of all files on that revision when available.
Search reads unverified metadata only. It neither downloads core payloads
nor grants publisher trust. Use [`flare plan`](#serving-plans) to estimate
memory needs after downloading a core.

### Downloading published cores

```sh
flare download ORG/MODEL --gpus 0,1,2,3
flare run ORG/MODEL@gb202 --filename model.safetensors --gpus 0,1,2,3
```
Repositories hold prepared cores on GPU platform revisions such as `ad102`,
`ga100` and `gb202`. Auto-detection queries PCI IDs via NVML in a short-lived
process without initializing CUDA, and treats empty, whitespace, or
leading-negative `CUDA_VISIBLE_DEVICES` masks as hiding all GPUs. When NVML
omits PCI or capability data, is unavailable, or reports zero devices,
detection falls back to CUDA driver compute capability for `ga10b` and
`gb10b`. Select GPUs of one platform or pass `--revision`, which also works
without GPUs.

If the Hub returns HTTP 404 for an exact platform name in
[`PLATFORMS`](../helios/src/core/naming.rs), Flare tries `<platform>-tp<K>`
in descending order through `-tp1`. Flare starts at the largest requested
`--tensor-parallel` size. Without that option it starts at the number of
GPUs selected with `--gpus` or the detected compatible GPU count, with a
minimum of one. A successful lookup or an error other than HTTP 404 stops
the search.

Primary selection ignores SHA-256 blobs and `*-data-NN-of-NN.safetensors`
companions (multiple primaries need `--filename`); companions resolve from the
primary's directory at the pinned commit. `--rank N` fetches only rank `N`'s
payload closure for a single `--tensor-parallel` deployment (payload-format
cores only; rejected when multiple `--tensor-parallel` sizes are selected or
`N >= tensor_parallel`) without updating the default `refs/<model>` selection.
Local paths (existing, absolute, `./`, `../`, or `.safetensors`) reject
download flags.

- **Publisher import.** Unknown signing keys trigger fetching `publisher.json`
  from the resolved commit and verifying signed metadata before downloading
  companions. Interactive namespace confirmation saves the profile under
  `imported` (separate from `trusted` execution approvals); unattended runs
  require `--publisher-keys`.
- **Transport and user HF cache.** `flare/src/hub.rs` owns HTTP/2 striping,
  concurrent file transfers (up to 8 file workers, or 4 on hosts with less than
  `16 GiB` of total RAM, ordered largest first), range resume, backoff, and
  progress. File identity always comes from the repository origin (never CDN
  redirects); tokens never go off-origin; SHA-256 ETags quarantine/retry bad
  bytes once, while opaque ETags leave signed core verification authoritative.
  Matching complete files in `[paths] hub_cache` (default
  `~/.cache/huggingface/hub`) at the pinned commit snapshot or the repository's
  content-addressed `blobs/` store (verified by size + LFS SHA-256 or Git blob
  hash) are adopted read-only into transport (via Linux `FICLONE` copy-on-write
  reflink when supported, falling back to a streaming copy) without mutating or
  locking the user cache (`--offline` skips it).
- **Updates and offline bound records.** Local exports have no Hub origin.
  Unqualified Hub-origin `MODEL` checks its recorded repo/revision on
  `flare run` unless `--offline`, rejects model-ID changes, and keeps the
  default unchanged on failure (`MODEL@VERSION` and paths stay pinned).
  Downloads record the authenticated envelope SHA-256 in `sources/`; `--offline`
  requires a matching bound record (rejecting unbound/mismatched records, never
  reading HF snapshots), and requesting another TP size never falls back to an
  older commit.

### Core snapshots

`ignition export MODEL` writes an immutable directory-form core under
`~/.cache/flare/cores` (`blobs/`, `models/<key>/<version>/`, `refs/`,
`sources/`, `staging/`, `locks/`) with hardlinked content-addressed blobs and
prints the entry path (plus validated `--repo-id` or recipe `export_repository`
without modifying the entry). `ignition convert CACHE_ENTRY --form packed
--output FILE` (or `--output DIR`) converts without GPU or signing key
(`--output` refuses existing paths; hardlinks on same filesystem). Conversion
accepts payload cores only and rejects logical-resource containers, while
serving accepts payload format 2 and signed format-4/6 containers
([core format](core-format-design.md),
[re-exporting with cached weights](model-preparation.md#re-exporting-with-cached-weights)).

Private S3 archive storage uses `s3://flare-models-555824081510-us-west-2/`
(`us-west-2`): public access blocked, bucket-owner enforced, S3-managed AES-256
at-rest encryption (separate from zstd level-3 executable framing), with
incomplete multipart uploads expiring after 7 days (completed objects do not
expire). Upload packed single-file cores via `uv run scripts/s3_upload.py` (see
`--help` for `--threads`, `--part-size-mib`, `--profile`, `--region`,
`--dry-run`).

### Editing core frontend metadata

`ignition edit CORE --output PATH` writes a development-signed copy replacing
`--served-model-name` and/or `--chat-template` (UTF-8 Jinja validated for syntax
and message boundaries; non-Jinja prompt encoders reject template edits). At
least one edit is required, `--output` must not exist, unchanged companions
hardlink on the same filesystem without rehashing weights or recompressing
executables, and output always uses the local development key beside the config
file regardless of `[publishing]` (promote via `ignition sign`).

### Signing and local development

All exported cores are signed with zstd-compressed executables; there is no
unsigned mode or blanket approval for development keys. Set all three
`[publishing]` fields (`signing_key` owner-only Ed25519 PKCS#8 PEM,
`namespace`, `official_source`) for production exports; otherwise Ignition
creates `development-signing-key.pem` and `development-publisher.json` beside
`config.toml` (`local-development`). Online loads fetch `publisher.json` from
signed `official_source` and unconditionally reject revoked/unlisted keys.
First use requires interactive namespace/license consent or both
`--dangerously-approve-key` and `--dangerously-accept-publisher`; revoke with
`flare trust revoke`. `ignition relocate-weights CORE --weight-repo
[ORG/NAME]@COMMIT --output DIR [--prefix PREFIX]` rewrites only unsigned
`flare.locations` in a directory-form payload core so companions under `PREFIX`
(default `weights/`) reference a pinned 40-character lowercase commit SHA in
the same (`@COMMIT`) or another (`ORG/NAME@COMMIT`) Hub repository: signed
bodies and Ed25519 signatures stay unchanged, no signing key is needed, and
relocated companions are omitted from `DIR`. On acquisition, Flare downloads
referenced companions from that target, verifies every byte against signed
`PayloadDescriptor.id` SHA-256, and clears the external hint in the installed
offline cache entry. See [production signing](signing.md).

### 3.3 Configuration file

Default path: `~/.config/flare/config.toml` (`--config PATH` overrides; absent
default supplies no overrides; missing explicit path or invalid setting fails;
`--help` skips config). On first export, `ignition/cli/config.py::write_initial()`
writes commented defaults only for the "Emitted by `write_initial()`" keys
below; additional optional keys are accepted when added manually:

| Section | Emitted by `write_initial()` | Additional optional keys |
| --- | --- | --- |
| `[publishing]` | *(empty table header)* | `signing_key`, `namespace`, `official_source` |
| `[server]` | `host`, `port`, `api_key`, `thinking_token_budget` | `api_key_file` (exclusive with `api_key`), `allowed_origins` (list of exact `http://` or `https://` browser origins), `advertise` (`flare run` disables mDNS if `false`; desktop advertises only if `true`), `scheduler_policy` (`balanced`, `throughput`, `interactive`), `cuda_stream_priority` (`normal`, `high`, `low`), `scheduler_checkpoint_extra_work_fraction` (backward compat), `sleep_on_idle`, `sleep_on_idle_level`, `wake_on_request`, `prefill_servers` (list of `http://` or `https://` Prefill URLs), `prefill_handoff_policy` (`fallback`, `strict`), `prefill_api_key_file` |
| `[defaults]` | `model`, `max_concurrency` | `embedding_table_storage` (`auto`, `ram`, `disk`) |
| `[preparation]` | `compile_workers`, `autotune_effort` | `checkpoint_token_file`, `checkout` |
| `[memory]` | `reserve` | `limit` (size, reserve, fraction, or `greedy`, exclusive with `reserve`), `kv_cache_limit` (`auto`, `memory`, `context`, `concurrency`, or tokens), `pool_vram`, `pool_ram` (`0`, `12G`, `-8G`, `0.25`), `kv_cache_extend` (`off`, `auto`, `ram`, `512k`, `2M`) |
| `[prefix_cache]` | *(omitted)* | `memory`, `background_batch_bytes` (`1M..=16M`), `disk_limit`, `drain_on_shutdown`, `max_age`, `compression`, `pool`, `pool_ca`, `pool_cert`, `pool_key`, `pool_token_file` (`deny_unknown_fields` in native Flare) |
| `[models.<name>]` | *(omitted)* | `max_concurrency`, `served_model_name`, `embedding_table_storage` |
| `[paths]` | `hub_cache`, `kernel_cache`, `core_cache`, `export_staging`, `cuda` | `prefix_cache`, `video_dir`, `audio_voices_dir`, `audio_default_voice` (default reference WAV for `voice_cloning: true` speech cores), `adapter_dirs` (list of additional non-cache-managed adapter directories scanned alongside `<core_cache>/adapters`), `embedding_table_share` (and alias `package_cache` only when `core_cache` is absent) |
| `[roce]` | *(omitted)* | `devices` (at most 4 RDMA device names; absent: every eligible device), `traffic_class` (`0..=255`, DSCP << 2 \| ECN; absent: 0) (`deny_unknown_fields` in native Flare) |
| `[updates]` | *(omitted)* | `auto` (`true` or `false`; overrides standalone background auto-updates for installations carrying `install.json`; `deny_unknown_fields` in native Flare) |
| `[doctor]` | *(omitted)* | `disable_pcie_relaxed_ordering_failure` (boolean, default `false`; `deny_unknown_fields` in native Flare) |

Ignition enforces this static schema strictly and rejects unknown sections or
keys. Native Flare reads `[server]`, `[memory]`, `[defaults]`
(`max_concurrency`, `embedding_table_storage`), `[models.<name>]`
(`max_concurrency`, `served_model_name`, `embedding_table_storage`),
`[prefix_cache]`, `[paths]` (`prefix_cache`, `core_cache`, `video_dir`,
`audio_voices_dir`, `audio_default_voice` on `voice_cloning: true` speech cores,
`adapter_dirs`, `embedding_table_share`, read-only `hub_cache`), `[roce]`,
`[updates]`, and `[doctor]`, ignoring unused keys everywhere except
`[prefix_cache]`, `[roce]`, `[updates]`, and `[doctor]`, which enforce
`deny_unknown_fields`. The desktop `flare` controller (`flare/src/settings.rs`,
`flare/src/controller.rs`) parses and validates the full schema and forwards
`[server] scheduler_policy`, `[server] cuda_stream_priority`, `[memory]`, `[defaults] embedding_table_storage`,
the advisory `[paths] embedding_table_share` (attached only when effective
storage is `ram`), `[models.<name>] served_model_name`, and `[models.<name>]
embedding_table_storage`. `[roce]` applies to multi-host serving ranks, core
distribution, the agent's fabric transfers, `flare doctor`, and Ignition
preparation on the host; it has no command-line flag and is never forwarded to
other ranks ([RoCE devices and traffic class](multi-host.md#roce-devices-and-traffic-class)).
`[models.<name>]` matches signed canonical IDs and aliases independently of
filename or `--served-model-name` (conflicts error unless overridden by
`--max-concurrency`, `--embedding-table-storage`, or a differing desktop
`RuntimeSettings.embedding_table_storage`). On `orbit run`, host `[memory] limit` or `[memory] reserve` applies
when neither flags nor a saved group set `--memory-limit` and never persists
into saved group definitions. Sampling defaults and bounds, and any declared
reasoning-effort vocabulary with its served default, come from core metadata
(only `[server] thinking_token_budget` is configurable).

To suppress the PCIe Relaxed Ordering preflight failure in `flare doctor` and
`flare run` on a host where PCIe Relaxed Ordering is enabled intentionally, add
this table to `config.toml`:

```toml
[doctor]
disable_pcie_relaxed_ordering_failure = true
```

### 3.4 Configuration boundaries

| Setting | Owner or derivation |
| --- | --- |
| Checkpoint, TP & concurrency | `MODEL`; `--gpus` count else smallest fitting TP; `--max-concurrency` > `[models.<name>]` > `[defaults]` > recipe; `--image-concurrency` = `min(4, max_concurrency)` |
| Context, KV & prefix cache | Smaller of prepared ceiling and physical KV pool (after fixed memory, reserves, `--kv-cache-limit`, virtual extents); GPU prefix cache borrows KV backing on demand under extra-work allowance |
| Headroom & margin | Prep: `1 GiB` (`128 MiB` if all GPUs `<= 16 GiB` Linux integrated SoCs) + `128 KiB`/token above `4,096`; serving margin: `64 MiB` |
| Live state, buckets & tuning | One null row + recipe rows/slot; `1..=max_concurrency` rounded to recipe buckets; recipe defaults overridden by `--prefill-chunk-size`, `--no-mtp`, `--mtp-*`, `--compile-workers`, `--autotune-effort`, `--tuning-gpus`, `--compile-gpus` |
| RoCE devices & traffic class | Each host's `[roce] devices` and `traffic_class`; otherwise every eligible device and class 0. Ranks must agree on the class |
| Toolkit, API key & sampling | `[paths] cuda` else non-Windows `CUDA_HOME` -> `/usr/local/cuda`; `--api-key-file` > `[server] api_key` (excluded from cores); recipe defaults + optional clamping ranges |

## 5. Command behavior

### 5.1 `ignition export` & 5.2 `flare run`

- **`ignition export`** resolves `MODEL`, plans GPUs via NVML, downloads
  missing weights, prepares graphs, and publishes an immutable cache entry
  under `paths.core_cache` (staging in `[paths] export_staging`). Failures
  publish nothing; `SIGINT`/`SIGTERM` exit immediately. Exit codes: `0`
  success, `2` usage, `3` fetch, `4` capacity, `5` preparation.
- **`flare run`** verifies signed metadata and mandatory frontend/module-global
  hashes (adding weights and embedding planes under `--verify-weights`),
  initializes GPUs, loads resources, sizes caches, starts HTTP, and manages
  mDNS. On Linux single-process `TP > 1`, right after GPU init and before
  allocation, it checks `/proc/driver/nvidia/params` and IOMMU (not ACS);
  failures on non-NVLink pairs abort directing the operator to `flare doctor`
  unless `--bypass-performance-check` is passed. When mapped-host VMA setup
  overlaps with device weight uploads, `Allocate model memory` appends
  `(overlapping)` to its host-size summary; kernel, graph, embedding, cache,
  and prefix-cache stages that run alongside mapped-host weight loading replay
  in canonical stage order after `Load weights` completes with a
  ` · overlapped` detail suffix and their original measured elapsed times.

### Serving plans

`flare plan CORE [--json]` previews a single-host launch on the visible GPUs.
Use the same placement, memory and policy settings as `flare run` to compare
automatic placement with an explicit choice. The parser rejects options for
launching peers, granting trust, configuring API credentials or media directories,
advertising the server and changing startup diagnostics.

```sh
flare plan model.safetensors
flare plan model.safetensors --gpus 0,1 --max-concurrency 4 --json
```

The command accepts local paths, installed `MODEL[@VERSION]` names, cached Hub
repositories, and uncached Hugging Face repositories (`ORG/NAME[@REVISION]`).
For local and cached cores, it keeps the installed version, verifies signed
metadata, and uses the same isolated hardware probe and deployment selector as
`flare run`. For uncached Hugging Face payload-format cores, it queries the
revision file listing and fetches only the primary container's signed metadata
tensors using bounded HTTP `Range` requests, refusing responses that ignore
`Range` (such as HTTP 200 OK) without downloading bulk weights or modifying the
core cache or trust store. Use `--offline` to restrict planning to local or
cached cores and skip online publisher checks. By default, planning verifies
signed metadata. `--verify-weights` also reads and hashes stored payload data
and is rejected for uncached remote repositories because weight payloads are not
downloaded. Planning never downloads bulk weights, changes the default version,
grants execution trust, creates serving contexts or starts a listener. Use
`flare download` to materialize a core locally and
`flare orbit run CORE --dry-run` for multi-host placement.

The report identifies the core, its publisher, and the cached or remote Hub
revision and commit when recorded. For uncached remote repositories, it also
reports the selected deployment's download closure in bytes and file count. It
describes the selected deployment, other deployments the selector considered,
and why they ranked lower or failed a constraint. Pinning a deployment bypasses
that comparison. GPU ordinals follow rank order. For automatic placement across
multiple GPUs, `used_nvlink_clique` reports whether all selected GPUs have
direct NVLink connections. The value is null when the planner did not make that
choice.

The serving section shows the scheduler, bind address, idle sleep level, wake
policy and prefix-cache offload settings. The CLI and config lines list
overrides. JSON includes the source of each reported option in
`setting_sources`. Credentials, private directory names and pool addresses
are omitted.

For payload cores, the pre-context feasibility check estimates concurrency,
speculative verification widths, embedding storage and cache capacity. Use
`--json` to compare the following values across runs.

- `source` identifies the publisher and cached or remote Hub origin. For
  uncached remote repositories, it sets `remote` to `true`, reports the
  selected deployment's download closure in `download_bytes` and
  `download_files`, and reports the HTTP `Range` response payload bytes
  received from the primary container in `metadata_bytes_transferred`. These
  four fields are omitted for local and cached cores.
- `deployment_candidates` gives the selector's outcome and reason for each
  candidate it evaluated.
- `memory_limit` records the requested setting or `null` for automatic sizing.
  Each entry in `ranks` gives the memory snapshot, fixed weights, effective
  `occupied_limit_bytes` and remaining cache and pool budget for that GPU.
  Integrated ranks share the occupied limit. A free-memory reserve appears
  as headroom and leaves `occupied_limit_bytes` null.
  `estimates.memory` gives the reserves, host
  allocations and embedding budget used in the calculation. Its
  `embedding_promotion` field gives the number of complete tables in RAM and
  the next cache budget that would allow another table to fit.
- `estimates.cache` gives execution and snapshot rows, device pool bounds and
  sizes per rank, and per-rank KV, state and transfer bytes. Snapshot rows
  alias KV storage. On unified memory the async device reserve already
  includes host pools and bounce buffers.
- `estimates.device_kv_tokens` counts shared logical pages once across all
  ranks, including draft storage. The KV preference guides device pool
  sizing. The minimum takes precedence when it exceeds that preference.
  `estimates.host_kv_tokens` estimates extra capacity assuming compatible
  host-backed CUDA virtual memory. On discrete GPUs, the host budget reserves
  prefix-cache and input storage, fixed mappings and mandatory embedding
  allocations before sizing KV extension and transfer pools. An explicit row
  cache size or a request to keep scales in RAM reserves that space even with
  automatic table placement. If a smaller transfer pool frees GPU memory for
  KV pages, the preview uses the revised page count to estimate host KV and
  the remaining budget for embedding tables.

Graph upload, host allocation limits, table promotion and memory use by other
processes can change the final sizes. A failed pool or cache calculation
stops the preview. Legacy cores report placement after basic option and device
checks. They skip payload-specific cache, concurrency and speculative graph
validation. Use `flare inspect` to read prepared limits on a machine without a
compatible GPU.

### 5.3 `flare inspect`

Shared with `flare models inspect`. Existing, absolute, `./`, or `../` paths
take precedence over `MODEL[@VERSION]` even with `@`. Verifies signed index and
companion layout offline without weights, executables, CUDA, or consent prompts.
Multi-deployment cores need `--deployment ID` or a unique `--tensor-parallel N`.
If both are supplied, `flare inspect` rejects a size that conflicts with the named
deployment. `flare run`, `flare orbit run`, and `flare orbit push` also accept
`--deployment ID` on payload cores and otherwise select automatically from
hardware memory and serving flags. `--rank N` inspects one rank. Additive
flags: `--memory-map`, `--graphs`, `--frontend`, `--all`, `--json`, `--plain`,
`--unverified` (primary metadata only; conflicts with `--publisher-keys` /
`--trust-store`). Declaring `DEVICE_POOL`, `async_transfers`, `external_extents`,
tuning graphs, or persistent workers adds dynamic-pool output in text and JSON.
The Model panel lists each captured MTP draft depth with the batch capacities
of its speculative graphs (`draft depths`; JSON
`speculation.captured_draft_depths`, read from the first inspected rank;
unverified payload inspection omits it).
Speculation widths and draft depths are independent: packed verification can
capture shallower graphs at small batch capacities. With speculation enabled,
`--mtp-draft-tokens N` limits each graph shape and sampling mode to its deepest
eligible draft depth at or below `N`, and each retained lifecycle or width-one
speculative batch capacity `B` requires a wider speculative graph when `2 × B`
fits the selected verification token capacity.

### 5.4 `flare doctor`

Checks Linux host preflight readiness (`flare doctor [--gpus N[,N...]] [--json | --plain]`)
via NVML without creating a CUDA context:

- **Linux PCIe `TP > 1`** (`not_applicable` if all selected pairs have NVLink):
  `/proc/driver/nvidia/params` (`EnableResizableBar: 1`, `RegistryDwords` with
  `ForceP2P=0x11`, `RMForceP2PType=1`, `RMPcieP2PType=1` or `2`,
  `GrdmaPciTopoCheckOverride=1`);
  IOMMU `off` or `identity` (`/sys/bus/pci/devices/<bdf>/iommu_group/type`,
  fallback kernel cmdline); and PCIe ACS (`0x000d`: `ReqRedir`, `CmpltRedir`,
  `UpstreamFwd`, `EgressCtrl` disabled on bridges from selected GPUs' lowest
  common ancestor downward; reading `/sys/bus/pci/devices/<bdf>/config` needs
  `CAP_SYS_ADMIN`, else `unverified` suggesting `sudo flare doctor`).
- **Optional PCIe Relaxed Ordering.** When the NVIDIA parameters are readable,
  `EnablePCIERelaxedOrderingMode` set to a non-zero or unrecognized value can
  cause stale GPU-to-host reads on some platforms. `flare doctor` fails and
  recommends setting `options nvidia NVreg_EnablePCIERelaxedOrderingMode=0` and
  reloading the driver or rebooting, and `flare run` Linux PCIe `TP > 1`
  preflight rejects the host unless the setting is disabled, suppressed in
  `config.toml`, or bypassed with `--bypass-performance-check`. If enabled
  intentionally, set `disable_pcie_relaxed_ordering_failure = true` under
  `[doctor]` in `config.toml` (default `false`). This suppresses only the
  failure status, not the observation.

  In `--json`, the `checks` entry with `id` `nvidia.enable_pcie_relaxed_ordering_mode`
  has `expected: null` and `actual` equal to the observed non-empty string (for
  example, `"1"`, `"0x1"`, or `"0"`), or `null` if the key is absent or empty.
  A non-zero or unparseable value yields `status: "fail"` and a `remediation`
  string (pointing to `flare doctor`, the `NVreg_EnablePCIERelaxedOrderingMode=0`
  modprobe option, and the `[doctor]` opt-out snippet) unless suppressed, which
  sets `ok: false` and exits nonzero under the unchanged `ok` (no `Fail`)
  exit-code contract. When the value is `0`, absent/empty, or suppressed by
  config, the status is `"not_applicable"` and `remediation` is `null`;
  `detail` identifies an absent key or a suppressed failure. With all required
  checks passing and no warnings, the human summary is `FAIL` when unsuppressed
  (exiting nonzero) and `PASS` (with `ok: true`, exiting 0) when `0`, absent,
  or suppressed.
- **Linux GB10 / RTX Spark N1X ConnectX-7** (independent of `--gpus`;
  `not_applicable` without PF `15b3:1021`): checks driver, active links,
  RoCEv2 GIDs, IPv4 prefixes, and MTUs (warns on missing driver/link/GID,
  `/0` or `/32`, network/broadcast addresses, overlapping non-link-local
  subnets, or link-local IPv4 without LLDP-confirmed direct peer; MTU 9000
  direct vs 1500 ring/switched). Applies the host's `[roce] devices` as serving
  does, naming the active devices it excludes and warning on a listed device
  serving cannot use, and states the `[roce] traffic_class` of the queue pairs.
- **Linux Transparent Hugepages (`host.thp`)** (runs on all Linux hosts,
  independent of GPU count or interconnect; omitted when
  `/sys/kernel/mm/transparent_hugepage` is absent): reads `enabled`, `defrag`,
  and `hpage_pmd_size` (validated against the kernel base page size with
  2/32/512 MiB fallback for 4/16/64 KiB pages when `hpage_pmd_size` is absent)
  and, on large-PMD hosts (`> 2 MiB`), `hugepages-2048kB/enabled` and
  `hugepages-{pmd_kb}kB/enabled`. Reports `unverified` when `enabled`/`defrag`
  cannot be read or `hpage_pmd_size` is invalid; `warn` (never `fail`) when
  THP is disabled or unrecognized, when synchronous defrag prevents parallel
  non-blocking `MappedHost` pre-faulting, when a large-PMD host uses `defer` or
  `defer+madvise` (waking `kcompactd`), or when a large-PMD host with per-size
  mTHP sysfs has `hugepages-2048kB` inactive for the active `MADV_HUGEPAGE`
  policy; and `pass` otherwise. Warnings include a host-wide
  `/etc/tmpfiles.d/flare-thp.conf` remediation (including `hugepages-2048kB`
  only when per-size mTHP sysfs is present on a large-PMD host).
- **Output.** JSON statuses `pass`, `fail`, `warn`, `unverified`,
  `not_applicable`; only `fail` exits nonzero. Non-Linux hosts report
  `not_applicable` and exit 0.

## 6. Capacity errors

Infeasible plans fail pre-load naming required vs available per-GPU memory
(weights + graphs + live state + `8,192` tokens/request minimum pages) and
single-option fixes (lower `[memory] reserve`, lower `--max-concurrency`,
`--no-mtp`, or more GPUs). Mid-preparation OOMs, invalid GPU counts, and HTTP
admission rejections use the same contract naming the limit and setting. During
serving deployment selection, automatic concurrency rejects a deployment for
insufficient capacity only if a single request also exceeds the budget.

## 7. Caches and model resolution

Compiled kernels, autotuning cache, and FlashInfer JIT builds live under
`[paths] kernel_cache` (default `~/.cache/flare/kernels`), keyed by checkpoint
revision, recipe version, GPU, and settings. FlashInfer workspaces hash each
installation's resolved path (`ignition/cli/environment.py`), isolating
editable checkouts sharing a version and architecture. On Linux, Helios persists
warm graph-duration priors (including per-context speculative bins and
prefill/mixed context slopes) under `~/.cache/flare/scheduler-costs`, scoped by
core digest, GPU topology, executable, driver, resolved embedding-table storage, and graph catalog
(`--no-scheduler-cost-cache` disables reads and writes).

`MODEL` resolves in order: (1) existing directory, (2) `org/name[@rev]` matched
case-insensitively against declared Hub sources, (3) alias. With
`CheckpointOverlay(manifest, schema, assets_subdir, required_files)`
declarations: local directories check MXFP4-CSF `manifest.json` before overlay
manifests; remote declared overlay repos at non-pinned revisions check their
declared overlay manifest filenames first and match parsed manifests against
every declared overlay sharing that filename, while undeclared repos probe root
`config.json` and `model.safetensors.index.json` first (falling back to root
`model_index.json` for plain Diffusers checkpoints only when `config.json` is
absent; a root `config.json` always takes precedence and disables Diffusers
component aggregation) and check overlays only when root metadata is absent,
matches an architecture whose recipes declare overlays, or names an
architecture no plain recipe supports (so supported plain architectures make no
extra Hub requests). Missing repositories or revisions
fail immediately without overlay probes; when an unpinned or mutable revision
resolves its first metadata file to a 40-hex commit SHA, subsequent metadata
downloads in that resolution pin to that commit. Matching overlay manifests
require `schema == overlay.schema` and a nonempty `files` list of canonical
relative paths with positive byte sizes; carrier `config.json` and the
safetensors index read from `overlay.assets_subdir` (or checkpoint root when
empty), `Recipe.inspect_replacement(metadata_dir, replacement)` receives
`overlay.assets_subdir` when nonempty (matching MXFP4-CSF's `metadata/`, not
the overlay root holding `overlay.manifest`), and conflicting `assets_subdir`,
omitted `files`, or missing carrier metadata raises a usage error. Pre-download
verifies manifest and carrier index metadata, while local/post-download checks
verify every required file, declared file size, and non-empty carrier shard.
Plain Diffusers checkpoints resolved via `model_index.json` match `_class_name`
against declared recipe architectures, derive component subdirectories
dynamically from `model_index.json` (rejecting invalid or multi-segment names),
aggregate indexed and single-file `model`/`diffusion_pytorch_model` safetensors
weights once per component directory without downloading tensor payloads (and
with zero Hub size queries on warm local snapshots), validate `model_index.json`
and any present component indexes/shards pre-download, and verify all declared
component directories and weight-bearing shards on local or post-download
completeness checks (overlays and MXFP4-CSF containers never fall back to
`model_index.json`).
For local directories and declared Hub snapshots, when none of MXFP4-CSF
`manifest.json`, Diffusers `model_index.json`, an indexed safetensors manifest,
or a single-file safetensors payload matches, resolution consults
`Recipe.shard_names(snapshot)` if declared (falling back to the declared
`stored_bytes` when absent or returning `None`). Returned shard lists must be
non-empty sequences of at most `4096` unique canonical relative `.safetensors`
filenames; pre-download verification (`complete=False`) skips the hook when a
declared Hub snapshot directory is absent, treats a hook `FileNotFoundError` as
not applicable, rejects present empty shards while permitting absent shards,
and local or post-download checks (`complete=True`) require every declared
shard to be present and non-empty.
Unregistered Hub `org/name[@rev]` lookups still require
`model.safetensors.index.json` (matching single-file and consolidated
safetensors handling).
Core Ignition passes the checkpoint root to preparation for sidecars, provides
`read_overlay_manifest` for speculative probing, and exposes fail-closed
carrier/frontend asset lookup through `ResolvedModel.assets(hub_cache)`,
`checkpoint_assets_root`, and `prepare_frontend(..., overlay=...)`. Hub aliases
reuse complete pinned snapshots (exact-case before case-variant; incomplete
snapshots never hide complete case-variants; other revisions never substitute);
external draft checkpoints share the hub cache and skip under `--no-mtp`. For
recipe obligations, see [model development](model-development.md).

### Experimental RoCE ring configuration

`ignition export` and `ignition debug-serve` accept `--roce-ring` or
`--roce-chain` with `--ranks N`; `flare run`, `flare orbit run`, and
`flare orbit push` accept mutually exclusive `--roce-ring` or `--roce-chain`
with optional `--roce-proxy` for multi-host cores (`flare run` and `flare orbit run` also accept
explicit `--roce-hairpin`, mutually exclusive with `--roce-proxy`, so Orbit
agents fail fast against executables without hardware-hairpin support). Both
`--roce-ring` and `--roce-chain` default to ConnectX-7 NIC hardware-hairpin
routing (`Shape::HairpinRing` / `Shape::HairpinChain`, `2..=4` ranks, direct
all-to-all RoCEv2 QPs without CPU proxy relay while keeping neighbor-relayed
TCP core distribution); Orbit and `flare run --hosts` reject 5..16-rank hairpin
serving groups while retaining 5..16-rank CPU-proxy serving (`--roce-proxy`,
`Shape::Ring` / `Shape::Chain`) and TCP-only staging. Rank order defines the
ring or chain across `2..=16` ranks; `--roce-switch-only` and
`--transfer-streams` (`1..=64`, default `8`) configure fabric topology and
transfer streams. See
[RoCE ring and chain transport](multi-host.md#roce-ring-and-chain-transport)
and [Orbit](orbit.md).

## Local model management

`flare models` uses `--core-cache PATH` (flag > `paths.core_cache` or alias
`paths.package_cache` [error if both] > `~/.cache/flare/cores` > in-place
`~/.cache/flare/packages` when `cores` is absent): `select MODEL@VERSION`
atomically sets the default ref for a published entry; `remove MODEL@VERSION
[--clear-default]` refuses leased entries and refuses the default without
`--clear-default` (never silently selects another); removing the last version
removes the model's empty directory.

- `gc [--prune] [--downloads [--cache-dir PATH]] [--json]` removes abandoned
  staging trees, empty model directories, unreferenced payload blobs, and
  unreferenced `blobs/legacy/` containers without touching published entries,
  refs, or leases; empty model directories are reported as
  `empty_model_directories` in `--json`. `--prune`
  deletes superseded entries per `(model, build)` matching
  `<platform>-tp<N>[+tp<M>...]-<YYYYMMDDHHMM>[-<ordinal>]`, retaining the most
  recent readable entry while preserving defaults, leased entries, and
  unrecognized names (unreadable entries never displace readable anchors).
  Unlocked staging trees holding `models--*`/`datasets--*`/`spaces--*` with
  `blobs/` are preserved as `preserved_transport_trees` until `gc --downloads`.
- `list [MODEL] [--json] [--offline]` decodes manifests unverified, checks Hub
  updates unless `--offline`, and reports: `logical_bytes` (unique signed
  payload lengths; not disk usage, not reclaimable), `disk_logical_bytes` /
  `disk_physical_bytes` (apparent sizes and `st_blocks * 512` of unique entry
  inodes), `shared_logical_bytes` / `shared_physical_bytes` (inodes with link
  count > 1), and `reclaimable_bytes` (single-linked bytes freeable on unleased
  non-default entries, else `null` with `reclaimable_note`).

### Download cache

`flare models downloads [--cache-dir PATH] [--json]` inspects
`<parent>/transport/hub/v1` read-only (JSON schemas: `flare/src/download_cache.rs`).
`acquisition.lock` is held shared by acquisitions and exclusively (non-blocking)
by post-install cleanup and `gc --downloads`. `<scope>` is `SHA-256(endpoint ||
NUL || repo_folder)`; `<key>` losslessly encodes ETags without `.` (`_` ->
`_5F`, `.` -> `_2E`, other non-`[A-Za-z0-9-]` -> `_XX`) to avoid suffix
collisions with `.part`, `.lock`, `.corrupt-*`, and `.adopt-*`. Successful
installs reclaim consumed snapshots/blobs under exclusive `acquisition.lock`
(deferring via `repos/<scope>/<folder>/installed/<commit>` when busy).
On Linux and Windows, the installed cache can hardlink a completed transport
file that exactly matches a canonical single-payload companion and verifies
against the signed payload digest. The transport and installed paths share
storage. Cross-filesystem installs and other container layouts stream payloads
into the installed cache. The transport keeps incomplete files for resume.
Cleanup removes consumed transport links and preserves files referenced by
another transport snapshot. A failed scan leaves the installed commit's
snapshot available for a later cleanup attempt.
`gc --downloads` skips the shared root if `acquisition.lock` is held; otherwise
it keeps root/`version`/`acquisition.lock`/scopes/`*.lock`/unknown/foreign
entries, locking each `<key>.lock` exclusively before removing complete,
`.part`, `.corrupt-*`, or `.adopt-*` files. Legacy `staging/trees/<txn>` trees
reclaim only when `locks/staging/<txn>.lock` and all inner locks are free with
no files outside `blobs/`, `refs/`, and `snapshots/`. `gc --downloads` never
removes `.flare-hub-staging-*` directories (unverified legacy staging lacking
an operation lease). On platforms without inode identity, `retained_bytes`
double-counts hardlinks and blob cleanup defers to explicit `gc --downloads`.
