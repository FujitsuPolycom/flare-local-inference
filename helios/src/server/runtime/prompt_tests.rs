/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Native graph timings for an explicitly supplied, trusted TP1 core.

use super::*;

#[test]
#[ignore = "requires CUDA and FLARE_PROMPT_TEST_CORE plus FLARE_PROMPT_TEST_PUBLISHERS"]
fn prompt_prefill_gpu_and_native_costs() {
    use crate::runtime_core::{LoadOptions, NativeModel, Publisher, VerifiedCore};
    use serde_json::json;
    use std::{collections::VecDeque, time::Instant};

    let path = std::env::var("FLARE_PROMPT_TEST_CORE").unwrap();
    let profiles = std::env::var("FLARE_PROMPT_TEST_PUBLISHERS").unwrap();
    let publishers: Vec<Publisher> = serde_json::from_slice(&std::fs::read(profiles).unwrap()).unwrap();
    let verified = VerifiedCore::open(std::path::Path::new(&path), &publishers, None).unwrap();
    let namespace = verified.publisher().namespace.clone();
    let authorized = verified.authorize(&namespace, false).unwrap();
    // The test's explicit publisher file authorizes this core's captured code.
    let owner = unsafe { NativeModel::load(authorized, &[0], &LoadOptions::default(),
        &crate::startup::StartupProgress::silent()).unwrap() };
    let manifest = owner.manifests().unwrap().remove(0);
    let bootstrap = crate::server::Bootstrap::load(&owner.server_config().to_string(), &manifest).unwrap();
    let frontend = Arc::new(bootstrap.frontend);
    let config = bootstrap.model;
    println!("{}", json!({"core":path,"pages":config.limits.pages,
        "page_tokens":config.contract.cache.page_tokens,"graphs":manifest.graphs.len()}));
    let scoring = manifest.prompt_logprob_capacity().unwrap() > 0;
    let runtime = unsafe { ModelRuntime::start(manifest, config, 16, 256, frontend,
        None, crate::scheduler::PolicyConfig::default()).unwrap() };
    runtime.metrics().scheduler_trace.start();
    let asynchronous = tokio::runtime::Runtime::new().unwrap();
    let mut samples = VecDeque::new();
    let mut serial = 0;
    asynchronous.block_on(async {
        for length in [128, 512, 4096, 4097] {
            for trial in 0..3 {
                for (scored, budget) in [(false, 1), (true, 1), (true, 0)] {
                    if scored && !scoring { continue; }
                    serial += 1;
                    let mut tokens = vec![42; length];
                    tokens[0] = 100 + serial;
                    let prompt = Prompt {
                        tokens, message_boundaries: vec![],
                        data: crate::model::PromptData { positions: (0..length).map(|i| [i as i64; 3]).collect(),
                            vision_token_indices: vec![-1; length], spans: vec![], ..crate::model::PromptData::default() },
                        conditioned_inputs: vec![], conditioning: vec![], sampling: crate::model::SamplingParameters {
                            top_k: 1, ..Default::default()
                        }, core_parameters: Default::default(), max_new_tokens: budget, reasoning_cut: None, stop_sequences: vec![], stop_strings: vec![],
                        grammar: None, tml_guard: None, ignore_eos: false, cache_salt: None, logprobs: false,
                        logprob_token_ids: vec![], prompt_logprobs: scored,
                        prefill_only: false,
                        preserve_message_anchor: false,
                        defer_uneconomical_anchor: false,
                        cache_write_policy: Default::default(),
                        handoff_put: None,
                        prefix_handoff: None,
                        prederived_cache_salt: None,
                    };
                    runtime.metrics().scheduler_trace.drain(&mut samples);
                    let started = Instant::now();
                    let mut generation = runtime.generate(prompt).unwrap();
                    let mut positions = 0;
                    loop {
                        match generation.events.recv().await.unwrap() {
                            GenerationEvent::PromptLogprobs { start, tokens, values } => {
                                assert!(scored);
                                assert_eq!(start, positions);
                                assert_eq!(tokens.len(), values.len());
                                if start == 0 { assert!(values[0].is_none()); }
                                positions += values.len();
                            }
                            GenerationEvent::Finished { reused_prompt_tokens, .. } => {
                                assert_eq!(reused_prompt_tokens, 0);
                                break;
                            }
                            GenerationEvent::Error(e) | GenerationEvent::AdmissionRejected(e) => panic!("{e}"),
                            _ => {}
                        }
                    }
                    let wall_ns = started.elapsed().as_nanos();
                    assert_eq!(positions, if scored { length } else { 0 });
                    runtime.metrics().scheduler_trace.drain(&mut samples);
                    let catalog = runtime.metrics().scheduler_trace.catalog.get().unwrap();
                    let prefill: Vec<_> = samples.iter().filter(|s| catalog[s.graph].kind.is_prefill()).collect();
                    assert!(!prefill.is_empty());
                    assert!(prefill.iter().all(|s| catalog[s.graph].kind == if scored {
                        GraphKind::ScoredPrefill
                    } else { GraphKind::Prefill }));
                    let gpu_ns: u64 = prefill.iter().map(|s| s.gpu_ns.unwrap()).sum();
                    println!("{}", json!({"length":length,"trial":trial,"scored":scored,"max_new_tokens":budget,
                        "gpu_prefill_ns":gpu_ns,"native_wall_ns":wall_ns,"prefill_graphs":prefill.len(),
                        "graphs":prefill.iter().map(|s| &catalog[s.graph].name).collect::<Vec<_>>()}));
                }
            }
        }
    });
    let shutdown = runtime.close();
    assert!(shutdown.drained);
    drop(runtime);
    drop(owner);
}

#[cfg(target_os = "linux")]
mod retained_cost_qual_tests {
    use super::*;
    use crate::runtime_core::{KvCacheLimit, LoadOptions, NativeModel, Publisher, VerifiedCore};
    use crate::scheduler::{CostFreshness, PolicyConfig, TimingOrigin};
    use serde_json::{Value, json};
    use std::{
        collections::{BTreeMap, BTreeSet, VecDeque},
        num::NonZeroU64,
        path::{Path, PathBuf},
        sync::{Arc, atomic::Ordering},
        time::{Duration, Instant, SystemTime, UNIX_EPOCH},
    };

    struct TempCostCacheDir(PathBuf);

    impl TempCostCacheDir {
        fn create() -> Self {
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let path = std::env::temp_dir().join(format!(
                "flare-retained-cost-qual-{}-{nanos}",
                std::process::id()
            ));
            std::fs::create_dir_all(&path).unwrap();
            Self(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempCostCacheDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[derive(Clone, Debug)]
    struct GraphMeta {
        kind: GraphKind,
        batch: usize,
        tokens: usize,
        prefill: usize,
        packed: usize,
        persistent_key: String,
    }

    #[derive(Clone, Copy)]
    struct PromptGeometry {
        position_dims: usize,
        has_image_tokens: bool,
    }

    fn percentile(sorted: &[u64], num: usize, den: usize) -> u64 {
        if sorted.is_empty() {
            return 0;
        }
        let idx = ((sorted.len() - 1) * num) / den;
        sorted[idx]
    }

    fn stats_json(values: &[u64]) -> Value {
        if values.is_empty() {
            return json!({"n": 0, "p50_us": 0.0, "p95_us": 0.0, "max_us": 0.0, "sum_ms": 0.0});
        }
        let mut sorted = values.to_vec();
        sorted.sort_unstable();
        let sum: u128 = sorted.iter().map(|&v| u128::from(v)).sum();
        json!({
            "n": sorted.len(),
            "p50_us": percentile(&sorted, 50, 100) as f64 / 1e3,
            "p95_us": percentile(&sorted, 95, 100) as f64 / 1e3,
            "max_us": *sorted.last().unwrap() as f64 / 1e3,
            "sum_ms": sum as f64 / 1e6,
        })
    }

    fn sample_observed_ns(s: &crate::server::metrics::scheduler::GraphSample) -> u64 {
        s.gpu_ns
            .map(|g| if s.queued { g } else { g.max(s.wall_ns) })
            .unwrap_or(if s.queued { 0 } else { s.wall_ns })
    }

    fn summarize_samples(
        samples: &[crate::server::metrics::scheduler::GraphSample],
        meta: &[GraphMeta],
    ) -> Value {
        let mut by_origin = [0usize; 4];
        let mut ns_by_origin = [0u64; 4];
        let mut by_freshness = [0usize; 3];
        let mut gpu_all = Vec::new();
        let mut gpu_queued = Vec::new();
        let mut gpu_unqueued = Vec::new();
        let mut plan_ns = Vec::new();
        let mut unqueued_host_ns = Vec::new();
        let mut queued_wait_plus_host_ns = Vec::new();
        let mut queued_overlap_ns = Vec::new();
        let mut active_lane_counts = BTreeSet::new();
        let mut graph_counts: BTreeMap<String, usize> = BTreeMap::new();
        let mut prev_sample: Option<(u64, u64)> = None;

        for s in samples {
            let orig_idx = match s.selection.origin {
                TimingOrigin::Ordinary => 0,
                TimingOrigin::Discovery => 1,
                TimingOrigin::Refresh => 2,
                TimingOrigin::Acceptance => 3,
            };
            by_origin[orig_idx] += 1;
            ns_by_origin[orig_idx] = ns_by_origin[orig_idx].saturating_add(sample_observed_ns(s));

            let fresh_idx = match s.selection.freshness {
                CostFreshness::Unknown => 0,
                CostFreshness::Fresh => 1,
                CostFreshness::Stale => 2,
            };
            by_freshness[fresh_idx] += 1;

            plan_ns.push(s.selection.commit_ns.saturating_sub(s.selection.selected_at_ns));
            if let Some(gpu) = s.gpu_ns {
                gpu_all.push(gpu);
                let delta = s.wall_ns.saturating_sub(gpu);
                if s.queued {
                    gpu_queued.push(gpu);
                    queued_wait_plus_host_ns.push(delta);
                    if let Some((prev_fence, prev_at)) = prev_sample {
                        if prev_fence.saturating_add(1) == s.fence.0 {
                            queued_overlap_ns.push(prev_at.saturating_sub(s.selection.commit_ns));
                        }
                    }
                } else {
                    gpu_unqueued.push(gpu);
                    unqueued_host_ns.push(delta);
                }
            }
            let lanes = s.generations.iter().filter(|&&g| g != 0).count();
            if lanes > 0 {
                active_lane_counts.insert(lanes);
            }
            *graph_counts
                .entry(meta[s.graph].persistent_key.clone())
                .or_default() += 1;
            prev_sample = Some((s.fence.0, s.at_ns));
        }

        let queued_n = gpu_queued.len();
        json!({
            "frames": samples.len(),
            "origins": {
                "ordinary": by_origin[0],
                "discovery": by_origin[1],
                "refresh": by_origin[2],
                "acceptance": by_origin[3],
            },
            "origin_ms": {
                "ordinary": ns_by_origin[0] as f64 / 1e6,
                "discovery": ns_by_origin[1] as f64 / 1e6,
                "refresh": ns_by_origin[2] as f64 / 1e6,
                "acceptance": ns_by_origin[3] as f64 / 1e6,
            },
            "freshness": {
                "unknown": by_freshness[0],
                "fresh": by_freshness[1],
                "stale": by_freshness[2],
            },
            "queued_frames": queued_n,
            "queued_fraction": if samples.is_empty() { 0.0 } else { queued_n as f64 / samples.len() as f64 },
            "gpu_replay": stats_json(&gpu_all),
            "gpu_replay_queued": stats_json(&gpu_queued),
            "gpu_replay_unqueued": stats_json(&gpu_unqueued),
            "queue_wait_plus_host": stats_json(&queued_wait_plus_host_ns),
            "queue_pipeline_overlap": stats_json(&queued_overlap_ns),
            "unqueued_host_overhead": stats_json(&unqueued_host_ns),
            "host_planning": stats_json(&plan_ns),
            "distinct_active_lane_counts": active_lane_counts.into_iter().collect::<Vec<_>>(),
            "graphs": graph_counts,
        })
    }

    struct RequestLatency {
        ttft_ns: u64,
        itl_ns: Vec<u64>,
        wall_ns: u64,
        generated_tokens: u32,
    }

    fn summarize_requests(reqs: &[RequestLatency]) -> Value {
        let ttfts: Vec<u64> = reqs.iter().map(|r| r.ttft_ns).collect();
        let itls: Vec<u64> = reqs.iter().flat_map(|r| r.itl_ns.iter().copied()).collect();
        let walls: Vec<u64> = reqs.iter().map(|r| r.wall_ns).collect();
        let tokens: u64 = reqs.iter().map(|r| u64::from(r.generated_tokens)).sum();
        json!({
            "requests": reqs.len(),
            "tokens": tokens,
            "ttft": stats_json(&ttfts),
            "itl": stats_json(&itls),
            "wall": stats_json(&walls),
        })
    }

    fn make_prompt(
        tokens: Vec<u32>,
        geom: PromptGeometry,
        sampling: crate::model::SamplingParameters,
        seed: u64,
        max_new_tokens: u32,
        cache_salt: String,
    ) -> Prompt {
        let len = tokens.len();
        let mut sampling = sampling;
        sampling.seed = seed;
        Prompt {
            tokens,
            message_boundaries: vec![],
            data: crate::model::PromptData {
                positions: if geom.position_dims == 3 {
                    (0..len).map(|i| [i as i64; 3]).collect()
                } else {
                    vec![]
                },
                vision_token_indices: if geom.has_image_tokens {
                    vec![-1; len]
                } else {
                    vec![]
                },
                spans: vec![],
            },
            conditioned_inputs: vec![],
            conditioning: vec![],
            sampling,
            core_parameters: Default::default(),
            max_new_tokens,
            reasoning_cut: None,
            stop_sequences: vec![],
            stop_strings: vec![],
            grammar: None,
            tml_guard: None,
            ignore_eos: true,
            cache_salt: Some(cache_salt),
            logprobs: false,
            logprob_token_ids: vec![],
            prompt_logprobs: false,
            preserve_message_anchor: false,
        }
    }

    async fn drive_single_request(
        runtime: &ModelRuntime,
        prompt: Prompt,
        expected_tokens: u32,
    ) -> RequestLatency {
        let started = Instant::now();
        let mut generation = runtime.generate(prompt).unwrap();
        let mut first_token_at: Option<Instant> = None;
        let mut last_token_at: Option<Instant> = None;
        let mut itl_ns = Vec::with_capacity(expected_tokens as usize);
        let generated_tokens;
        loop {
            match generation.events.recv().await.unwrap() {
                GenerationEvent::Token(_) => {
                    let now = Instant::now();
                    if first_token_at.is_none() {
                        first_token_at = Some(now);
                    }
                    if let Some(prev) = last_token_at {
                        itl_ns.push(now.duration_since(prev).as_nanos() as u64);
                    }
                    last_token_at = Some(now);
                }
                GenerationEvent::Finished {
                    generated_tokens: n,
                    reused_prompt_tokens,
                    ..
                } => {
                    assert_eq!(reused_prompt_tokens, 0);
                    generated_tokens = n;
                    break;
                }
                GenerationEvent::Error(e) | GenerationEvent::AdmissionRejected(e) => {
                    panic!("generation failed: {e}");
                }
                _ => {}
            }
        }
        assert_eq!(generated_tokens, expected_tokens);
        RequestLatency {
            ttft_ns: first_token_at
                .expect("at least one generated token")
                .duration_since(started)
                .as_nanos() as u64,
            itl_ns,
            wall_ns: started.elapsed().as_nanos() as u64,
            generated_tokens,
        }
    }

    async fn run_with_trace<F, Fut>(
        runtime: &Arc<ModelRuntime>,
        f: F,
    ) -> (Vec<RequestLatency>, Vec<crate::server::metrics::scheduler::GraphSample>)
    where
        F: FnOnce(Arc<ModelRuntime>) -> Fut,
        Fut: std::future::Future<Output = Vec<RequestLatency>>,
    {
        let mut discard = VecDeque::new();
        runtime.metrics().scheduler_trace.drain(&mut discard);
        let dropped_before = runtime
            .metrics()
            .scheduler_trace
            .dropped
            .load(Ordering::Relaxed);
        let latencies = f(runtime.clone()).await;
        let mut batch = VecDeque::new();
        runtime.metrics().scheduler_trace.drain(&mut batch);
        let samples: Vec<_> = batch.into_iter().collect();
        let dropped_after = runtime
            .metrics()
            .scheduler_trace
            .dropped
            .load(Ordering::Relaxed);
        assert_eq!(
            dropped_after, dropped_before,
            "scheduler trace dropped samples during qualification window"
        );
        (latencies, samples)
    }

    struct LiveSession {
        owner: Option<NativeModel>,
        runtime: Option<Arc<ModelRuntime>>,
        frontend: Arc<crate::frontend::Frontend>,
        geom: PromptGeometry,
        sampling: crate::model::SamplingParameters,
        meta: Vec<GraphMeta>,
        max_active: usize,
    }

    impl LiveSession {
        fn start(
            core_path: &Path,
            publishers: &[Publisher],
            kv_limit: KvCacheLimit,
            cache_root: &Path,
        ) -> Self {
            let verified = VerifiedCore::open(core_path, publishers, None).unwrap();
            let namespace = verified.publisher().namespace.clone();
            let authorized = verified.authorize(&namespace, false).unwrap();
            let options = LoadOptions {
                kv_cache_limit: kv_limit,
                ..Default::default()
            };
            // Explicit publisher file authorizes this core's captured code.
            let owner = unsafe {
                NativeModel::load(
                    authorized,
                    &[0],
                    &options,
                    &crate::startup::StartupProgress::silent(),
                )
                .unwrap()
            };
            let manifest = owner.manifests().unwrap().remove(0);
            let meta: Vec<GraphMeta> = manifest
                .graphs
                .iter()
                .map(|g| GraphMeta {
                    kind: g.kind,
                    batch: g.batch_capacity,
                    tokens: g.token_capacity,
                    prefill: g.prefill_capacity,
                    packed: g.packed_token_capacity,
                    persistent_key: format!(
                        "{:?}:{}:{}:{}:{}:{}",
                        g.kind,
                        g.batch_capacity,
                        g.draft_tokens,
                        g.token_capacity,
                        g.prefill_capacity,
                        g.packed_token_capacity
                    ),
                })
                .collect();
            let max_active = manifest.max_active;
            let bootstrap =
                crate::server::Bootstrap::load(&owner.server_config().to_string(), &manifest)
                    .unwrap();
            let frontend = Arc::new(bootstrap.frontend);
            let geom = PromptGeometry {
                position_dims: bootstrap.model.contract.frontend.position_dimensions,
                has_image_tokens: bootstrap.model.contract.frontend.image_tokens.is_some(),
            };
            let sampling = bootstrap.model.sampling_defaults.clone();
            let config = bootstrap.model;
            let runtime = unsafe {
                ModelRuntime::start_with_graph_cost_cache(
                    manifest,
                    config,
                    32,
                    512,
                    frontend.clone(),
                    None,
                    PolicyConfig::default(),
                    crate::scheduler::DiffusionPolicyConfig::default(),
                    false,
                    Some((cache_root.to_path_buf(), owner.core_envelope_digest())),
                )
                .unwrap()
            };
            runtime.metrics().scheduler_trace.start();
            Self {
                owner: Some(owner),
                runtime: Some(Arc::new(runtime)),
                frontend,
                geom,
                sampling,
                meta,
                max_active,
            }
        }

        fn rt(&self) -> &Arc<ModelRuntime> {
            self.runtime.as_ref().unwrap()
        }

        fn shutdown(&mut self) -> std::result::Result<(), &'static str> {
            let Some(rt_arc) = self.runtime.take() else {
                drop(self.owner.take());
                return Ok(());
            };
            match Arc::try_unwrap(rt_arc) {
                Ok(rt) => {
                    let shutdown = rt.close();
                    if shutdown.drained {
                        drop(rt);
                        drop(self.owner.take());
                        Ok(())
                    } else {
                        // Keep NativeModel allocations alive if GPU replay did not drain cleanly.
                        std::mem::forget((rt, self.owner.take()));
                        Err("runtime close must drain cleanly")
                    }
                }
                Err(shared) => {
                    // Never free NativeModel while another handle still owns CUDA replay state.
                    std::mem::forget((shared, self.owner.take()));
                    Err("expected unique ModelRuntime handle at LiveSession::close")
                }
            }
        }

        fn close(mut self) {
            if let Err(msg) = self.shutdown() {
                panic!("{msg}");
            }
        }
    }

    impl Drop for LiveSession {
        fn drop(&mut self) {
            let _ = self.shutdown();
        }
    }

    fn single_cache_file(cache_root: &Path) -> PathBuf {
        let mut files: Vec<PathBuf> = std::fs::read_dir(cache_root)
            .unwrap()
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|ext| ext == "json"))
            .collect();
        files.sort();
        assert_eq!(
            files.len(),
            1,
            "expected exactly one persisted graph cost JSON in {:?}, found {:?}",
            cache_root,
            files
        );
        files.remove(0)
    }

    fn read_cost_map(path: &Path) -> (Value, BTreeMap<String, u64>) {
        let raw: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        let mut map = BTreeMap::new();
        for entry in raw["costs"].as_array().unwrap() {
            let key = entry["key"].as_str().unwrap().to_owned();
            let nanos = entry["nanos"].as_u64().unwrap();
            map.insert(key, nanos);
        }
        (raw, map)
    }

    fn build_fixed_len_prompt(
        frontend: &crate::frontend::Frontend,
        topic: usize,
        target_len: usize,
    ) -> Vec<u32> {
        let seed_text = format!(
            "Technical note #{topic}: Explain how modern CUDA graph scheduling balances prefill chunking, \
             concurrent decode batching, speculative draft verification, and bounded timing refresh credit \
             so steady-state serving avoids discovery stalls while adapting to kernel latency shifts. "
        );
        let mut text = String::new();
        while text.len() < target_len * 8 {
            text.push_str(&seed_text);
        }
        let mut tokens = frontend.encode(&text, true).unwrap();
        assert!(
            tokens.len() >= target_len,
            "encoded prompt shorter than {target_len}: {}",
            tokens.len()
        );
        tokens.truncate(target_len);
        tokens
    }

    #[test]
    #[ignore = "requires CUDA and FLARE_PROMPT_TEST_CORE plus FLARE_PROMPT_TEST_PUBLISHERS"]
    fn retained_graph_costs_and_funded_remeasurement() {
        let path = std::env::var("FLARE_PROMPT_TEST_CORE").unwrap();
        let profiles = std::env::var("FLARE_PROMPT_TEST_PUBLISHERS").unwrap();
        let kv_limit = match std::env::var("FLARE_PROMPT_TEST_KV_TOKENS").ok().as_deref() {
            Some("memory") => KvCacheLimit::Memory,
            Some(v) => KvCacheLimit::Tokens(NonZeroU64::new(v.parse::<u64>().unwrap()).unwrap()),
            None => KvCacheLimit::Tokens(NonZeroU64::new(524_288).unwrap()),
        };
        let publishers: Vec<Publisher> =
            serde_json::from_slice(&std::fs::read(profiles).unwrap()).unwrap();
        let core_path = Path::new(&path);
        let cache_dir = TempCostCacheDir::create();
        let async_rt = tokio::runtime::Runtime::new().unwrap();
        const PROMPT_LEN: usize = 128;

        // Phase 1A: Cold session — discover decode/speculative/prefill shapes
        // across C=1, C=4, and max_active (capped at 8), then persist cache.
        let s1 = LiveSession::start(core_path, &publishers, kv_limit, cache_dir.path());
        let high_conc = s1.max_active.min(8);
        let mid_conc = s1.max_active.min(4);
        assert!(
            mid_conc >= 2,
            "concurrent decode qualification requires max_active >= 2"
        );

        let (cold_reqs, cold_samples) = async_rt.block_on(run_with_trace(s1.rt(), |rt| {
            let fe = s1.frontend.clone();
            let geom = s1.geom;
            let samp = s1.sampling.clone();
            async move {
                let mut out = Vec::new();
                for (stage, conc, max_tok) in
                    [(0, 1usize, 128u32), (1, mid_conc, 128), (2, high_conc, 96)]
                {
                    let mut handles = Vec::new();
                    for i in 0..conc {
                        let r = rt.clone();
                        let tokens = build_fixed_len_prompt(&fe, stage * 32 + i, PROMPT_LEN);
                        let p = make_prompt(
                            tokens,
                            geom,
                            samp.clone(),
                            1000 + (stage * 32 + i) as u64,
                            max_tok,
                            format!("cold-{stage}-{i}"),
                        );
                        handles.push(tokio::spawn(async move {
                            drive_single_request(&r, p, max_tok).await
                        }));
                    }
                    for h in handles {
                        out.push(h.await.unwrap());
                    }
                }
                out
            }
        }));
        let cold_discovery = cold_samples
            .iter()
            .filter(|s| s.selection.origin == TimingOrigin::Discovery)
            .count();
        let cold_ordinary = cold_samples
            .iter()
            .filter(|s| s.selection.origin == TimingOrigin::Ordinary)
            .count();
        assert!(cold_discovery > 0, "cold session must perform graph cost discovery");
        assert!(cold_ordinary > 0, "cold session must execute ordinary steps");
        println!(
            "{}",
            json!({
                "phase": "phase1_cold_discovery",
                "core": path,
                "max_active": s1.max_active,
                "requests": summarize_requests(&cold_reqs),
                "trace": summarize_samples(&cold_samples, &s1.meta),
            })
        );
        s1.close();

        let cache_file = single_cache_file(cache_dir.path());
        let (_, saved_after_cold) = read_cost_map(&cache_file);
        let persisted_measured_keys: BTreeSet<String> = saved_after_cold
            .iter()
            .filter(|&(_, &v)| v > 0)
            .map(|(k, _)| k.clone())
            .collect();
        assert!(
            !persisted_measured_keys.is_empty(),
            "persisted cost cache must contain measured entries"
        );

        // Phase 1B + Phase 2 + Phase 3: Fresh warm-restored session
        let s2 = LiveSession::start(core_path, &publishers, kv_limit, cache_dir.path());

        // Phase 1B: Warm restore check (C=1, zero discovery on all persisted graphs).
        let (warm_c1_reqs, warm_c1_samples) = async_rt.block_on(run_with_trace(s2.rt(), |rt| {
            let fe = s2.frontend.clone();
            let geom = s2.geom;
            let samp = s2.sampling.clone();
            async move {
                let tokens = build_fixed_len_prompt(&fe, 200, PROMPT_LEN);
                let p = make_prompt(tokens, geom, samp, 2000, 128, "warm-c1".into());
                vec![drive_single_request(&rt, p, 128).await]
            }
        }));
        let warm_c1_persisted_discovery = warm_c1_samples
            .iter()
            .filter(|s| {
                s.selection.origin == TimingOrigin::Discovery
                    && persisted_measured_keys.contains(&s2.meta[s.graph].persistent_key)
            })
            .count();
        assert_eq!(
            warm_c1_persisted_discovery, 0,
            "warm restored C=1 must avoid Discovery on persisted shapes"
        );
        let warm_c1_stale = warm_c1_samples
            .iter()
            .filter(|s| s.selection.freshness == CostFreshness::Stale)
            .count();
        assert!(
            warm_c1_stale > 0,
            "restored costs must start stale until refreshed by live execution"
        );

        println!(
            "{}",
            json!({
                "phase": "phase1_warm_restore_c1",
                "saved_nonzero_entries": persisted_measured_keys.len(),
                "requests": summarize_requests(&warm_c1_reqs),
                "trace": summarize_samples(&warm_c1_samples, &s2.meta),
            })
        );

        // Phase 2A: Concurrent decode latency (C=mid_conc, 160 tokens each).
        let (conc_reqs, conc_samples) = async_rt.block_on(run_with_trace(s2.rt(), |rt| {
            let fe = s2.frontend.clone();
            let geom = s2.geom;
            let samp = s2.sampling.clone();
            async move {
                let mut handles = Vec::new();
                for i in 0..mid_conc {
                    let r = rt.clone();
                    let tokens = build_fixed_len_prompt(&fe, 300 + i, PROMPT_LEN);
                    let p = make_prompt(
                        tokens,
                        geom,
                        samp.clone(),
                        3000 + i as u64,
                        160,
                        format!("conc-{i}"),
                    );
                    handles.push(tokio::spawn(async move {
                        drive_single_request(&r, p, 160).await
                    }));
                }
                let mut out = Vec::new();
                for h in handles {
                    out.push(h.await.unwrap());
                }
                out
            }
        }));
        let conc_queued = conc_samples.iter().filter(|s| s.queued).count();
        assert!(
            conc_queued > 0,
            "steady concurrent decode must exercise two-frame pipelined queueing"
        );
        println!(
            "{}",
            json!({
                "phase": "phase2_concurrent_decode",
                "concurrency": mid_conc,
                "requests": summarize_requests(&conc_reqs),
                "trace": summarize_samples(&conc_samples, &s2.meta),
            })
        );

        // Phase 2B: Queued generation transitions (C=1 -> C=mid -> C=high -> C=mid -> C=1).
        let (trans_reqs, trans_samples) = async_rt.block_on(run_with_trace(s2.rt(), |rt| {
            let fe = s2.frontend.clone();
            let geom = s2.geom;
            let samp = s2.sampling.clone();
            async move {
                let mut handles = Vec::new();
                {
                    let r = rt.clone();
                    let tokens = build_fixed_len_prompt(&fe, 400, PROMPT_LEN);
                    let p = make_prompt(tokens, geom, samp.clone(), 4000, 360, "trans-w0".into());
                    handles.push(tokio::spawn(async move {
                        drive_single_request(&r, p, 360).await
                    }));
                }
                tokio::time::sleep(Duration::from_millis(250)).await;
                for i in 1..mid_conc {
                    let r = rt.clone();
                    let tokens = build_fixed_len_prompt(&fe, 400 + i, PROMPT_LEN);
                    let p = make_prompt(
                        tokens,
                        geom,
                        samp.clone(),
                        4000 + i as u64,
                        220,
                        format!("trans-w1-{i}"),
                    );
                    handles.push(tokio::spawn(async move {
                        drive_single_request(&r, p, 220).await
                    }));
                }
                tokio::time::sleep(Duration::from_millis(250)).await;
                for i in mid_conc..high_conc {
                    let r = rt.clone();
                    let tokens = build_fixed_len_prompt(&fe, 400 + i, PROMPT_LEN);
                    let p = make_prompt(
                        tokens,
                        geom,
                        samp.clone(),
                        4000 + i as u64,
                        100,
                        format!("trans-w2-{i}"),
                    );
                    handles.push(tokio::spawn(async move {
                        drive_single_request(&r, p, 100).await
                    }));
                }
                let mut out = Vec::new();
                for h in handles {
                    out.push(h.await.unwrap());
                }
                out
            }
        }));
        let trans_queued = trans_samples.iter().filter(|s| s.queued).count();
        let trans_lane_counts: BTreeSet<usize> = trans_samples
            .iter()
            .map(|s| s.generations.iter().filter(|&&g| g != 0).count())
            .filter(|&c| c > 0)
            .collect();
        assert!(
            trans_queued > 0,
            "generation transitions must include queued pipelined frames"
        );
        let min_distinct_lanes = high_conc.min(3);
        assert!(
            trans_lane_counts.len() >= min_distinct_lanes,
            "expected >= {min_distinct_lanes} distinct active lane counts during C=1->C={mid_conc}->C={high_conc}->C=1 transition, got {:?}",
            trans_lane_counts
        );
        println!(
            "{}",
            json!({
                "phase": "phase2_queued_generation_transitions",
                "ramp": [1, mid_conc, high_conc, mid_conc, 1],
                "requests": summarize_requests(&trans_reqs),
                "trace": summarize_samples(&trans_samples, &s2.meta),
            })
        );

        // Phase 3: Idle past default 30 s estimate_ttl_ns, then resume sustained decode
        // until >= 6.0 s of ordinary execution accumulates so funded Refresh triggers.
        std::thread::sleep(Duration::from_secs(31));
        let mut post_idle_reqs = Vec::new();
        let mut post_idle_samples = Vec::new();
        let mut post_idle_ordinary_ns = 0u64;
        for iter in 0..10usize {
            let (reqs, samples) = async_rt.block_on(run_with_trace(s2.rt(), |rt| {
                let fe = s2.frontend.clone();
                let geom = s2.geom;
                let samp = s2.sampling.clone();
                async move {
                    let tokens = build_fixed_len_prompt(&fe, 500 + iter, PROMPT_LEN);
                    let p = make_prompt(
                        tokens,
                        geom,
                        samp,
                        5000 + iter as u64,
                        256,
                        format!("post-idle-{iter}"),
                    );
                    vec![drive_single_request(&rt, p, 256).await]
                }
            }));
            for s in &samples {
                if s.selection.origin == TimingOrigin::Ordinary {
                    post_idle_ordinary_ns =
                        post_idle_ordinary_ns.saturating_add(sample_observed_ns(s));
                }
            }
            post_idle_reqs.extend(reqs);
            post_idle_samples.extend(samples);
            let refreshes = post_idle_samples
                .iter()
                .filter(|s| s.selection.origin == TimingOrigin::Refresh)
                .count();
            if post_idle_ordinary_ns >= 6_000_000_000 && refreshes >= 1 {
                break;
            }
        }
        let post_idle_persisted_discovery = post_idle_samples
            .iter()
            .filter(|s| {
                s.selection.origin == TimingOrigin::Discovery
                    && persisted_measured_keys.contains(&s2.meta[s.graph].persistent_key)
            })
            .count();
        let post_idle_stale = post_idle_samples
            .iter()
            .filter(|s| s.selection.freshness == CostFreshness::Stale)
            .count();
        let post_idle_refresh: Vec<_> = post_idle_samples
            .iter()
            .filter(|s| s.selection.origin == TimingOrigin::Refresh)
            .collect();
        assert_eq!(
            post_idle_persisted_discovery, 0,
            "idle/resume past 30 s TTL must not trigger Discovery on warmed shapes"
        );
        assert!(
            post_idle_stale > 0,
            "31 s idle must expire the default 30 s estimate TTL"
        );
        assert!(
            !post_idle_refresh.is_empty(),
            "sustained post-idle ordinary decode must fund at least one Refresh probe"
        );

        let session_ordinary_ns =
            s2.rt().metrics().scheduler_trace.execution_ns[0].load(Ordering::Relaxed);
        let session_discovery_ns =
            s2.rt().metrics().scheduler_trace.execution_ns[1].load(Ordering::Relaxed);
        let session_refresh_ns =
            s2.rt().metrics().scheduler_trace.execution_ns[2].load(Ordering::Relaxed);
        let session_acceptance_ns =
            s2.rt().metrics().scheduler_trace.execution_ns[3].load(Ordering::Relaxed);
        let session_all_samples = warm_c1_samples
            .iter()
            .chain(conc_samples.iter())
            .chain(trans_samples.iter())
            .chain(post_idle_samples.iter());
        // RefreshState::complete credits INCOME_RATE via cost::observed_duration_ns
        // (GPU-timed Ordinary frames, using gpu_ns.max(wall_ns) when unqueued)
        // and only the final Refresh probe can drive credit_ns below zero.
        let ordinary_credited_ns: u64 = session_all_samples
            .clone()
            .filter(|s| s.selection.origin == TimingOrigin::Ordinary)
            .filter_map(|s| {
                s.gpu_ns
                    .filter(|&g| g > 0)
                    .map(|g| if s.queued { g } else { g.max(s.wall_ns) })
            })
            .sum();
        let last_refresh_probe_ns = session_all_samples
            .filter(|s| s.selection.origin == TimingOrigin::Refresh)
            .map(sample_observed_ns)
            .last()
            .unwrap_or(0);
        // Tight aggregate funded refresh bound: P <= (0.002 / 0.998) * O_credited + D_last.
        let refresh_budget_bound_ns =
            (0.002 / 0.998) * (ordinary_credited_ns as f64) + (last_refresh_probe_ns as f64);
        assert!(
            (session_refresh_ns as f64) <= refresh_budget_bound_ns,
            "funded refresh expense {session_refresh_ns} ns exceeded tight budget bound {refresh_budget_bound_ns:.0} ns \
             (ordinary_credited={ordinary_credited_ns} ns, last_probe={last_refresh_probe_ns} ns)"
        );
        println!(
            "{}",
            json!({
                "phase": "phase3_idle_resume_31s",
                "idle_secs": 31,
                "session_execution_ms": {
                    "ordinary": session_ordinary_ns as f64 / 1e6,
                    "ordinary_credited": ordinary_credited_ns as f64 / 1e6,
                    "discovery": session_discovery_ns as f64 / 1e6,
                    "refresh": session_refresh_ns as f64 / 1e6,
                    "acceptance": session_acceptance_ns as f64 / 1e6,
                    "last_refresh_probe": last_refresh_probe_ns as f64 / 1e6,
                    "refresh_budget_bound": refresh_budget_bound_ns / 1e6,
                },
                "requests": summarize_requests(&post_idle_reqs),
                "trace": summarize_samples(&post_idle_samples, &s2.meta),
            })
        );

        let mut c1_ordinary_counts: BTreeMap<usize, usize> = BTreeMap::new();
        for s in &post_idle_samples {
            if s.selection.origin == TimingOrigin::Ordinary
                && matches!(s2.meta[s.graph].kind, GraphKind::Decode | GraphKind::Speculative)
                && s2.meta[s.graph].batch == 1
            {
                *c1_ordinary_counts.entry(s.graph).or_default() += 1;
            }
        }
        let winning_c1_graph = c1_ordinary_counts
            .into_iter()
            .max_by_key(|&(_, count)| count)
            .map(|(g, _)| g)
            .expect("expected winning batch=1 decode/speculative graph in sustained C=1 decode");
        let winning_c1_meta = s2.meta[winning_c1_graph].clone();
        let s2_meta = s2.meta.clone();
        s2.close();

        // Phase 4: Cost-change recovery — poison winning batch=1 target key (and
        // any wider tokens/packed/prefill keys in the same (kind, batch) so
        // monotonicity clamping preserves the 10x inflation while narrower
        // alternatives remain unpoisoned), restart, and verify displacement ->
        // funded Refresh remeasurement -> persisted cost recovery (< 2.5x baseline).
        let (mut cached_json, saved_before_poison) = read_cost_map(&cache_file);
        let target_key = winning_c1_meta.persistent_key.clone();
        let baseline_nanos = *saved_before_poison
            .get(&target_key)
            .filter(|&&v| v > 0)
            .expect("winning C=1 graph must have a positive persisted cost");
        let poisoned_nanos = baseline_nanos.saturating_mul(10);
        let keys_to_poison: BTreeSet<String> = s2_meta
            .iter()
            .filter(|m| {
                m.kind == winning_c1_meta.kind
                    && m.batch == winning_c1_meta.batch
                    && m.tokens >= winning_c1_meta.tokens
                    && m.packed >= winning_c1_meta.packed
                    && m.prefill >= winning_c1_meta.prefill
            })
            .map(|m| m.persistent_key.clone())
            .collect();
        let non_c1_decode_spec: BTreeSet<String> = s2_meta
            .iter()
            .filter(|m| matches!(m.kind, GraphKind::Decode | GraphKind::Speculative) && m.batch > 1)
            .map(|m| m.persistent_key.clone())
            .collect();
        let mut poisoned_keys = Vec::new();
        for entry in cached_json["costs"].as_array_mut().unwrap() {
            let key = entry["key"].as_str().unwrap().to_owned();
            let nanos = entry["nanos"].as_u64().unwrap();
            if non_c1_decode_spec.contains(&key) {
                entry["nanos"] = json!(0);
                if let Some(obj) = entry.as_object_mut() {
                    obj.remove("spec_deep_nanos");
                }
            } else if keys_to_poison.contains(&key) && nanos > 0 {
                entry["nanos"] = json!(nanos.saturating_mul(10));
                if let Some(deep) = entry.get("spec_deep_nanos").and_then(|v| v.as_u64()) {
                    entry["spec_deep_nanos"] = json!(deep.saturating_mul(10));
                }
                poisoned_keys.push(key);
            }
        }
        assert!(poisoned_keys.contains(&target_key));
        std::fs::write(&cache_file, serde_json::to_vec(&cached_json).unwrap()).unwrap();

        let (_, verified_poisoned_map) = read_cost_map(&cache_file);
        let retained_poisoned_ns = *verified_poisoned_map
            .get(&target_key)
            .expect("poisoned target key present before Phase 4 load");
        assert_eq!(
            retained_poisoned_ns, poisoned_nanos,
            "persisted JSON must carry the exact 10x poisoned cost before Phase 4 restart"
        );

        let s3 = LiveSession::start(core_path, &publishers, kv_limit, cache_dir.path());
        let mut rec_reqs = Vec::new();
        let mut rec_samples = Vec::new();
        let mut rec_ordinary_ns = 0u64;
        let mut displaced_ordinary = 0usize;
        let mut pre_refresh_target_ordinary = 0usize;
        let mut refresh_hit_target_gpu_ns: Option<u64> = None;
        let mut recovered_ordinary = 0usize;

        for iter in 0..20usize {
            let (reqs, samples) = async_rt.block_on(run_with_trace(s3.rt(), |rt| {
                let fe = s3.frontend.clone();
                let geom = s3.geom;
                let samp = s3.sampling.clone();
                async move {
                    let tokens = build_fixed_len_prompt(&fe, 700 + iter, PROMPT_LEN);
                    let p = make_prompt(
                        tokens,
                        geom,
                        samp,
                        7000 + iter as u64,
                        256,
                        format!("recover-{iter}"),
                    );
                    vec![drive_single_request(&rt, p, 256).await]
                }
            }));
            for s in &samples {
                let gmeta = &s3.meta[s.graph];
                if s.selection.origin == TimingOrigin::Ordinary {
                    rec_ordinary_ns = rec_ordinary_ns.saturating_add(sample_observed_ns(s));
                    if matches!(gmeta.kind, GraphKind::Decode | GraphKind::Speculative) {
                        if gmeta.persistent_key == target_key {
                            if refresh_hit_target_gpu_ns.is_some() {
                                recovered_ordinary += 1;
                            } else {
                                pre_refresh_target_ordinary += 1;
                            }
                        } else if refresh_hit_target_gpu_ns.is_none()
                            && s.selection.freshness != CostFreshness::Unknown
                            && (gmeta.kind == winning_c1_meta.kind
                                || (winning_c1_meta.kind == GraphKind::Speculative
                                    && gmeta.kind == GraphKind::Decode))
                            && gmeta.batch == winning_c1_meta.batch
                            && gmeta.tokens <= winning_c1_meta.tokens
                            && gmeta.packed <= winning_c1_meta.packed
                            && gmeta.prefill <= winning_c1_meta.prefill
                        {
                            displaced_ordinary += 1;
                        }
                    }
                } else if s.selection.origin == TimingOrigin::Refresh
                    && gmeta.persistent_key == target_key
                {
                    assert!(
                        !s.queued || s.gpu_ns.is_some(),
                        "queued Refresh probe without GPU event timing cannot validate recovery"
                    );
                    if refresh_hit_target_gpu_ns.is_none() {
                        assert_eq!(
                            s.selection.retained_ns, poisoned_nanos,
                            "first Refresh probe must observe the exact 10x restored poisoned cost"
                        );
                    }
                    if let Some(gpu) = s.gpu_ns {
                        refresh_hit_target_gpu_ns.get_or_insert(gpu);
                    }
                }
            }
            rec_reqs.extend(reqs);
            rec_samples.extend(samples);
            if refresh_hit_target_gpu_ns.is_some() && recovered_ordinary >= 4 {
                break;
            }
            if rec_ordinary_ns >= 25_000_000_000 {
                break;
            }
        }

        let s3_meta = s3.meta.clone();
        s3.close();

        let (_, saved_after_recovery) = read_cost_map(&cache_file);
        let recovered_nanos = *saved_after_recovery
            .get(&target_key)
            .expect("target key present after recovery");

        println!(
            "{}",
            json!({
                "phase": "phase4_cost_change_recovery",
                "target_key": target_key,
                "poisoned_keys": poisoned_keys,
                "baseline_ms": baseline_nanos as f64 / 1e6,
                "poisoned_ms": poisoned_nanos as f64 / 1e6,
                "refresh_probe_ms": refresh_hit_target_gpu_ns.map(|v| v as f64 / 1e6),
                "recovered_persisted_ms": recovered_nanos as f64 / 1e6,
                "pre_refresh_target_ordinary": pre_refresh_target_ordinary,
                "displaced_ordinary": displaced_ordinary,
                "recovered_ordinary": recovered_ordinary,
                "requests": summarize_requests(&rec_reqs),
                "trace": summarize_samples(&rec_samples, &s3_meta),
            })
        );

        assert_eq!(
            pre_refresh_target_ordinary, 0,
            "10x poisoned winning graph must not be selected as Ordinary before Refresh"
        );
        assert!(
            displaced_ordinary > 0,
            "10x poisoned winning graph must be displaced by a dominated alternative before refresh"
        );
        let probe_ns = refresh_hit_target_gpu_ns
            .expect("funded Refresh must probe the 10x poisoned winning graph");
        assert!(
            probe_ns < baseline_nanos * 5 / 2,
            "refresh probe measured {probe_ns} ns vs baseline {baseline_nanos} ns"
        );
        assert!(
            recovered_nanos < baseline_nanos * 5 / 2,
            "persisted cost failed to recover from {poisoned_nanos} ns: got {recovered_nanos} ns vs baseline {baseline_nanos} ns"
        );
        assert!(
            recovered_ordinary > 0,
            "recovered winning graph must return to ordinary selection after funded Refresh"
        );
    }
}
