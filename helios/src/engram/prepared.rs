/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Immutable resident tables shared across preparation-owned rank processes.

use super::{Binding, Index, Plane, Planes, Shared, Table, reader};
use crate::{
    Result,
    execution::{Dtype, ExecutionManifest},
};
use std::{
    collections::{HashMap, HashSet},
    fs::File,
    os::fd::FromRawFd,
    path::PathBuf,
    sync::Arc,
};

/// A checkpoint range containing consecutive complete rows of a table plane.
#[derive(Clone, Debug)]
pub struct SourceSegment {
    pub path: PathBuf,
    pub offset: u64,
    pub nbytes: usize,
}

/// Ordered checkpoint ranges assembled into one resident plane without conversion.
#[derive(Clone, Debug)]
pub struct PlaneSource {
    pub segments: Vec<SourceSegment>,
    pub row_bytes: usize,
}

/// Table geometry and the prepared buffers consumed by native row delivery.
#[derive(Clone, Debug)]
pub struct TableSource {
    pub weights_plane: PlaneSource,
    pub heads: usize,
    pub weights: String,
    pub scales: Option<(PlaneSource, String)>,
    pub hashes: String,
    pub event: String,
    pub request: Option<String>,
}

/// Read-only RAM planes. Shared descriptors keep one physical copy across ranks;
/// delivery staging and CUDA events belong to each rank's native binding.
pub struct PreparedTables {
    index: Arc<Index>,
    data: Vec<(Arc<reader::Resident>, Option<Arc<reader::Resident>>)>,
}

impl PreparedTables {
    fn index(vocabulary: usize, sources: &[TableSource]) -> Result<Arc<Index>> {
        if vocabulary == 0 || sources.is_empty() {
            return Err("embedding catalog requires a vocabulary and tables".into());
        }
        let mut names = HashSet::new();
        let mut events = HashSet::new();
        let mut tables = Vec::new();
        let mut total_bytes = 0usize;
        for (table_idx, source) in sources.iter().enumerate() {
            if source.heads == 0
                || source.heads > 64
                || source.event.is_empty()
                || !events.insert(source.event.clone())
                || [&source.weights, &source.hashes]
                    .into_iter()
                    .chain(source.scales.iter().map(|(_, name)| name))
                    .chain(source.request.iter())
                    .any(|name| name.is_empty() || !names.insert(name.clone()))
            {
                return Err("invalid embedding table bindings or head count".into());
            }
            let mut rows = None;
            let mut validate_plane = |plane: &PlaneSource| -> Result<Plane> {
                if plane.row_bytes == 0 || plane.segments.is_empty() {
                    return Err("invalid embedding table source plane".into());
                }
                let mut nbytes = 0usize;
                for segment in &plane.segments {
                    if segment.path.as_os_str().is_empty()
                        || segment.nbytes == 0
                        || segment.nbytes % plane.row_bytes != 0
                        || segment
                            .offset
                            .checked_add(segment.nbytes as u64)
                            .is_none_or(|end| end > i64::MAX as u64)
                    {
                        return Err("invalid embedding table source segment".into());
                    }
                    nbytes = nbytes
                        .checked_add(segment.nbytes)
                        .ok_or("embedding source plane exceeds host range")?;
                }
                let count = nbytes / plane.row_bytes;
                total_bytes = total_bytes
                    .checked_add(nbytes)
                    .ok_or("resident embedding catalog exceeds host range")?;
                if rows
                    .replace(count)
                    .is_some_and(|previous| previous != count)
                {
                    return Err(
                        "embedding weight and scale planes have different row counts".into(),
                    );
                }
                Ok(Plane::single(0, 0, nbytes, plane.row_bytes))
            };
            let weights_plane = validate_plane(&source.weights_plane)?;
            let scales_plane = source
                .scales
                .as_ref()
                .map(|(plane, _)| validate_plane(plane))
                .transpose()?;
            tables.push(Table {
                layer: table_idx as u32,
                planes: Planes {
                    weights: weights_plane,
                    scales: scales_plane,
                },
                partition: None,
                heads: source.heads,
                per_rank: false,
                weights: source.weights.clone(),
                scales: source.scales.as_ref().map(|(_, name)| name.clone()),
                hashes: source.hashes.clone(),
                event: source.event.clone(),
                request: source.request.clone(),
                prefetch: None,
            });
        }
        Ok(Arc::new(Index { tables }))
    }

    /// Load checkpoint spans once into sealed RAM-backed files. Serving never
    /// opens or reads the checkpoint files after this constructor succeeds.
    pub fn load(vocabulary: usize, sources: &[TableSource]) -> Result<Self> {
        let index = Self::index(vocabulary, sources)?;
        let load_plane = |source: &PlaneSource, plane: &Plane| -> Result<Arc<reader::Resident>> {
            let segments = source
                .segments
                .iter()
                .map(|segment| {
                    let file = File::open(&segment.path)
                        .map_err(|error| format!("open embedding source segment: {error}"))?;
                    Ok((file, segment.offset, segment.nbytes))
                })
                .collect::<Result<Vec<_>>>()?;
            Ok(Arc::new(reader::Resident::load_segments(plane, &segments)?))
        };
        let mut data = Vec::new();
        for (source, table) in sources.iter().zip(&index.tables) {
            let weights = load_plane(&source.weights_plane, &table.planes.weights)?;
            let scales = source
                .scales
                .as_ref()
                .zip(table.planes.scales.as_ref())
                .map(|((src, _), plane)| load_plane(src, plane))
                .transpose()?;
            data.push((weights, scales));
        }
        Ok(Self { index, data })
    }

    /// Map shared resident planes received during rank setup. The caller keeps
    /// ownership of its descriptors; this object duplicates and retains them.
    pub fn from_shared(
        vocabulary: usize,
        sources: &[TableSource],
        descriptors: &[i32],
    ) -> Result<Self> {
        let index = Self::index(vocabulary, sources)?;
        let expected_descriptors: usize = index
            .tables
            .iter()
            .map(|table| 1 + usize::from(table.planes.scales.is_some()))
            .sum();
        if descriptors.len() != expected_descriptors {
            return Err("shared embedding descriptor count differs from its catalog".into());
        }
        let dup_plane = |plane: &Plane, descriptor: i32| -> Result<Arc<reader::Resident>> {
            let owned = unsafe { libc::fcntl(descriptor, libc::F_DUPFD_CLOEXEC, 0) };
            if owned < 0 {
                return Err(format!(
                    "duplicate resident embedding descriptor: {}",
                    std::io::Error::last_os_error()
                )
                .into());
            }
            let file = unsafe { File::from_raw_fd(owned) };
            Ok(Arc::new(reader::Resident::from_shared(file, plane)?))
        };
        let mut data = Vec::new();
        let mut cursor = descriptors.iter().copied();
        for table in &index.tables {
            let weights = dup_plane(&table.planes.weights, cursor.next().unwrap())?;
            let scales = table
                .planes
                .scales
                .as_ref()
                .map(|plane| dup_plane(plane, cursor.next().unwrap()))
                .transpose()?;
            data.push((weights, scales));
        }
        Ok(Self { index, data })
    }

    /// Borrowed file descriptors, ordered by table and then weight/scale plane.
    pub fn descriptors(&self) -> Vec<i32> {
        self.data
            .iter()
            .flat_map(|(weights, scales)| {
                std::iter::once(
                    weights
                        .descriptor()
                        .expect("prepared resident weights plane must be memfd-backed"),
                )
                .chain(scales.as_ref().map(|plane| {
                    plane
                        .descriptor()
                        .expect("prepared resident scales plane must be memfd-backed")
                }))
            })
            .collect()
    }

    pub fn table_count(&self) -> usize {
        self.index.tables.len()
    }

    pub fn nbytes(&self) -> usize {
        self.index
            .tables
            .iter()
            .flat_map(|table| table.planes.iter())
            .map(|plane| plane.nbytes)
            .sum()
    }

    /// Validate manifest, consumer graphs, readiness events, buffer geometry, mailbox
    /// alignment, and host-hash bindings before opening CUDA streams or readers.
    fn validate_binding(
        &self,
        manifest: &ExecutionManifest,
        events: &HashMap<String, usize>,
    ) -> Result<(usize, Vec<usize>)> {
        manifest.validate()?;
        let tokens = manifest
            .graphs
            .iter()
            .enumerate()
            .filter(|(i, _)| manifest.graph_consumes_engram(*i))
            .map(|(_, graph)| graph.packed_tokens())
            .max()
            .ok_or("embedding catalog lacks consumer graphs")?;
        let mut handles = Vec::new();
        for table in &self.index.tables {
            let handle = events
                .get(&table.event)
                .copied()
                .filter(|handle| *handle != 0)
                .ok_or("prepared embedding readiness event is missing")?;
            handles.push(handle);
            let rows = tokens
                .checked_mul(table.heads)
                .ok_or("embedding row capacity exceeds host range")?;
            let mut required = vec![
                (
                    &table.weights,
                    Dtype::Uint8,
                    rows,
                    table.planes.weights.row_bytes,
                ),
                (&table.hashes, Dtype::Int64, tokens, table.heads),
            ];
            if let (Some(name), Some(plane)) = (&table.scales, &table.planes.scales) {
                required.push((name, Dtype::Uint8, rows, plane.row_bytes));
            }
            for (name, dtype, height, width) in required {
                let buffer = manifest.buffer(name)?;
                if buffer.dtype != dtype
                    || buffer.shape.len() != 2
                    || buffer.shape[0] < height
                    || buffer.shape[1] != width
                    || buffer.strides != [width, 1]
                {
                    return Err(
                        "prepared embedding buffer geometry differs from its catalog".into(),
                    );
                }
            }
            if let Some(name) = &table.request {
                let request = manifest.buffer(name)?;
                if request.dtype != Dtype::Int64
                    || request.shape.len() != 1
                    || request.shape[0] <= rows
                    || request.strides != [1]
                    || request.address % 8 != 0
                {
                    return Err("invalid prepared embedding request mailbox".into());
                }
            } else if manifest
                .graphs
                .iter()
                .enumerate()
                .filter(|(i, _)| manifest.graph_consumes_engram(*i))
                .any(|(_, graph)| {
                    !graph.input_bindings.iter().any(|binding| {
                        binding.buffer_name == table.hashes
                            && binding.nbytes >= graph.packed_tokens() * table.heads * 8
                    })
                })
            {
                return Err("prepared embedding graph lacks its hash input binding".into());
            }
        }
        Ok((tokens, handles))
    }

    /// Attach process-local native delivery to already captured graph buffers.
    /// Every diagnostic rank has its own staging and completion accounting;
    /// only the immutable resident table bytes are shared across processes.
    pub fn bind(
        &self,
        manifest: &ExecutionManifest,
        events: &HashMap<String, usize>,
    ) -> Result<Binding> {
        let (tokens, handles) = self.validate_binding(manifest, events)?;
        let stats = Arc::new(super::Stats::default());
        let readers = self
            .data
            .iter()
            .map(|(weights, scales)| {
                reader::Reader::resident(weights.clone(), scales.clone(), stats.clone())
            })
            .collect();
        Ok(Binding {
            shared: Shared::with_readers(
                self.index.clone(),
                readers,
                1,
                tokens,
                manifest.context,
                manifest.device,
                stats,
                None,
                false,
            )?,
            rank: 0,
            events: handles,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn separate_checkpoint_planes_are_shared_without_reopening_sources() {
        let root =
            std::env::temp_dir().join(format!("helios-embedding-sources-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let first = root.join("weights.bin");
        let second = root.join("scales.bin");
        let weights: Vec<_> = (0..9000).map(|i| (i * 13 + (i / 256) * 17) as u8).collect();
        let scales: Vec<_> = (0..1000).map(|i| (i * 17) as u8).collect();
        std::fs::write(&first, &weights).unwrap();
        std::fs::write(&second, &scales).unwrap();
        let sources = [TableSource {
            weights_plane: PlaneSource {
                segments: vec![
                    SourceSegment {
                        path: first.clone(),
                        offset: 37 + 4096,
                        nbytes: 4096,
                    },
                    SourceSegment {
                        path: first,
                        offset: 37,
                        nbytes: 4096,
                    },
                ],
                row_bytes: 256,
            },
            heads: 24,
            weights: "weights".into(),
            scales: Some((
                PlaneSource {
                    segments: vec![
                        SourceSegment {
                            path: second.clone(),
                            offset: 43 + 128,
                            nbytes: 128,
                        },
                        SourceSegment {
                            path: second,
                            offset: 43,
                            nbytes: 128,
                        },
                    ],
                    row_bytes: 8,
                },
                "scales".into(),
            )),
            hashes: "hashes".into(),
            event: "ready".into(),
            request: Some("requests".into()),
        }];
        let owner = PreparedTables::load(129280, &sources).unwrap();
        assert_eq!(owner.nbytes(), 8448);
        let peer = PreparedTables::from_shared(129280, &sources, &owner.descriptors()).unwrap();
        assert!(PreparedTables::from_shared(129280, &sources, &[-1, -1]).is_err());
        assert!(PreparedTables::from_shared(129280, &sources, &owner.descriptors()[..1]).is_err());
        std::fs::remove_dir_all(root).unwrap();
        drop(owner);
        let mut reader = reader::Reader::resident(
            peer.data[0].0.clone(),
            peer.data[0].1.clone(),
            Arc::default(),
        );
        let mut output = vec![0; 3 * (256 + 8)];
        reader
            .gather(&peer.index.tables[0].planes, &[31, -1, 0], &mut output)
            .unwrap();
        assert_eq!(&output[..256], &weights[37 + 15 * 256..37 + 16 * 256]);
        assert_eq!(&output[256..512], &[0; 256]);
        assert_eq!(&output[512..768], &weights[37 + 16 * 256..37 + 17 * 256]);
        assert_eq!(&output[768..776], &scales[43 + 15 * 8..43 + 16 * 8]);
        assert_eq!(&output[776..784], &[0; 8]);
        assert_eq!(&output[784..], &scales[43 + 16 * 8..43 + 17 * 8]);
        assert!(
            reader
                .gather(&peer.index.tables[0].planes, &[32], &mut vec![0; 264])
                .is_err()
        );
    }

    fn single_plane_sources(
        root: &std::path::Path,
        row_bytes: usize,
        offset: u64,
        prefix: &str,
        request: Option<&str>,
    ) -> (Vec<u8>, [TableSource; 1]) {
        std::fs::create_dir_all(root).unwrap();
        let path = root.join("weights.bin");
        let weights: Vec<u8> = (0..offset as usize + 16 * row_bytes)
            .map(|i| ((i * 19 + i / 64) & 0xFF) as u8)
            .collect();
        std::fs::write(&path, &weights).unwrap();
        let sources = [TableSource {
            weights_plane: PlaneSource {
                segments: vec![SourceSegment {
                    path,
                    offset,
                    nbytes: 16 * row_bytes,
                }],
                row_bytes,
            },
            heads: 1,
            weights: format!("{prefix}_weights"),
            scales: None,
            hashes: format!("{prefix}_hashes"),
            event: format!("{prefix}_ready"),
            request: request.map(str::to_string),
        }];
        (weights, sources)
    }

    fn test_graph(
        name: &str,
        kind: crate::execution::GraphKind,
        token_capacity: usize,
        input_bindings: Vec<crate::execution::InputBinding>,
    ) -> crate::execution::GraphDescriptor {
        crate::execution::GraphDescriptor {
            name: name.into(),
            kind,
            sampling_mode: crate::execution::SamplingMode::General,
            handle: 1,
            batch_capacity: 1,
            token_capacity,
            packed_token_capacity: 0,
            prefill_capacity: 0,
            confidence_width: 0,
            draft_tokens: 0,
            estimated_duration_ns: 1000,
            input_bindings,
            tuned_bindings: vec![],
            output_bindings: vec![],
            grammar_delivery: false,
        }
    }

    #[test]
    fn single_plane_table_shares_one_descriptor_and_gathers_rows() {
        let root = std::env::temp_dir().join(format!(
            "helios-embedding-single-{}",
            std::process::id()
        ));
        let row_bytes = 512;
        let (weights, sources) =
            single_plane_sources(&root, row_bytes, 37, "ple", Some("ple_requests"));
        let owner = PreparedTables::load(16, &sources).unwrap();
        assert_eq!(owner.descriptors().len(), 1);
        assert_eq!(owner.nbytes(), 16 * row_bytes);
        let peer = PreparedTables::from_shared(16, &sources, &owner.descriptors()).unwrap();
        assert!(PreparedTables::from_shared(16, &sources, &[]).is_err());
        assert!(PreparedTables::from_shared(16, &sources, &[-1, -1]).is_err());
        std::fs::remove_dir_all(root).unwrap();
        drop(owner);
        let mut reader = reader::Reader::resident(peer.data[0].0.clone(), None, Arc::default());
        let mut output = vec![0xA5; 3 * row_bytes];
        reader
            .gather(&peer.index.tables[0].planes, &[15, -1, 0], &mut output)
            .unwrap();
        assert_eq!(&output[..row_bytes], &weights[37 + 15 * row_bytes..37 + 16 * row_bytes]);
        assert_eq!(&output[row_bytes..2 * row_bytes], &vec![0u8; row_bytes]);
        assert_eq!(&output[2 * row_bytes..], &weights[37..37 + row_bytes]);
    }

    #[test]
    fn bind_tracks_per_graph_engram_participation_across_diffusion_and_omni() {
        use crate::execution::{BufferDescriptor, GraphKind, InputBinding, OutputReadback};

        let root = std::env::temp_dir().join(format!(
            "helios-embedding-diffusion-bind-{}",
            std::process::id()
        ));
        let row_bytes = 256;
        let (_, sources) =
            single_plane_sources(&root, row_bytes, 0, "embed", Some("embed_requests"));
        let tables = PreparedTables::load(16, &sources).unwrap();
        let (_, host_hash_sources) = single_plane_sources(&root, row_bytes, 0, "embed", None);
        let host_hash_tables = PreparedTables::load(16, &host_hash_sources).unwrap();
        std::fs::remove_dir_all(&root).unwrap();

        let base_bindings = vec![
            InputBinding { buffer_name: "frame_index".into(), host_offset: 0, nbytes: 4 },
            InputBinding { buffer_name: "submission_sequence".into(), host_offset: 8, nbytes: 8 },
        ];
        let mut with_hashes = base_bindings.clone();
        with_hashes.push(InputBinding {
            buffer_name: "embed_hashes".into(),
            host_offset: 16,
            nbytes: 16 * 8,
        });
        let base_manifest = |mut graphs: Vec<crate::execution::GraphDescriptor>,
                             engram_graphs,
                             weight_rows,
                             hash_rows| {
            for (idx, graph) in graphs.iter_mut().enumerate() {
                graph.handle = idx + 1;
            }
            let mut manifest = crate::execution::tests::manifest();
            manifest.input_frame_bytes = 256;
            manifest.buffers.extend([
                BufferDescriptor { name: "embed_weights".into(), address: 0x20_0000, nbytes: weight_rows * row_bytes, dtype: Dtype::Uint8, shape: vec![weight_rows, row_bytes], strides: vec![row_bytes, 1] },
                BufferDescriptor { name: "embed_hashes".into(), address: 0x30_0000, nbytes: hash_rows * 8, dtype: Dtype::Int64, shape: vec![hash_rows, 1], strides: vec![1, 1] },
                BufferDescriptor { name: "embed_requests".into(), address: 0x40_0000, nbytes: (hash_rows + 1) * 8, dtype: Dtype::Int64, shape: vec![hash_rows + 1], strides: vec![1] },
                BufferDescriptor { name: "rgb_out".into(), address: 0x50_0000, nbytes: 16 * 16 * 3, dtype: Dtype::Uint8, shape: vec![1, 16, 16, 3], strides: vec![16 * 16 * 3, 16 * 3, 3, 1] },
            ]);
            manifest.graphs = graphs;
            manifest.engram_graphs = engram_graphs;
            manifest
        };
        let events = HashMap::from([("embed_ready".into(), 1usize)]);

        // Denoise + decode alone must fail with "embedding catalog lacks consumer graphs".
        let mut decode_graph =
            test_graph("decode_b1", GraphKind::DiffusionDecode, 256, base_bindings.clone());
        decode_graph.output_bindings.push(OutputReadback {
            buffer_name: "rgb_out".into(),
            rank_zero_only: true,
        });
        let no_encode = base_manifest(
            vec![
                test_graph("denoise_b1", GraphKind::DiffusionDenoise, 256, base_bindings.clone()),
                decode_graph,
            ],
            None,
            64,
            64,
        );
        let err = tables.bind(&no_encode, &events).unwrap_err().to_string();
        assert!(err.contains("lacks consumer graphs"), "unexpected error: {err}");

        // Pure diffusion without explicit engram_graphs never silently opts DiffusionEncode in.
        let unopted_encode = base_manifest(
            vec![test_graph("encode_b1", GraphKind::DiffusionEncode, 64, base_bindings.clone())],
            None,
            64,
            64,
        );
        let err = tables.bind(&unopted_encode, &events).unwrap_err().to_string();
        assert!(err.contains("lacks consumer graphs"), "unexpected error: {err}");

        // Explicit DiffusionEncode consumer validates buffer rows against its 64-token capacity.
        let with_encode_undersized = base_manifest(
            vec![test_graph("encode_b1", GraphKind::DiffusionEncode, 64, base_bindings.clone())],
            Some(vec![0]),
            32,
            64,
        );
        let err = tables
            .bind(&with_encode_undersized, &events)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("buffer geometry differs from its catalog"),
            "DiffusionEncode should pass consumer check and fail undersized geometry, got: {err}"
        );

        // Host-hash mode (request: None) requires hash input binding on participating DiffusionEncode.
        let missing_hash_binding = base_manifest(
            vec![test_graph("encode_b1", GraphKind::DiffusionEncode, 16, base_bindings.clone())],
            Some(vec![0]),
            16,
            16,
        );
        let err = host_hash_tables
            .bind(&missing_hash_binding, &events)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("lacks its hash input binding"),
            "unexpected error: {err}"
        );

        // Legacy text-Engram Omni (engram_graphs: None, request: None): Prefill(16) has hash
        // binding while wider DiffusionEncode(128) does not; sizing stays at 16 and skips encode.
        let legacy_omni = base_manifest(
            vec![
                test_graph("prefill_16", GraphKind::Prefill, 16, with_hashes.clone()),
                test_graph("encode_128", GraphKind::DiffusionEncode, 128, base_bindings.clone()),
            ],
            None,
            16,
            16,
        );
        assert_eq!(
            host_hash_tables.validate_binding(&legacy_omni, &events).unwrap(),
            (16, vec![1]),
            "legacy text-Engram Omni must validate against Prefill(16) and ignore DiffusionEncode(128)"
        );

        // Explicit DiffusionEncode-Engram Omni: wider Prefill(128) without hash binding is ignored;
        // sizing and hash-binding validation apply strictly to DiffusionEncode(16).
        let diffusion_omni = base_manifest(
            vec![
                test_graph("prefill_128", GraphKind::Prefill, 128, base_bindings),
                test_graph("encode_16", GraphKind::DiffusionEncode, 16, with_hashes),
            ],
            Some(vec![1]),
            16,
            16,
        );
        assert_eq!(
            host_hash_tables.validate_binding(&diffusion_omni, &events).unwrap(),
            (16, vec![1]),
            "DiffusionEncode-Engram Omni must validate against DiffusionEncode(16) and ignore Prefill(128)"
        );
    }
}
