/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Preparation-only registration of shared RAM tables for native graph execution.

use crate::engram::Binding;
#[cfg(unix)]
use crate::engram::{PlaneSource, PreparedTables, SourceSegment, TableSource};
#[cfg(unix)]
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::{exceptions::PyKeyError, prelude::*};
#[cfg(unix)]
use std::{collections::HashMap, path::PathBuf};

#[cfg(unix)]
fn sources(value: &Bound<'_, PyAny>) -> PyResult<(usize, Vec<TableSource>)> {
    let vocabulary = value.get_item("vocabulary")?.extract()?;
    let mut tables = Vec::new();
    for table in value.get_item("tables")?.try_iter()? {
        let table = table?;
        let mut planes = Vec::new();
        for plane in table.get_item("planes")?.try_iter()? {
            let plane = plane?;
            let mut segments = Vec::new();
            for segment in plane.get_item("segments")?.try_iter()? {
                let segment = segment?;
                segments.push(SourceSegment {
                    path: PathBuf::from(segment.get_item("path")?.extract::<String>()?),
                    offset: segment.get_item("offset")?.extract()?,
                    nbytes: segment.get_item("nbytes")?.extract()?,
                });
            }
            planes.push(PlaneSource {
                segments,
                row_bytes: plane.get_item("row_bytes")?.extract()?,
            });
        }
        if planes.is_empty() || planes.len() > 2 {
            return Err(PyValueError::new_err(
                "embedding table requires weight plane and optional scale plane",
            ));
        }
        let weights_plane = planes.remove(0);
        let scales_plane = (!planes.is_empty()).then(|| planes.remove(0));
        let scales_name: Option<String> = match table.get_item("scales") {
            Ok(item) if item.is_none() => None,
            Ok(item) => Some(item.extract()?),
            Err(error) if error.is_instance_of::<PyKeyError>(table.py()) => None,
            Err(error) => return Err(error),
        };
        let scales = match (scales_plane, scales_name) {
            (Some(plane), Some(name)) => Some((plane, name)),
            (None, None) => None,
            _ => {
                return Err(PyValueError::new_err(
                    "embedding table scale plane and scale buffer binding must both be present or both absent",
                ));
            }
        };
        tables.push(TableSource {
            weights_plane,
            heads: table.get_item("heads")?.extract()?,
            weights: table.get_item("weights")?.extract()?,
            scales,
            hashes: table.get_item("hashes")?.extract()?,
            event: table.get_item("event")?.extract()?,
            request: table.get_item("request")?.extract()?,
        });
    }
    Ok((vocabulary, tables))
}

#[pyclass(name = "EmbeddingTables", module = "flare_heliopause")]
pub(crate) struct NativeEmbeddingTables {
    #[cfg(unix)]
    tables: PreparedTables,
}

#[pymethods]
impl NativeEmbeddingTables {
    #[new]
    #[pyo3(signature = (catalog, *, descriptors=None))]
    fn new(
        py: Python<'_>,
        catalog: &Bound<'_, PyAny>,
        descriptors: Option<Vec<i32>>,
    ) -> PyResult<Self> {
        #[cfg(unix)]
        {
            let (vocabulary, sources) = sources(catalog)?;
            let tables = py
                .detach(|| match descriptors {
                    Some(descriptors) => {
                        PreparedTables::from_shared(vocabulary, &sources, &descriptors)
                    }
                    None => PreparedTables::load(vocabulary, &sources),
                })
                .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
            Ok(Self { tables })
        }
        #[cfg(windows)]
        {
            let _ = (py, catalog, descriptors);
            Err(pyo3::exceptions::PyNotImplementedError::new_err(
                "shared RAM table handoff for ignition debug-serve requires Linux; load an exported core for native RAM serving",
            ))
        }
    }

    #[cfg(unix)]
    #[getter]
    fn descriptors(&self) -> Vec<i32> {
        self.tables.descriptors()
    }

    #[cfg(unix)]
    #[getter]
    fn nbytes(&self) -> usize {
        self.tables.nbytes()
    }

    #[cfg(unix)]
    #[pyo3(signature = (manifest, events, *, contract_json=None))]
    fn bind(
        &self,
        py: Python<'_>,
        manifest: &Bound<'_, PyAny>,
        events: HashMap<String, usize>,
        contract_json: Option<&str>,
    ) -> PyResult<NativeEmbeddingBinding> {
        let mut manifest = crate::python::execution_manifest(manifest)?;
        if manifest.engram.is_some() {
            return Err(PyValueError::new_err(
                "prepared execution already has embedding tables",
            ));
        }
        if let Some(contract_json) = contract_json {
            let contract = crate::python::parse_validated_engram_contract(
                contract_json,
                self.tables.table_count(),
            )?;
            manifest.bind_engram_graphs(&contract);
        }
        let binding = py
            .detach(|| self.tables.bind(&manifest, &events))
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
        Ok(NativeEmbeddingBinding { binding })
    }
}

#[pyclass(name = "EmbeddingBinding", module = "flare_heliopause")]
pub(crate) struct NativeEmbeddingBinding {
    binding: Binding,
}

pub(crate) fn binding(value: &Bound<'_, PyAny>) -> PyResult<Option<Binding>> {
    match value.get_item("engram") {
        Ok(value) if value.is_none() => Ok(None),
        Ok(value) => Ok(Some(
            value
                .extract::<PyRef<'_, NativeEmbeddingBinding>>()?
                .binding
                .clone(),
        )),
        Err(error) if error.is_instance_of::<PyKeyError>(value.py()) => Ok(None),
        Err(error) => Err(error),
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use pyo3::types::{PyDict, PyList};

    #[test]
    fn native_embedding_tables_bind_respects_contract_json_and_rejects_invalid_json() {
        use crate::python::{
            test_graph_contract, test_prepared_contract, test_py_graph, test_py_manifest,
        };
        use helios_core::model::contract::GraphOperation;

        let row_bytes = 16usize;
        let weight_file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(weight_file.path(), vec![0u8; 8 * row_bytes]).unwrap();
        let weight_path = weight_file.path();

        Python::initialize();
        Python::attach(|py| {
            let module = PyModule::new(py, "flare_heliopause").unwrap();
            module.add_class::<NativeEmbeddingTables>().unwrap();
            module.add_class::<NativeEmbeddingBinding>().unwrap();

            let table_entry = |suffix: &str| {
                let seg = PyDict::new(py);
                seg.set_item("path", weight_path.to_str().unwrap()).unwrap();
                seg.set_item("offset", 0u64).unwrap();
                seg.set_item("nbytes", 8 * row_bytes).unwrap();
                let plane = PyDict::new(py);
                plane.set_item("segments", PyList::new(py, [seg]).unwrap()).unwrap();
                plane.set_item("row_bytes", row_bytes).unwrap();
                let entry = PyDict::new(py);
                entry.set_item("planes", PyList::new(py, [plane]).unwrap()).unwrap();
                entry.set_item("heads", 1usize).unwrap();
                entry.set_item("weights", format!("emb_weights{suffix}")).unwrap();
                entry.set_item("hashes", format!("emb_hashes{suffix}")).unwrap();
                entry.set_item("event", format!("emb_ready{suffix}")).unwrap();
                entry.set_item("request", format!("emb_requests{suffix}")).unwrap();
                entry
            };
            let catalog = PyDict::new(py);
            catalog.set_item("vocabulary", 8usize).unwrap();
            catalog.set_item("tables", PyList::new(py, [table_entry("")]).unwrap()).unwrap();

            let tables = module
                .getattr("EmbeddingTables")
                .unwrap()
                .call1((&catalog,))
                .unwrap();

            // Omni manifest where decode has 16 packed tokens and diffusion_encode has 8, while
            // embedding buffers are sized for 8 tokens only.
            let manifest = test_py_manifest(
                py,
                16,
                serde_json::json!([
                    {"name": "emb_weights", "address": 0x40000, "nbytes": 8 * 16, "dtype": "uint8", "shape": [8, 16], "strides": [16, 1]},
                    {"name": "emb_hashes", "address": 0x50000, "nbytes": 8 * 8, "dtype": "int64", "shape": [8, 1], "strides": [1, 1]},
                    {"name": "emb_requests", "address": 0x60000, "nbytes": 9 * 8, "dtype": "int64", "shape": [9], "strides": [1]},
                ]),
                serde_json::json!([
                    test_py_graph("decode", "decode", 101, 16, 1, serde_json::json!([])),
                    test_py_graph("diffusion_encode", "diffusion_encode", 102, 1, 8, serde_json::json!([])),
                ]),
            );
            let events = PyDict::new(py);
            events.set_item("emb_ready", 1usize).unwrap();

            let assert_bind_value_err =
                |target: &Bound<'_, PyAny>, contract_json: &str, needle: &str| {
                    let kwargs = PyDict::new(py);
                    kwargs.set_item("contract_json", contract_json).unwrap();
                    let err = target
                        .call_method("bind", (&manifest, &events), Some(&kwargs))
                        .unwrap_err();
                    assert!(err.is_instance_of::<PyValueError>(py));
                    assert!(err.to_string().contains(needle), "{err}");
                };

            // Invalid JSON fails with PyValueError.
            assert_bind_value_err(&tables, "not-json", "invalid prepared storage contract");

            // Without contract_json, legacy fallback checks decode(16) against 8-row buffers and fails.
            let legacy_err = tables
                .call_method1("bind", (&manifest, &events))
                .unwrap_err();
            assert!(legacy_err.is_instance_of::<PyRuntimeError>(py));
            assert!(
                legacy_err
                    .to_string()
                    .contains("buffer geometry differs from its catalog"),
                "expected legacy decode(16) geometry failure, got: {legacy_err}"
            );

            // With contract_json binding embedding_tables to diffusion_encode(8), pure-CPU
            // manifest + geometry validation succeeds inside bind and reaches CUDA stream init.
            let contract = test_prepared_contract(
                3,
                8,
                vec![
                    test_graph_contract("decode", GraphOperation::Decode, vec![], vec![]),
                    test_graph_contract(
                        "diffusion_encode",
                        GraphOperation::DiffusionEncode,
                        vec![0],
                        vec![],
                    ),
                ],
            );
            let ok_json = serde_json::to_string(&contract).unwrap();
            let ok_kwargs = PyDict::new(py);
            ok_kwargs.set_item("contract_json", &ok_json).unwrap();
            match tables.call_method("bind", (&manifest, &events), Some(&ok_kwargs)) {
                Ok(bound) => {
                    assert!(bound.extract::<PyRef<'_, NativeEmbeddingBinding>>().is_ok());
                }
                Err(err) => {
                    assert!(err.is_instance_of::<PyRuntimeError>(py));
                    let msg = err.to_string();
                    assert!(
                        msg.contains("CUDA") || msg.contains("cuCtx") || msg.contains("cuStream"),
                        "expected post-validation CUDA driver/context error on dummy context, got: {msg}"
                    );
                }
            }

            // Representative table_count boundary checks preserving sensitivity to Some(table_count).
            let mut out_of_range = contract.clone();
            out_of_range.graphs[1].embedding_tables = vec![99];
            assert_bind_value_err(
                &tables,
                &serde_json::to_string(&out_of_range).unwrap(),
                "absent embedding-table resource",
            );

            let two_catalog = PyDict::new(py);
            two_catalog.set_item("vocabulary", 8usize).unwrap();
            two_catalog
                .set_item(
                    "tables",
                    PyList::new(py, [table_entry("_0"), table_entry("_1")]).unwrap(),
                )
                .unwrap();
            let two_tables = module
                .getattr("EmbeddingTables")
                .unwrap()
                .call1((&two_catalog,))
                .unwrap();
            assert_bind_value_err(&two_tables, &ok_json, "complete embedding-table catalog");
        });
    }
}
