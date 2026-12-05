/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Capture prepared CUDA graph declarations and their reachable storage.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::ffi::{CStr, c_char, c_int, c_uint, c_void};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use libloading::Library;
use prost::Message;

use super::{
    Allocation, Argument, CaptureRequest, DeviceIdentity, ExportResult, FilePart, FileSource,
    Kernel, RankOutput, Relocation, WeightPayloadGroup, WeightPayloadSourceSpan,
    WeightPayloadSources, cubin, invalid, weight_payload,
    reachability::{Reachability, merge_ranges, subtract_ranges},
    recorder::Recorder,
    wire,
};

type Handle = *mut c_void;

macro_rules! cuda_api {
    (
        $(
            $(#[$meta:meta])*
            $field:ident : $symbol:literal ( $($arg:ty),* )
        );* $(;)?
    ) => {
        pub(crate) struct CudaApi {
            $(
                $(#[$meta])*
                pub(crate) $field: unsafe extern "C" fn($($arg),*) -> c_int,
            )*
        }

        impl CudaApi {
            fn load(library: &Library) -> ExportResult<Self> {
                // SAFETY: Each signature matches the NVIDIA CUDA driver ABI, and
                // `Cuda` retains `library` for the lifetime of this function table.
                unsafe {
                    Ok(Self {
                        $(
                            $(#[$meta])*
                            $field: *library.get(concat!($symbol, "\0").as_bytes())?,
                        )*
                    })
                }
            }
        }
    };
}

cuda_api! {
    get_error_string: "cuGetErrorString"(c_int, *mut *const c_char);
    ctx_get_current: "cuCtxGetCurrent"(*mut Handle);
    ctx_set_current: "cuCtxSetCurrent"(Handle);
    ctx_synchronize: "cuCtxSynchronize"();
    ctx_get_device: "cuCtxGetDevice"(*mut c_int);
    ctx_get_flags: "cuCtxGetFlags"(*mut c_uint);
    ctx_get_cache_config: "cuCtxGetCacheConfig"(*mut c_int);
    ctx_get_limit: "cuCtxGetLimit"(*mut usize, c_int);
    device_get_attribute: "cuDeviceGetAttribute"(*mut c_int, c_int, c_int);
    pointer_get_attribute: "cuPointerGetAttribute"(*mut c_void, c_int, u64);
    mem_alloc: "cuMemAlloc_v2"(*mut u64, usize);
    mem_free: "cuMemFree_v2"(u64);
    mem_host_alloc: "cuMemHostAlloc"(*mut Handle, usize, c_uint);
    mem_free_host: "cuMemFreeHost"(Handle);
    memcpy_htod_async: "cuMemcpyHtoDAsync_v2"(u64, *const c_void, usize, Handle);
    memcpy_dtoh_async: "cuMemcpyDtoHAsync_v2"(Handle, u64, usize, Handle);
    memset_d8: "cuMemsetD8_v2"(u64, u8, usize);
    stream_create: "cuStreamCreate"(*mut Handle, c_uint);
    stream_synchronize: "cuStreamSynchronize"(Handle);
    stream_destroy: "cuStreamDestroy_v2"(Handle);
    event_create: "cuEventCreate"(*mut Handle, c_uint);
    event_record: "cuEventRecord"(Handle, Handle);
    event_synchronize: "cuEventSynchronize"(Handle);
    event_destroy: "cuEventDestroy_v2"(Handle);
    func_get_module: "cuFuncGetModule"(*mut Handle, Handle);
    func_get_name: "cuFuncGetName"(*mut *const c_char, Handle);
    func_get_attribute: "cuFuncGetAttribute"(*mut c_int, c_int, Handle);
    func_get_param_info: "cuFuncGetParamInfo"(Handle, usize, *mut usize, *mut usize);
    kernel_get_function: "cuKernelGetFunction"(*mut Handle, Handle);
    library_get_module: "cuLibraryGetModule"(*mut Handle, Handle);
    module_get_global: "cuModuleGetGlobal_v2"(*mut u64, *mut usize, Handle, *const c_char);
    tensor_map_replace_address: "cuTensorMapReplaceAddress"(*mut c_void, *mut c_void);
    graph_exec_get_flags: "cuGraphExecGetFlags"(Handle, *mut u64);
    graph_get_nodes: "cuGraphGetNodes"(Handle, *mut Handle, *mut usize);
    graph_node_get_type: "cuGraphNodeGetType"(Handle, *mut c_int);
    graph_kernel_node_get_params: "cuGraphKernelNodeGetParams_v2"(Handle, *mut KernelParams);
    graph_kernel_node_get_attribute: "cuGraphKernelNodeGetAttribute"(Handle, c_int, *mut c_void);
    graph_memcpy_node_get_params: "cuGraphMemcpyNodeGetParams"(Handle, *mut CopyParams);
    graph_memset_node_get_params: "cuGraphMemsetNodeGetParams"(Handle, *mut MemsetParams);
    graph_event_wait_node_get_event: "cuGraphEventWaitNodeGetEvent"(Handle, *mut Handle);
    graph_get_edges: "cuGraphGetEdges_v2"(Handle, *mut Handle, *mut Handle, *mut [u8; 8], *mut usize);
    #[cfg(test)]
    init: "cuInit"(u32);
    #[cfg(test)]
    ctx_create: "cuCtxCreate_v2"(*mut Handle, u32, c_int);
    #[cfg(test)]
    memcpy_htod: "cuMemcpyHtoD_v2"(u64, *const u8, usize);
    #[cfg(test)]
    ctx_destroy: "cuCtxDestroy_v2"(Handle);
}

macro_rules! cuda_api_field {
    ($api:expr, "cuCtxGetCurrent") => { $api.ctx_get_current };
    ($api:expr, "cuCtxSetCurrent") => { $api.ctx_set_current };
    ($api:expr, "cuCtxSynchronize") => { $api.ctx_synchronize };
    ($api:expr, "cuCtxGetDevice") => { $api.ctx_get_device };
    ($api:expr, "cuCtxGetFlags") => { $api.ctx_get_flags };
    ($api:expr, "cuCtxGetCacheConfig") => { $api.ctx_get_cache_config };
    ($api:expr, "cuCtxGetLimit") => { $api.ctx_get_limit };
    ($api:expr, "cuDeviceGetAttribute") => { $api.device_get_attribute };
    ($api:expr, "cuPointerGetAttribute") => { $api.pointer_get_attribute };
    ($api:expr, "cuMemAlloc_v2") => { $api.mem_alloc };
    ($api:expr, "cuMemFree_v2") => { $api.mem_free };
    ($api:expr, "cuMemHostAlloc") => { $api.mem_host_alloc };
    ($api:expr, "cuMemFreeHost") => { $api.mem_free_host };
    ($api:expr, "cuMemcpyHtoDAsync_v2") => { $api.memcpy_htod_async };
    ($api:expr, "cuMemcpyDtoHAsync_v2") => { $api.memcpy_dtoh_async };
    ($api:expr, "cuMemsetD8_v2") => { $api.memset_d8 };
    ($api:expr, "cuStreamCreate") => { $api.stream_create };
    ($api:expr, "cuStreamSynchronize") => { $api.stream_synchronize };
    ($api:expr, "cuStreamDestroy_v2") => { $api.stream_destroy };
    ($api:expr, "cuEventCreate") => { $api.event_create };
    ($api:expr, "cuEventRecord") => { $api.event_record };
    ($api:expr, "cuEventSynchronize") => { $api.event_synchronize };
    ($api:expr, "cuEventDestroy_v2") => { $api.event_destroy };
    ($api:expr, "cuFuncGetModule") => { $api.func_get_module };
    ($api:expr, "cuFuncGetName") => { $api.func_get_name };
    ($api:expr, "cuFuncGetAttribute") => { $api.func_get_attribute };
    ($api:expr, "cuFuncGetParamInfo") => { $api.func_get_param_info };
    ($api:expr, "cuKernelGetFunction") => { $api.kernel_get_function };
    ($api:expr, "cuLibraryGetModule") => { $api.library_get_module };
    ($api:expr, "cuModuleGetGlobal_v2") => { $api.module_get_global };
    ($api:expr, "cuTensorMapReplaceAddress") => { $api.tensor_map_replace_address };
    ($api:expr, "cuGraphExecGetFlags") => { $api.graph_exec_get_flags };
    ($api:expr, "cuGraphGetNodes") => { $api.graph_get_nodes };
    ($api:expr, "cuGraphNodeGetType") => { $api.graph_node_get_type };
    ($api:expr, "cuGraphKernelNodeGetParams_v2") => { $api.graph_kernel_node_get_params };
    ($api:expr, "cuGraphKernelNodeGetAttribute") => { $api.graph_kernel_node_get_attribute };
    ($api:expr, "cuGraphMemcpyNodeGetParams") => { $api.graph_memcpy_node_get_params };
    ($api:expr, "cuGraphMemsetNodeGetParams") => { $api.graph_memset_node_get_params };
    ($api:expr, "cuGraphEventWaitNodeGetEvent") => { $api.graph_event_wait_node_get_event };
    ($api:expr, "cuGraphGetEdges_v2") => { $api.graph_get_edges };
    ($api:expr, "cuInit") => { $api.init };
    ($api:expr, "cuCtxCreate_v2") => { $api.ctx_create };
    ($api:expr, "cuMemcpyHtoD_v2") => { $api.memcpy_htod };
    ($api:expr, "cuCtxDestroy_v2") => { $api.ctx_destroy };
}

macro_rules! status {
    ($cuda:expr, $name:tt, ($($ty:ty),*), $($arg:expr),* $(,)?) => {{
        let api = $cuda.api()?;
        let function: unsafe extern "C" fn($($ty),*) -> c_int = cuda_api_field!(api, $name);
        unsafe { function($($arg),*) }
    }};
    ($cuda:expr, $name:tt, ()) => {{
        let api = $cuda.api()?;
        let function: unsafe extern "C" fn() -> c_int = cuda_api_field!(api, $name);
        unsafe { function() }
    }};
}
macro_rules! cu {
    ($cuda:expr, $name:tt, ($($ty:ty),*), $($arg:expr),* $(,)?) => {{
        let status = status!($cuda, $name, ($($ty),*), $($arg),*);
        $cuda.check($name, status)
    }};
    ($cuda:expr, $name:tt, ()) => {{ $cuda.check($name, status!($cuda, $name, ())) }};
}

pub(crate) struct Cuda {
    library: Library,
    api: std::sync::OnceLock<CudaApi>,
}
impl Cuda {
    pub(crate) fn new() -> ExportResult<Self> {
        #[cfg(windows)]
        let library =
            unsafe { libloading::os::windows::Library::load_with_flags("nvcuda.dll", 0x800)? }
                .into();
        #[cfg(not(windows))]
        let library = unsafe { Library::new("libcuda.so.1")? };
        Ok(Self {
            library,
            api: std::sync::OnceLock::new(),
        })
    }
    pub(crate) fn api(&self) -> ExportResult<&CudaApi> {
        if let Some(api) = self.api.get() {
            return Ok(api);
        }
        let loaded = CudaApi::load(&self.library)?;
        let _ = self.api.set(loaded);
        Ok(self.api.get().unwrap())
    }
    fn check(&self, name: &str, status: c_int) -> ExportResult<()> {
        if status == 0 {
            return Ok(());
        }
        let mut message = std::ptr::null();
        if let Some(api) = self.api.get() {
            unsafe {
                (api.get_error_string)(status, &mut message);
            }
        } else if let Ok(function) = unsafe {
            self.library
                .get::<unsafe extern "C" fn(c_int, *mut *const c_char) -> c_int>(
                    b"cuGetErrorString\0",
                )
        } {
            unsafe {
                function(status, &mut message);
            }
        }
        let message = if message.is_null() {
            "unknown error".into()
        } else {
            unsafe { CStr::from_ptr(message) }.to_string_lossy()
        };
        Err(invalid(format!("{name}: CUDA {status}: {message}")))
    }
    fn current(&self) -> ExportResult<usize> {
        let mut context = std::ptr::null_mut();
        cu!(self, "cuCtxGetCurrent", (*mut Handle), &mut context)?;
        Ok(context as usize)
    }
    fn synchronize(&self) -> ExportResult<()> {
        cu!(self, "cuCtxSynchronize", ())
    }
    fn is_device(&self, address: u64) -> ExportResult<bool> {
        let mut memory = 0i32;
        cu!(
            self,
            "cuPointerGetAttribute",
            (*mut c_void, c_int, u64),
            (&mut memory as *mut i32).cast(),
            2,
            address
        )?;
        Ok(memory == 2)
    }
}

struct ContextGuard<'a> {
    cuda: &'a Cuda,
    previous: usize,
}
impl<'a> ContextGuard<'a> {
    fn enter(cuda: &'a Cuda, context: usize) -> ExportResult<Self> {
        if context == 0 {
            return Err(invalid("export requires a live CUDA context"));
        }
        let previous = cuda.current()?;
        cu!(cuda, "cuCtxSetCurrent", (Handle), context as Handle)?;
        Ok(Self { cuda, previous })
    }
}
impl Drop for ContextGuard<'_> {
    fn drop(&mut self) {
        let _ = (|| -> ExportResult<()> {
            cu!(
                self.cuda,
                "cuCtxSetCurrent",
                (Handle),
                self.previous as Handle
            )
        })();
    }
}

#[repr(C)]
#[derive(Default)]
pub(crate) struct KernelParams {
    function: Handle,
    grid: [u32; 3],
    block: [u32; 3],
    shared: u32,
    params: *mut Handle,
    extra: *mut Handle,
    kernel: Handle,
    context: Handle,
}
#[repr(C)]
#[derive(Default)]
pub(crate) struct MemsetParams {
    destination: u64,
    pitch: usize,
    value: u32,
    element_size: u32,
    width: usize,
    height: usize,
}
#[repr(C)]
#[derive(Default)]
struct CopyEndpoint {
    x: usize,
    y: usize,
    z: usize,
    lod: usize,
    memory: c_int,
    host: Handle,
    device: u64,
    array: Handle,
    reserved: Handle,
    pitch: usize,
    height: usize,
}
#[repr(C)]
#[derive(Default)]
pub(crate) struct CopyParams {
    source: CopyEndpoint,
    destination: CopyEndpoint,
    width: usize,
    height: usize,
    depth: usize,
}

fn kernel_params(cuda: &Cuda, node: Handle) -> ExportResult<(KernelParams, usize)> {
    let mut params = KernelParams::default();
    cu!(
        cuda,
        "cuGraphKernelNodeGetParams_v2",
        (Handle, *mut KernelParams),
        node,
        &mut params
    )?;
    let mut function = params.function;
    if function.is_null() {
        cu!(
            cuda,
            "cuKernelGetFunction",
            (*mut Handle, Handle),
            &mut function,
            params.kernel
        )?;
    }
    if function.is_null() {
        return Err(invalid("kernel node has no CUDA function"));
    }
    Ok((params, function as usize))
}

fn nodes(cuda: &Cuda, graph: usize) -> ExportResult<Vec<Handle>> {
    let mut count = 0usize;
    cu!(
        cuda,
        "cuGraphGetNodes",
        (Handle, *mut Handle, *mut usize),
        graph as Handle,
        std::ptr::null_mut(),
        &mut count
    )?;
    let mut nodes = vec![std::ptr::null_mut(); count];
    cu!(
        cuda,
        "cuGraphGetNodes",
        (Handle, *mut Handle, *mut usize),
        graph as Handle,
        nodes.as_mut_ptr(),
        &mut count
    )?;
    nodes.truncate(count);
    Ok(nodes)
}

fn node_kind(cuda: &Cuda, node: Handle) -> ExportResult<c_int> {
    let mut kind = 0;
    cu!(
        cuda,
        "cuGraphNodeGetType",
        (Handle, *mut c_int),
        node,
        &mut kind
    )?;
    Ok(kind)
}

fn reference(
    allocations: &[Allocation],
    address: u64,
    nbytes: u64,
) -> ExportResult<wire::Reference> {
    let end = address
        .checked_add(nbytes)
        .ok_or_else(|| invalid("CUDA span address overflow"))?;
    let mut matches = allocations
        .iter()
        .filter(|a| a.address <= address && end <= a.address + a.nbytes);
    let allocation = matches
        .next()
        .ok_or_else(|| invalid(format!("unregistered CUDA span {address:#x}+{nbytes}")))?;
    if matches.next().is_some() {
        return Err(invalid("CUDA span belongs to overlapping allocations"));
    }
    Ok(wire::Reference {
        allocation: allocation.name.clone(),
        offset: address - allocation.address,
    })
}

fn address(allocations: &[Allocation], reference: &super::Reference) -> ExportResult<u64> {
    let allocation = allocations
        .iter()
        .find(|a| a.name == reference.allocation)
        .ok_or_else(|| {
            invalid(format!(
                "unregistered graph allocation: {}",
                reference.allocation
            ))
        })?;
    if reference.offset >= allocation.nbytes {
        return Err(invalid("allocation reference offset is out of bounds"));
    }
    Ok(allocation.address + reference.offset)
}
fn relocation(value: &Relocation) -> ExportResult<wire::Relocation> {
    let kind = match value.kind.as_str() {
        "pointer" => 0,
        "tensor_map" => 1,
        _ => return Err(invalid("unsupported relocation kind")),
    };
    Ok(wire::Relocation {
        offset: value.offset,
        target: Some(wire::Reference {
            allocation: value.target.allocation.clone(),
            offset: value.target.offset,
        }),
        kind,
    })
}
fn check_relocations(
    allocations: &[Allocation],
    size: u64,
    relocations: &[Relocation],
) -> ExportResult<()> {
    let mut relocations: Vec<_> = relocations.iter().collect();
    relocations.sort_by_key(|r| r.offset);
    let mut end = 0;
    for binding in relocations {
        let width = match binding.kind.as_str() {
            "pointer" => 8,
            "tensor_map" => 128,
            _ => return Err(invalid("unsupported relocation kind")),
        };
        let stop = binding
            .offset
            .checked_add(width)
            .ok_or_else(|| invalid("relocation extent overflow"))?;
        if binding.offset < end || stop > size {
            return Err(invalid("invalid or overlapping relocation fields"));
        }
        address(allocations, &binding.target)?;
        end = stop;
    }
    Ok(())
}
fn check_bindings(
    cuda: &Cuda,
    allocations: &[Allocation],
    data: &[u8],
    relocations: &[Relocation],
) -> ExportResult<()> {
    for binding in relocations {
        let target = address(allocations, &binding.target)?;
        let offset = binding.offset as usize;
        if binding.kind == "pointer" {
            if data.get(offset..offset + 8) != Some(target.to_le_bytes().as_slice()) {
                return Err(invalid(format!(
                    "pointer binding does not match {}",
                    binding.target.allocation
                )));
            }
        } else {
            #[repr(C, align(64))]
            struct TensorMap([u8; 128]);
            let original = data
                .get(offset..offset + 128)
                .ok_or_else(|| invalid("tensor-map binding outside argument"))?;
            let mut map = TensorMap(original.try_into().unwrap());
            cu!(
                cuda,
                "cuTensorMapReplaceAddress",
                (*mut c_void, *mut c_void),
                map.0.as_mut_ptr().cast(),
                target as usize as Handle
            )?;
            if map.0.as_slice() != original {
                return Err(invalid(format!(
                    "tensor-map binding does not match {}",
                    binding.target.allocation
                )));
            }
        }
    }
    Ok(())
}

unsafe fn argument_data(
    params: &KernelParams,
    layout: &[(usize, usize)],
) -> ExportResult<Vec<Vec<u8>>> {
    if !params.params.is_null() {
        if !params.extra.is_null() {
            return Err(invalid(
                "kernel specifies both parameter-array and packed arguments",
            ));
        }
        return layout
            .iter()
            .enumerate()
            .map(|(index, &(_, size))| {
                let pointer = unsafe { *params.params.add(index) };
                if pointer.is_null() {
                    return Err(invalid("kernel parameter array contains a null argument"));
                }
                Ok(unsafe { std::slice::from_raw_parts(pointer.cast::<u8>(), size) }.to_vec())
            })
            .collect();
    }
    if params.extra.is_null() {
        return if layout.is_empty() {
            Ok(vec![])
        } else {
            Err(invalid("kernel has parameters but no launch arguments"))
        };
    }
    let mut buffer: *const u8 = std::ptr::null();
    let mut size_pointer: *const usize = std::ptr::null();
    let mut terminated = false;
    let mut seen = [false; 3];
    for index in (0..5).step_by(2) {
        let tag = unsafe { *params.extra.add(index) } as usize;
        if tag == 0 {
            terminated = true;
            break;
        }
        if index == 4 || tag > 2 || seen[tag] {
            return Err(invalid("invalid packed kernel argument options"));
        }
        seen[tag] = true;
        let value = unsafe { *params.extra.add(index + 1) };
        match tag {
            1 => buffer = value as *const u8,
            2 => size_pointer = value as *const usize,
            _ => return Err(invalid("invalid packed kernel argument options")),
        }
    }
    if !terminated {
        return Err(invalid("packed kernel argument options lack a terminator"));
    }
    if size_pointer.is_null() {
        return Err(invalid("packed kernel arguments lack a buffer size"));
    }
    let nbytes = unsafe { *size_pointer };
    if nbytes > 0 && buffer.is_null() {
        return Err(invalid("packed kernel arguments lack a buffer"));
    }
    layout
        .iter()
        .map(|&(offset, size)| {
            if offset.checked_add(size).is_none_or(|end| end > nbytes) {
                return Err(invalid(
                    "kernel parameter extends beyond its packed argument buffer",
                ));
            }
            if size == 0 {
                return Ok(vec![]);
            }
            Ok(unsafe { std::slice::from_raw_parts(buffer.add(offset), size) }.to_vec())
        })
        .collect()
}

fn function_layout(cuda: &Cuda, function: usize) -> ExportResult<Vec<(usize, usize)>> {
    let get_param_info = cuda.api()?.func_get_param_info;
    let mut layout = Vec::new();
    for index in 0..4096usize {
        let (mut offset, mut size) = (0usize, 0usize);
        let status = unsafe { get_param_info(function as Handle, index, &mut offset, &mut size) };
        if status == 1 {
            return Ok(layout);
        }
        cuda.check("cuFuncGetParamInfo", status)?;
        if size == 0 {
            return Err(invalid("kernel arguments must have positive sizes"));
        }
        layout.push((offset, size));
    }
    Err(invalid("kernel exceeds supported parameter count"))
}

const KERNEL_ATTRIBUTES: [c_int; 10] = [1, 2, 4, 5, 8, 9, 10, 11, 13, 14];

fn kernel_cluster_size(kernel: &wire::Kernel) -> ExportResult<u32> {
    let Some(attribute) = kernel
        .attributes
        .iter()
        .find(|attr| attr.id == helios_core::runtime_core::CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION)
    else {
        return Ok(0);
    };
    let Some(blob) = attribute.value.as_ref() else {
        return Ok(0);
    };
    helios_core::runtime_core::kernel_cluster_size_from_bytes(&blob.data)
        .map_err(|error| invalid(error.to_string()))
}

fn graph_sm_requirements(
    nodes: &[wire::Node],
    declared_min_compute_sms: u32,
) -> ExportResult<(u32, u32)> {
    let mut max_cluster_size = 0u32;
    for node in nodes {
        if let Some(wire::node::Operation::Kernel(kernel)) = &node.operation {
            max_cluster_size = max_cluster_size.max(kernel_cluster_size(kernel)?);
        }
    }
    Ok((declared_min_compute_sms, max_cluster_size))
}

#[derive(Debug)]
struct RecordedKernel {
    function: usize,
    grid: [u32; 3],
    block: [u32; 3],
    shared: u32,
    arguments: Vec<u8>,
    attributes: Vec<(c_int, [u64; 8])>,
    attribute_11: bool,
}

#[derive(Debug)]
enum RecordedNode {
    Kernel(RecordedKernel),
    Copy {
        source: u64,
        destination: u64,
        nbytes: u64,
    },
    Memset {
        destination: u64,
        pitch: u64,
        value: u32,
        element_size: u32,
        width: u64,
        height: u64,
    },
    Empty,
    EventWait(usize),
}

#[derive(Debug)]
pub(crate) struct RecordedGraph {
    pub(crate) context: usize,
    flags: u64,
    layouts: BTreeMap<usize, Vec<(usize, usize)>>,
    nodes: Vec<RecordedNode>,
    edges: Vec<wire::Edge>,
}

#[cfg(test)]
impl RecordedGraph {
    pub(crate) fn empty(context: usize) -> Self {
        Self {
            context,
            flags: 0,
            layouts: BTreeMap::new(),
            nodes: vec![],
            edges: vec![],
        }
    }
}

fn executable_flags(cuda: &Cuda, executable: usize) -> ExportResult<u64> {
    let mut flags = 0u64;
    cu!(
        cuda,
        "cuGraphExecGetFlags",
        (Handle, *mut u64),
        executable as Handle,
        &mut flags
    )?;
    Ok(flags)
}

#[allow(clippy::type_complexity)]
fn record_kernel_arguments(
    cuda: &Cuda,
    context: usize,
    node: Handle,
    layouts: &mut BTreeMap<usize, Vec<(usize, usize)>>,
    recorder: Option<&Recorder>,
) -> ExportResult<(KernelParams, usize, Vec<u8>)> {
    let (params, function, layout, arguments) = match recorder.filter(|r| r.is_active()) {
        Some(recorder) => {
            let mut outcome = None;
            for _ in 0..8 {
                let pre_epoch = recorder.unload_epoch();
                let (params, function) = kernel_params(cuda, node)?;
                if let Some(cached) = recorder.with_cached_function_layout(
                    context,
                    function,
                    pre_epoch,
                    |layout| unsafe { argument_data(&params, layout) },
                ) {
                    let (layout, parts) = cached?;
                    outcome = Some((
                        params,
                        function,
                        layout,
                        parts.into_iter().flatten().collect(),
                    ));
                    break;
                }
                let mut module = std::ptr::null_mut();
                cu!(
                    cuda,
                    "cuFuncGetModule",
                    (*mut Handle, Handle),
                    &mut module,
                    function as Handle
                )?;
                let layout = function_layout(cuda, function)?;
                if let Some((layout, parts)) = recorder.finish_missed_function_layout(
                    context,
                    module as usize,
                    function,
                    pre_epoch,
                    layout,
                    |layout| unsafe { argument_data(&params, layout) },
                )? {
                    outcome = Some((
                        params,
                        function,
                        layout,
                        parts.into_iter().flatten().collect(),
                    ));
                    break;
                }
            }
            outcome.ok_or_else(|| invalid("captured function's module was unloaded during export"))?
        }
        None => {
            let (params, function) = kernel_params(cuda, node)?;
            let layout = match layouts.get(&function) {
                Some(existing) => existing.clone(),
                None => function_layout(cuda, function)?,
            };
            let arguments = unsafe { argument_data(&params, &layout)? }
                .into_iter()
                .flatten()
                .collect();
            (params, function, layout, arguments)
        }
    };
    match layouts.entry(function) {
        std::collections::btree_map::Entry::Vacant(entry) => {
            entry.insert(layout);
        }
        std::collections::btree_map::Entry::Occupied(entry) => {
            if entry.get() != &layout {
                return Err(invalid(
                    "captured function's module was unloaded during export",
                ));
            }
        }
    }
    Ok((params, function, arguments))
}

fn record_kernel(
    cuda: &Cuda,
    context: usize,
    node: Handle,
    layouts: &mut BTreeMap<usize, Vec<(usize, usize)>>,
    recorder: Option<&Recorder>,
) -> ExportResult<RecordedKernel> {
    let (params, function, arguments) =
        record_kernel_arguments(cuda, context, node, layouts, recorder)?;
    let get_attribute = cuda.api()?.graph_kernel_node_get_attribute;
    let mut attributes = Vec::new();
    let mut attribute_11 = false;
    for id in KERNEL_ATTRIBUTES {
        let mut value = [0u64; 8];
        let status = unsafe { get_attribute(node, id, value.as_mut_ptr().cast()) };
        if id == 11 && status == 1 {
            continue;
        }
        cuda.check(&format!("cuGraphKernelNodeGetAttribute({id})"), status)?;
        if id == 11 {
            attribute_11 = true;
        }
        let any = value.iter().any(|&v| v != 0);
        if id == 13 && any {
            return Err(invalid(
                "device-updatable kernel nodes require explicit export support",
            ));
        }
        if id != 13 && any {
            attributes.push((id, value));
        }
    }
    Ok(RecordedKernel {
        function,
        grid: params.grid,
        block: params.block,
        shared: params.shared,
        arguments,
        attributes,
        attribute_11,
    })
}

fn record_graph(
    cuda: &Cuda,
    graph: usize,
    flags: u64,
    recorder: Option<&Recorder>,
    mut node_id: impl FnMut(usize) -> ExportResult<u64>,
) -> ExportResult<RecordedGraph> {
    let context = cuda.current()?;
    if graph == 0 || context == 0 || flags & !9 != 0 {
        return Err(invalid(
            "graph recording requires a live template, context, and supported instantiation flags",
        ));
    }
    let mut ordered = nodes(cuda, graph)?
        .into_iter()
        .map(|node| Ok((node_id(node as usize)?, node)))
        .collect::<ExportResult<Vec<_>>>()?;
    ordered.sort_by_key(|&(id, _)| id);
    let node_indices: HashMap<_, _> = ordered
        .iter()
        .enumerate()
        .map(|(index, &(_, node))| (node as usize, index as u64))
        .collect();
    let mut layouts = BTreeMap::new();
    let mut result = Vec::with_capacity(ordered.len());
    for (_, node) in ordered {
        let operation = match node_kind(cuda, node)? {
            0 => RecordedNode::Kernel(record_kernel(cuda, context, node, &mut layouts, recorder)?),
            1 => {
                let mut params = CopyParams::default();
                cu!(
                    cuda,
                    "cuGraphMemcpyNodeGetParams",
                    (Handle, *mut CopyParams),
                    node,
                    &mut params
                )?;
                if params.height != 1 || params.depth != 1 {
                    return Err(invalid(
                        "only contiguous device-to-device graph copies are supported",
                    ));
                }
                for endpoint in [&params.source, &params.destination] {
                    if ![2, 4].contains(&endpoint.memory)
                        || endpoint.y != 0
                        || endpoint.z != 0
                        || endpoint.lod != 0
                        || (endpoint.memory == 4 && !cuda.is_device(endpoint.device)?)
                    {
                        return Err(invalid(
                            "only contiguous device-to-device graph copies are supported",
                        ));
                    }
                }
                RecordedNode::Copy {
                    source: params
                        .source
                        .device
                        .checked_add(params.source.x as u64)
                        .ok_or_else(|| invalid("copy source address overflow"))?,
                    destination: params
                        .destination
                        .device
                        .checked_add(params.destination.x as u64)
                        .ok_or_else(|| invalid("copy destination address overflow"))?,
                    nbytes: params.width as u64,
                }
            }
            2 => {
                let mut params = MemsetParams::default();
                cu!(
                    cuda,
                    "cuGraphMemsetNodeGetParams",
                    (Handle, *mut MemsetParams),
                    node,
                    &mut params
                )?;
                RecordedNode::Memset {
                    destination: params.destination,
                    pitch: params.pitch as u64,
                    value: params.value,
                    element_size: params.element_size,
                    width: params.width as u64,
                    height: params.height as u64,
                }
            }
            5 => RecordedNode::Empty,
            6 => {
                let mut event = std::ptr::null_mut();
                cu!(
                    cuda,
                    "cuGraphEventWaitNodeGetEvent",
                    (Handle, *mut Handle),
                    node,
                    &mut event
                )?;
                RecordedNode::EventWait(event as usize)
            }
            kind => return Err(invalid(format!("unsupported CUDA graph node type {kind}"))),
        };
        result.push(operation);
    }
    let mut count = 0usize;
    cu!(
        cuda,
        "cuGraphGetEdges_v2",
        (Handle, *mut Handle, *mut Handle, *mut [u8; 8], *mut usize),
        graph as Handle,
        std::ptr::null_mut(),
        std::ptr::null_mut(),
        std::ptr::null_mut(),
        &mut count
    )?;
    let mut sources = vec![std::ptr::null_mut(); count];
    let mut destinations = sources.clone();
    let mut data = vec![[0u8; 8]; count];
    if count > 0 {
        cu!(
            cuda,
            "cuGraphGetEdges_v2",
            (Handle, *mut Handle, *mut Handle, *mut [u8; 8], *mut usize),
            graph as Handle,
            sources.as_mut_ptr(),
            destinations.as_mut_ptr(),
            data.as_mut_ptr(),
            &mut count
        )?;
    }
    let edges = sources
        .into_iter()
        .zip(destinations)
        .zip(data)
        .take(count)
        .map(|((source, destination), data)| {
            Ok(wire::Edge {
                source: *node_indices
                    .get(&(source as usize))
                    .ok_or_else(|| invalid("graph edge has unregistered source"))?,
                destination: *node_indices
                    .get(&(destination as usize))
                    .ok_or_else(|| invalid("graph edge has unregistered destination"))?,
                data: data.to_vec(),
            })
        })
        .collect::<ExportResult<Vec<_>>>()?;
    Ok(RecordedGraph {
        context,
        flags,
        layouts,
        nodes: result,
        edges,
    })
}

pub(crate) fn record_prepared_graph(
    graph: usize,
    executable: usize,
    recorder: &Recorder,
) -> ExportResult<RecordedGraph> {
    if graph == 0 || executable == 0 {
        return Err(invalid(
            "graph recording requires live template and executable handles",
        ));
    }
    let cuda = recorder.cuda()?;
    record_graph(
        cuda,
        graph,
        executable_flags(cuda, executable)?,
        Some(recorder),
        |node| recorder.graph_node_id(node),
    )
}

pub(crate) fn record_prepared_template(
    graph: usize,
    flags: u64,
    recorder: &Recorder,
) -> ExportResult<RecordedGraph> {
    let cuda = recorder.cuda()?;
    record_graph(cuda, graph, flags, Some(recorder), |node| {
        recorder.graph_node_id(node)
    })
}

fn graph_metadata(
    cuda: &Cuda,
    graph: &super::GraphHandle,
    recorder: Option<&Recorder>,
    cupti: Option<&Library>,
) -> ExportResult<Arc<RecordedGraph>> {
    if graph.recorded != 0 {
        let recorded = recorder
            .ok_or_else(|| invalid("retained graph metadata requires a native module recorder"))?
            .recorded_template(graph.recorded)?;
        if recorded.context != cuda.current()? {
            return Err(invalid("retained graph metadata belongs to another CUDA context"));
        }
        return Ok(recorded);
    }
    if graph.graph == 0 {
        let recorded = recorder
            .ok_or_else(|| invalid("retained graph metadata requires a native module recorder"))?
            .recorded_graph(graph.executable)?;
        if recorded.context != cuda.current()?
            || recorded.flags != executable_flags(cuda, graph.executable)?
        {
            return Err(invalid(
                "retained graph metadata differs from its live executable or context",
            ));
        }
        return Ok(recorded);
    }
    let flags = match graph.instantiate_flags {
        Some(flags) => flags,
        None => executable_flags(cuda, graph.executable)?,
    };
    if let Some(recorder) = recorder {
        return Ok(Arc::new(record_graph(
            cuda,
            graph.graph,
            flags,
            Some(recorder),
            |node| recorder.graph_node_id(node),
        )?));
    }
    let mut get_node_id = None;
    Ok(Arc::new(record_graph(
        cuda,
        graph.graph,
        flags,
        None,
        |node| {
            let function = match get_node_id {
                Some(function) => function,
                None => {
                    let library =
                        cupti.ok_or_else(|| invalid("graph node ordering requires CUPTI"))?;
                    let resolved = unsafe {
                        *library.get::<unsafe extern "C" fn(Handle, *mut u64) -> c_int>(
                            b"cuptiGetGraphNodeId\0",
                        )?
                    };
                    get_node_id = Some(resolved);
                    resolved
                }
            };
            let mut id = 0u64;
            let status = unsafe { function(node as Handle, &mut id) };
            if status != 0 {
                return Err(invalid(format!("cuptiGetGraphNodeId: CUPTI {status}")));
            }
            Ok(id)
        },
    )?))
}

fn encode_kernel(
    cuda: &Cuda,
    recorded: &RecordedKernel,
    allocations: &[Allocation],
    kernels: &[Kernel],
    layouts: &[Vec<(usize, usize)>],
    indices: &HashMap<usize, usize>,
) -> ExportResult<wire::Kernel> {
    let index = *indices
        .get(&recorded.function)
        .ok_or_else(|| invalid("no explicit argument bindings for kernel"))?;
    let kernel = &kernels[index];
    let mut cursor = 0usize;
    let arguments = layouts[index]
        .iter()
        .zip(&kernel.arguments)
        .map(|(&(_, size), argument)| {
            let end = cursor
                .checked_add(size)
                .ok_or_else(|| invalid("kernel parameter size overflow"))?;
            let data = recorded
                .arguments
                .get(cursor..end)
                .ok_or_else(|| invalid("recorded kernel parameter bytes are truncated"))?;
            cursor = end;
            check_bindings(cuda, allocations, data, &argument.relocations)?;
            Ok(wire::Blob {
                data: data.to_vec(),
                relocations: argument
                    .relocations
                    .iter()
                    .map(relocation)
                    .collect::<ExportResult<_>>()?,
            })
        })
        .collect::<ExportResult<Vec<_>>>()?;
    if cursor != recorded.arguments.len() {
        return Err(invalid(
            "recorded kernel parameters differ from the CUDA function layout",
        ));
    }
    let mut attributes = Vec::new();
    for id in KERNEL_ATTRIBUTES {
        if id == 13 || id == 11 && !recorded.attribute_11 {
            continue;
        }
        let value = recorded
            .attributes
            .iter()
            .find(|(attribute, _)| *attribute == id)
            .map(|(_, value)| *value)
            .unwrap_or([0; 8]);
        if id == 14 && value.iter().all(|&v| v == 0) {
            continue;
        }
        let relocations = if id == 1 && value[1] != 0 {
            vec![wire::Relocation {
                offset: 0,
                target: Some(reference(allocations, value[0], value[1])?),
                kind: 0,
            }]
        } else {
            vec![]
        };
        attributes.push(wire::Attribute {
            id,
            value: Some(wire::Blob {
                data: value.into_iter().flat_map(u64::to_ne_bytes).collect(),
                relocations,
            }),
        });
    }
    Ok(wire::Kernel {
        function: index as u64,
        grid: recorded.grid.to_vec(),
        block: recorded.block.to_vec(),
        shared: recorded.shared,
        arguments,
        attributes,
    })
}

fn capture_graph(
    cuda: &Cuda,
    name: &str,
    recorded: &RecordedGraph,
    allocations: &[Allocation],
    kernels: &[Kernel],
    layouts: &[Vec<(usize, usize)>],
    indices: &HashMap<usize, usize>,
    events: &BTreeMap<String, usize>,
) -> ExportResult<(Vec<wire::Node>, Vec<wire::Edge>, u64)> {
    for (function, layout) in &recorded.layouts {
        let index = indices
            .get(function)
            .ok_or_else(|| invalid("no explicit argument bindings for kernel"))?;
        if layout != &layouts[*index] {
            return Err(invalid(
                "recorded kernel parameters differ from the CUDA function layout",
            ));
        }
    }
    let nodes = recorded
        .nodes
        .iter()
        .map(|node| {
            use wire::node::Operation;
            let operation = match node {
                RecordedNode::Kernel(kernel) => Operation::Kernel(encode_kernel(
                    cuda,
                    kernel,
                    allocations,
                    kernels,
                    layouts,
                    indices,
                )?),
                RecordedNode::Copy {
                    source,
                    destination,
                    nbytes,
                } => Operation::Copy(wire::Copy {
                    source: Some(reference(allocations, *source, *nbytes)?),
                    destination: Some(reference(allocations, *destination, *nbytes)?),
                    nbytes: *nbytes,
                }),
                RecordedNode::Memset {
                    destination,
                    pitch,
                    value,
                    element_size,
                    width,
                    height,
                } => {
                    let extent = height
                        .checked_sub(1)
                        .and_then(|h| h.checked_mul(*pitch))
                        .and_then(|n| {
                            width
                                .checked_mul(u64::from(*element_size))
                                .and_then(|w| n.checked_add(w))
                        })
                        .ok_or_else(|| invalid("invalid graph memset extent"))?;
                    Operation::Memset(wire::Memset {
                        destination: Some(reference(allocations, *destination, extent)?),
                        pitch: *pitch,
                        value: *value,
                        element_size: *element_size,
                        width: *width,
                        height: *height,
                    })
                }
                RecordedNode::Empty => Operation::Empty(wire::Empty {}),
                RecordedNode::EventWait(event) => {
                    let name = events
                        .iter()
                        .find(|(_, value)| **value == *event)
                        .map(|(name, _)| name.clone())
                        .ok_or_else(|| {
                            invalid(format!("graph {name}: undeclared external readiness event"))
                        })?;
                    Operation::EventWait(wire::EventWait { event: name })
                }
            };
            Ok(wire::Node {
                operation: Some(operation),
            })
        })
        .collect::<ExportResult<Vec<_>>>()?;
    Ok((nodes, recorded.edges.clone(), recorded.flags))
}

struct DownloadSlot {
    pointer: Handle,
    event: Handle,
    offset: u64,
    nbytes: usize,
}
struct Downloader<'a> {
    cuda: &'a Cuda,
    stream: Handle,
    fence: u64,
    slots: Vec<DownloadSlot>,
    drained: bool,
    downloaded: u64,
    #[cfg(test)]
    copies: u64,
}
impl<'a> Downloader<'a> {
    const CHUNK: usize = 8 << 20;
    const FENCE_BYTES: usize = 64;
    fn new(cuda: &'a Cuda) -> ExportResult<Self> {
        let mut this = Self {
            cuda,
            stream: std::ptr::null_mut(),
            fence: 0,
            slots: Vec::new(),
            drained: true,
            downloaded: 0,
            #[cfg(test)]
            copies: 0,
        };
        cu!(
            cuda,
            "cuMemAlloc_v2",
            (*mut u64, usize),
            &mut this.fence,
            Self::FENCE_BYTES
        )
        .map_err(|error| {
            invalid(format!(
                "allocating {}-byte D2H fence buffer: {error}",
                Self::FENCE_BYTES
            ))
        })?;
        cu!(
            cuda,
            "cuStreamCreate",
            (*mut Handle, c_uint),
            &mut this.stream,
            1
        )?;
        for _ in 0..2 {
            let mut pointer = std::ptr::null_mut();
            cu!(
                cuda,
                "cuMemHostAlloc",
                (*mut Handle, usize, c_uint),
                &mut pointer,
                Self::CHUNK,
                0
            )?;
            this.slots.push(DownloadSlot {
                pointer,
                event: std::ptr::null_mut(),
                offset: 0,
                nbytes: 0,
            });
            let slot = this.slots.last_mut().unwrap();
            cu!(
                cuda,
                "cuEventCreate",
                (*mut Handle, c_uint),
                &mut slot.event,
                2
            )?;
        }
        Ok(this)
    }
    fn drain(&mut self) -> ExportResult<()> {
        if self.stream.is_null() {
            return Ok(());
        }
        cu!(self.cuda, "cuStreamSynchronize", (Handle), self.stream)?;
        self.drained = true;
        Ok(())
    }
    /// Drain posted PCIe device-to-host writes into coherent host memory before
    /// stream or event completion.
    ///
    /// With PCIe Relaxed Ordering enabled, stream synchronization or a recorded
    /// completion event can become visible to the host before the trailing cache
    /// lines of an asynchronous device-to-host transfer land in pinned host RAM.
    /// Queueing a same-stream non-posted host-to-device read from the end of the
    /// staged host range forces prior posted writes to complete in host memory
    /// before subsequent synchronization returns.
    fn flush_d2h_tail(&self, host: *const u8, len: usize) -> ExportResult<()> {
        if len == 0 {
            return Ok(());
        }
        if host.is_null() || len > Self::CHUNK || self.fence == 0 {
            return Err(invalid(format!(
                "invalid D2H tail fence span ({len} bytes at {host:p}, fence {:#x})",
                self.fence
            )));
        }
        let count = len.min(Self::FENCE_BYTES);
        let tail = unsafe { host.add(len - count) }.cast::<c_void>();
        cu!(
            self.cuda,
            "cuMemcpyHtoDAsync_v2",
            (u64, *const c_void, usize, Handle),
            self.fence,
            tail,
            count,
            self.stream
        )
        .map_err(|error| {
            invalid(format!(
                "flushing {count}-byte D2H tail into fence {:#x}: {error}",
                self.fence
            ))
        })
    }
    fn read(&mut self, address: u64, memory: &str, output: &mut [u8]) -> ExportResult<()> {
        if memory == "mapped_host" {
            unsafe {
                std::ptr::copy_nonoverlapping(
                    address as usize as *const u8,
                    output.as_mut_ptr(),
                    output.len(),
                );
            }
            return Ok(());
        }
        for (index, chunk) in output.chunks_mut(Self::CHUNK).enumerate() {
            self.drained = false;
            self.downloaded += chunk.len() as u64;
            #[cfg(test)]
            { self.copies += 1; }
            let pointer = self.slots[0].pointer;
            cu!(
                self.cuda,
                "cuMemcpyDtoHAsync_v2",
                (Handle, u64, usize, Handle),
                pointer,
                address + (index * Self::CHUNK) as u64,
                chunk.len(),
                self.stream
            ).map_err(|error| invalid(format!(
                "reading {memory} storage at {:#x}+{}: {error}",
                address + (index * Self::CHUNK) as u64, chunk.len()
            )))?;
            self.flush_d2h_tail(pointer.cast::<u8>(), chunk.len())?;
            self.drain()?;
            chunk.copy_from_slice(unsafe {
                std::slice::from_raw_parts(pointer.cast::<u8>(), chunk.len())
            });
        }
        Ok(())
    }
    fn for_each(
        &mut self,
        allocation: &Allocation,
        spans: &[(u64, u64)],
        mut visit: impl FnMut(u64, &[u8]) -> ExportResult<()>,
    ) -> ExportResult<()> {
        let chunks = spans.iter().flat_map(|&(start, size)| {
            (0..size).step_by(Self::CHUNK).map(move |relative| {
                (
                    start + relative,
                    (size - relative).min(Self::CHUNK as u64) as usize,
                )
            })
        });
        if allocation.memory == "mapped_host" {
            for (offset, size) in chunks {
                visit(offset, unsafe {
                    std::slice::from_raw_parts(
                        (allocation.address + offset) as usize as *const u8,
                        size,
                    )
                })?;
            }
            return Ok(());
        }
        let mut pending = std::collections::VecDeque::new();
        for (offset, size) in chunks {
            if pending.len() == self.slots.len() {
                let index = pending.pop_front().unwrap();
                self.consume(index, &mut visit)?;
            }
            let index = if pending.is_empty() {
                0
            } else {
                1 - pending[0]
            };
            let (slot_ptr, slot_event) = {
                let slot = &mut self.slots[index];
                slot.offset = offset;
                slot.nbytes = size;
                (slot.pointer, slot.event)
            };
            self.drained = false;
            self.downloaded += size as u64;
            #[cfg(test)]
            { self.copies += 1; }
            cu!(
                self.cuda,
                "cuMemcpyDtoHAsync_v2",
                (Handle, u64, usize, Handle),
                slot_ptr,
                allocation.address + offset,
                size,
                self.stream
            ).map_err(|error| invalid(format!(
                "scanning allocation {:?} ({}) at {:#x}+{}, offset {offset}: {error}",
                allocation.name, allocation.memory, allocation.address + offset, size
            )))?;
            self.flush_d2h_tail(slot_ptr.cast::<u8>(), size)?;
            cu!(
                self.cuda,
                "cuEventRecord",
                (Handle, Handle),
                slot_event,
                self.stream
            )?;
            pending.push_back(index);
        }
        while let Some(index) = pending.pop_front() {
            self.consume(index, &mut visit)?;
        }
        self.drain()
    }
    fn consume(
        &mut self,
        index: usize,
        visit: &mut impl FnMut(u64, &[u8]) -> ExportResult<()>,
    ) -> ExportResult<()> {
        let slot = &self.slots[index];
        cu!(self.cuda, "cuEventSynchronize", (Handle), slot.event)?;
        visit(slot.offset, unsafe {
            std::slice::from_raw_parts(slot.pointer.cast::<u8>(), slot.nbytes)
        })
    }
}
impl Drop for Downloader<'_> {
    fn drop(&mut self) {
        if !self.drained && self.drain().is_err() {
            return;
        }
        for slot in &self.slots {
            if !slot.event.is_null() {
                let _ = (|| -> ExportResult<()> {
                    cu!(self.cuda, "cuEventDestroy_v2", (Handle), slot.event)
                })();
            }
            let _ = (|| -> ExportResult<()> {
                cu!(self.cuda, "cuMemFreeHost", (Handle), slot.pointer)
            })();
        }
        if !self.stream.is_null() {
            let _ = (|| -> ExportResult<()> {
                cu!(self.cuda, "cuStreamDestroy_v2", (Handle), self.stream)
            })();
        }
        if self.fence != 0 {
            let _ = (|| -> ExportResult<()> {
                cu!(self.cuda, "cuMemFree_v2", (u64), self.fence)
            })();
        }
    }
}

fn live_pieces(allocation: &Allocation, inactive: &[(u64, u64)]) -> Vec<Allocation> {
    let (begin, end, granule) = (
        allocation.address,
        allocation.address + allocation.nbytes,
        allocation.alignment,
    );
    let mut cursor = begin;
    let mut pieces = Vec::new();
    for &(start, stop) in inactive {
        if stop <= begin {
            continue;
        }
        if start >= end {
            break;
        }
        let start = start.max(begin).div_ceil(granule) * granule;
        let stop = stop.min(end) / granule * granule;
        if start < stop {
            if cursor < start {
                pieces.push((cursor, start));
            }
            cursor = cursor.max(stop);
        }
    }
    if cursor < end {
        pieces.push((cursor, end));
    }
    if pieces.is_empty() || pieces == [(begin, end)] {
        return vec![allocation.clone()];
    }
    let count = pieces.len();
    pieces
        .into_iter()
        .enumerate()
        .map(|(index, (start, stop))| {
            let mut piece = allocation.clone();
            if count > 1 {
                piece.name = format!("{}.{}", allocation.name, index);
            }
            piece.address = start;
            piece.nbytes = stop - start;
            piece
        })
        .collect()
}

fn without_zero_ranges(allocation: &mut Allocation, zero: &[(u64, u64)]) {
    if allocation.initialize == "zero" {
        return;
    }
    let mut kept = Vec::new();
    for (offset, size) in allocation
        .snapshot_spans
        .clone()
        .unwrap_or_else(|| vec![(0, allocation.nbytes)])
    {
        for (start, end) in subtract_ranges(
            allocation.address + offset,
            allocation.address + offset + size,
            zero,
        ) {
            kept.push((start - allocation.address, end - start));
        }
    }
    if kept.is_empty() {
        allocation.initialize = "zero".into();
        allocation.snapshot_spans = None;
    } else {
        allocation.snapshot_spans = Some(kept);
    }
}

fn external_allocations(mut spans: Vec<(u64, u64)>, granule: u64) -> ExportResult<Vec<Allocation>> {
    if !granule.is_power_of_two() {
        return Err(invalid("allocation granularity must be a power of two"));
    }
    spans.sort_unstable();
    let mut groups: Vec<(u64, u64, Vec<(u64, u64)>)> = Vec::new();
    for (address, nbytes) in spans {
        if address == 0 || nbytes == 0 {
            return Err(invalid(
                "external allocation requires nonnull address and positive size",
            ));
        }
        let start = address & !(granule - 1);
        let end = address
            .checked_add(nbytes)
            .and_then(|n| n.checked_add(granule - 1))
            .map(|n| n & !(granule - 1))
            .ok_or_else(|| invalid("external allocation address overflow"))?;
        if let Some(group) = groups.last_mut().filter(|group| start <= group.1) {
            group.1 = group.1.max(end);
            group.2.push((address, nbytes));
        } else {
            groups.push((start, end, vec![(address, nbytes)]));
        }
    }
    groups
        .into_iter()
        .enumerate()
        .map(|(index, (start, end, spans))| {
            Ok(Allocation {
                name: format!("external-{index}"),
                address: start,
                nbytes: end - start,
                alignment: granule,
                initialize: "snapshot".into(),
                relocations: vec![],
                preserve_address: true,
                memory: "device".into(),
                snapshot_spans: Some(
                    spans
                        .into_iter()
                        // Adjacent CUDA allocations require separate device transfers.
                        .map(|(address, size)| (address - start, size))
                        .collect(),
                ),
                sizing: None,
            })
        })
        .collect()
}

fn storage_ranges(ranges: &[(u64, u64)]) -> ExportResult<Vec<(u64, u64)>> {
    let intervals = ranges
        .iter()
        .map(|&(address, size)| {
            if address == 0 || size == 0 {
                return Err(invalid(
                    "storage ranges require a nonnull address and positive size",
                ));
            }
            address
                .checked_add(size)
                .map(|end| (address, end))
                .ok_or_else(|| invalid("storage range address overflow"))
        })
        .collect::<ExportResult<_>>()?;
    Ok(merge_ranges(intervals))
}

fn prepare_allocations(
    cuda: &Cuda,
    request: &CaptureRequest,
    recorder: Option<&Recorder>,
) -> ExportResult<(Vec<Allocation>, Vec<(u64, u64)>)> {
    let mut allocations = request.allocations.clone();
    let mut external = Vec::new();
    if recorder.is_none() && (request.discover_allocations || !request.peer_mappings.is_empty()) {
        return Err(invalid(
            "allocation discovery and peer mapping validation require a native module recorder",
        ));
    }
    if let Some(recorder) =
        recorder.filter(|_| request.discover_allocations || !request.peer_mappings.is_empty())
    {
        let recorded_allocations = recorder.recorded_allocations()?;
        for &(address, nbytes) in &request.peer_mappings {
            if !recorded_allocations
                .iter()
                .any(|a| a.address == address && a.nbytes == nbytes && a.memory == "device")
            {
                return Err(invalid(format!(
                    "peer mapping {address:#x}+{nbytes} differs from the recorded allocation"
                )));
            }
        }
        for recorded in recorded_allocations
            .into_iter()
            .filter(|_| request.discover_allocations)
        {
            if recorded.memory != "device" {
                continue;
            }
            let end = recorded
                .address
                .checked_add(recorded.nbytes)
                .ok_or_else(|| invalid("recorded allocation address overflow"))?;
            if allocations
                .iter()
                .any(|a| a.address <= recorded.address && end <= a.address + a.nbytes)
            {
                continue;
            }
            let mut context = std::ptr::null_mut();
            let mut memory = 0i32;
            cu!(
                cuda,
                "cuPointerGetAttribute",
                (*mut c_void, c_int, u64),
                (&mut context as *mut Handle).cast(),
                1,
                recorded.address
            )?;
            cu!(
                cuda,
                "cuPointerGetAttribute",
                (*mut c_void, c_int, u64),
                (&mut memory as *mut i32).cast(),
                2,
                recorded.address
            )?;
            if memory != 2 || context as usize != request.context {
                return Err(invalid(format!(
                    "external allocation {:#x}+{} is not device memory in the serving context (memory {memory}, context {:?}, recorded context {:?}, serving context {:#x})",
                    recorded.address, recorded.nbytes, context, recorded.context, request.context
                )));
            }
            external.push((recorded.address, recorded.nbytes));
        }
    }
    allocations.extend(external_allocations(external.clone(), request.granularity)?);
    let inactive = merge_ranges(request.inactive.clone());
    let peer: HashSet<_> = request.peer_addresses.iter().copied().collect();
    allocations = allocations
        .into_iter()
        .flat_map(|a| {
            if a.memory == "device"
                && a.sizing.is_none()
                && !peer.contains(&a.address)
                && a.snapshot_spans.is_none()
            {
                live_pieces(&a, &inactive)
            } else {
                vec![a]
            }
        })
        .collect();
    let zero = storage_ranges(&request.zero_ranges)?;
    for allocation in &mut allocations {
        without_zero_ranges(allocation, &zero);
    }
    Ok((allocations, external))
}

fn validate_allocations(allocations: &[Allocation]) -> ExportResult<()> {
    if allocations.is_empty() {
        return Err(invalid("runtime core requires allocations and kernels"));
    }
    let mut names = HashSet::new();
    let mut intervals = Vec::new();
    for a in allocations {
        if a.name.is_empty() || a.address == 0 || a.nbytes == 0 || !names.insert(&a.name) {
            return Err(invalid(
                "allocations require a unique name, nonnull address, and positive size",
            ));
        }
        let end = a
            .address
            .checked_add(a.nbytes)
            .ok_or_else(|| invalid("allocation address overflow"))?;
        if !a.alignment.is_power_of_two() || a.address % a.alignment != 0 {
            return Err(invalid(
                "allocation alignment must be a satisfied power of two",
            ));
        }
        if !["snapshot", "zero"].contains(&a.initialize.as_str()) {
            return Err(invalid("allocation initializer must be snapshot or zero"));
        }
        if !["device", "mapped_host", "peer"].contains(&a.memory.as_str()) {
            return Err(invalid("unsupported allocation memory type"));
        }
        if a.memory == "peer"
            && (!a.preserve_address || a.initialize != "zero" || !a.relocations.is_empty())
        {
            return Err(invalid(
                "peer allocations name another rank's storage at its recorded address",
            ));
        }
        if a.memory == "mapped_host" && !a.preserve_address {
            return Err(invalid(
                "mapped host allocations require a recorded address",
            ));
        }
        if let Some(spans) = &a.snapshot_spans {
            if a.initialize != "snapshot" {
                return Err(invalid("snapshot spans require a snapshot initializer"));
            }
            let mut cursor = 0;
            for &(offset, size) in spans {
                let stop = offset
                    .checked_add(size)
                    .ok_or_else(|| invalid("snapshot span overflow"))?;
                if offset < cursor || size == 0 || stop > a.nbytes {
                    return Err(invalid(
                        "snapshot spans must be ordered, disjoint, and within the allocation",
                    ));
                }
                cursor = stop;
            }
        }
        check_relocations(allocations, a.nbytes, &a.relocations)?;
        intervals.push((a.address, end));
    }
    intervals.sort_unstable();
    if intervals.windows(2).any(|w| w[0].1 > w[1].0) {
        return Err(invalid(
            "register shared backing storage once, with offset references for views",
        ));
    }
    Ok(())
}

struct PackedDownload<'a, 'b> {
    downloader: &'a mut Downloader<'b>,
    allocation: &'a Allocation,
    spans: &'a [(u64, u64)],
    size: u64,
    pending: std::collections::VecDeque<usize>,
    next: u64,
}
impl PackedDownload<'_, '_> {
    fn queue(&mut self, index: usize, offset: u64) -> ExportResult<()> {
        let count = (self.size - offset).min(Downloader::CHUNK as u64) as usize;
        let downloader = &mut self.downloader;
        let (slot_ptr, slot_event) = {
            let slot = &mut downloader.slots[index];
            slot.offset = offset;
            slot.nbytes = count;
            (slot.pointer.cast::<u8>(), slot.event)
        };
        let mut d2h_end = 0usize;
        let mut logical = 0;
        let mut copied = 0usize;
        for &(start, length) in self.spans {
            if logical + length <= offset {
                logical += length;
                continue;
            }
            let relative = offset.saturating_sub(logical);
            let bytes = (length - relative).min((count - copied) as u64) as usize;
            let span_start = start + relative;
            let output = unsafe {
                std::slice::from_raw_parts_mut(slot_ptr.add(copied), bytes)
            };
            let whole = [(0, self.allocation.nbytes)];
            let ranges = self.allocation.snapshot_spans.as_deref().unwrap_or(&whole);
            copy_recorded_ranges(ranges, self.allocation.nbytes, span_start, output, |source, output| {
                if output.is_empty() {
                    return Ok(());
                }
                downloader.drained = false;
                downloader.downloaded += output.len() as u64;
                #[cfg(test)]
                { downloader.copies += 1; }
                d2h_end = copied + (source - span_start) as usize + output.len();
                cu!(downloader.cuda, "cuMemcpyDtoHAsync_v2", (Handle, u64, usize, Handle),
                    output.as_mut_ptr().cast(), self.allocation.address + source, output.len(), downloader.stream)
                    .map_err(|error| invalid(format!(
                        "packing allocation {:?} at {:#x}+{}: {error}",
                        self.allocation.name, self.allocation.address + source, output.len()
                    )))
            })?;
            copied += bytes;
            logical += length;
            if copied == count {
                break;
            }
        }
        if copied != count {
            return Err(invalid(
                "packed allocation payload extends beyond stored spans",
            ));
        }
        downloader.flush_d2h_tail(slot_ptr, d2h_end)?;
        cu!(
            downloader.cuda,
            "cuEventRecord",
            (Handle, Handle),
            slot_event,
            downloader.stream
        )?;
        self.pending.push_back(index);
        self.next = offset + count as u64;
        Ok(())
    }
    fn fill(&mut self, offset: u64, output: &mut [u8]) -> ExportResult<()> {
        if self.allocation.memory == "mapped_host" {
            let mut logical = 0;
            let mut copied = 0;
            for &(start, length) in self.spans {
                if logical + length <= offset {
                    logical += length;
                    continue;
                }
                let relative = offset.saturating_sub(logical);
                let count = (length - relative).min((output.len() - copied) as u64) as usize;
                self.downloader.read(
                    self.allocation.address + start + relative,
                    "mapped_host",
                    &mut output[copied..copied + count],
                )?;
                copied += count;
                logical += length;
                if copied == output.len() {
                    return Ok(());
                }
            }
            return Err(invalid(
                "packed host allocation payload extends beyond stored spans",
            ));
        }
        if offset == 0 {
            self.downloader.drain()?;
            self.pending.clear();
            self.next = 0;
            self.queue(0, 0)?;
            if self.next < self.size {
                self.queue(1, self.next)?;
            }
        }
        let index = self
            .pending
            .pop_front()
            .ok_or_else(|| invalid("nonsequential allocation payload download"))?;
        let slot = &self.downloader.slots[index];
        if slot.offset != offset || slot.nbytes != output.len() {
            return Err(invalid("nonsequential allocation payload download"));
        }
        cu!(
            self.downloader.cuda,
            "cuEventSynchronize",
            (Handle),
            slot.event
        )?;
        output.copy_from_slice(unsafe {
            std::slice::from_raw_parts(slot.pointer.cast::<u8>(), slot.nbytes)
        });
        if self.next < self.size {
            self.queue(index, self.next)?;
        }
        Ok(())
    }
}

// Transfer whole chunks while consumers retain owner-relative zero-block boundaries.
struct WeightDownload<'a, 'cuda> {
    downloader: &'a mut Downloader<'cuda>,
    spans: &'a [weight_payload::PayloadSpan],
    allocations: Vec<&'a Allocation>,
    next_span: usize,
    next_offset: u64,
    pending: std::collections::VecDeque<(usize, usize, usize)>,
}

impl<'a, 'cuda> WeightDownload<'a, 'cuda> {
    fn new(
        downloader: &'a mut Downloader<'cuda>,
        allocations: &'a [Allocation],
        spans: &'a [weight_payload::PayloadSpan],
    ) -> ExportResult<Self> {
        let allocations = spans.iter().map(|span| {
            allocations.iter().find(|allocation| allocation.name == span.allocation)
                .ok_or_else(|| invalid("owner reads require a retained allocation"))
        }).collect::<ExportResult<Vec<_>>>()?;
        downloader.drain()?;
        let mut reader = Self {
            downloader, spans, allocations, next_span: 0, next_offset: 0,
            pending: std::collections::VecDeque::new(),
        };
        for index in 0..reader.downloader.slots.len() {
            reader.queue(index)?;
        }
        Ok(reader)
    }

    fn queue(&mut self, index: usize) -> ExportResult<()> {
        while self.next_span < self.spans.len()
            && self.next_offset == self.spans[self.next_span].nbytes
        {
            self.next_span += 1;
            self.next_offset = 0;
        }
        let Some(span) = self.spans.get(self.next_span) else { return Ok(()); };
        let allocation = self.allocations[self.next_span];
        let size = (span.nbytes - self.next_offset).min(Downloader::CHUNK as u64) as usize;
        let destination = span.destination_offset.checked_add(self.next_offset)
            .ok_or_else(|| invalid("weight span offset overflow"))?;
        let downloader = &mut self.downloader;
        let (slot_ptr, slot_event) = {
            let slot = &mut downloader.slots[index];
            slot.offset = destination;
            slot.nbytes = size;
            (slot.pointer.cast::<u8>(), slot.event)
        };
        let buffer = unsafe { std::slice::from_raw_parts_mut(slot_ptr, size) };
        let whole = [(0, allocation.nbytes)];
        let ranges = if allocation.initialize == "zero" {
            &[][..]
        } else {
            allocation.snapshot_spans.as_deref().unwrap_or(&whole)
        };
        let mut d2h_end = 0usize;
        copy_recorded_ranges(ranges, allocation.nbytes, destination, buffer, |offset, output| {
            if output.is_empty() {
                return Ok(());
            }
            if allocation.memory == "mapped_host" {
                unsafe {
                    std::ptr::copy_nonoverlapping((allocation.address + offset) as *const u8,
                        output.as_mut_ptr(), output.len());
                }
            } else {
                downloader.drained = false;
                downloader.downloaded += output.len() as u64;
                #[cfg(test)]
                { downloader.copies += 1; }
                d2h_end = (offset - destination) as usize + output.len();
                cu!(downloader.cuda, "cuMemcpyDtoHAsync_v2", (Handle, u64, usize, Handle),
                    output.as_mut_ptr().cast(), allocation.address + offset, output.len(), downloader.stream)
                    .map_err(|error| invalid(format!(
                        "reading weight allocation {:?} at {:#x}+{}: {error}",
                        allocation.name, allocation.address + offset, output.len()
                    )))?;
            }
            Ok(())
        })?;
        if allocation.memory != "mapped_host" && allocation.initialize != "zero" {
            downloader.flush_d2h_tail(slot_ptr, d2h_end)?;
            cu!(downloader.cuda, "cuEventRecord", (Handle, Handle), slot_event, downloader.stream)?;
        }
        self.pending.push_back((index, self.next_span, 0));
        self.next_offset += size as u64;
        Ok(())
    }

    fn read_into(&mut self, allocation: &str, mut destination: u64, mut output: &mut [u8]) -> ExportResult<()> {
        while !output.is_empty() {
            let (index, span, consumed) = self.pending.front_mut()
                .ok_or_else(|| invalid("weight read exceeds its declared spans"))?;
            let slot = &self.downloader.slots[*index];
            if self.spans[*span].allocation != allocation || slot.offset + *consumed as u64 != destination {
                return Err(invalid("weight payload reads must follow declared span order"));
            }
            if *consumed == 0
                && self.allocations[*span].memory != "mapped_host"
                && self.allocations[*span].initialize != "zero"
            {
                cu!(self.downloader.cuda, "cuEventSynchronize", (Handle), slot.event)?;
            }
            let count = output.len().min(slot.nbytes - *consumed);
            output[..count].copy_from_slice(unsafe {
                std::slice::from_raw_parts(slot.pointer.cast::<u8>().add(*consumed), count)
            });
            *consumed += count;
            destination += count as u64;
            output = &mut output[count..];
            if *consumed == slot.nbytes {
                let (index, _, _) = self.pending.pop_front().unwrap();
                self.queue(index)?;
            }
        }
        Ok(())
    }
}

impl Drop for WeightDownload<'_, '_> {
    fn drop(&mut self) {
        // A consumer can stop while the next chunk is still being copied.
        let _ = self.downloader.drain();
    }
}

struct AllocationCommit {
    allocation: Allocation,
    spans: Vec<(u64, u64)>,
    prepared: super::blob::PreparedBlob,
}

fn commit_allocations(
    context: usize,
    store: &super::blob::BlobStore,
    jobs: std::sync::mpsc::Receiver<AllocationCommit>,
) -> ExportResult<u64> {
    let cuda = Cuda::new()?;
    let _context = ContextGuard::enter(&cuda, context)?;
    let mut downloader = Downloader::new(&cuda)?;
    let result = (|| -> ExportResult<()> {
        for job in jobs {
            let size = job.spans.iter().map(|&(_, n)| n).sum();
            let mut reader = PackedDownload {
                downloader: &mut downloader,
                allocation: &job.allocation,
                spans: &job.spans,
                size,
                pending: std::collections::VecDeque::new(),
                next: 0,
            };
            store.commit(job.prepared, |offset, output| reader.fill(offset, output))?;
            reader.downloader.drain()?;
        }
        Ok(())
    })();
    let drained = downloader.drain().and_then(|_| cuda.synchronize());
    result?;
    drained?;
    Ok(downloader.downloaded)
}

fn with_allocation_commits<T>(
    context: usize,
    store: Option<&super::blob::BlobStore>,
    produce: impl FnOnce(Option<&std::sync::mpsc::SyncSender<AllocationCommit>>) -> ExportResult<T>,
) -> ExportResult<(T, u64)> {
    std::thread::scope(|scope| {
        let (commits, worker) = if let Some(store) = store {
            let (sender, receiver) = std::sync::mpsc::sync_channel(0);
            (
                Some(sender),
                Some(scope.spawn(move || commit_allocations(context, store, receiver))),
            )
        } else {
            (None, None)
        };
        let produced = produce(commits.as_ref());
        drop(commits);
        let committed = match worker {
            Some(worker) => worker
                .join()
                .map_err(|_| invalid("allocation commit worker panicked"))?,
            None => Ok(0),
        };
        let downloaded = committed?;
        Ok((produced?, downloaded))
    })
}

fn pass_one_skip_numeric(
    request: &CaptureRequest,
    allocations: &[Allocation],
) -> ExportResult<(bool, Vec<(u64, u64)>)> {
    // Declared captures with a cache persist only semantic objects; the scan
    // validates reachability outside numeric ranges and records sparse spans,
    // while owner bytes are downloaded once through the live downloader later.
    let cache_scan = request.weight_payload.is_some() && request.options.cache.is_some();
    let skip_numeric = if cache_scan {
        merge_ranges(request.numeric.clone())
    } else {
        super::weight_reuse::numeric_ranges(request, allocations)?
    };
    Ok((cache_scan, skip_numeric))
}

fn allocation_scan_ranges(
    allocation: &Allocation,
    reused_numeric: &[(u64, u64)],
) -> (Vec<(u64, u64)>, Vec<(u64, u64)>) {
    let retained = allocation
        .snapshot_spans
        .clone()
        .unwrap_or_else(|| vec![(0, allocation.nbytes)]);
    let mut read = Vec::new();
    let mut reused = Vec::new();
    for (offset, length) in retained {
        let start = allocation.address + offset;
        let end = start + length;
        read.extend(
            subtract_ranges(start, end, reused_numeric)
                .into_iter()
                .map(|(begin, stop)| (begin - allocation.address, stop - begin)),
        );
        for &(begin, stop) in reused_numeric {
            let begin = begin.max(start);
            let stop = stop.min(end);
            if begin < stop {
                reused.push((begin - allocation.address, stop - begin));
            }
        }
    }
    (read, reused)
}
fn write_allocation(
    downloader: &mut Downloader<'_>,
    allocation: &Allocation,
    path: &Path,
    reach: &mut Reachability,
    store: Option<&super::blob::BlobStore>,
    commits: Option<&std::sync::mpsc::SyncSender<AllocationCommit>>,
    required: bool,
    persist: bool,
    reused_numeric: &[(u64, u64)],
    phase: &helios_core::startup::Phase,
    scanned: &mut u64,
) -> ExportResult<(Option<FileSource>, Vec<(u64, u64)>)> {
    if allocation.initialize == "zero" {
        return Ok((None, vec![]));
    }
    let (spans, mut stored) = allocation_scan_ranges(allocation, reused_numeric);
    phase.advance_bytes(stored.iter().map(|&(_, length)| length).sum());
    let mut file = if !persist || store.is_some() {
        None
    } else {
        Some(BufWriter::new(File::create(path)?))
    };
    let mut written_since_flush = 0usize;
    downloader.for_each(allocation, &spans, |offset, data| {
        reach.contents(allocation, offset, data)?;
        *scanned += data.len() as u64;
        phase.advance_bytes(data.len() as u64);
        for (block, bytes) in data.chunks(64 << 10).enumerate() {
            if !bytes.iter().any(|&b| b != 0) {
                continue;
            }
            let begin = offset + (block * (64 << 10)) as u64;
            if let Some(last) = stored.last_mut().filter(|last| last.0 + last.1 == begin) {
                last.1 += bytes.len() as u64;
            } else {
                stored.push((begin, bytes.len() as u64));
            }
            if let Some(file) = &mut file {
                file.write_all(bytes)?;
                written_since_flush += bytes.len();
            }
        }
        if written_since_flush >= 256 << 20 {
            if let Some(file) = &mut file {
                flush_payload(file)?;
            }
            written_since_flush = 0;
        }
        Ok(())
    })?;
    let stored: Vec<_> = merge_ranges(stored.into_iter().map(|(start, length)| (start, start + length)).collect())
        .into_iter().map(|(start, end)| (start, end - start)).collect();
    let size = stored.iter().map(|&(_, n)| n).sum();
    if let Some(file) = &mut file {
        flush_payload(file)?;
    }
    if stored.is_empty() {
        drop(file);
        if path.exists() {
            fs::remove_file(path)?;
        }
        return Ok((None, stored));
    }
    if !persist {
        return Ok((None, stored));
    }
    let source = if let Some(store) = store {
        let mut reader = PackedDownload {
            downloader,
            allocation,
            spans: &stored,
            size,
            pending: std::collections::VecDeque::new(),
            next: 0,
        };
        let prepared = store.prepare(size, required, None, |offset, output| {
            reader.fill(offset, output)
        })?;
        reader.downloader.drain()?;
        let name = match prepared {
            super::blob::PreparedBlob::Reused(name) => name,
            prepared => {
                let name = match &prepared {
                    super::blob::PreparedBlob::Write { name, .. } => name.clone(),
                    _ => unreachable!(),
                };
                if let Some(commits) = commits {
                    commits
                        .send(AllocationCommit {
                            allocation: allocation.clone(),
                            spans: stored.clone(),
                            prepared,
                        })
                        .map_err(|_| invalid("allocation commit worker stopped"))?;
                    name
                } else {
                    store.commit(prepared, |offset, output| reader.fill(offset, output))?
                }
            }
        };
        FileSource {
            path: store.root.join(name),
            offset: 4096,
            nbytes: size,
        }
    } else {
        FileSource {
            path: path.to_path_buf(),
            offset: 0,
            nbytes: size,
        }
    };
    Ok((Some(source), stored))
}

fn flush_payload(output: &mut BufWriter<File>) -> ExportResult<()> {
    output.flush()?;
    output.get_ref().sync_data()?;
    #[cfg(target_os = "linux")]
    {
        use std::os::fd::AsRawFd;
        let status = unsafe {
            libc::posix_fadvise(
                output.get_ref().as_raw_fd(),
                0,
                0,
                libc::POSIX_FADV_DONTNEED,
            )
        };
        if status != 0 {
            return Err(std::io::Error::from_raw_os_error(status).into());
        }
    }
    Ok(())
}

fn stage_directory(path: &Path) -> ExportResult<PathBuf> {
    static SEQUENCE: AtomicU64 = AtomicU64::new(0);
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent)?;
    let stem = path
        .file_name()
        .ok_or_else(|| invalid("runtime core path requires a filename"))?
        .to_string_lossy();
    loop {
        let stage = parent.join(format!(
            ".{stem}-{}-{}",
            std::process::id(),
            SEQUENCE.fetch_add(1, Ordering::Relaxed)
        ));
        match fs::create_dir(&stage) {
            Ok(()) => return Ok(stage),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e.into()),
        }
    }
}
struct Stage {
    path: PathBuf,
    keep: bool,
}
impl Drop for Stage {
    fn drop(&mut self) {
        if !self.keep {
            let _ = fs::remove_dir_all(&self.path);
        }
    }
}
fn write_record(output: &mut impl Write, message: &impl Message) -> ExportResult<()> {
    let data = message.encode_to_vec();
    if data.len() > 1 << 20 {
        return Err(invalid("CUDA graph record exceeds 1 MiB"));
    }
    output.write_all(&(data.len() as u32).to_le_bytes())?;
    output.write_all(&data)?;
    Ok(())
}
/// Resolve the declared semantic weight groups against the retained byte
/// sources staged for this rank. Group bytes are assembled into their own
/// staged files with zero blocks elided relative to each owner piece, so a
/// group's payload identity does not depend on allocation placement. Spans carry
/// both the destination allocation offset and the offset in the rank's logical
/// payload concatenation, so the publisher can emit per-group payloads and
/// initializers without re-reading tensor metadata.


/// Platform identifier for the current CUDA device.
///
/// CUDA exposes the device's PCI bus location, not its NVIDIA product id, so the
/// NVML PCI information for the same bus address supplies the product id. The
/// mapping table itself lives in Helios and is shared with Flare.
fn current_platform(cuda: &Cuda) -> ExportResult<Option<String>> {
    let mut device: c_int = -1;
    cu!(cuda, "cuCtxGetDevice", (*mut c_int), &mut device)?;
    let attribute = |number: c_int| -> ExportResult<c_uint> {
        let mut value: c_int = 0;
        cu!(
            cuda,
            "cuDeviceGetAttribute",
            (*mut c_int, c_int, c_int),
            &mut value,
            number,
            device
        )?;
        Ok(value as c_uint)
    };
    let integrated = attribute(18)?;
    if integrated != 0 {
        let major = attribute(75)?;
        let minor = attribute(76)?;
        if let Some(platform) = helios_core::core::naming::platform_from_capability(major, minor) {
            return Ok(Some(platform.to_string()));
        }
    }
    // 33/34/50 are the PCI bus, slot, and domain of the device location; the
    // NVML product id comes from that device's PCI information, never from
    // these attributes.
    let bus = attribute(33)?;
    let slot = attribute(34)?;
    let domain = attribute(50)?;
    let bus_id = std::ffi::CString::new(format!("{domain:04x}:{bus:02x}:{slot:02x}.0"))?;
    let nvml = helios_core::nvml::Nvml::load()
        .map_err(|error| invalid(format!("NVML is required to name an export: {error}")))?;
    let handle = nvml
        .device_by_pci_bus_id(&bus_id)
        .map_err(|code| invalid(format!("nvmlDeviceGetHandleByPciBusId_v2: NVML error {code}")))?;
    let pci = nvml
        .device_pci_info(handle)
        .map_err(|code| invalid(format!("nvmlDeviceGetPciInfo_v3: NVML error {code}")))?;
    match helios_core::core::naming::platform_from_pci(pci.device_id) {
        Some(platform) => Ok(Some(platform.to_string())),
        None => Err(invalid(format!(
            "NVML reports unsupported GPU PCI id {:#010x}",
            pci.device_id
        ))),
    }
}

#[cfg(test)]
pub(super) fn resolve_staged_weight_payload(
    request: &CaptureRequest,
    output: &mut RankOutput,
) -> ExportResult<Option<WeightPayloadSources>> {
    resolve_weight_payload(request, &output.allocations.clone(), output, None)
}
fn resolve_weight_payload(
    request: &CaptureRequest,
    all_allocations: &[Allocation],
    output: &mut RankOutput,
    device: Option<(&mut Downloader<'_>, &[Allocation])>,
) -> ExportResult<Option<WeightPayloadSources>> {
    let Some(declaration) = request.weight_payload.clone() else {
        return Ok(None);
    };
    let declaration: weight_payload::WeightPayloadDeclaration = serde_json::from_value(declaration)?;
    let allocations = weight_allocations(all_allocations);
    if allocations.is_empty() {
        return Err(invalid(
            "weight declarations require capture allocations with recorded addresses",
        ));
    }
    let views: Vec<super::WeightPayloadView> = declaration
        .views
        .iter()
        .map(|view| super::WeightPayloadView {
            name: view.name.clone(),
            group: view.group.clone(),
            storage: view.storage.as_str().to_string(),
            sources: view.sources.clone(),
            packing: view.packing.clone(),
            packing_parameters: view.packing_parameters.clone(),
            statistics_domain: view.statistics_domain.clone(),
        })
        .collect();
    let retained_allocations = weight_allocations(&output.allocations);
    let retained = retained_allocations.iter().map(|a| a.name.as_str()).collect();
    let mut zero_ranges = request.zero_ranges.clone();
    for allocation in &output.allocations {
        if allocation.initialize == "zero"
            && allocation.memory != "peer"
            && allocation.sizing.is_none()
            && allocation.nbytes > 0
            && allocation.address != 0
        {
            zero_ranges.push((allocation.address, allocation.nbytes));
        }
    }
    let catalog = weight_payload::extract_retained(
        &declaration.into_request(allocations, zero_ranges),
        &retained,
    )?;
    let root = match request.options.cache.as_ref() {
        Some(cache) => Some(helios_core::core::cache::Root::open(cache)?),
        None => None,
    };
    let retained = match device {
        Some(_) => HashMap::new(),
        None => retained_sources(&output.index.ranks[0])?,
    };
    let parts = if device.is_some() { Vec::new() } else { output.payload.clone() };
    let stage = output
        .staging
        .clone()
        .ok_or_else(|| invalid("weight payload staging requires a stage directory"))?;
    let (mut device_reader, device_allocations) = match device {
        Some((downloader, allocations)) => (Some(downloader), allocations),
        None => (None, &[][..]),
    };
    let mut reader = RetainedReader::new(&retained, &parts);
    let reused = request.options.reuse_weights.as_ref().map(|source| source.groups(
        request, output, &catalog, &WeightPayloadSources { views: views.clone(), ..Default::default() },
    )).transpose()?;
    let mut payloads: Vec<(bool, String, weight_payload::StorageClass, &[weight_payload::PayloadSpan])> =
        catalog
            .groups
            .iter()
            .filter(|_| reused.is_none())
            .map(|group| (true, group.name.clone(), group.storage, group.spans.as_slice()))
            .chain(std::iter::once((
                false,
                catalog.state.name.clone(),
                catalog.state.storage,
                catalog.state.spans.as_slice(),
            )))
            .collect();
    let mut resolved: Vec<(
        bool,
        String,
        weight_payload::StorageClass,
        Vec<WeightPayloadSourceSpan>,
        Vec<u8>,
        u64,
    )> = Vec::with_capacity(payloads.len());
    let mut remote_cached: Vec<helios_core::core::schema::wire::PayloadDescriptor> = Vec::new();
    for (is_weight, name, storage, spans) in payloads.drain(..) {
        if let Some(root) = &root {
            let mut download = device_reader
                .as_deref_mut()
                .map(|downloader| WeightDownload::new(downloader, device_allocations, spans))
                .transpose()?;
            let mut cache_reader = RetainedReader::new(&retained, &parts);
            let Some((captured, mapped, length)) = capture_group_into_cache(
                root,
                request.options.no_weights,
                request.options.remote_cache,
                is_weight,
                &name,
                spans,
                &mut |allocation, destination, buffer| match download.as_mut() {
                    Some(download) => download.read_into(allocation, destination, buffer),
                    None => cache_reader.read_into(allocation, destination, buffer),
                },
            )?
            else {
                continue;
            };
            let payload_id = match captured {
                CapturedGroupPayload::Local(object) => {
                    let id = object.id();
                    output.payload_leases.0.push(object);
                    id
                }
                CapturedGroupPayload::Remote(id) => {
                    remote_cached.push(helios_core::core::schema::wire::PayloadDescriptor {
                        id: id.as_bytes().to_vec(),
                        nbytes: length,
                    });
                    id
                }
            };
            resolved.push((
                is_weight,
                name,
                storage,
                mapped,
                payload_id.as_bytes().to_vec(),
                length,
            ));
            continue;
        }
        let file = format!("weight-{}.bin", resolved.len());
        let path = stage.join(&file);
        let mut writer = BufWriter::new(File::create(&path)?);
        let mut written = 0u64;
        let mut mapped = Vec::new();
        weight_payload::for_each_owner_block(
            spans,
            &mut |allocation, destination, buffer| {
                reader.read_into(allocation, destination, buffer)
            },
            &mut |span, offset, block| {
                writer.write_all(block)?;
                let destination = span
                    .destination_offset
                    .checked_add(offset)
                    .ok_or_else(|| invalid("weight span offset overflow"))?;
                mapped.push((
                    span.allocation.clone(),
                    destination,
                    written,
                    block.len() as u64,
                ));
                written = written
                    .checked_add(block.len() as u64)
                    .ok_or_else(|| invalid("staged weight length overflow"))?;
                Ok(())
            },
        )?;
        writer.flush()?;
        drop(writer);
        if written == 0 {
            let _ = fs::remove_file(&path);
            resolved.push((is_weight, name, storage, Vec::new(), Vec::new(), 0));
            continue;
        }
        append_resource(
            output,
            file.clone(),
            FileSource {
                path: path.clone(),
                offset: 0,
                nbytes: written,
            },
        )?;
        let base = output.index.ranks[0]
            .resources
            .get(&file)
            .ok_or_else(|| invalid("staged weight resource missing"))?
            .offset;
        resolved.push((
            is_weight,
            name,
            storage,
            mapped
                .into_iter()
                .map(|(allocation, destination_offset, file_offset, nbytes)| {
                    WeightPayloadSourceSpan {
                        allocation,
                        destination_offset,
                        source_offset: base + file_offset,
                        nbytes,
                    }
                })
                .collect(),
            Vec::new(),
            written,
        ));
    }

    let mut groups = Vec::new();
    let mut initial_state = None;
    for (is_weight, name, storage, spans, payload_id, nbytes) in resolved {
        let group = WeightPayloadGroup {
            nbytes,
            name,
            storage: storage.as_str().to_string(),
            spans,
            payload_id,
        };
        if is_weight {
            groups.push(group);
        } else {
            initial_state = Some(group);
        }
    }
    let initial_state = initial_state.unwrap_or_else(|| WeightPayloadGroup {
        name: weight_payload::INITIAL_STATE_PAYLOAD.to_string(),
        storage: weight_payload::StorageClass::Stable.as_str().to_string(),
        nbytes: 0,
        spans: Vec::new(),
        payload_id: Vec::new(),
    });
    let cached = reused
        .as_ref()
        .map(|groups| {
            groups
                .iter()
                .map(|group| helios_core::core::schema::wire::PayloadDescriptor {
                    id: group.payload_id.clone(),
                    nbytes: group.nbytes,
                })
                .collect()
        })
        .unwrap_or(remote_cached);
    let sources = WeightPayloadSources {
        cached, engram: output.weight_payload.as_ref().and_then(|sources| sources.engram.clone()),
        groups: reused.unwrap_or(groups),
        initial_state,
        views,
    };
    Ok(Some(sources))
}



/// Live capture allocations that can own stored weight bytes.
///
/// Ownership extraction uses the addresses observed during capture, so a
/// relocatable allocation (one whose serialized metadata omits its address)
/// still resolves its views. Peer and dynamic allocations are excluded.
pub(crate) fn weight_allocations(
    allocations: &[Allocation],
) -> Vec<weight_payload::WeightAllocationInput> {
    allocations
        .iter()
        .filter(|allocation| {
            allocation.memory != "peer"
                && allocation.sizing.is_none()
                && allocation.nbytes > 0
                && allocation.address != 0
        })
        .map(|allocation| weight_payload::WeightAllocationInput {
            name: allocation.name.clone(),
            address: allocation.address,
            nbytes: allocation.nbytes,
        })
        .collect()
}



/// Copy only ranges that have recorded storage; omitted bytes read as zero.
///
/// This mirrors RetainedReader's zero reconstruction for live device reads: an
/// allocation's snapshot spans (or its whole extent) define readable bytes.
fn copy_recorded_ranges<R>(
    ranges: &[(u64, u64)],
    nbytes: u64,
    destination: u64,
    buffer: &mut [u8],
    mut read: R,
) -> ExportResult<()>
where
    R: FnMut(u64, &mut [u8]) -> ExportResult<()>,
{
    buffer.fill(0);
    let end = destination
        .checked_add(buffer.len() as u64)
        .ok_or_else(|| invalid("owner read offset overflow"))?;
    if end > nbytes {
        return Err(invalid("owner read exceeds its allocation"));
    }
    for &(offset, length) in ranges {
        let run_end = offset
            .checked_add(length)
            .ok_or_else(|| invalid("recorded range overflow"))?;
        let start = offset.max(destination);
        let stop = run_end.min(end);
        if start >= stop {
            continue;
        }
        let local = (start - destination) as usize;
        let count = (stop - start) as usize;
        read(start, &mut buffer[local..local + count])?;
    }
    Ok(())
}

/// Visit one group's owner-anchored nonzero 64 KiB blocks.
///
/// Reads go through RetainedReader (pinned handles, bounded buffers); zero
/// blocks are skipped exactly as `weight_payload::for_each_owner_block` does.
fn for_each_group_block<R, F>(
    read_into: &mut R,
    spans: &[weight_payload::PayloadSpan],
    mut emit: F,
) -> ExportResult<()>
where
    R: FnMut(&str, u64, &mut [u8]) -> ExportResult<()>,
    F: FnMut(&str, u64, &[u8]) -> ExportResult<()>,
{
    let mut buffer = vec![0u8; weight_payload::ELIDE_BLOCK as usize];
    for span in spans {
        let mut offset = 0u64;
        while offset < span.nbytes {
            let nbytes = weight_payload::ELIDE_BLOCK.min(span.nbytes - offset);
            let destination = span
                .destination_offset
                .checked_add(offset)
                .ok_or_else(|| invalid("weight span offset overflow"))?;
            let block = &mut buffer[..nbytes as usize];
            block.fill(0);
            read_into(&span.allocation, destination, block)?;
            if block.iter().any(|byte| *byte != 0) {
                emit(&span.allocation, destination, block)?;
            }
            offset += nbytes;
        }
    }
    Ok(())
}

enum CapturedGroupPayload {
    Local(helios_core::core::cache::PayloadObject),
    Remote(helios_core::core::PayloadId),
}

/// Capture one weight or state group directly into the core cache in a single
/// source read pass.
///
/// For `--no-weights` weight groups, hashes the source stream once and verifies
/// the installed cached blob on disk without writing a staging file (or returns
/// only the computed identity when `remote_cache` defers cache verification to
/// the multi-host coordinator). For all other groups, streams non-zero blocks
/// once into the cache's deterministic companion wrapper, discarding the
/// temporary file on a cache hit and publishing it directly on a miss.
#[allow(clippy::type_complexity)]
fn capture_group_into_cache<R>(
    root: &helios_core::core::cache::Root,
    no_weights: bool,
    remote_cache: bool,
    is_weight: bool,
    name: &str,
    spans: &[weight_payload::PayloadSpan],
    read_into: &mut R,
) -> ExportResult<
    Option<(
        CapturedGroupPayload,
        Vec<WeightPayloadSourceSpan>,
        u64,
    )>,
>
where
    R: FnMut(&str, u64, &mut [u8]) -> ExportResult<()>,
{
    // `--no-weights` requires cached stable/tuned weight payloads. An
    // initial-state group is not a weight: graph or capacity changes may
    // legitimately produce new state bytes, which are written below.
    if no_weights && is_weight {
        let (payload_id, length, blocks) = scan_group_blocks(read_into, spans)?;
        if length == 0 {
            // A group with no stored bytes produces no payload object and no
            // catalog entry; `no_weights` must not look for an empty object.
            return Ok(None);
        }
        let mapped = blocks
            .into_iter()
            .map(|(allocation, destination_offset, source_offset, nbytes)| {
                WeightPayloadSourceSpan {
                    allocation,
                    destination_offset,
                    source_offset,
                    nbytes,
                }
            })
            .collect();
        if remote_cache {
            return Ok(Some((
                CapturedGroupPayload::Remote(payload_id),
                mapped,
                length,
            )));
        }
        let object = root.verified_payload(payload_id, length)?.ok_or_else(|| {
            invalid(format!(
                "no-weights export is missing cached payload {payload_id} (group {name})"
            ))
        })?;
        return Ok(Some((
            CapturedGroupPayload::Local(object),
            mapped,
            length,
        )));
    }

    let mut mapped = Vec::new();
    let mut total = 0u64;
    let mut callback_error: Option<Box<dyn std::error::Error + Send + Sync>> = None;
    let captured = root.capture_streaming_payload(|writer| {
        if let Err(error) =
            for_each_group_block(read_into, spans, |allocation, destination, block| {
                writer
                    .write_all(block)
                    .map_err(|err| invalid(err.to_string()))?;
                mapped.push(WeightPayloadSourceSpan {
                    allocation: allocation.to_string(),
                    destination_offset: destination,
                    source_offset: total,
                    nbytes: block.len() as u64,
                });
                total = total
                    .checked_add(block.len() as u64)
                    .ok_or_else(|| invalid("group payload length overflow"))?;
                Ok(())
            })
        {
            let message = error.to_string();
            callback_error = Some(error);
            return Err(message.into());
        }
        Ok(())
    });
    if let Some(error) = callback_error {
        return Err(error);
    }
    let Some((object, length)) = captured? else {
        return Ok(None);
    };
    if length != total {
        return Err(invalid(format!(
            "streamed payload length {length} differs from recorded span total {total} (group {name})"
        )));
    }
    Ok(Some((
        CapturedGroupPayload::Local(object),
        mapped,
        length,
    )))
}

/// Sequential reader over the same blocks, used by tests to cross-check block streams.
#[cfg(test)]
struct ElidedBlocks<'a, R> {
    read_into: R,
    spans: &'a [weight_payload::PayloadSpan],
    span: usize,
    offset: u64,
    block: Vec<u8>,
    position: usize,
    length: usize,
}

#[cfg(test)]
impl<'a, R> ElidedBlocks<'a, R>
where
    R: FnMut(&str, u64, &mut [u8]) -> ExportResult<()>,
{
    fn new(read_into: R, spans: &'a [weight_payload::PayloadSpan]) -> Self {
        Self {
            read_into,
            spans,
            span: 0,
            offset: 0,
            block: Vec::new(),
            position: 0,
            length: 0,
        }
    }

    fn next_block(&mut self) -> ExportResult<bool> {
        while self.span < self.spans.len() {
            let span = &self.spans[self.span];
            let nbytes = weight_payload::ELIDE_BLOCK.min(span.nbytes - self.offset);
            let destination = span
                .destination_offset
                .checked_add(self.offset)
                .ok_or_else(|| invalid("weight span offset overflow"))?;
            self.block.resize(nbytes as usize, 0);
            self.block.fill(0);
            (self.read_into)(&span.allocation, destination, &mut self.block)?;
            self.offset += nbytes;
            if self.offset == span.nbytes {
                self.span += 1;
                self.offset = 0;
            }
            if self.block.iter().any(|byte| *byte != 0) {
                self.position = 0;
                self.length = nbytes as usize;
                return Ok(true);
            }
        }
        Ok(false)
    }
}

#[cfg(test)]
impl<R> std::io::Read for ElidedBlocks<'_, R>
where
    R: FnMut(&str, u64, &mut [u8]) -> ExportResult<()>,
{
    fn read(&mut self, output: &mut [u8]) -> std::io::Result<usize> {
        while self.position == self.length {
            if !self.next_block().map_err(std::io::Error::other)? {
                return Ok(0);
            }
        }
        let count = (self.length - self.position).min(output.len());
        output[..count].copy_from_slice(&self.block[self.position..self.position + count]);
        self.position += count;
        Ok(count)
    }
}

/// Hash and size one group's block stream, recording each stored block.
#[allow(clippy::type_complexity)]
fn scan_group_blocks<R>(
    read_into: &mut R,
    spans: &[weight_payload::PayloadSpan],
) -> ExportResult<(
    helios_core::core::PayloadId,
    u64,
    Vec<(String, u64, u64, u64)>,
)>
where
    R: FnMut(&str, u64, &mut [u8]) -> ExportResult<()>,
{
    use sha2::{Digest, Sha256};

    let mut hasher = Sha256::new();
    let mut blocks = Vec::new();
    let mut total = 0u64;
    for_each_group_block(read_into, spans, |allocation, destination, block| {
        hasher.update(block);
        blocks.push((
            allocation.to_string(),
            destination,
            total,
            block.len() as u64,
        ));
        total = total
            .checked_add(block.len() as u64)
            .ok_or_else(|| invalid("group payload length overflow"))?;
        Ok(())
    })?;
    Ok((
        helios_core::core::PayloadId::from_bytes(hasher.finalize().into()),
        total,
        blocks,
    ))
}

/// Retained byte sources of one rank: for each allocation, its stored spans with
/// the logical payload offset of each span start.
fn retained_sources(
    index: &wire::BundleIndex,
) -> ExportResult<HashMap<String, (u64, Vec<(u64, u64, u64)>)>> {
    let mut retained = HashMap::new();
    for allocation in &index.allocations {
        let Some(file) = allocation.file.as_ref() else {
            continue;
        };
        let resource = index
            .resources
            .get(file)
            .ok_or_else(|| invalid(format!("allocation names unknown resource {file:?}")))?;
        let mut spans = Vec::new();
        let mut cursor = resource.offset;
        for span in &allocation.data_spans {
            if span.nbytes == 0 {
                continue;
            }
            if !span.filename.is_empty() {
                return Err(invalid("allocation destination spans cannot name a file"));
            }
            spans.push((span.offset, span.nbytes, cursor));
            cursor = cursor
                .checked_add(span.nbytes)
                .ok_or_else(|| invalid("retained span offset overflow"))?;
        }
        if cursor != resource.offset + resource.nbytes {
            return Err(invalid(
                "allocation resource length disagrees with its stored spans",
            ));
        }
        retained.insert(allocation.name.clone(), (resource.offset, spans));
    }
    Ok(retained)
}

/// Reads allocation bytes back from the staged payload parts, returning zero for
/// bytes the emitter elided.
struct RetainedReader<'a> {
    retained: &'a HashMap<String, (u64, Vec<(u64, u64, u64)>)>,
    parts: &'a [FilePart],
    open: HashMap<PathBuf, File>,
}

impl<'a> RetainedReader<'a> {
    fn new(
        retained: &'a HashMap<String, (u64, Vec<(u64, u64, u64)>)>,
        parts: &'a [FilePart],
    ) -> Self {
        Self {
            retained,
            parts,
            open: HashMap::new(),
        }
    }

    fn read_into(
        &mut self,
        allocation: &str,
        destination: u64,
        buffer: &mut [u8],
    ) -> ExportResult<()> {
        buffer.fill(0);
        let Some((_base, stored)) = self.retained.get(allocation) else {
            return Ok(());
        };
        let end = destination
            .checked_add(buffer.len() as u64)
            .ok_or_else(|| invalid("retained read overflow"))?;
        let first = stored.partition_point(|&(start, len, _)| start + len <= destination);
        for &(stored_start, stored_len, payload_offset) in &stored[first..] {
            let stored_end = stored_start + stored_len;
            if stored_start >= end {
                break;
            }
            let start = stored_start.max(destination);
            let stop = stored_end.min(end);
            if start >= stop {
                continue;
            }
            let offset = payload_offset
                .checked_add(start - stored_start)
                .ok_or_else(|| invalid("retained payload offset overflow"))?;
            let local = (start - destination) as usize;
            self.read_payload(offset, &mut buffer[local..local + (stop - start) as usize])?;
        }
        Ok(())
    }

    fn read_payload(&mut self, offset: u64, buffer: &mut [u8]) -> ExportResult<()> {
        let end = offset
            .checked_add(buffer.len() as u64)
            .ok_or_else(|| invalid("payload read overflow"))?;
        let part = self
            .parts
            .iter()
            .find(|part| part.offset <= offset && end <= part.offset + part.source.nbytes)
            .ok_or_else(|| invalid("retained bytes are not covered by staged payload parts"))?;
        let file = match self.open.get_mut(&part.source.path) {
            Some(file) => file,
            None => self
                .open
                .entry(part.source.path.clone())
                .or_insert(File::open(&part.source.path)?),
        };
        use std::io::{Read, Seek, SeekFrom};
        file.seek(SeekFrom::Start(part.source.offset + (offset - part.offset)))?;
        file.read_exact(buffer)?;
        Ok(())
    }
}

fn append_resource(output: &mut RankOutput, name: String, source: FileSource) -> ExportResult<()> {
    let cursor = output
        .payload
        .iter()
        .map(|part| part.offset + part.source.nbytes)
        .max()
        .unwrap_or(0)
        .checked_add(4095)
        .map(|n| n & !4095)
        .ok_or_else(|| invalid("payload offset overflow"))?;
    output.index.ranks[0].resources.insert(
        name,
        wire::Span {
            offset: cursor,
            nbytes: source.nbytes,
            filename: String::new(),
        },
    );
    output.payload.push(FilePart {
        offset: cursor,
        source,
    });
    Ok(())
}
fn file_source(path: PathBuf) -> ExportResult<FileSource> {
    let nbytes = fs::metadata(&path)?.len();
    Ok(FileSource {
        path,
        offset: 0,
        nbytes,
    })
}

fn validate_external_extents(
    execution: &wire::Execution,
    external_extents: &[super::ExternalExtentInput],
) -> ExportResult<()> {
    let container_align = helios_core::core::container::ALIGNMENT;
    let min_align = u64::from(helios_core::async_transfer::MIN_ALIGNMENT);
    let mut seen_channels = BTreeSet::new();
    for ext in external_extents {
        if !seen_channels.insert(ext.channel.clone()) {
            return Err(invalid(format!(
                "duplicate external_extents table for channel {:?}",
                ext.channel
            )));
        }
        let channel = execution
            .async_transfers
            .iter()
            .find(|ch| ch.name == ext.channel)
            .ok_or_else(|| {
                invalid(format!(
                    "external_extents references unknown async transfer channel {:?}",
                    ext.channel
                ))
            })?;
        if ext.segments.is_empty() {
            return Err(invalid(format!(
                "external_extents channel {:?} requires at least one segment",
                ext.channel
            )));
        }
        let align = u64::from(channel.alignment);
        if align < min_align || !align.is_power_of_two() {
            return Err(invalid(format!(
                "external_extents channel {:?} alignment {align} must be a power of two >= {min_align}",
                ext.channel
            )));
        }
        if align > container_align {
            return Err(invalid(format!(
                "external_extents channel {:?} alignment {align} exceeds core container alignment {container_align}",
                ext.channel
            )));
        }
        let dir_bytes = fs::read(&ext.directory).map_err(|e| {
            invalid(format!(
                "read external extent directory {}: {e}",
                ext.directory.display()
            ))
        })?;
        if dir_bytes.is_empty() {
            return Err(invalid(format!(
                "external_extents channel {:?} directory {} is empty",
                ext.channel,
                ext.directory.display()
            )));
        }
        let mut resolved_segments = Vec::with_capacity(ext.segments.len());
        for (seg_idx, seg_path) in ext.segments.iter().enumerate() {
            let meta = fs::metadata(seg_path).map_err(|e| {
                invalid(format!(
                    "stat external extent segment {}: {e}",
                    seg_path.display()
                ))
            })?;
            let len = meta.len();
            if len == 0 || len % align != 0 {
                return Err(invalid(format!(
                    "external extent segment {} length {len} must be a positive multiple of {align}",
                    seg_path.display()
                )));
            }
            // Payload containers guarantee `container::ALIGNMENT` (4 KiB) base alignment;
            // validating at `container_align` exercises the real nonzero container offset.
            resolved_segments.push((seg_idx as u32, container_align, len));
        }
        helios_core::async_transfer::decode_extent_directory(
            &dir_bytes,
            &resolved_segments,
            channel.alignment,
        )
        .map_err(invalid)?;
    }
    Ok(())
}

pub(crate) fn capture_rank(
    request: &CaptureRequest,
    recorder: Option<&Recorder>,
) -> ExportResult<RankOutput> {
    if request.world_size == 0 {
        return Err(invalid("export rank count must be positive"));
    }
    let local_ranks = request.local_rank_count()?;
    if request.path.exists() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::AlreadyExists,
            &*request.path.to_string_lossy(),
        )
        .into());
    }
    if request.graphs.is_empty()
        || request
            .graphs
            .iter()
            .any(|g| {
                g.name.is_empty()
                    || if g.recorded != 0 {
                        g.graph != 0 || g.executable != 0 || g.instantiate_flags.is_some()
                    } else {
                        (g.executable == 0) == g.instantiate_flags.is_none()
                            || g.instantiate_flags.is_some_and(|flags| g.graph == 0 || flags & !9 != 0)
                    }
            })
    {
        return Err(invalid(
            "named graphs require retained metadata, a live executable, or a live template with supported instantiation flags",
        ));
    }
    if request
        .graphs
        .iter()
        .map(|g| &g.name)
        .collect::<HashSet<_>>()
        .len()
        != request.graphs.len()
    {
        return Err(invalid("graph names must be unique"));
    }
    if request
        .events
        .iter()
        .any(|(name, &handle)| name.is_empty() || handle == 0)
        || request.events.values().collect::<HashSet<_>>().len() != request.events.len()
    {
        return Err(invalid(
            "external events require unique names and live handles",
        ));
    }
    if request.transports.len() > 1 {
        return Err(invalid("a rank exports at most one RoCE transport"));
    }
    if request.sources && request.publisher.is_some() {
        return Err(invalid("a signed core cannot reference staged sources"));
    }
    if (request.options.no_weights || request.options.reuse_weights.is_some()) && request.options.cache.is_none() {
        return Err(invalid(
            "export without weight writes requires a core cache",
        ));
    }
    // Validate serving defaults before reading graph handles or storage.
    super::binding::validate_metadata(request)?;
    let progress = if request.rank == 0 {
        helios_core::startup::StartupProgress::stderr_rows()
    } else {
        helios_core::startup::StartupProgress::silent()
    };
    let clear_phase = progress.phase("Clear disposable storage", None);
    let cuda = Cuda::new()?;
    let _context = ContextGuard::enter(&cuda, request.context)?;
    cuda.synchronize()?;
    if !request.allocations.is_empty() {
        validate_allocations(&request.allocations)?;
    }
    let (allocations, external) = prepare_allocations(&cuda, request, recorder)?;
    validate_allocations(&allocations)?;
    let dynamic: Vec<_> = allocations
        .iter()
        .filter(|a| a.sizing.is_some())
        .map(|a| (a.address, a.address + a.nbytes))
        .collect();
    let clear_ranges: Vec<_> = request
        .zero_ranges
        .iter()
        .copied()
        .filter(|&(address, _)| {
            !dynamic
                .iter()
                .any(|&(start, end)| start <= address && address < end)
        })
        .collect();
    let zero = storage_ranges(&clear_ranges)?;
    for &(start, end) in &zero {
        cu!(
            &cuda,
            "cuMemsetD8_v2",
            (u64, u8, usize),
            start,
            0,
            (end - start) as usize
        )?;
    }
    cuda.synchronize()?;
    clear_phase.finish(format!(
        "{} bytes",
        zero.iter().map(|&(start, end)| end - start).sum::<u64>()
    ));

    let inspect_phase = progress.phase(
        "Inspect CUDA graph functions",
        Some(request.graphs.len() as u64),
    );
    let mut kernels = request.kernels.clone();
    let mut modules: BTreeMap<String, Arc<[u8]>> = request
        .modules
        .iter()
        .map(|(name, path)| Ok((name.clone(), Arc::from(fs::read(path)?))))
        .collect::<ExportResult<_>>()?;
    for kernel in &kernels {
        if !modules.contains_key(&kernel.module) {
            let recorder = recorder.ok_or_else(|| {
                invalid("kernel requires a registered module image or native module recorder")
            })?;
            modules.insert(kernel.module.clone(), recorder.image_for(kernel.function)?);
        }
    }
    let mut module_names = HashMap::new();
    let mut indices: HashMap<_, _> = kernels
        .iter()
        .enumerate()
        .map(|(index, kernel)| (kernel.function, index))
        .collect();
    if indices.len() != kernels.len() {
        return Err(invalid("kernel function registrations must be unique"));
    }
    let standalone_cupti = if recorder.is_none() {
        Some(unsafe {
            Library::new(request.cupti_path.as_ref().ok_or_else(|| {
                invalid("standalone graph export requires a CUPTI library path")
            })?)?
        })
    } else {
        None
    };
    let recorded_graphs = request.graphs.iter().map(|graph| {
        graph_metadata(&cuda, graph, recorder, standalone_cupti.as_ref())
    }).collect::<ExportResult<Vec<_>>>()?;
    for graph in &recorded_graphs {
        for &function in graph.layouts.keys() {
            if indices.contains_key(&function) {
                continue;
            }
            if !request.kernels.is_empty() {
                return Err(invalid("no explicit argument bindings for kernel"));
            }
            let recorder = recorder.ok_or_else(|| {
                invalid("automatic kernel discovery requires a native module recorder")
            })?;
            let mut module = std::ptr::null_mut();
            cu!(
                &cuda,
                "cuFuncGetModule",
                (*mut Handle, Handle),
                &mut module,
                function as Handle
            )?;
            let count = module_names.len();
            let name = module_names
                .entry(module as usize)
                .or_insert_with(|| format!("module-{count}"))
                .clone();
            if !modules.contains_key(&name) {
                modules.insert(name.clone(), recorder.image_for(function)?);
            }
            let arguments = function_layout(&cuda, function)?
                .iter()
                .map(|&(_, size)| Argument {
                    size,
                    relocations: vec![],
                    numeric: vec![],
                })
                .collect();
            indices.insert(function, kernels.len());
            kernels.push(Kernel {
                function,
                module: name,
                arguments,
            });
        }
        inspect_phase.advance(1);
    }
    if kernels.is_empty() {
        return Err(invalid("runtime core requires allocations and kernels"));
    }
    if modules.values().any(|image| !image.starts_with(b"\x7fELF")) {
        return Err(invalid("module images must be compiled cubins"));
    }
    let mut layouts = Vec::new();
    let mut functions = Vec::new();
    for kernel in &mut kernels {
        if kernel.function == 0 || !modules.contains_key(&kernel.module) {
            return Err(invalid(
                "kernel requires a live function and registered module image",
            ));
        }
        let layout = function_layout(&cuda, kernel.function)?;
        if layout
            .iter()
            .map(|&(_, size)| size)
            .ne(kernel.arguments.iter().map(|a| a.size))
        {
            return Err(invalid(
                "argument layout does not cover exactly the kernel's parameters",
            ));
        }
        if let Some(typed) = request.parameter_layouts.get(&kernel.function) {
            if typed
                .iter()
                .map(|&(size, _)| size)
                .ne(kernel.arguments.iter().map(|a| a.size))
            {
                return Err(invalid(
                    "compiler parameter metadata differs from the CUDA function layout",
                ));
            }
            for (argument, &(_, numeric)) in kernel.arguments.iter_mut().zip(typed) {
                if numeric {
                    argument.numeric = vec![(0, argument.size)];
                }
            }
        }
        for argument in &kernel.arguments {
            check_relocations(&allocations, argument.size as u64, &argument.relocations)?;
            let mut end = 0;
            for &(start, stop) in &argument.numeric {
                if start < end || stop <= start || stop > argument.size {
                    return Err(invalid(
                        "numeric argument fields must be ordered, disjoint, and within the parameter",
                    ));
                }
                if argument.relocations.iter().any(|r| {
                    start < r.offset as usize + if r.kind == "pointer" { 8 } else { 128 }
                        && (r.offset as usize) < stop
                }) {
                    return Err(invalid("numeric argument fields overlap a pointer binding"));
                }
                end = stop;
            }
        }
        let mut name = std::ptr::null();
        cu!(
            &cuda,
            "cuFuncGetName",
            (*mut *const c_char, Handle),
            &mut name,
            kernel.function as Handle
        )?;
        if name.is_null() {
            return Err(invalid("CUDA function has no symbol name"));
        }
        let symbol = unsafe { CStr::from_ptr(name) }.to_str()?.to_owned();
        let mut attributes = Vec::new();
        for id in [8, 9, 14, 15] {
            let mut value = 0;
            cu!(
                &cuda,
                "cuFuncGetAttribute",
                (*mut c_int, c_int, Handle),
                &mut value,
                id,
                kernel.function as Handle
            )?;
            attributes.push(wire::FunctionAttribute { id, value });
        }
        functions.push(wire::Function {
            module: kernel.module.clone(),
            symbol,
            parameter_sizes: kernel.arguments.iter().map(|a| a.size as u64).collect(),
            attributes,
        });
        layouts.push(layout);
    }
    inspect_phase.finish(format!(
        "{} functions, {} modules",
        kernels.len(),
        modules.len()
    ));
    let mut device = 0;
    cu!(&cuda, "cuCtxGetDevice", (*mut c_int), &mut device)?;
    let mut architecture = Vec::new();
    for attribute in [75, 76] {
        let mut value = 0;
        cu!(
            &cuda,
            "cuDeviceGetAttribute",
            (*mut c_int, c_int, c_int),
            &mut value,
            attribute,
            device
        )?;
        architecture.push(value);
    }
    let (mut flags, mut cache) = (0u32, 0i32);
    cu!(&cuda, "cuCtxGetFlags", (*mut c_uint), &mut flags)?;
    cu!(&cuda, "cuCtxGetCacheConfig", (*mut c_int), &mut cache)?;
    let mut limits = Vec::new();
    for id in 0..7 {
        let mut value = 0usize;
        let status = status!(&cuda, "cuCtxGetLimit", (*mut usize, c_int), &mut value, id);
        if status == 215 {
            continue;
        }
        cuda.check(&format!("cuCtxGetLimit({id})"), status)?;
        limits.push(wire::Limit {
            id: id as u64,
            value: value as u64,
        });
    }
    let mut stage = Stage {
        path: stage_directory(&request.path)?,
        keep: false,
    };
    let mut output = RankOutput {
        index: wire::ModelIndex {
            version: 4,
            ranks: vec![wire::BundleIndex {
                architecture,
                functions,
                context: Some(wire::Context {
                    flags,
                    cache,
                    limits,
                }),
                events: request.events.keys().cloned().collect(),
                ..Default::default()
            }],
            ..Default::default()
        },
        payload: vec![],
        allocations: vec![],
        module_globals: vec![],
        external,
        staging: Some(stage.path.clone()),
        weight_payload: None,
        hardware: None,
        external_extents: vec![],
        payload_leases: Default::default(),
    };
    let mut roots = request.roots.clone();
    roots.extend(
        allocations
            .iter()
            .filter(|a| request.peer_addresses.contains(&a.address))
            .map(|a| a.name.clone()),
    );
    for transport in &request.transports {
        for part in ["region", "counters"] {
            let pointer = transport[part]["address"]
                .as_u64()
                .ok_or_else(|| invalid("transport storage address is missing"))?;
            roots.push(reference(&allocations, pointer, 1)?.allocation);
        }
    }
    let mut reach = Reachability::new(&allocations, &request.numeric, &request.inactive, &roots)?;
    if let Some(execution) = &request.execution {
        let execution = super::binding::execution(execution, &allocations)?;
        reach.execution(&execution)?;
        if !request.external_extents.is_empty() {
            validate_external_extents(&execution, &request.external_extents)?;
            output.external_extents = request.external_extents.clone();
        }
        output.index.ranks[0].execution = Some(execution);
    } else if !request.external_extents.is_empty() {
        return Err(invalid(
            "external_extents requires an execution manifest with matching async_transfers",
        ));
    }
    let mut other_resources = Vec::new();
    let graph_phase = progress.phase("Serialize CUDA graphs", Some(request.graphs.len() as u64));
    let mut graph_bytes = 0u64;
    for (index, graph) in request.graphs.iter().enumerate() {
        let (nodes, edges, flags) = capture_graph(
            &cuda,
            &graph.name,
            &recorded_graphs[index],
            &allocations,
            &kernels,
            &layouts,
            &indices,
            &request.events,
        )?;
        reach.graph(&graph.name, &nodes, &kernels)?;
        let file = format!("graph-{index}.bin");
        let path = stage.path.join(&file);
        let mut writer = BufWriter::new(File::create(&path)?);
        for node in &nodes {
            write_record(&mut writer, node)?;
        }
        for edge in &edges {
            write_record(&mut writer, edge)?;
        }
        writer.flush()?;
        let functions: BTreeSet<_> = nodes
            .iter()
            .filter_map(|n| match &n.operation {
                Some(wire::node::Operation::Kernel(k)) => Some(k.function),
                _ => None,
            })
            .collect();
        let (min_compute_sms, max_cluster_size) =
            graph_sm_requirements(&nodes, graph.min_compute_sms)?;
        output.index.ranks[0].graphs.push(wire::GraphIndex {
            name: graph.name.clone(),
            flags,
            resource: file.clone(),
            node_count: nodes.len() as u64,
            edge_count: edges.len() as u64,
            functions: functions.into_iter().collect(),
            min_compute_sms,
            max_cluster_size,
        });
        let source = file_source(path)?;
        graph_bytes += source.nbytes;
        other_resources.push((file, source));
        graph_phase.advance(1);
    }
    graph_phase.finish(format!(
        "{} graphs, {graph_bytes} bytes",
        request.graphs.len()
    ));
    for line in reach.unresolved_report(&output.index.ranks[0].functions) {
        eprintln!("export: rank {}: {line}", request.rank);
    }
    let module_phase = progress.phase("Capture compiled modules and globals", None);
    let mut module_bytes = 0u64;
    let mut downloader = Downloader::new(&cuda)?;
    for (index, (name, image)) in modules.into_iter().enumerate() {
        let file = format!("module-{index}.cubin");
        let keep_functions: BTreeSet<&str> = output.index.ranks[0]
            .functions
            .iter()
            .filter(|f| f.module == name)
            .map(|f| f.symbol.as_str())
            .collect();
        let exported = cubin::strip_and_prune(&image, &keep_functions)?;
        module_bytes += exported.len() as u64;
        module_phase.advance_bytes(exported.len() as u64);
        fs::write(stage.path.join(&file), &exported)?;
        let mut globals = Vec::new();
        let Some(kernel) = kernels.iter().find(|k| k.module == name) else {
            if !cubin::global_symbols(&exported)?.is_empty() {
                return Err(invalid(format!(
                    "standalone module {name} declares globals without a captured kernel"
                )));
            }
            output.index.ranks[0].modules.push(wire::Module {
                name,
                file: file.clone(),
                globals,
            });
            other_resources.push((file.clone(), file_source(stage.path.join(file))?));
            continue;
        };
        let mut module = std::ptr::null_mut();
        cu!(
            &cuda,
            "cuFuncGetModule",
            (*mut Handle, Handle),
            &mut module,
            kernel.function as Handle
        )?;
        for symbol in cubin::global_symbols(&exported)? {
            let symbol_c = std::ffi::CString::new(symbol.clone())?;
            let (mut address, mut size) = (0u64, 0usize);
            cu!(
                &cuda,
                "cuModuleGetGlobal_v2",
                (*mut u64, *mut usize, Handle, *const c_char),
                &mut address,
                &mut size,
                module,
                symbol_c.as_ptr()
            )?;
            output
                .module_globals
                .push((address, size as u64, format!("{name}.{symbol}")));
            let data_file = format!("module-{index}-global-{}.bin", globals.len());
            let path = stage.path.join(&data_file);
            let mut writer = BufWriter::new(File::create(&path)?);
            let global = Allocation {
                name: format!("module-global:{name}.{symbol}"),
                address,
                nbytes: size as u64,
                alignment: 1,
                initialize: "snapshot".into(),
                relocations: vec![],
                preserve_address: true,
                memory: "device".into(),
                snapshot_spans: None,
                sizing: None,
            };
            downloader.for_each(&global, &[(0, size as u64)], |offset, bytes| {
                let mut redacted = Vec::new();
                let data = if symbol.starts_with("assertFile_") {
                    if offset + bytes.len() as u64 == size as u64 && bytes.last() != Some(&0) {
                        return Err(invalid(
                            "CUDA assertion filename must be a terminated string",
                        ));
                    }
                    redacted.resize(bytes.len(), 0);
                    if offset == 0 {
                        let length = 6.min(size.saturating_sub(1));
                        redacted[..length].copy_from_slice(&b"kernel"[..length]);
                    }
                    redacted.as_slice()
                } else {
                    bytes
                };
                reach.opaque_contents(&global.name, offset, data)?;
                writer.write_all(data)?;
                module_bytes += data.len() as u64;
                module_phase.advance_bytes(data.len() as u64);
                Ok(())
            })?;
            writer.flush()?;
            other_resources.push((data_file.clone(), file_source(path)?));
            globals.push(wire::Global {
                symbol,
                file: data_file,
                nbytes: size as u64,
                relocations: vec![],
            });
        }
        output.index.ranks[0].modules.push(wire::Module {
            name,
            file: file.clone(),
            globals,
        });
        other_resources.push((file.clone(), file_source(stage.path.join(file))?));
    }
    module_phase.finish(format!(
        "{module_bytes} bytes, {} global bytes downloaded",
        downloader.downloaded
    ));
    let storage_phase = progress.phase(
        "Scan and copy reachable storage",
        Some(
            allocations
                .iter()
                .filter(|a| a.initialize == "snapshot")
                .map(|a| {
                    a.snapshot_spans
                        .as_ref()
                        .map(|spans| spans.iter().map(|&(_, size)| size).sum())
                        .unwrap_or(a.nbytes)
                })
                .sum(),
        ),
    );
    let storage_download_start = downloader.downloaded;
    let mut scanned = 0u64;
    let mut stored_bytes = 0u64;
    let (cache_scan, skip_numeric) = pass_one_skip_numeric(request, &allocations)?;
    let budget = super::io::IoBudget::for_capture(local_ranks)?;
    let store = if cache_scan {
        None
    } else {
        request
            .options
            .cache
            .as_ref()
            .map(|root| super::blob::BlobStore::new(root, budget))
            .transpose()?
    };
    let (_, committed_downloads) = with_allocation_commits(
        request.context,
        store.as_ref(),
        |commits| {
            while let Some(allocation) = reach.take()? {
                if allocation.memory == "device"
                    && allocation.preserve_address
                    && allocation.address < request.device_address_floor
                {
                    return Err(invalid(format!(
                        "retained device allocation {:?} at {:#x} is below the restorable address floor {:#x}",
                        allocation.name, allocation.address, request.device_address_floor
                    )));
                }
                let file = format!("storage-{}.bin", output.allocations.len());
                let (source, spans) = write_allocation(
                    &mut downloader,
                    &allocation,
                    &stage.path.join(&file),
                    &mut reach,
                    if cache_scan { None } else { store.as_ref() },
                    commits,
                    request.options.no_weights && !request.options.remote_cache,
                    !cache_scan,
                    &skip_numeric,
                    &storage_phase,
                    &mut scanned,
                )?;
                stored_bytes += source.as_ref().map(|s| s.nbytes).unwrap_or(0);
                for binding in &allocation.relocations {
                    let width = if binding.kind == "pointer" { 8 } else { 128 };
                    let mut data = vec![0; width];
                    downloader.read(
                        allocation.address + binding.offset,
                        &allocation.memory,
                        &mut data,
                    )?;
                    let mut relative = binding.clone();
                    relative.offset = 0;
                    check_bindings(&cuda, &allocations, &data, &[relative])?;
                }
                if spans.is_empty()
                    && allocation
                        .relocations
                        .iter()
                        .any(|r| r.kind == "tensor_map")
                {
                    return Err(invalid(
                        "tensor-map storage requires stored initialization coverage",
                    ));
                }
                let sizing = allocation
                    .sizing
                    .as_ref()
                    .map(|value| super::binding::message("Sizing", value))
                    .transpose()?;
                output.index.ranks[0].allocations.push(wire::Allocation {
                    name: allocation.name.clone(),
                    nbytes: if allocation.sizing.is_some() {
                        0
                    } else {
                        allocation.nbytes
                    },
                    alignment: allocation.alignment,
                    file: source.as_ref().map(|_| file.clone()),
                    data_spans: spans
                        .into_iter()
                        .map(|(offset, nbytes)| wire::Span {
                            offset,
                            nbytes,
                            filename: String::new(),
                        })
                        .collect(),
                    relocations: allocation
                        .relocations
                        .iter()
                        .map(relocation)
                        .collect::<ExportResult<_>>()?,
                    address: allocation.preserve_address.then_some(allocation.address),
                    memory: match allocation.memory.as_str() {
                        "mapped_host" => 1,
                        "peer" => 2,
                        _ => 0,
                    },
                    sizing,
                });
                if let Some(source) = source {
                    append_resource(&mut output, file, source)?;
                }
                output.allocations.push(allocation);
            }
            Ok(())
        },
    )?;
    downloader.drain()?;
    cuda.synchronize()?;
    storage_phase.finish(format!("{scanned} bytes scanned, {} bytes downloaded, {stored_bytes} bytes stored; {} allocations omitted", downloader.downloaded - storage_download_start + committed_downloads, allocations.len() - output.allocations.len()));
    let weight_phase = progress.phase(if request.options.reuse_weights.is_some() {
        "Reuse cached weight payloads"
    } else { "Materialize weight payloads" }, None);
    let device_allocations = output.allocations.clone();
    if request.options.reuse_weights.is_none() {
        output.weight_payload = resolve_weight_payload(
            &request,
            &allocations,
            &mut output,
            if cache_scan {
                Some((&mut downloader, device_allocations.as_slice()))
            } else {
                None
            },
        )?;
    }
    output.hardware = match request.device_identity {
        DeviceIdentity::Required => current_platform(&cuda)?,
        DeviceIdentity::None => None,
    };
    drop(store);
    let granule = request.granularity.max(1 << 30);
    let reservations = if request.reservations.is_empty() {
        merge_ranges(
            output
                .allocations
                .iter()
                .filter(|a| a.memory == "device")
                .map(|a| {
                    (
                        a.address & !(granule - 1),
                        (a.address + a.nbytes).div_ceil(granule) * granule,
                    )
                })
                .collect(),
        )
    } else {
        request
            .reservations
            .iter()
            .filter(|&&(start, size)| {
                output
                    .allocations
                    .iter()
                    .any(|a| a.memory == "device" && start <= a.address && a.address < start + size)
            })
            .map(|&(start, size)| (start, start + size))
            .collect()
    };
    output.index.ranks[0].reservations = reservations
        .into_iter()
        .map(|(address, end)| wire::Reservation {
            address,
            nbytes: end - address,
        })
        .collect();
    other_resources.sort_by(|a, b| a.0.cmp(&b.0));
    for (name, source) in other_resources {
        append_resource(&mut output, name, source)?;
    }
    super::binding::finish_rank(request, &mut output)?;
    if request.options.reuse_weights.is_some() {
        output.weight_payload = resolve_weight_payload(request, &allocations, &mut output,
            Some((&mut downloader, device_allocations.as_slice())))?;
    }
    weight_phase.finish("");
    drop(downloader);
    if let Some(recorder) = recorder {
        recorder.check_error()?;
    }
    stage.keep = true;
    Ok(output)
}

pub(crate) fn reset_peer_storage(context: usize, ranges: &[(u64, u64)]) -> ExportResult<()> {
    let ranges = storage_ranges(ranges)?;
    let cuda = Cuda::new()?;
    let _context = ContextGuard::enter(&cuda, context)?;
    cuda.synchronize()?;
    for (start, end) in ranges {
        cu!(
            &cuda,
            "cuMemsetD8_v2",
            (u64, u8, usize),
            start,
            0,
            (end - start) as usize
        )?;
    }
    cuda.synchronize()
}

pub(crate) fn drain_context(context: usize) -> ExportResult<()> {
    let cuda = Cuda::new()?;
    let _context = ContextGuard::enter(&cuda, context)?;
    cuda.synchronize()
}

#[cfg(test)]
mod tests {
    use super::*;
    fn allocation(name: &str, address: u64, nbytes: u64) -> Allocation {
        Allocation {
            name: name.into(),
            address,
            nbytes,
            alignment: 256,
            initialize: "snapshot".into(),
            relocations: vec![],
            preserve_address: true,
            memory: "device".into(),
            snapshot_spans: None,
            sizing: None,
        }
    }

    #[test]
    fn allocation_scan_preserves_state_and_skips_only_reused_numeric_weights() {
        let mut allocation = allocation("weights-and-state", 0x1000, 512);
        allocation.snapshot_spans = Some(vec![(0, 128), (256, 256)]);
        let (read, reused) = allocation_scan_ranges(&allocation, &[(0x1020, 0x1040), (0x1100, 0x1180)]);
        assert_eq!(read, vec![(0, 32), (64, 64), (384, 128)]);
        assert_eq!(reused, vec![(32, 32), (256, 128)]);
        let (read, reused) = allocation_scan_ranges(&allocation, &[]);
        assert_eq!(read, vec![(0, 128), (256, 256)]);
        assert!(reused.is_empty());
    }
    #[test]
    fn weight_allocations_use_live_addresses_for_relocatable_storage() {
        let measure = allocation("input", 0x4000, 0x1000);
        let mut relocatable = allocation("weights", 0x9000, 0x2000);
        // Serialized metadata would omit this address; extraction uses capture.
        relocatable.preserve_address = false;
        let mut peer = allocation("peer", 0x9000, 0x1000);
        peer.memory = "peer".into();
        peer.preserve_address = true;
        let mut dynamic = allocation("cache", 0x10000, 0x1000);
        dynamic.initialize = "zero".into();
        dynamic.sizing = Some(serde_json::json!({"capacity": 0, "unit_bytes": 4096, "maximum": 4}));
        let selected = weight_allocations(&[measure, relocatable, peer, dynamic]);
        assert_eq!(selected.len(), 2);
        assert_eq!(selected[0].name, "input");
        assert_eq!(selected[1].name, "weights");
        assert_eq!(selected[1].address, 0x9000);
        assert_eq!(selected[1].nbytes, 0x2000);
    }

    fn declared_capture(
        directory: &Path,
        bytes: &[u8],
        no_weights: bool,
    ) -> ExportResult<(CaptureRequest, RankOutput)> {
        declared_capture_view(directory, bytes, bytes.len(), no_weights)
    }

    fn declared_capture_view(
        directory: &Path,
        bytes: &[u8],
        view_bytes: usize,
        no_weights: bool,
    ) -> ExportResult<(CaptureRequest, RankOutput)> {
        let source = directory.join("storage.bin");
        fs::write(&source, bytes)?;
        let cache = directory.join("cache");
        fs::create_dir_all(&cache)?;
        let (address, nbytes) = (0x1000u64, bytes.len() as u64);
        let mut bundle = wire::BundleIndex {
            architecture: vec![12, 0],
            ..Default::default()
        };
        bundle.allocations.push(wire::Allocation {
            name: "device-0".into(),
            nbytes,
            alignment: 256,
            address: Some(address),
            file: Some("storage.bin".into()),
            data_spans: vec![wire::Span { offset: 0, nbytes, filename: String::new() }],
            ..Default::default()
        });
        bundle.resources.insert(
            "storage.bin".into(),
            wire::Span { offset: 0, nbytes, filename: String::new() },
        );
        let request: CaptureRequest = serde_json::from_value(serde_json::json!({
            "path": directory.join("core"),
            "context": 0,
            "graphs": [],
            "allocations": [],
            "weight_payload": {"version": 1, "views": [{
                "name": "weights.embedding", "group": "embedding", "storage": "stable",
                "element_bytes": 1, "shape": [view_bytes], "stride": [1], "address": address
            }]},
            "options": {"cache": cache, "no_weights": no_weights},
        }))?;
        let output = RankOutput {
            hardware: Some("gb202".to_string()),
            payload_leases: Default::default(),
            index: wire::ModelIndex {
                version: 4,
                ranks: vec![bundle],
                contract: Some(Default::default()),
                frontend: Some(Default::default()),
                sampling_defaults: Some(Default::default()),
                ..Default::default()
            },
            payload: vec![FilePart {
                offset: 0,
                source: FileSource { path: source, offset: 0, nbytes },
            }],
            allocations: vec![Allocation {
                name: "device-0".into(),
                address,
                nbytes,
                alignment: 256,
                initialize: "snapshot".into(),
                relocations: vec![],
                preserve_address: false,
                memory: "device".into(),
                snapshot_spans: None,
                sizing: None,
            }],
            module_globals: vec![],
            external: vec![],
            staging: Some(directory.join("stage")),
            weight_payload: None,
            external_extents: vec![],
        };
        fs::create_dir_all(directory.join("stage"))?;
        Ok((request, output))
    }

    #[test]
    fn recorded_range_reads_zero_fill_omitted_bytes() -> ExportResult<()> {
        let mut read_ranges = Vec::new();
        let mut buffer = [0xAAu8; 16];
        copy_recorded_ranges(
            &[(0, 4), (8, 4)],
            32,
            0,
            &mut buffer,
            |offset, output| {
                read_ranges.push((offset, output.len() as u64));
                for byte in output.iter_mut() {
                    *byte = 0x7F;
                }
                Ok(())
            },
        )?;
        assert_eq!(&buffer[..4], &[0x7F; 4]);
        assert_eq!(&buffer[4..8], &[0; 4], "omitted bytes must be zero");
        assert_eq!(&buffer[8..12], &[0x7F; 4]);
        assert_eq!(&buffer[12..], &[0; 4], "omitted tail must be zero");
        assert_eq!(read_ranges, vec![(0, 4), (8, 4)]);
        // Reads outside the allocation are rejected, not silently zeroed.
        assert!(copy_recorded_ranges(&[(0, 4)], 8, 6, &mut buffer[..4], |_, _| Ok(())).is_err());
        Ok(())
    }

    #[test]
    fn payload_materialization_omits_unreachable_weight_storage() -> ExportResult<()> {
        let directory = tempfile::tempdir()?;
        let bytes = vec![0x37u8; 128];
        let (mut request, mut output) = declared_capture_view(directory.path(), &bytes, 64, false)?;
        let mut allocations = output.allocations.clone();
        let expected = resolve_weight_payload(&request, &allocations, &mut output, None)?.unwrap();
        allocations.push(allocation("discarded-scales", 0x2000, 256));
        request.weight_payload.as_mut().unwrap()["views"].as_array_mut().unwrap().push(
            serde_json::json!({
                "name": "weights.source_scales", "group": "embedding", "storage": "stable",
                "element_bytes": 1, "shape": [256], "stride": [1], "address": 0x2000
            })
        );
        let actual = resolve_weight_payload(&request, &allocations, &mut output, None)?.unwrap();
        assert_eq!(actual.groups.len(), 1);
        assert_eq!(actual.groups[0].payload_id, expected.groups[0].payload_id);
        assert_eq!(actual.groups[0].nbytes, 64);
        assert_eq!(actual.initial_state.payload_id, expected.initial_state.payload_id);
        assert_eq!(output.allocations.len(), 1);
        Ok(())
    }

    #[test]
    fn no_weights_reuses_weights_and_allows_new_initial_state() -> ExportResult<()> {
        let directory = std::env::temp_dir().join(format!(
            "flare-capture-state-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&directory);
        fs::create_dir_all(&directory)?;
        let total = 8192usize;
        let view = 4096usize;
        let mut bytes = vec![0x11u8; total];
        let (request, mut output) = declared_capture_view(&directory, &bytes, view, false)?;
        let catalog = resolve_staged_weight_payload(&request, &mut output)?.unwrap();
        let weight_id = catalog.groups[0].payload_id.clone();
        assert_eq!(catalog.groups.len(), 1);
        assert!(!catalog.initial_state.payload_id.is_empty());
        let state_id = catalog.initial_state.payload_id.clone();
        drop(output);
        // Same stable weights, different residual state.
        for byte in &mut bytes[view..] {
            *byte = 0x22;
        }
        let (request, mut output) = declared_capture_view(&directory, &bytes, view, true)?;
        let catalog = resolve_staged_weight_payload(&request, &mut output)?.unwrap();
        assert_eq!(catalog.groups[0].payload_id, weight_id);
        assert_ne!(catalog.initial_state.payload_id, state_id);
        // Missing stable weight data still fails under no_weights.
        drop(output);
        let root = helios_core::core::cache::Root::open(directory.join("cache"))?;
        let id: [u8; 32] = weight_id.as_slice().try_into().unwrap();
        let object = root
            .payload(helios_core::core::PayloadId::from_bytes(id))?
            .unwrap();
        let path = object.path().to_path_buf();
        drop(object);
        fs::remove_file(&path)?;
        let (request, mut output) = declared_capture_view(&directory, &bytes, view, true)?;
        let error = resolve_staged_weight_payload(&request, &mut output).unwrap_err();
        assert!(error.to_string().contains("missing cached payload"), "{error}");
        let _ = fs::remove_dir_all(&directory);
        Ok(())
    }

    #[test]
    fn declared_capture_leases_objects_through_collection() -> ExportResult<()> {
        let directory = std::env::temp_dir().join(format!(
            "flare-capture-lease-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&directory);
        fs::create_dir_all(&directory)?;
        let block = weight_payload::ELIDE_BLOCK as usize;
        let mut bytes = vec![0u8; block + 8];
        bytes[0] = 3;
        let (request, mut output) = declared_capture(&directory, &bytes, false)?;
        let catalog = resolve_staged_weight_payload(&request, &mut output)?
            .ok_or_else(|| invalid("declared capture missing catalog"))?;
        let group = &catalog.groups[0];
        assert!(!group.payload_id.is_empty());
        assert_eq!(group.nbytes, block as u64);
        assert!(!output.payload_leases.0.is_empty());
        let staged: Vec<_> = fs::read_dir(directory.join("stage"))?
            .flatten()
            .map(|entry| entry.file_name().to_string_lossy().into_owned())
            .collect();
        assert!(staged.is_empty(), "{staged:?}");
        let root = helios_core::core::cache::Root::open(directory.join("cache"))?;
        root.collect()?;
        assert!(root.payload(helios_core::core::PayloadId::from_bytes(
            group.payload_id.clone().try_into().unwrap()
        ))?.is_some(), "lease must keep the object during capture");
        drop(output);
        root.collect()?;
        assert!(root.payload(helios_core::core::PayloadId::from_bytes(
            group.payload_id.clone().try_into().unwrap()
        ))?.is_none(), "released lease lets collection reclaim the object");
        let _ = fs::remove_dir_all(&directory);
        Ok(())
    }

    #[test]
    fn declared_capture_no_weights_requires_the_exact_cached_object() -> ExportResult<()> {
        let directory = std::env::temp_dir().join(format!(
            "flare-capture-noweights-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&directory);
        fs::create_dir_all(&directory)?;
        let bytes = vec![5u8; 4096];
        let (request, mut output) = declared_capture(&directory, &bytes, false)?;
        let catalog = resolve_staged_weight_payload(&request, &mut output)?.unwrap();
        let id: [u8; 32] = catalog.groups[0].payload_id.clone().try_into().unwrap();
        let payload = helios_core::core::PayloadId::from_bytes(id);
        drop(output);
        // Warm: an existing object validates.
        let (request, mut output) = declared_capture(&directory, &bytes, true)?;
        assert!(resolve_staged_weight_payload(&request, &mut output)?.is_some());
        drop(output);
        // Corrupted cached bytes are rejected even with the right length.
        let root = helios_core::core::cache::Root::open(directory.join("cache"))?;
        let object = root.payload(payload)?.unwrap();
        let length = object.length();
        let path = object.path().to_path_buf();
        drop(object);
        fs::remove_file(&path)?;
        fs::write(&path, vec![0u8; length as usize])?;
        let (request, mut output) = declared_capture(&directory, &bytes, true)?;
        assert!(resolve_staged_weight_payload(&request, &mut output).is_err());
        drop(output);
        // Absent object fails rather than publishing fresh weights.
        fs::remove_file(&path)?;
        let (request, mut output) = declared_capture(&directory, &bytes, true)?;
        let error = resolve_staged_weight_payload(&request, &mut output).unwrap_err();
        assert!(error.to_string().contains("missing cached payload"), "{error}");
        let _ = fs::remove_dir_all(&directory);
        Ok(())
    }

    #[test]
    fn declared_capture_all_zero_group_requires_no_object() -> ExportResult<()> {
        let directory = std::env::temp_dir().join(format!(
            "flare-capture-zero-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&directory);
        fs::create_dir_all(&directory)?;
        let (request, mut output) = declared_capture(&directory, &vec![0u8; 4096], false)?;
        let catalog = resolve_staged_weight_payload(&request, &mut output)?.unwrap();
        assert!(catalog.groups.is_empty());
        assert!(catalog.initial_state.payload_id.is_empty());
        assert!(output.payload_leases.0.is_empty());
        let _ = fs::remove_dir_all(&directory);
        Ok(())
    }

    #[test]
    fn group_blocks_record_stored_offsets_and_match_the_insert_stream() -> ExportResult<()> {
        let directory = std::env::temp_dir().join(format!(
            "flare-capture-blocks-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&directory);
        fs::create_dir_all(&directory)?;
        let path = directory.join("storage.bin");
        let block = weight_payload::ELIDE_BLOCK as usize;
        let mut bytes = vec![0u8; 3 * block];
        bytes[0] = 7;
        // The middle block stays zero and must be elided.
        bytes[2 * block + 7] = 11;
        fs::write(&path, &bytes)?;
        let parts = vec![FilePart {
            offset: 0,
            source: FileSource {
                path,
                offset: 0,
                nbytes: bytes.len() as u64,
            },
        }];
        let mut retained = HashMap::new();
        retained.insert(
            "device-0".to_string(),
            (0u64, vec![(0u64, bytes.len() as u64, 0u64)]),
        );
        let spans = vec![weight_payload::PayloadSpan {
            payload_offset: 0,
            allocation: "device-0".into(),
            destination_offset: 0,
            nbytes: bytes.len() as u64,
        }];
        let mut reader = RetainedReader::new(&retained, &parts);
        let (id, length, blocks) = scan_group_blocks(
            &mut |allocation: &str, destination: u64, buffer: &mut [u8]| {
                reader.read_into(allocation, destination, buffer)
            },
            &spans,
        )?;
        assert_eq!(length, 2 * weight_payload::ELIDE_BLOCK);
        assert_eq!(blocks.len(), 2);
        assert_eq!(blocks[0].2, 0);
        assert_eq!(blocks[1].2, weight_payload::ELIDE_BLOCK);
        assert_eq!(blocks[0].3, weight_payload::ELIDE_BLOCK);
        let mut stream = Vec::new();
        let mut reader = RetainedReader::new(&retained, &parts);
        let mut blocks_reader = ElidedBlocks::new(
            move |allocation: &str, destination: u64, buffer: &mut [u8]| {
                reader.read_into(allocation, destination, buffer)
            },
            &spans,
        );
        std::io::Read::read_to_end(&mut blocks_reader, &mut stream)?;
        assert_eq!(stream.len() as u64, length);
        assert_eq!(helios_core::core::PayloadId::of(&stream), id);
        assert_eq!(stream[0], 7);
        assert_eq!(stream[weight_payload::ELIDE_BLOCK as usize + 7], 11);
        let _ = fs::remove_dir_all(&directory);
        Ok(())
    }

    #[test]
    fn retained_reader_reconstructs_elided_zero_bytes() -> ExportResult<()> {
        let directory = std::env::temp_dir().join(format!(
            "flare-capture-retained-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&directory);
        fs::create_dir_all(&directory)?;
        let path = directory.join("storage-0.bin");
        fs::write(&path, b"0123456789abcdef")?;
        let parts = vec![FilePart {
            offset: 0,
            source: FileSource {
                path: path.clone(),
                offset: 0,
                nbytes: 16,
            },
        }];
        let mut retained = HashMap::new();
        retained.insert(
            "device-0".to_string(),
            (0u64, vec![(0x1000u64, 4u64, 0u64), (0x1100u64, 8u64, 4u64)]),
        );
        let mut reader = RetainedReader::new(&retained, &parts);
        let mut buffer = [0u8; 0x110];
        reader.read_into("device-0", 0x1000, &mut buffer)?;
        assert_eq!(&buffer[..4], b"0123");
        assert!(buffer[4..0x100].iter().all(|byte| *byte == 0));
        assert_eq!(&buffer[0x100..0x108], b"456789ab");
        assert!(buffer[0x108..].iter().all(|byte| *byte == 0));
        let mut missing = [0u8; 4];
        reader.read_into("device-absent", 0x1000, &mut missing)?;
        assert_eq!(missing, [0u8; 4]);
        let _ = fs::remove_dir_all(&directory);
        Ok(())
    }

    #[test]
    #[ignore = "requires an explicitly assigned CUDA device"]
    fn adjacent_external_allocations_download_exact_bytes() -> ExportResult<()> {
        let cuda = Cuda::new()?;
        cu!(&cuda, "cuInit", (u32), 0)?;
        let previous = cuda.current()?;
        let mut context = std::ptr::null_mut();
        cu!(&cuda, "cuCtxCreate_v2", (*mut Handle, u32, c_int), &mut context, 0, 0)?;
        let size = 2 << 20;
        let mut addresses = Vec::new();
        let result = (|| -> ExportResult<()> {
            for _ in 0..32 {
                let mut address = 0;
                cu!(&cuda, "cuMemAlloc_v2", (*mut u64, usize), &mut address, size)?;
                addresses.push(address);
            }
            addresses.sort_unstable();
            let pair = addresses.windows(2).find(|pair| pair[0] + size as u64 == pair[1])
                .ok_or_else(|| invalid("CUDA allocator did not provide adjacent external allocations"))?;
            cu!(&cuda, "cuMemsetD8_v2", (u64, u8, usize), pair[0], 0x37, size)?;
            cu!(&cuda, "cuMemsetD8_v2", (u64, u8, usize), pair[1], 0xa5, size)?;
            cuda.synchronize()?;
            let allocations = external_allocations(
                vec![(pair[0], size as u64), (pair[1], size as u64)], size as u64)?;
            assert_eq!(allocations.len(), 1);
            let allocation = &allocations[0];
            let mut actual = vec![0; 2 * size];
            let mut downloader = Downloader::new(&cuda)?;
            downloader.for_each(allocation, allocation.snapshot_spans.as_ref().unwrap(), |offset, bytes| {
                actual[offset as usize..offset as usize + bytes.len()].copy_from_slice(bytes);
                Ok(())
            })?;
            assert!(actual[..size].iter().all(|byte| *byte == 0x37));
            assert!(actual[size..].iter().all(|byte| *byte == 0xa5));
            let expected = actual.clone();
            let spans = [(0, (2 * size) as u64)];
            let mut packed = PackedDownload {
                downloader: &mut downloader, allocation, spans: &spans, size: (2 * size) as u64,
                pending: std::collections::VecDeque::new(), next: 0,
            };
            actual.fill(0);
            packed.fill(0, &mut actual)?;
            assert_eq!(actual, expected);
            let spans = [weight_payload::PayloadSpan {
                payload_offset: 0, allocation: allocation.name.clone(), destination_offset: 0,
                nbytes: (2 * size) as u64,
            }];
            let mut weights = WeightDownload::new(&mut downloader, &allocations, &spans)?;
            actual.fill(0);
            weights.read_into(&allocation.name, 0, &mut actual)?;
            assert_eq!(actual, expected);
            Ok(())
        })();
        cuda.synchronize()?;
        for address in addresses {
            cu!(&cuda, "cuMemFree_v2", (u64), address)?;
        }
        cu!(&cuda, "cuCtxDestroy_v2", (Handle), context)?;
        cu!(&cuda, "cuCtxSetCurrent", (Handle), previous as Handle)?;
        result
    }

    #[test]
    #[ignore = "requires an explicitly assigned CUDA device"]
    fn weight_payload_device_materialization_matches_staged_bytes() -> ExportResult<()> {
        let cuda = Cuda::new()?;
        cu!(&cuda, "cuInit", (u32), 0)?;
        let previous = cuda.current()?;
        let mut context = std::ptr::null_mut();
        cu!(&cuda, "cuCtxCreate_v2", (*mut Handle, u32, c_int), &mut context, 0, 0)?;
        let size = (256 << 20) + 97;
        let mut address = 0u64;
        let result = (|| -> ExportResult<()> {
            let mut bytes = vec![0x37; size];
            let block = weight_payload::ELIDE_BLOCK as usize;
            bytes[13 + block..13 + 2 * block].fill(0);
            let hole = (Downloader::CHUNK - 19, Downloader::CHUNK + 35);
            bytes[hole.0..hole.1].fill(0);
            cu!(&cuda, "cuMemAlloc_v2", (*mut u64, usize), &mut address, size)?;
            cu!(&cuda, "cuMemcpyHtoD_v2", (u64, *const u8, usize), address, bytes.as_ptr(), size)?;
            // Omitted storage must read as zero even when its backing is poisoned.
            cu!(&cuda, "cuMemsetD8_v2", (u64, u8, usize), address + hole.0 as u64, 0xAA, hole.1 - hole.0)?;
            cuda.synchronize()?;
            let reference = tempfile::tempdir()?;
            let device = tempfile::tempdir()?;
            let prepare = |directory: &Path| -> ExportResult<(CaptureRequest, RankOutput)> {
                let (mut request, mut output) = declared_capture(directory, &bytes, false)?;
                let view = &mut request.weight_payload.as_mut().unwrap()["views"][0];
                view["address"] = (address + 13).into();
                view["shape"] = serde_json::json!([size - 29]);
                output.allocations[0].address = address;
                output.allocations[0].snapshot_spans = Some(vec![
                    (0, hole.0 as u64), (hole.1 as u64, (size - hole.1) as u64),
                ]);
                output.index.ranks[0].allocations[0].address = Some(address);
                Ok((request, output))
            };
            let (reference_request, mut reference_output) = prepare(reference.path())?;
            let expected = resolve_staged_weight_payload(&reference_request, &mut reference_output)?.unwrap();
            let (mut request, mut output) = prepare(device.path())?;
            let allocations = output.allocations.clone();
            let mut downloader = Downloader::new(&cuda)?;
            for pass in 0..2 {
                request.options.no_weights = pass == 1;
                let copies = downloader.copies;
                let downloaded = downloader.downloaded;
                let started = std::time::Instant::now();
                let actual = resolve_weight_payload(&request, &output.allocations.clone(), &mut output,
                    Some((&mut downloader, &allocations)))?.unwrap();
                downloader.drain()?;
                eprintln!("weight materialization: bytes={size}, cached={}, copies={}, elapsed={:?}",
                    pass == 1, downloader.copies - copies, started.elapsed());
                assert_eq!(serde_json::to_value(actual)?, serde_json::to_value(&expected)?);
                assert_eq!(downloader.downloaded - downloaded, 2 * (size - (hole.1 - hole.0)) as u64);
                assert!(downloader.copies - copies <= 2 * (size.div_ceil(Downloader::CHUNK) + 4) as u64);
            }
            let mut host = allocation("host", bytes.as_ptr() as u64, size as u64);
            host.memory = "mapped_host".into();
            let mixed = [allocations[0].clone(), host];
            let spans: Vec<_> = [
                ("device-0", (size - 7) as u64, 7),
                ("host", 13, 2 * block as u64 + 1),
                ("device-0", 17, (2 * Downloader::CHUNK + 97) as u64),
                ("host", 0, 0),
                ("device-0", 0, 13),
            ].into_iter().map(|(allocation, destination_offset, nbytes)| weight_payload::PayloadSpan {
                payload_offset: 0, allocation: allocation.into(), destination_offset, nbytes,
            }).collect();
            {
                let mut reader = WeightDownload::new(&mut downloader, &mixed, &spans)?;
                for span in &spans {
                    let mut offset = 0usize;
                    for amount in [7, block, 2 * Downloader::CHUNK + 97] {
                        let amount = amount.min(span.nbytes as usize - offset);
                        let mut actual = vec![0xAA; amount];
                        reader.read_into(&span.allocation, span.destination_offset + offset as u64, &mut actual)?;
                        let begin = span.destination_offset as usize + offset;
                        assert_eq!(actual, bytes[begin..begin + amount]);
                        offset += amount;
                    }
                    assert_eq!(offset as u64, span.nbytes);
                }
            }
            {
                let mut reader = WeightDownload::new(&mut downloader, &mixed, &spans)?;
                assert!(reader.read_into("wrong allocation", 0, &mut [0]).is_err());
            }
            assert!(downloader.drained);
            Ok(())
        })();
        cuda.synchronize()?;
        if address != 0 { cu!(&cuda, "cuMemFree_v2", (u64), address)?; }
        cu!(&cuda, "cuCtxDestroy_v2", (Handle), context)?;
        cu!(&cuda, "cuCtxSetCurrent", (Handle), previous as Handle)?;
        result
    }

    #[test]
    fn zero_init_allocations_skip_weight_download_and_match_staged_state() -> ExportResult<()> {
        let cuda = metadata_cuda();
        let mut backing = vec![0xAAu8; 4096];
        let mut downloader = Downloader {
            cuda: &cuda,
            stream: std::ptr::null_mut(),
            fence: 0,
            slots: vec![DownloadSlot {
                pointer: backing.as_mut_ptr().cast(),
                event: std::ptr::null_mut(),
                offset: 0,
                nbytes: 0,
            }],
            drained: true,
            downloaded: 0,
            copies: 0,
        };
        let host_dirty = vec![0xCCu8; 256];
        let mut host_zero = allocation("host-zero", host_dirty.as_ptr() as u64, host_dirty.len() as u64);
        host_zero.memory = "mapped_host".into();
        host_zero.initialize = "zero".into();
        let mut device_zero = allocation("device-zero", 0xDEAD_0000, 512);
        device_zero.initialize = "zero".into();
        let allocations = [host_zero.clone(), device_zero.clone()];
        let spans = [
            weight_payload::PayloadSpan {
                payload_offset: 0,
                allocation: "host-zero".into(),
                destination_offset: 0,
                nbytes: 256,
            },
            weight_payload::PayloadSpan {
                payload_offset: 256,
                allocation: "device-zero".into(),
                destination_offset: 0,
                nbytes: 512,
            },
        ];
        {
            let mut reader = WeightDownload::new(&mut downloader, &allocations, &spans)?;
            let mut out = vec![0xFFu8; 256];
            reader.read_into("host-zero", 0, &mut out)?;
            assert!(out.iter().all(|&byte| byte == 0));
            let mut out = vec![0xFFu8; 512];
            reader.read_into("device-zero", 0, &mut out)?;
            assert!(out.iter().all(|&byte| byte == 0));
        }
        assert_eq!(downloader.copies, 0);
        assert_eq!(downloader.downloaded, 0);

        // Compare uncached staged resolution vs cached live resolution when a retained
        // mapped_host allocation is initialize="zero" with dirty bytes in memory.
        let snapshot_bytes = vec![0x37u8; 128];
        let staged_dir = tempfile::tempdir()?;
        let live_dir = tempfile::tempdir()?;
        let prepare = |directory: &Path| -> ExportResult<(CaptureRequest, RankOutput)> {
            let (mut request, mut output) = declared_capture_view(directory, &snapshot_bytes, 64, false)?;
            let mut snapshot_host = allocation("device-0", snapshot_bytes.as_ptr() as u64, snapshot_bytes.len() as u64);
            snapshot_host.memory = "mapped_host".into();
            request.weight_payload.as_mut().unwrap()["views"][0]["address"] =
                (snapshot_bytes.as_ptr() as u64).into();
            output.allocations[0] = snapshot_host;
            output.index.ranks[0].allocations[0].address = Some(snapshot_bytes.as_ptr() as u64);
            output.allocations.push(host_zero.clone());
            output.index.ranks[0].allocations.push(wire::Allocation {
                name: host_zero.name.clone(),
                nbytes: host_zero.nbytes,
                alignment: host_zero.alignment,
                address: Some(host_zero.address),
                memory: 1,
                ..Default::default()
            });
            Ok((request, output))
        };
        let (staged_req, mut staged_out) = prepare(staged_dir.path())?;
        let expected = resolve_staged_weight_payload(&staged_req, &mut staged_out)?.unwrap();
        let (live_req, mut live_out) = prepare(live_dir.path())?;
        let live_allocs = live_out.allocations.clone();
        let actual = resolve_weight_payload(
            &live_req,
            &live_allocs,
            &mut live_out,
            Some((&mut downloader, &live_allocs)),
        )?
        .unwrap();
        assert_eq!(serde_json::to_value(&actual)?, serde_json::to_value(&expected)?);
        assert!(actual.initial_state.spans.iter().all(|span| span.allocation != "host-zero"));
        assert_eq!(actual.initial_state.nbytes, 64);
        downloader.slots.clear();
        Ok(())
    }

    #[test]
    #[ignore = "requires an explicitly assigned CUDA device"]
    fn weight_payload_zero_init_device_allocation_matches_staged_bytes() -> ExportResult<()> {
        let cuda = Cuda::new()?;
        cu!(&cuda, "cuInit", (u32), 0)?;
        let previous = cuda.current()?;
        let mut context = std::ptr::null_mut();
        cu!(&cuda, "cuCtxCreate_v2", (*mut Handle, u32, c_int), &mut context, 0, 0)?;
        let snapshot_size = 128usize;
        let zero_size = (2 * weight_payload::ELIDE_BLOCK as usize) + 64;
        let mut snapshot_addr = 0u64;
        let mut zero_addr = 0u64;
        let result = (|| -> ExportResult<()> {
            let snapshot_bytes = vec![0x37u8; snapshot_size];
            cu!(&cuda, "cuMemAlloc_v2", (*mut u64, usize), &mut snapshot_addr, snapshot_size)?;
            cu!(&cuda, "cuMemcpyHtoD_v2", (u64, *const u8, usize), snapshot_addr, snapshot_bytes.as_ptr(), snapshot_size)?;
            cu!(&cuda, "cuMemAlloc_v2", (*mut u64, usize), &mut zero_addr, zero_size)?;
            // Poison post-warmup GPU bytes in the initialize="zero" allocation.
            cu!(&cuda, "cuMemsetD8_v2", (u64, u8, usize), zero_addr, 0xCC, zero_size)?;
            cuda.synchronize()?;

            let mut downloader = Downloader::new(&cuda)?;
            let mut zero_alloc = allocation("zero-scratch", zero_addr, zero_size as u64);
            zero_alloc.initialize = "zero".into();
            let direct_spans = [weight_payload::PayloadSpan {
                payload_offset: 0,
                allocation: "zero-scratch".into(),
                destination_offset: 0,
                nbytes: zero_size as u64,
            }];
            {
                let mut reader = WeightDownload::new(&mut downloader, std::slice::from_ref(&zero_alloc), &direct_spans)?;
                let mut out = vec![0xFFu8; zero_size];
                reader.read_into("zero-scratch", 0, &mut out)?;
                assert!(out.iter().all(|&byte| byte == 0));
            }
            assert_eq!(downloader.copies, 0);
            assert_eq!(downloader.downloaded, 0);

            let staged_dir = tempfile::tempdir()?;
            let live_dir = tempfile::tempdir()?;
            let prepare = |directory: &Path| -> ExportResult<(CaptureRequest, RankOutput)> {
                let (mut request, mut output) = declared_capture_view(directory, &snapshot_bytes, 64, false)?;
                request.weight_payload.as_mut().unwrap()["views"][0]["address"] = snapshot_addr.into();
                output.allocations[0].address = snapshot_addr;
                output.index.ranks[0].allocations[0].address = Some(snapshot_addr);
                output.allocations.push(zero_alloc.clone());
                output.index.ranks[0].allocations.push(wire::Allocation {
                    name: zero_alloc.name.clone(),
                    nbytes: zero_alloc.nbytes,
                    alignment: zero_alloc.alignment,
                    address: Some(zero_alloc.address),
                    ..Default::default()
                });
                Ok((request, output))
            };
            let (staged_req, mut staged_out) = prepare(staged_dir.path())?;
            let expected = resolve_staged_weight_payload(&staged_req, &mut staged_out)?.unwrap();
            let (live_req, mut live_out) = prepare(live_dir.path())?;
            let live_allocs = live_out.allocations.clone();
            let copies_before = downloader.copies;
            let downloaded_before = downloader.downloaded;
            let actual = resolve_weight_payload(
                &live_req,
                &live_allocs,
                &mut live_out,
                Some((&mut downloader, &live_allocs)),
            )?
            .unwrap();
            downloader.drain()?;
            assert_eq!(serde_json::to_value(&actual)?, serde_json::to_value(&expected)?);
            assert!(actual.initial_state.spans.iter().all(|span| span.allocation != "zero-scratch"));
            assert_eq!(actual.initial_state.nbytes, 64);
            // Only the snapshot allocation (64B weight + 64B state, scanned + inserted) is read.
            assert_eq!(downloader.downloaded - downloaded_before, 2 * snapshot_size as u64);
            assert!(downloader.copies > copies_before);
            Ok(())
        })();
        cuda.synchronize()?;
        if zero_addr != 0 { cu!(&cuda, "cuMemFree_v2", (u64), zero_addr)?; }
        if snapshot_addr != 0 { cu!(&cuda, "cuMemFree_v2", (u64), snapshot_addr)?; }
        cu!(&cuda, "cuCtxDestroy_v2", (Handle), context)?;
        cu!(&cuda, "cuCtxSetCurrent", (Handle), previous as Handle)?;
        result
    }

    #[test]
    fn d2h_tail_fence_skips_empty_transfers_and_rejects_invalid_bounds() {
        let cuda = metadata_cuda();
        let mut downloader = Downloader {
            cuda: &cuda,
            stream: std::ptr::null_mut(),
            fence: 0x1000,
            slots: Vec::new(),
            drained: true,
            downloaded: 0,
            copies: 0,
        };
        let staged = [0x5Au8; 16];
        downloader.flush_d2h_tail(std::ptr::null(), 0).unwrap();
        downloader.flush_d2h_tail(staged.as_ptr(), 0).unwrap();
        assert!(downloader.flush_d2h_tail(std::ptr::null(), 8).is_err());
        assert!(
            downloader
                .flush_d2h_tail(staged.as_ptr(), Downloader::CHUNK + 1)
                .is_err()
        );
        downloader.fence = 0;
        assert!(downloader.flush_d2h_tail(staged.as_ptr(), 8).is_err());
    }

    #[test]
    #[ignore = "requires an explicitly assigned CUDA device"]
    fn downloader_repeated_transfers_preserve_trailing_bytes() -> ExportResult<()> {
        let cuda = Cuda::new()?;
        cu!(&cuda, "cuInit", (u32), 0)?;
        let previous = cuda.current()?;
        let mut context = std::ptr::null_mut();
        cu!(&cuda, "cuCtxCreate_v2", (*mut Handle, u32, c_int), &mut context, 0, 0)?;
        const BLOCK: usize = 64 << 10;
        const BLOCKS: usize = 256;
        const TAIL_WINDOW: usize = 256;
        let size = BLOCK * BLOCKS;
        let mut address = 0u64;
        let result = (|| -> ExportResult<()> {
            let mut host = vec![0u8; size];
            for (block, chunk) in host.chunks_exact_mut(BLOCK).enumerate() {
                let tag = (block as u64 + 1) << 32;
                for (word_index, slot) in chunk.chunks_exact_mut(8).enumerate() {
                    slot.copy_from_slice(&(tag | word_index as u64).to_le_bytes());
                }
            }
            let check_block = |path: &str, iteration: usize, block: usize, actual: &[u8]| {
                let offset = block * BLOCK;
                let expected = &host[offset..offset + BLOCK];
                let tail_start = BLOCK - TAIL_WINDOW;
                assert_eq!(
                    &actual[tail_start..],
                    &expected[tail_start..],
                    "{path} corrupted trailing {TAIL_WINDOW} bytes of block {block} on iteration {iteration}"
                );
                assert_eq!(
                    actual, expected,
                    "{path} corrupted block {block} on iteration {iteration}"
                );
            };
            cu!(&cuda, "cuMemAlloc_v2", (*mut u64, usize), &mut address, size)?;
            cu!(&cuda, "cuMemcpyHtoD_v2", (u64, *const u8, usize), address, host.as_ptr(), size)?;
            cuda.synchronize()?;
            let mut downloader = Downloader::new(&cuda)?;
            let mut actual = vec![0u8; BLOCK];

            for iteration in 0..4096usize {
                let block = iteration % BLOCKS;
                let offset = block * BLOCK;
                downloader.read(address + offset as u64, "device", &mut actual)?;
                check_block("Downloader::read", iteration, block, &actual);
            }

            let allocation = allocation("stress", address, size as u64);
            let for_each_spans: Vec<_> = (0..2048usize)
                .map(|iteration| (((iteration % BLOCKS) * BLOCK) as u64, BLOCK as u64))
                .collect();
            let mut visited = 0usize;
            downloader.for_each(&allocation, &for_each_spans, |offset, bytes| {
                let block = (offset as usize) / BLOCK;
                assert_eq!(block, visited % BLOCKS);
                check_block("Downloader::for_each", visited, block, bytes);
                visited += 1;
                Ok(())
            })?;
            assert_eq!(visited, for_each_spans.len());

            for iteration in 0..2048usize {
                let block = iteration % BLOCKS;
                let spans = [((block * BLOCK) as u64, BLOCK as u64)];
                let mut packed = PackedDownload {
                    downloader: &mut downloader,
                    allocation: &allocation,
                    spans: &spans,
                    size: BLOCK as u64,
                    pending: std::collections::VecDeque::new(),
                    next: 0,
                };
                packed.fill(0, &mut actual)?;
                check_block("PackedDownload::fill(single-block)", iteration, block, &actual);
            }
            downloader.drain()?;

            const BLOCKS_PER_CHUNK: usize = Downloader::CHUNK / BLOCK;
            const PACKED_CHUNKS: usize = 16;
            let packed_spans: Vec<_> = (0..PACKED_CHUNKS * BLOCKS_PER_CHUNK)
                .map(|step| {
                    let chunk = step / BLOCKS_PER_CHUNK;
                    let within = step % BLOCKS_PER_CHUNK;
                    let block = (chunk * 7 + within) % BLOCKS;
                    ((block * BLOCK) as u64, BLOCK as u64)
                })
                .collect();
            let mut chunk_actual = vec![0u8; Downloader::CHUNK];
            let mut packed = PackedDownload {
                downloader: &mut downloader,
                allocation: &allocation,
                spans: &packed_spans,
                size: (PACKED_CHUNKS * Downloader::CHUNK) as u64,
                pending: std::collections::VecDeque::new(),
                next: 0,
            };
            for chunk in 0..PACKED_CHUNKS {
                packed.fill((chunk * Downloader::CHUNK) as u64, &mut chunk_actual)?;
                for (within, block_bytes) in chunk_actual.chunks_exact(BLOCK).enumerate() {
                    let step = chunk * BLOCKS_PER_CHUNK + within;
                    let block = (chunk * 7 + within) % BLOCKS;
                    check_block("PackedDownload::fill(pipelined)", step, block, block_bytes);
                }
            }
            drop(packed);
            downloader.drain()?;

            let weight_spans: Vec<_> = (0..2048usize)
                .map(|iteration| weight_payload::PayloadSpan {
                    payload_offset: (iteration * BLOCK) as u64,
                    allocation: allocation.name.clone(),
                    destination_offset: ((iteration % BLOCKS) * BLOCK) as u64,
                    nbytes: BLOCK as u64,
                })
                .collect();
            let allocs = [allocation];
            let mut reader = WeightDownload::new(&mut downloader, &allocs, &weight_spans)?;
            for (iteration, span) in weight_spans.iter().enumerate() {
                reader.read_into(&span.allocation, span.destination_offset, &mut actual)?;
                let block = (span.destination_offset as usize) / BLOCK;
                check_block("WeightDownload::read_into", iteration, block, &actual);
            }
            drop(reader);
            downloader.drain()?;
            Ok(())
        })();
        cuda.synchronize()?;
        if address != 0 {
            cu!(&cuda, "cuMemFree_v2", (u64), address)?;
        }
        cu!(&cuda, "cuCtxDestroy_v2", (Handle), context)?;
        cu!(&cuda, "cuCtxSetCurrent", (Handle), previous as Handle)?;
        result
    }

    #[test]
    #[ignore = "requires an explicitly assigned CUDA device"]
    fn allocation_commit_worker_binds_context_reuses_cache_and_rejects_mutation() -> ExportResult<()>
    {
        let cuda = Cuda::new()?;
        cu!(&cuda, "cuInit", (u32), 0)?;
        let previous = cuda.current()?;
        let mut context = std::ptr::null_mut();
        cu!(
            &cuda,
            "cuCtxCreate_v2",
            (*mut Handle, u32, c_int),
            &mut context,
            0,
            0
        )?;
        let size = (2 * Downloader::CHUNK + 4096) as u64;
        let mut addresses = Vec::new();
        let result = (|| -> ExportResult<()> {
            for value in [3u8, 7] {
                let mut address = 0u64;
                cu!(
                    &cuda,
                    "cuMemAlloc_v2",
                    (*mut u64, usize),
                    &mut address,
                    size as usize
                )?;
                addresses.push(address);
                cu!(
                    &cuda,
                    "cuMemsetD8_v2",
                    (u64, u8, usize),
                    address,
                    value,
                    size as usize
                )?;
            }
            cuda.synchronize()?;
            let allocations: Vec<_> = addresses
                .iter()
                .enumerate()
                .map(|(index, &address)| allocation(&format!("device-{index}"), address, size))
                .collect();
            let root = tempfile::tempdir()?;
            let store = super::super::blob::BlobStore::new(
                root.path(),
                super::super::io::IoBudget::for_capture(1)?,
            )?;
            let progress = helios_core::startup::StartupProgress::silent();
            let phase = progress.phase("Copy device allocations", None);
            let mut downloader = Downloader::new(&cuda)?;
            for pass in 0..2 {
                let mut reach = Reachability::new(&allocations, &[], &[], &[])?;
                let mut scanned = 0;
                let (_, downloaded) =
                    with_allocation_commits(context as usize, Some(&store), |commits| {
                        for allocation in &allocations {
                            let (source, spans) = write_allocation(
                                &mut downloader,
                                allocation,
                                &root.path().join(&allocation.name),
                                &mut reach,
                                Some(&store),
                                commits,
                                false,
                                true,
                                &[],
                                &phase,
                                &mut scanned,
                            )?;
                            assert_eq!(source.unwrap().nbytes, size);
                            assert_eq!(spans, vec![(0, size)]);
                        }
                        Ok(())
                    })?;
                assert_eq!(scanned, size * 2);
                assert_eq!(downloaded, if pass == 0 { size * 2 } else { 0 });
                assert_eq!(store.written.load(Ordering::Relaxed), size * 2);
            }
            cu!(
                &cuda,
                "cuMemsetD8_v2",
                (u64, u8, usize),
                allocations[0].address,
                11,
                size as usize
            )?;
            cuda.synchronize()?;
            let mut reach = Reachability::new(&allocations, &[], &[], &[])?;
            let mut scanned = 0;
            let stopped: ExportResult<((), u64)> =
                with_allocation_commits(context as usize, Some(&store), |commits| {
                    write_allocation(
                        &mut downloader,
                        &allocations[0],
                        &root.path().join("stopped"),
                        &mut reach,
                        Some(&store),
                        commits,
                        false,
                        true,
                        &[],
                        &phase,
                        &mut scanned,
                    )?;
                    Err(invalid("producer stopped"))
                });
            assert_eq!(stopped.unwrap_err().to_string(), "producer stopped");
            assert_eq!(store.written.load(Ordering::Relaxed), size * 3);
            let allocation = &allocations[0];
            let spans = [(0, size)];
            let mut reader = PackedDownload {
                downloader: &mut downloader,
                allocation,
                spans: &spans,
                size,
                pending: std::collections::VecDeque::new(),
                next: 0,
            };
            let other = tempfile::tempdir()?;
            let empty_store =
                super::super::blob::BlobStore::new(other.path(), store.budget.clone())?;
            let prepared = empty_store.prepare(size, false, None, |offset, output| {
                reader.fill(offset, output)
            })?;
            reader.downloader.drain()?;
            cu!(
                &cuda,
                "cuMemsetD8_v2",
                (u64, u8, usize),
                allocation.address,
                9,
                size as usize
            )?;
            cuda.synchronize()?;
            let error = with_allocation_commits(context as usize, Some(&empty_store), |commits| {
                commits.unwrap().send(AllocationCommit {
                    allocation: allocation.clone(),
                    spans: spans.to_vec(),
                    prepared,
                })?;
                Ok(())
            })
            .unwrap_err();
            assert!(
                error.to_string().contains("payload changed during export"),
                "{error}"
            );
            assert_eq!(empty_store.written.load(Ordering::Relaxed), 0);
            assert_eq!(fs::read_dir(&empty_store.root)?.count(), 0);
            downloader.drain()?;
            Ok(())
        })();
        for address in addresses {
            cu!(&cuda, "cuMemFree_v2", (u64), address)?;
        }
        cu!(&cuda, "cuCtxDestroy_v2", (Handle), context)?;
        cu!(&cuda, "cuCtxSetCurrent", (Handle), previous as Handle)?;
        result
    }

    fn metadata_cuda() -> Cuda {
        #[cfg(unix)]
        let library = libloading::os::unix::Library::this().into();
        #[cfg(windows)]
        let library = libloading::os::windows::Library::this().unwrap().into();
        Cuda {
            library,
            api: std::sync::OnceLock::new(),
        }
    }

    mod stub_driver {
        use super::*;
        use std::cell::RefCell;

        pub(super) struct StubKernel {
            pub function: usize,
            _arg_storage: Vec<Vec<u8>>,
            pub param_ptrs: Vec<Handle>,
        }

        impl StubKernel {
            pub(super) fn new(function: usize, _module: usize, args: Vec<Vec<u8>>) -> Self {
                let mut param_ptrs: Vec<Handle> = args
                    .iter()
                    .map(|bytes| bytes.as_ptr() as *mut c_void)
                    .collect();
                // Trailing null sentinel traps any stale layout that indexes past `args.len()`.
                param_ptrs.push(std::ptr::null_mut());
                param_ptrs.push(std::ptr::null_mut());
                Self {
                    function,
                    _arg_storage: args,
                    param_ptrs,
                }
            }
        }

        #[derive(Default)]
        pub(super) struct StubState {
            pub context: usize,
            pub exec_flags: u64,
            pub nodes_by_graph: HashMap<usize, Vec<usize>>,
            pub kernels_by_node: HashMap<usize, StubKernel>,
            pub retired_kernels: Vec<StubKernel>,
            pub layouts_by_func: HashMap<usize, Vec<(usize, usize)>>,
            pub modules_by_func: HashMap<usize, usize>,
            pub param_info_calls: usize,
            pub on_get_nodes: Option<Box<dyn FnMut(&mut StubState)>>,
            pub on_kernel_params: Option<Box<dyn FnMut(&mut StubState, usize)>>,
            pub on_func_get_module: Option<Box<dyn FnMut(&mut StubState, usize)>>,
        }

        thread_local! {
            pub(super) static STATE: RefCell<StubState> = RefCell::new(StubState::default());
        }

        unsafe extern "C" fn unimplemented() -> c_int {
            999
        }
        unsafe extern "C" fn stub_error_string(_code: c_int, out: *mut *const c_char) -> c_int {
            unsafe {
                *out = c"stub error".as_ptr();
            }
            0
        }
        unsafe extern "C" fn stub_ctx_get_current(out: *mut Handle) -> c_int {
            STATE.with(|cell| {
                unsafe {
                    *out = cell.borrow().context as Handle;
                }
                0
            })
        }
        unsafe extern "C" fn stub_exec_get_flags(_exec: Handle, out: *mut u64) -> c_int {
            STATE.with(|cell| {
                unsafe {
                    *out = cell.borrow().exec_flags;
                }
                0
            })
        }
        unsafe extern "C" fn stub_graph_get_nodes(
            graph: Handle,
            nodes: *mut Handle,
            count: *mut usize,
        ) -> c_int {
            STATE.with(|cell| {
                if nodes.is_null() {
                    let mut guard = cell.borrow_mut();
                    if let Some(mut hook) = guard.on_get_nodes.take() {
                        hook(&mut guard);
                        guard.on_get_nodes = Some(hook);
                    }
                }
                let guard = cell.borrow();
                let Some(list) = guard.nodes_by_graph.get(&(graph as usize)) else {
                    return 400;
                };
                unsafe {
                    if !nodes.is_null() {
                        let n = (*count).min(list.len());
                        for (index, &handle) in list.iter().take(n).enumerate() {
                            *nodes.add(index) = handle as Handle;
                        }
                        *count = n;
                    } else {
                        *count = list.len();
                    }
                }
                0
            })
        }
        unsafe extern "C" fn stub_node_get_type(_node: Handle, kind: *mut c_int) -> c_int {
            unsafe {
                *kind = 0;
            }
            0
        }
        unsafe extern "C" fn stub_kernel_node_get_params(
            node: Handle,
            out: *mut KernelParams,
        ) -> c_int {
            STATE.with(|cell| {
                {
                    let mut guard = cell.borrow_mut();
                    if let Some(mut hook) = guard.on_kernel_params.take() {
                        hook(&mut guard, node as usize);
                        guard.on_kernel_params = Some(hook);
                    }
                }
                let guard = cell.borrow();
                let Some(kernel) = guard.kernels_by_node.get(&(node as usize)) else {
                    return 400;
                };
                unsafe {
                    *out = KernelParams {
                        function: kernel.function as Handle,
                        grid: [1, 1, 1],
                        block: [32, 1, 1],
                        shared: 0,
                        params: kernel.param_ptrs.as_ptr() as *mut Handle,
                        extra: std::ptr::null_mut(),
                        kernel: std::ptr::null_mut(),
                        context: guard.context as Handle,
                    };
                }
                0
            })
        }
        unsafe extern "C" fn stub_kernel_node_get_attribute(
            _node: Handle,
            id: c_int,
            out: *mut c_void,
        ) -> c_int {
            if id == 11 {
                return 1;
            }
            unsafe {
                std::ptr::write_bytes(out.cast::<u8>(), 0, 64);
            }
            0
        }
        unsafe extern "C" fn stub_func_get_module(out: *mut Handle, function: Handle) -> c_int {
            STATE.with(|cell| {
                {
                    let mut guard = cell.borrow_mut();
                    if let Some(mut hook) = guard.on_func_get_module.take() {
                        hook(&mut guard, function as usize);
                        guard.on_func_get_module = Some(hook);
                    }
                }
                let guard = cell.borrow();
                let Some(&module) = guard.modules_by_func.get(&(function as usize)) else {
                    return 400;
                };
                unsafe {
                    *out = module as Handle;
                }
                0
            })
        }
        unsafe extern "C" fn stub_func_get_param_info(
            function: Handle,
            index: usize,
            offset: *mut usize,
            size: *mut usize,
        ) -> c_int {
            STATE.with(|cell| {
                let mut guard = cell.borrow_mut();
                guard.param_info_calls += 1;
                let Some(layout) = guard.layouts_by_func.get(&(function as usize)) else {
                    return 400;
                };
                let Some(&(off, sz)) = layout.get(index) else {
                    return 1;
                };
                unsafe {
                    *offset = off;
                    *size = sz;
                }
                0
            })
        }
        unsafe extern "C" fn stub_graph_get_edges(
            _graph: Handle,
            _from: *mut Handle,
            _to: *mut Handle,
            _data: *mut [u8; 8],
            count: *mut usize,
        ) -> c_int {
            unsafe {
                *count = 0;
            }
            0
        }
        pub(super) unsafe extern "C" fn stub_cupti_node_id(node: usize, out: *mut u64) -> i32 {
            unsafe {
                *out = node as u64;
            }
            0
        }

        macro_rules! stub_fn {
            ($($arg:ty),*) => {{
                unsafe extern "C" fn f($(_: $arg),*) -> c_int {
                    unsafe { unimplemented() }
                }
                f
            }};
        }

        pub(super) fn cuda() -> Cuda {
            let base = super::metadata_cuda();
            let api = CudaApi {
                get_error_string: stub_error_string,
                ctx_get_current: stub_ctx_get_current,
                ctx_set_current: stub_fn!(Handle),
                ctx_synchronize: stub_fn!(),
                ctx_get_device: stub_fn!(*mut c_int),
                ctx_get_flags: stub_fn!(*mut c_uint),
                ctx_get_cache_config: stub_fn!(*mut c_int),
                ctx_get_limit: stub_fn!(*mut usize, c_int),
                device_get_attribute: stub_fn!(*mut c_int, c_int, c_int),
                pointer_get_attribute: stub_fn!(*mut c_void, c_int, u64),
                mem_alloc: stub_fn!(*mut u64, usize),
                mem_free: stub_fn!(u64),
                mem_host_alloc: stub_fn!(*mut Handle, usize, c_uint),
                mem_free_host: stub_fn!(Handle),
                memcpy_htod_async: stub_fn!(u64, *const c_void, usize, Handle),
                memcpy_dtoh_async: stub_fn!(Handle, u64, usize, Handle),
                memset_d8: stub_fn!(u64, u8, usize),
                stream_create: stub_fn!(*mut Handle, c_uint),
                stream_synchronize: stub_fn!(Handle),
                stream_destroy: stub_fn!(Handle),
                event_create: stub_fn!(*mut Handle, c_uint),
                event_record: stub_fn!(Handle, Handle),
                event_synchronize: stub_fn!(Handle),
                event_destroy: stub_fn!(Handle),
                func_get_module: stub_func_get_module,
                func_get_name: stub_fn!(*mut *const c_char, Handle),
                func_get_attribute: stub_fn!(*mut c_int, c_int, Handle),
                func_get_param_info: stub_func_get_param_info,
                kernel_get_function: stub_fn!(*mut Handle, Handle),
                library_get_module: stub_fn!(*mut Handle, Handle),
                module_get_global: stub_fn!(*mut u64, *mut usize, Handle, *const c_char),
                tensor_map_replace_address: stub_fn!(*mut c_void, *mut c_void),
                graph_exec_get_flags: stub_exec_get_flags,
                graph_get_nodes: stub_graph_get_nodes,
                graph_node_get_type: stub_node_get_type,
                graph_kernel_node_get_params: stub_kernel_node_get_params,
                graph_kernel_node_get_attribute: stub_kernel_node_get_attribute,
                graph_memcpy_node_get_params: stub_fn!(Handle, *mut CopyParams),
                graph_memset_node_get_params: stub_fn!(Handle, *mut MemsetParams),
                graph_event_wait_node_get_event: stub_fn!(Handle, *mut Handle),
                graph_get_edges: stub_graph_get_edges,
                init: stub_fn!(u32),
                ctx_create: stub_fn!(*mut Handle, u32, c_int),
                memcpy_htod: stub_fn!(u64, *const u8, usize),
                ctx_destroy: stub_fn!(Handle),
            };
            let _ = base.api.set(api);
            base
        }
    }

    #[test]
    fn cuda_api_caches_typed_function_table_and_rejects_missing_symbols() {
        let missing = metadata_cuda();
        assert!(missing.api().is_err());
        assert!(missing.api.get().is_none());

        stub_driver::STATE.with(|cell| {
            *cell.borrow_mut() = stub_driver::StubState {
                context: 0x1000,
                exec_flags: 9,
                layouts_by_func: HashMap::from([(0x11, vec![(0, 8), (8, 4)])]),
                ..Default::default()
            };
        });
        let cuda = stub_driver::cuda();
        let first = cuda.api().unwrap() as *const CudaApi;
        let second = cuda.api().unwrap() as *const CudaApi;
        assert_eq!(first, second);
        assert_eq!(cuda.current().unwrap(), 0x1000);
        assert_eq!(executable_flags(&cuda, 0x77).unwrap(), 9);
        assert_eq!(function_layout(&cuda, 0x11).unwrap(), vec![(0, 8), (8, 4)]);
    }

    #[test]
    fn record_prepared_template_reuses_cached_layouts_and_ignores_unrelated_unloads() {
        stub_driver::STATE.with(|cell| {
            let mut state = stub_driver::StubState {
                context: 0x1000,
                exec_flags: 1,
                ..Default::default()
            };
            state
                .layouts_by_func
                .insert(0x1001, vec![(0, 8), (8, 4)]);
            state.layouts_by_func.insert(0x1002, vec![(0, 16)]);
            state.modules_by_func.insert(0x1001, 0x5001);
            state.modules_by_func.insert(0x1002, 0x5002);

            state.nodes_by_graph.insert(0xA1, vec![1, 2, 3]);
            state.kernels_by_node.insert(
                1,
                stub_driver::StubKernel::new(
                    0x1001,
                    0x5001,
                    vec![0x1122_3344_5566_7788u64.to_le_bytes().to_vec(), 7u32.to_le_bytes().to_vec()],
                ),
            );
            state.kernels_by_node.insert(
                2,
                stub_driver::StubKernel::new(
                    0x1001,
                    0x5001,
                    vec![0x8877_6655_4433_2211u64.to_le_bytes().to_vec(), 9u32.to_le_bytes().to_vec()],
                ),
            );
            state.kernels_by_node.insert(
                3,
                stub_driver::StubKernel::new(0x1002, 0x5002, vec![vec![0xAB; 16]]),
            );

            state.nodes_by_graph.insert(0xA2, vec![4, 5]);
            state.kernels_by_node.insert(
                4,
                stub_driver::StubKernel::new(
                    0x1001,
                    0x5001,
                    vec![0xCAFE_BABE_0000_0001u64.to_le_bytes().to_vec(), 42u32.to_le_bytes().to_vec()],
                ),
            );
            state.kernels_by_node.insert(
                5,
                stub_driver::StubKernel::new(0x1002, 0x5002, vec![vec![0xCD; 16]]),
            );
            *cell.borrow_mut() = state;
        });

        let recorder = Arc::new(Recorder::test_active(
            stub_driver::cuda(),
            stub_driver::stub_cupti_node_id,
        ));
        recorder.test_register_standalone_module(0x5001, 0x1000);
        recorder.test_register_standalone_module(0x5002, 0x1000);

        let first = record_prepared_template(0xA1, 1, &recorder).unwrap();
        assert_eq!(first.nodes.len(), 3);
        let calls_after_first = stub_driver::STATE.with(|c| c.borrow().param_info_calls);
        // 3 calls for 2-param 0x1001 (0, 1, sentinel) + 2 calls for 1-param 0x1002 (0, sentinel) = 5.
        assert_eq!(calls_after_first, 5);

        // Second graph hits the cross-graph cache with zero additional cuFuncGetParamInfo calls.
        let second = record_prepared_template(0xA2, 1, &recorder).unwrap();
        assert_eq!(
            stub_driver::STATE.with(|c| c.borrow().param_info_calls),
            calls_after_first
        );
        let RecordedNode::Kernel(ref k4) = second.nodes[0] else {
            panic!("expected kernel node");
        };
        let mut expected_k4 = 0xCAFE_BABE_0000_0001u64.to_le_bytes().to_vec();
        expected_k4.extend_from_slice(&42u32.to_le_bytes());
        assert_eq!(k4.arguments, expected_k4);

        // Unrelated module, library, and context unloads — including one firing mid-recording —
        // must neither abort recording nor evict unrelated standalone modules.
        recorder.test_unload_module_enter(0x9999, 0x1000);
        recorder.test_unload_module_exit(0x9999, 0x1000);
        recorder.test_unload_library_enter(0x8888, 0x1000);
        recorder.test_destroy_context(0x2000);

        let hook_recorder = Arc::clone(&recorder);
        stub_driver::STATE.with(|cell| {
            cell.borrow_mut().on_kernel_params = Some(Box::new(move |_, node| {
                if node == 4 {
                    hook_recorder.test_unload_module_enter(0x7777, 0x1000);
                    hook_recorder.test_unload_module_exit(0x7777, 0x1000);
                }
            }));
        });
        let third = record_prepared_grid_check(&recorder);
        assert_eq!(third.nodes.len(), 2);
        assert_eq!(
            stub_driver::STATE.with(|c| c.borrow().param_info_calls),
            calls_after_first
        );
        stub_driver::STATE.with(|c| *c.borrow_mut() = Default::default());

        fn record_prepared_grid_check(recorder: &Recorder) -> RecordedGraph {
            record_prepared_template(0xA2, 1, recorder).unwrap()
        }
    }

    #[test]
    fn record_prepared_template_prevents_stale_layout_read_when_cufunction_is_reused() {
        stub_driver::STATE.with(|cell| {
            let mut state = stub_driver::StubState {
                context: 0x1000,
                exec_flags: 1,
                ..Default::default()
            };
            // Initial module 0x5001 at CUfunction 0x1001 has 3 × 16-byte parameters (48 bytes).
            state
                .layouts_by_func
                .insert(0x1001, vec![(0, 16), (16, 16), (32, 16)]);
            state.modules_by_func.insert(0x1001, 0x5001);
            state.nodes_by_graph.insert(0xB1, vec![10]);
            state.kernels_by_node.insert(
                10,
                stub_driver::StubKernel::new(
                    0x1001,
                    0x5001,
                    vec![vec![0x11; 16], vec![0x22; 16], vec![0x33; 16]],
                ),
            );
            state.nodes_by_graph.insert(0xB2, vec![20]);
            *cell.borrow_mut() = state;
        });

        let recorder = Arc::new(Recorder::test_active(
            stub_driver::cuda(),
            stub_driver::stub_cupti_node_id,
        ));
        let first = record_prepared_template(0xB1, 1, &recorder).unwrap();
        let RecordedNode::Kernel(ref k10) = first.nodes[0] else {
            panic!("expected kernel");
        };
        assert_eq!(k10.arguments.len(), 48);

        // Mid-recording of 0xB2 (inside `cuGraphGetNodes`, after `record_graph` starts),
        // unload module 0x5001 and reuse the exact same CUfunction handle 0x1001 for a
        // replacement 1-parameter 4-byte kernel whose `params` array has a null slot at index 1.
        // Passing the stale 3-parameter cached layout to `argument_data` would hit null/OOB.
        let hook_recorder = Arc::clone(&recorder);
        stub_driver::STATE.with(|cell| {
            cell.borrow_mut().on_get_nodes = Some(Box::new(move |state| {
                hook_recorder.test_unload_module_enter(0x5001, 0x1000);
                hook_recorder.test_unload_module_exit(0x5001, 0x1000);
                state.modules_by_func.insert(0x1001, 0x5009);
                state.layouts_by_func.insert(0x1001, vec![(0, 4)]);
                state.kernels_by_node.insert(
                    20,
                    stub_driver::StubKernel::new(
                        0x1001,
                        0x5009,
                        vec![0xDEAD_BEEFu32.to_le_bytes().to_vec()],
                    ),
                );
            }));
        });

        let second = record_prepared_template(0xB2, 1, &recorder).unwrap();
        let RecordedNode::Kernel(ref k20) = second.nodes[0] else {
            panic!("expected kernel");
        };
        assert_eq!(k20.arguments, 0xDEAD_BEEFu32.to_le_bytes());
        assert_eq!(second.layouts[&0x1001], vec![(0, 4)]);

        // If the kernel's own module unloads repeatedly between `kernel_params` and
        // `finish_missed_function_layout`, recording fails cleanly without calling `argument_data`
        // on mismatched parameters.
        let fail_recorder = Arc::clone(&recorder);
        stub_driver::STATE.with(|cell| {
            let mut state = cell.borrow_mut();
            state.on_get_nodes = None;
            state.nodes_by_graph.insert(0xB3, vec![30]);
            state.modules_by_func.insert(0x2002, 0x6001);
            state.layouts_by_func.insert(0x2002, vec![(0, 16), (16, 16)]);
            // Only 1 parameter pointer is populated (index 1 is null), so calling `argument_data`
            // with the 2-parameter layout would return `"null argument"` instead of `"unloaded"`.
            state.kernels_by_node.insert(
                30,
                stub_driver::StubKernel::new(0x2002, 0x6001, vec![vec![0x55; 16]]),
            );
            state.on_func_get_module = Some(Box::new(move |_, func| {
                if func == 0x2002 {
                    fail_recorder.test_unload_module_enter(0x6001, 0x1000);
                }
            }));
        });
        let err = record_prepared_template(0xB3, 1, &recorder).unwrap_err();
        assert!(
            err.to_string()
                .contains("captured function's module was unloaded during export"),
            "unexpected error: {err}"
        );

        // Post-`kernel_params` cache-miss ABA swap: `kernel_params` reads a 1-parameter
        // `params` array for module 0x7001 at `CUfunction` 0x3003 (cold miss), and before
        // `cuFuncGetModule` / `finish_missed_function_layout` run, module 0x7001 unloads and
        // fresh module 0x7002 reuses `CUfunction` 0x3003 with a 3-parameter layout.
        // Passing 0x7002's 3-parameter layout to 0x7001's 1-parameter `params` would read
        // the null sentinel at index 1; `finish_missed_function_layout` must reject the
        // stale `pre_epoch` and retry `kernel_params` cleanly.
        let aba_recorder = Arc::clone(&recorder);
        let mut swapped_once = false;
        let calls_before_aba = stub_driver::STATE.with(|c| c.borrow().param_info_calls);
        stub_driver::STATE.with(|cell| {
            let mut state = cell.borrow_mut();
            state.on_func_get_module = None;
            state.nodes_by_graph.insert(0xB4, vec![40]);
            state.modules_by_func.insert(0x3003, 0x7001);
            state.layouts_by_func.insert(0x3003, vec![(0, 8)]);
            state.kernels_by_node.insert(
                40,
                stub_driver::StubKernel::new(
                    0x3003,
                    0x7001,
                    vec![0x1111_2222_3333_4444u64.to_le_bytes().to_vec()],
                ),
            );
            state.on_func_get_module = Some(Box::new(move |state, func| {
                if func == 0x3003 && !swapped_once {
                    swapped_once = true;
                    aba_recorder.test_unload_module_enter(0x7001, 0x1000);
                    aba_recorder.test_unload_module_exit(0x7001, 0x1000);
                    aba_recorder.test_register_standalone_module(0x7002, 0x1000);
                    state.modules_by_func.insert(0x3003, 0x7002);
                    state
                        .layouts_by_func
                        .insert(0x3003, vec![(0, 8), (8, 8), (16, 8)]);
                    if let Some(previous) = state.kernels_by_node.insert(
                        40,
                        stub_driver::StubKernel::new(
                            0x3003,
                            0x7002,
                            vec![
                                10u64.to_le_bytes().to_vec(),
                                20u64.to_le_bytes().to_vec(),
                                30u64.to_le_bytes().to_vec(),
                            ],
                        ),
                    ) {
                        state.retired_kernels.push(previous);
                    }
                }
            }));
        });
        recorder.test_register_standalone_module(0x7001, 0x1000);
        let recovered = record_prepared_template(0xB4, 1, &recorder).unwrap();
        let RecordedNode::Kernel(ref k40) = recovered.nodes[0] else {
            panic!("expected kernel");
        };
        let mut expected_k40 = Vec::new();
        expected_k40.extend_from_slice(&10u64.to_le_bytes());
        expected_k40.extend_from_slice(&20u64.to_le_bytes());
        expected_k40.extend_from_slice(&30u64.to_le_bytes());
        assert_eq!(k40.arguments, expected_k40);
        assert_eq!(recovered.layouts[&0x3003], vec![(0, 8), (8, 8), (16, 8)]);
        // 4 calls on the rejected first attempt + 4 calls on the clean retry = 8 calls.
        assert_eq!(
            stub_driver::STATE.with(|c| c.borrow().param_info_calls) - calls_before_aba,
            8
        );

        stub_driver::STATE.with(|c| *c.borrow_mut() = Default::default());
    }

    fn recorded_kernel_graph() -> (RecordedGraph, Vec<Kernel>, Vec<Vec<(usize, usize)>>) {
        let mut bytes = [0u8; 16];
        bytes[..8].copy_from_slice(&0x1010u64.to_ne_bytes());
        bytes[8..12].copy_from_slice(&17u32.to_ne_bytes());
        let mut pointers = [
            bytes.as_mut_ptr().cast(),
            unsafe { bytes.as_mut_ptr().add(8) }.cast(),
        ];
        let params = KernelParams {
            params: pointers.as_mut_ptr(),
            ..Default::default()
        };
        let layout = vec![(0, 8), (8, 4)];
        let arguments = unsafe { argument_data(&params, &layout) }
            .unwrap()
            .into_iter()
            .flatten()
            .collect();
        bytes.fill(0xff);
        let graph = RecordedGraph {
            context: 0x10,
            flags: 9,
            layouts: BTreeMap::from([(0x1234, layout.clone())]),
            nodes: vec![
                RecordedNode::Kernel(RecordedKernel {
                    function: 0x1234,
                    grid: [3, 2, 1],
                    block: [32, 1, 1],
                    shared: 4096,
                    arguments,
                    attributes: vec![
                        (1, [0x1010, 8, 0, 0, 0, 0, 0, 0]),
                        (2, [1, 0, 0, 0, 0, 0, 0, 0]),
                    ],
                    attribute_11: true,
                }),
                RecordedNode::Copy {
                    source: 0x1010,
                    destination: 0x1040,
                    nbytes: 16,
                },
                RecordedNode::Memset {
                    destination: 0x1080,
                    pitch: 16,
                    value: 3,
                    element_size: 4,
                    width: 4,
                    height: 2,
                },
                RecordedNode::EventWait(0x5555),
                RecordedNode::Empty,
            ],
            edges: vec![wire::Edge {
                source: 0,
                destination: 1,
                data: vec![1, 2, 3, 4, 5, 6, 7, 8],
            }],
        };
        let kernels = vec![Kernel {
            function: 0x1234,
            module: "module".into(),
            arguments: vec![
                Argument {
                    size: 8,
                    relocations: vec![Relocation {
                        offset: 0,
                        target: super::super::Reference {
                            allocation: "buffer".into(),
                            offset: 16,
                        },
                        kind: "pointer".into(),
                    }],
                    numeric: vec![],
                },
                Argument {
                    size: 4,
                    relocations: vec![],
                    numeric: vec![(0, 4)],
                },
            ],
        }];
        (graph, kernels, vec![layout])
    }

    #[test]
    fn retained_graph_encodes_owned_arguments_attributes_endpoints_and_edges() {
        let (graph, kernels, layouts) = recorded_kernel_graph();
        let allocations = vec![allocation("buffer", 0x1000, 0x100)];
        let (nodes, edges, flags) = capture_graph(
            &metadata_cuda(),
            "serving",
            &graph,
            &allocations,
            &kernels,
            &layouts,
            &HashMap::from([(0x1234, 0)]),
            &BTreeMap::from([("ready".into(), 0x5555)]),
        )
        .unwrap();
        assert_eq!(flags, 9);
        assert_eq!(edges, graph.edges);
        let Some(wire::node::Operation::Kernel(kernel)) = &nodes[0].operation else {
            panic!()
        };
        assert_eq!(kernel.grid, [3, 2, 1]);
        assert_eq!(kernel.block, [32, 1, 1]);
        assert_eq!(kernel.shared, 4096);
        assert_eq!(kernel.arguments[0].data, 0x1010u64.to_ne_bytes());
        assert_eq!(kernel.arguments[1].data, 17u32.to_ne_bytes());
        assert_eq!(
            kernel.arguments[0].relocations[0]
                .target
                .as_ref()
                .unwrap()
                .offset,
            16
        );
        assert_eq!(
            kernel.attributes.iter().map(|a| a.id).collect::<Vec<_>>(),
            [1, 2, 4, 5, 8, 9, 10, 11]
        );
        assert_eq!(
            kernel.attributes[0].value.as_ref().unwrap().relocations[0]
                .target
                .as_ref()
                .unwrap()
                .offset,
            16
        );
        assert!(
            kernel.attributes[2]
                .value
                .as_ref()
                .unwrap()
                .data
                .iter()
                .all(|&v| v == 0)
        );
        let Some(wire::node::Operation::Copy(copy)) = &nodes[1].operation else {
            panic!()
        };
        assert_eq!(copy.source.as_ref().unwrap().offset, 16);
        assert_eq!(copy.destination.as_ref().unwrap().offset, 64);
        assert_eq!(copy.nbytes, 16);
        let Some(wire::node::Operation::Memset(memset)) = &nodes[2].operation else {
            panic!()
        };
        assert_eq!(memset.destination.as_ref().unwrap().offset, 128);
        assert_eq!(
            (memset.width, memset.height, memset.pitch, memset.value),
            (4, 2, 16, 3)
        );
        let Some(wire::node::Operation::EventWait(event)) = &nodes[3].operation else {
            panic!()
        };
        assert_eq!(event.event, "ready");
    }

    #[test]
    fn retained_graph_preserves_layout_binding_and_event_validation() {
        let (mut graph, kernels, layouts) = recorded_kernel_graph();
        let allocations = vec![allocation("buffer", 0x1000, 0x100)];
        let indices = HashMap::from([(0x1234, 0)]);
        let events = BTreeMap::from([("ready".into(), 0x5555)]);
        let encode = |graph: &RecordedGraph,
                      layouts: &[Vec<(usize, usize)>],
                      events: &BTreeMap<String, usize>| {
            capture_graph(
                &metadata_cuda(),
                "serving",
                graph,
                &allocations,
                &kernels,
                layouts,
                &indices,
                events,
            )
        };
        assert!(
            encode(&graph, &[vec![(0, 4), (8, 8)]], &events)
                .unwrap_err()
                .to_string()
                .contains("layout")
        );
        assert!(
            encode(&graph, &layouts, &BTreeMap::new())
                .unwrap_err()
                .to_string()
                .contains("readiness event")
        );
        let RecordedNode::Kernel(kernel) = &mut graph.nodes[0] else {
            panic!()
        };
        kernel.arguments[0] ^= 1;
        assert!(
            encode(&graph, &layouts, &events)
                .unwrap_err()
                .to_string()
                .contains("pointer binding")
        );
        let RecordedNode::Kernel(kernel) = &mut graph.nodes[0] else {
            panic!()
        };
        kernel.arguments[0] ^= 1;
        kernel.arguments.pop();
        assert!(
            encode(&graph, &layouts, &events)
                .unwrap_err()
                .to_string()
                .contains("truncated")
        );
    }

    #[test]
    fn retained_graph_restores_only_supported_zero_attributes() {
        let (mut graph, kernels, layouts) = recorded_kernel_graph();
        let RecordedNode::Kernel(kernel) = &mut graph.nodes[0] else {
            panic!()
        };
        kernel.attribute_11 = false;
        kernel.attributes.push((14, [2, 0, 0, 0, 0, 0, 0, 0]));
        let encoded = encode_kernel(
            &metadata_cuda(),
            kernel,
            &[allocation("buffer", 0x1000, 0x100)],
            &kernels,
            &layouts,
            &HashMap::from([(0x1234, 0)]),
        )
        .unwrap();
        assert_eq!(
            encoded.attributes.iter().map(|a| a.id).collect::<Vec<_>>(),
            [1, 2, 4, 5, 8, 9, 10, 14]
        );
    }
    #[test]
    fn packed_arguments_honor_abi_offsets_and_parameterless_launches() {
        let mut bytes = [0u8; 24];
        bytes[0..4].copy_from_slice(&17u32.to_le_bytes());
        bytes[8..16].copy_from_slice(&0x1020304050607080u64.to_le_bytes());
        bytes[16] = 9;
        let mut size = bytes.len();
        let mut options = [
            1usize as Handle,
            bytes.as_mut_ptr().cast(),
            2usize as Handle,
            (&mut size as *mut usize).cast(),
            std::ptr::null_mut(),
        ];
        let params = KernelParams {
            extra: options.as_mut_ptr(),
            ..Default::default()
        };
        let data = unsafe { argument_data(&params, &[(0, 4), (8, 8), (16, 1)]) }.unwrap();
        assert_eq!(
            data,
            vec![
                17u32.to_le_bytes().to_vec(),
                0x1020304050607080u64.to_le_bytes().to_vec(),
                vec![9]
            ]
        );
        assert!(
            unsafe { argument_data(&KernelParams::default(), &[]) }
                .unwrap()
                .is_empty()
        );
        assert!(unsafe { argument_data(&KernelParams::default(), &[(0, 4)]) }.is_err());
    }
    #[test]
    fn argument_options_reject_duplicate_unknown_missing_and_out_of_bounds_fields() {
        let mut bytes = [1u8; 16];
        let mut size = bytes.len();
        let mut duplicate = [
            1usize as Handle,
            bytes.as_mut_ptr().cast(),
            1usize as Handle,
            bytes.as_mut_ptr().cast(),
            std::ptr::null_mut(),
        ];
        let mut params = KernelParams {
            extra: duplicate.as_mut_ptr(),
            ..Default::default()
        };
        assert!(unsafe { argument_data(&params, &[]) }.is_err());
        let mut unknown = [3usize as Handle, std::ptr::null_mut(), std::ptr::null_mut()];
        params.extra = unknown.as_mut_ptr();
        assert!(unsafe { argument_data(&params, &[]) }.is_err());
        let mut no_size = [
            1usize as Handle,
            bytes.as_mut_ptr().cast(),
            std::ptr::null_mut(),
        ];
        params.extra = no_size.as_mut_ptr();
        assert!(unsafe { argument_data(&params, &[]) }.is_err());
        let mut good = [
            1usize as Handle,
            bytes.as_mut_ptr().cast(),
            2usize as Handle,
            (&mut size as *mut usize).cast(),
            std::ptr::null_mut(),
        ];
        params.extra = good.as_mut_ptr();
        assert!(unsafe { argument_data(&params, &[(12, 8)]) }.is_err());
        let mut pointers = [bytes.as_mut_ptr().cast()];
        params.params = pointers.as_mut_ptr();
        assert!(unsafe { argument_data(&params, &[(0, 4)]) }.is_err());
        params.extra = std::ptr::null_mut();
        let mut null_pointers = [std::ptr::null_mut()];
        params.params = null_pointers.as_mut_ptr();
        assert!(unsafe { argument_data(&params, &[(0, 4)]) }.is_err());
    }
    #[test]
    fn external_pages_preserve_only_live_byte_spans() {
        let spans = external_allocations(
            vec![
                (0x1500, 0x100),
                (0x1a00, 0x200),
                (0x2100, 0x80),
                (0x5100, 0x80),
            ],
            0x1000,
        )
        .unwrap();
        assert_eq!(spans.len(), 2);
        assert_eq!((spans[0].address, spans[0].nbytes), (0x1000, 0x2000));
        assert_eq!(
            spans[0].snapshot_spans,
            Some(vec![(0x500, 0x100), (0xa00, 0x200), (0x1100, 0x80)])
        );
        assert_eq!(spans[1].snapshot_spans, Some(vec![(0x100, 0x80)]));
    }
    #[test]
    fn trim_excludes_only_wholly_inactive_granules() {
        let a = allocation("arena", 0x1000, 0x1000);
        let pieces = live_pieces(&a, &[(0x1080, 0x1380), (0x1600, 0x1a00), (0x1f00, 0x2000)]);
        assert_eq!(
            pieces
                .iter()
                .map(|a| (a.name.as_str(), a.address, a.nbytes))
                .collect::<Vec<_>>(),
            vec![
                ("arena.0", 0x1000, 0x100),
                ("arena.1", 0x1300, 0x300),
                ("arena.2", 0x1a00, 0x500)
            ]
        );
        assert_eq!(live_pieces(&a, &[(0x1000, 0x2000)])[0].nbytes, a.nbytes);
    }
    #[test]
    fn zero_mask_preserves_neighboring_bytes_and_preexisting_holes() {
        let mut a = allocation("arena", 0x1000, 0x1000);
        a.snapshot_spans = Some(vec![(0, 0x300), (0x500, 0x500)]);
        without_zero_ranges(&mut a, &[(0x1100, 0x1200), (0x1600, 0x1800)]);
        assert_eq!(
            a.snapshot_spans,
            Some(vec![
                (0, 0x100),
                (0x200, 0x100),
                (0x500, 0x100),
                (0x800, 0x200)
            ])
        );
        without_zero_ranges(&mut a, &[(0x1000, 0x2000)]);
        assert_eq!(a.initialize, "zero");
        assert_eq!(a.snapshot_spans, None);
    }
    #[test]
    fn allocation_validation_rejects_shared_backing_and_invalid_peer_contracts() {
        assert!(
            validate_allocations(&[
                allocation("a", 0x1000, 0x1000),
                allocation("b", 0x1800, 0x100)
            ])
            .is_err()
        );
        assert!(
            validate_allocations(&[
                allocation("a", 0x1000, 0x100),
                allocation("a", 0x2000, 0x100)
            ])
            .is_err()
        );
        let mut peer = allocation("peer", 0x3000, 0x1000);
        peer.memory = "peer".into();
        assert!(validate_allocations(&[peer.clone()]).is_err());
        peer.initialize = "zero".into();
        validate_allocations(&[peer.clone()]).unwrap();
        peer.preserve_address = false;
        assert!(validate_allocations(&[peer]).is_err());
    }
    #[test]
    fn references_cover_exact_spans_and_relocations_do_not_overlap() {
        let allocations = [
            allocation("a", 0x1000, 0x100),
            allocation("b", 0x2000, 0x100),
        ];
        assert_eq!(reference(&allocations, 0x1080, 0x80).unwrap().offset, 0x80);
        assert!(reference(&allocations, 0x1080, 0x81).is_err());
        let pointer = Relocation {
            offset: 0,
            target: super::super::Reference {
                allocation: "b".into(),
                offset: 1,
            },
            kind: "pointer".into(),
        };
        check_relocations(&allocations, 8, &[pointer.clone()]).unwrap();
        assert!(check_relocations(&allocations, 7, &[pointer.clone()]).is_err());
        let mut overlap = pointer.clone();
        overlap.offset = 4;
        assert!(check_relocations(&allocations, 16, &[pointer.clone(), overlap]).is_err());
        let mut outside = pointer;
        outside.target.offset = 0x100;
        assert!(check_relocations(&allocations, 8, &[outside]).is_err());
    }
    #[test]
    fn disposable_storage_requires_nonnull_nonempty_ranges() {
        assert!(storage_ranges(&[(0, 1)]).is_err());
        assert!(storage_ranges(&[(0x1000, 0)]).is_err());
        assert!(storage_ranges(&[(u64::MAX, 1)]).is_err());
        assert_eq!(
            storage_ranges(&[(0x1200, 0x100), (0x1000, 0x200)]).unwrap(),
            vec![(0x1000, 0x1300)]
        );
    }

    #[test]
    fn graph_records_round_trip_native_protobuf_and_enforce_record_bound() {
        let node = wire::Node {
            operation: Some(wire::node::Operation::Copy(wire::Copy {
                source: Some(wire::Reference {
                    allocation: "a".into(),
                    offset: 0,
                }),
                destination: Some(wire::Reference {
                    allocation: "b".into(),
                    offset: 8,
                }),
                nbytes: 128,
            })),
        };
        let mut bytes = Vec::new();
        write_record(&mut bytes, &node).unwrap();
        let nbytes = u32::from_le_bytes(bytes[..4].try_into().unwrap()) as usize;
        assert_eq!(nbytes, bytes.len() - 4);
        let decoded = wire::Node::decode(&bytes[4..]).unwrap();
        assert_eq!(decoded, node);
        assert!(
            write_record(
                &mut Vec::new(),
                &wire::Blob {
                    data: vec![0; 1 << 20],
                    relocations: vec![]
                }
            )
            .is_err()
        );
    }

    #[test]
    fn capture_group_into_cache_reads_source_once_for_miss_hit_and_no_weights() -> ExportResult<()> {
        let temp = tempfile::tempdir()?;
        let root = helios_core::core::cache::Root::open(temp.path())?;
        let block = weight_payload::ELIDE_BLOCK as usize;
        // Three blocks: non-zero, all-zero (elided), non-zero.
        let mut backing = vec![0u8; 3 * block];
        backing[0] = 0x42;
        backing[2 * block + 13] = 0x7f;
        let spans = vec![weight_payload::PayloadSpan {
            allocation: "device-0".into(),
            destination_offset: 0x1000,
            payload_offset: 0,
            nbytes: backing.len() as u64,
        }];
        let mut expected_payload = Vec::with_capacity(2 * block);
        expected_payload.extend_from_slice(&backing[..block]);
        expected_payload.extend_from_slice(&backing[2 * block..]);
        let expected_id = helios_core::core::PayloadId::of(&expected_payload);

        fn read_from<'a>(
            source: &'a [u8],
            reads: &'a std::cell::Cell<usize>,
        ) -> impl FnMut(&str, u64, &mut [u8]) -> ExportResult<()> + 'a {
            move |_allocation, destination, out| {
                reads.set(reads.get() + 1);
                let offset = (destination - 0x1000) as usize;
                out.copy_from_slice(&source[offset..offset + out.len()]);
                Ok(())
            }
        }

        // 1. Cold miss: reads each of the 3 blocks exactly once (3 reads, not 6).
        let miss_reads = std::cell::Cell::new(0usize);
        let mut reader = read_from(&backing, &miss_reads);
        let (captured, mapped, length) = capture_group_into_cache(
            &root,
            false,
            false,
            true,
            "layer-000",
            &spans,
            &mut reader,
        )?
        .expect("non-empty weight group must publish");
        let CapturedGroupPayload::Local(object) = captured else {
            panic!("cold miss must produce a local cached object");
        };
        assert_eq!(miss_reads.get(), 3, "cold miss must read source in one pass");
        assert_eq!(object.id(), expected_id);
        assert_eq!(length, (2 * block) as u64);
        assert_eq!(mapped.len(), 2);
        assert_eq!(mapped[0].destination_offset, 0x1000);
        assert_eq!(mapped[0].source_offset, 0);
        assert_eq!(mapped[1].destination_offset, 0x1000 + (2 * block) as u64);
        assert_eq!(mapped[1].source_offset, block as u64);

        // 2. Warm hit: reads each block once and returns the verified cached object.
        let hit_reads = std::cell::Cell::new(0usize);
        let mut reader = read_from(&backing, &hit_reads);
        let (captured, hit_mapped, hit_length) = capture_group_into_cache(
            &root,
            false,
            false,
            true,
            "layer-000",
            &spans,
            &mut reader,
        )?
        .expect("warm hit must return cached object");
        let CapturedGroupPayload::Local(hit_object) = captured else {
            panic!("warm hit must produce a local cached object");
        };
        assert_eq!(hit_reads.get(), 3, "warm hit must read source in one pass");
        assert_eq!(hit_object.id(), expected_id);
        assert_eq!(hit_length, length);
        assert_eq!(hit_mapped.len(), 2);

        // 3. `--no-weights` hit: reads once and verifies on disk without staging writes.
        let locks_before = fs::read_dir(root.path().join("locks/staging"))?.count();
        let no_weights_reads = std::cell::Cell::new(0usize);
        let mut reader = read_from(&backing, &no_weights_reads);
        let (captured, nw_mapped, nw_length) = capture_group_into_cache(
            &root,
            true,
            false,
            true,
            "layer-000",
            &spans,
            &mut reader,
        )?
        .expect("no-weights hit must return verified cached object");
        let CapturedGroupPayload::Local(nw_object) = captured else {
            panic!("local no-weights hit must produce a local cached object");
        };
        assert_eq!(
            no_weights_reads.get(),
            3,
            "no-weights hit must read source in one pass"
        );
        assert_eq!(nw_object.id(), expected_id);
        assert_eq!(nw_length, length);
        assert_eq!(nw_mapped.len(), 2);
        assert_eq!(
            fs::read_dir(root.path().join("locks/staging"))?.count(),
            locks_before,
            "no-weights hit must not create a staging transaction"
        );
        assert_eq!(
            fs::read_dir(root.path().join("staging/wrapped"))?.count(),
            0,
            "no-weights hit must leave staging/wrapped empty"
        );

        // 4. `--no-weights` miss for weights fails after a single scan pass.
        let mut missing_backing = backing.clone();
        missing_backing[0] = 0x99;
        let missing_reads = std::cell::Cell::new(0usize);
        let mut reader = read_from(&missing_backing, &missing_reads);
        let err = match capture_group_into_cache(
            &root,
            true,
            false,
            true,
            "layer-000",
            &spans,
            &mut reader,
        ) {
            Err(error) => error,
            Ok(_) => panic!("expected missing cached payload error"),
        };
        assert_eq!(missing_reads.get(), 3);
        assert!(
            err.to_string()
                .contains("no-weights export is missing cached payload"),
            "unexpected error: {err}"
        );

        // 4b. Remote peer `--no-weights` hashes in one pass on a completely cold/empty local cache
        // without requiring a local blob or writing anything to staging.
        let cold_peer_temp = tempfile::tempdir()?;
        let cold_peer_root = helios_core::core::cache::Root::open(cold_peer_temp.path())?;
        let remote_reads = std::cell::Cell::new(0usize);
        let mut reader = read_from(&missing_backing, &remote_reads);
        let (remote_captured, remote_mapped, remote_length) = capture_group_into_cache(
            &cold_peer_root,
            true,
            true,
            true,
            "layer-000",
            &spans,
            &mut reader,
        )?
        .expect("remote no-weights peer must return hashed identity");
        let CapturedGroupPayload::Remote(remote_id) = remote_captured else {
            panic!("remote no-weights peer must defer cache lookup to coordinator");
        };
        assert_eq!(remote_reads.get(), 3);
        assert_eq!(remote_length, length);
        assert_eq!(remote_mapped.len(), 2);
        assert_ne!(remote_id, expected_id);
        assert!(cold_peer_root.payload(remote_id)?.is_none());
        let blob_files = fs::read_dir(cold_peer_root.path().join("blobs"))?
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().ends_with(".safetensors"))
            .count();
        assert_eq!(blob_files, 0);

        // 5. `--no-weights` for initial-state (`is_weight == false`) publishes in one pass.
        let state_reads = std::cell::Cell::new(0usize);
        let mut reader = read_from(&missing_backing, &state_reads);
        let (state_captured, _, _) = capture_group_into_cache(
            &root,
            true,
            false,
            false,
            "initial-state",
            &spans,
            &mut reader,
        )?
        .expect("state group under no-weights must publish");
        let CapturedGroupPayload::Local(state_object) = state_captured else {
            panic!("initial-state must publish a local object");
        };
        assert_eq!(state_reads.get(), 3);
        assert_ne!(state_object.id(), expected_id);
        Ok(())
    }

    #[test]
    fn cache_scan_skips_numeric_ranges_in_pass_one_without_dropping_data_spans() -> ExportResult<()>
    {
        let allocation: Allocation = serde_json::from_value(serde_json::json!({
            "name": "weights",
            "address": 0x10_0000u64,
            "nbytes": 0x4000u64,
            "memory": "device",
            "initialize": "snapshot",
            "preserve_address": true
        }))?;
        let mut request: CaptureRequest = serde_json::from_value(serde_json::json!({
            "path": "/tmp/out.flare",
            "context": 0,
            "graphs": [],
            "allocations": [],
            "numeric": [[0x10_1000u64, 0x10_3000u64], [0x10_2800u64, 0x10_3800u64]],
            "execution": null,
            "server": null,
            "rebuild_weights": null,
            "weight_payload": {"views": []},
            "core_data": null,
            "options": {"cache": "/tmp/cache"}
        }))?;
        let (cache_scan, skip_numeric) = pass_one_skip_numeric(&request, &[allocation.clone()])?;
        assert!(cache_scan);
        assert_eq!(skip_numeric, vec![(0x10_1000, 0x10_3800)]);

        let (read, reused) = allocation_scan_ranges(&allocation, &skip_numeric);
        assert_eq!(read, vec![(0x0, 0x1000), (0x3800, 0x800)]);
        assert_eq!(reused, vec![(0x1000, 0x2800)]);

        // Without a cache, Pass 1 must scan the full allocation (no reuse_weights).
        request.options.cache = None;
        let (cache_scan, skip_numeric) = pass_one_skip_numeric(&request, &[allocation.clone()])?;
        assert!(!cache_scan);
        assert!(skip_numeric.is_empty());
        let (read, reused) = allocation_scan_ranges(&allocation, &skip_numeric);
        assert_eq!(read, vec![(0, 0x4000)]);
        assert!(reused.is_empty());
        Ok(())
    }

    #[test]
    fn validate_external_extents_enforces_container_alignment_and_nonempty_directory()
    -> ExportResult<()> {
        let dir = tempfile::tempdir()?;
        let seg_path = dir.path().join("seg0.bin");
        let dir_path = dir.path().join("dir.bin");
        let empty_dir_path = dir.path().join("empty.bin");
        std::fs::write(&seg_path, vec![0xAAu8; 8192])?;
        let mut entry = Vec::with_capacity(24);
        entry.extend_from_slice(&0u32.to_le_bytes());
        entry.extend_from_slice(&0u32.to_le_bytes());
        entry.extend_from_slice(&0u64.to_le_bytes());
        entry.extend_from_slice(&4096u64.to_le_bytes());
        std::fs::write(&dir_path, &entry)?;
        std::fs::write(&empty_dir_path, b"")?;

        let make_exec = |alignment: u32| wire::Execution {
            async_transfers: vec![wire::AsyncTransfer {
                name: "experts".into(),
                alignment,
                ..Default::default()
            }],
            ..Default::default()
        };
        let input = vec![crate::export::ExternalExtentInput {
            channel: "experts".into(),
            directory: dir_path.clone(),
            segments: vec![seg_path.clone()],
        }];

        // 4 KiB matches core container alignment and passes validation.
        validate_external_extents(&make_exec(4096), &input)?;

        // Any alignment above container::ALIGNMENT (4 KiB) would pass at base=0 yet fail at load.
        let err = validate_external_extents(&make_exec(8192), &input)
            .unwrap_err()
            .to_string();
        assert!(err.contains("exceeds core container alignment 4096"), "{err}");

        // Invalid alignments below MIN_ALIGNMENT (including 0) fail cleanly without panicking.
        for bad in [0, 512, 6144] {
            assert!(
                validate_external_extents(&make_exec(bad), &input).is_err(),
                "alignment {bad} must be rejected"
            );
        }

        // Empty directory cannot be wrapped as a non-empty safetensors payload.
        let empty_input = vec![crate::export::ExternalExtentInput {
            channel: "experts".into(),
            directory: empty_dir_path,
            segments: vec![seg_path],
        }];
        let err = validate_external_extents(&make_exec(4096), &empty_input)
            .unwrap_err()
            .to_string();
        assert!(err.contains("is empty"), "{err}");
        Ok(())
    }

    #[test]
    fn graph_sm_requirements_extracts_cluster_dimension_and_preserves_unspecified_zero() -> ExportResult<()>
    {
        let mut cluster_bytes = vec![0u8; 64];
        cluster_bytes[0..4].copy_from_slice(&4u32.to_ne_bytes());
        cluster_bytes[4..8].copy_from_slice(&2u32.to_ne_bytes());
        cluster_bytes[8..12].copy_from_slice(&1u32.to_ne_bytes());

        let nodes = vec![
            wire::Node {
                operation: Some(wire::node::Operation::Kernel(wire::Kernel {
                    function: 0,
                    grid: vec![8, 1, 1],
                    block: vec![128, 1, 1],
                    shared: 0,
                    arguments: vec![],
                    attributes: vec![],
                })),
            },
            wire::Node {
                operation: Some(wire::node::Operation::Kernel(wire::Kernel {
                    function: 1,
                    grid: vec![8, 16, 1],
                    block: vec![128, 1, 1],
                    shared: 0,
                    arguments: vec![],
                    attributes: vec![wire::Attribute {
                        id: helios_core::runtime_core::CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION,
                        value: Some(wire::Blob {
                            data: cluster_bytes,
                            relocations: vec![],
                        }),
                    }],
                })),
            },
        ];

        assert_eq!(graph_sm_requirements(&nodes, 0)?, (0, 8));
        assert_eq!(graph_sm_requirements(&nodes, 128)?, (128, 8));
        assert_eq!(graph_sm_requirements(&nodes[..1], 0)?, (0, 0));
        assert_eq!(graph_sm_requirements(&[], 0)?, (0, 0));
        Ok(())
    }
}
