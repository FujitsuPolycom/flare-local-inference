/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Preparation-scoped CUPTI recording. Callbacks copy owned data without CUDA calls.

use super::{ExportResult, invalid};
use libloading::Library;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use std::collections::{BTreeMap, HashMap};
use std::ffi::{CStr, c_char, c_void};
use std::hash::{Hash, Hasher};
use std::ops::Deref;
use std::sync::{Arc, Condvar, Mutex, OnceLock, Weak};
use std::thread::ThreadId;

#[repr(C)]
struct Resource {
    context: usize,
    handle: usize,
    descriptor: *const Module,
}
#[repr(C)]
struct Module {
    id: u32,
    size: usize,
    image: *const u8,
}
#[repr(C)]
struct Call {
    site: i32,
    name: *const c_char,
    params: *const usize,
    result: *const i32,
    symbol: *const c_char,
    context: usize,
    context_id: u32,
    correlation: *mut u64,
    correlation_id: u32,
}
#[derive(Clone, Debug)]
struct Image {
    context: usize,
    module_id: u32,
    cubin: Arc<Cubin>,
}
#[derive(Debug, PartialEq, Eq)]
struct Cubin {
    // Weak index entries must not keep unloaded cubin byte allocations alive.
    bytes: Arc<[u8]>,
}
impl Deref for Cubin {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        &self.bytes
    }
}
#[derive(Clone, Debug)]
struct Binding {
    cubin: Arc<Cubin>,
    context: usize,
    image: Option<Arc<Image>>,
    owner: Arc<()>,
}
impl Binding {
    fn new(cubin: Arc<Cubin>, context: usize) -> Self {
        Self::with_owner(cubin, context, Arc::new(()))
    }
    fn with_owner(cubin: Arc<Cubin>, context: usize, owner: Arc<()>) -> Self {
        Self {
            cubin,
            context,
            image: None,
            owner,
        }
    }
    fn materialized(image: &Arc<Image>) -> Self {
        Self {
            image: Some(image.clone()),
            ..Self::new(image.cubin.clone(), image.context)
        }
    }
    fn in_context(mut self, context: usize) -> Self {
        self.context = context;
        if self
            .image
            .as_ref()
            .is_some_and(|image| image.context != context)
        {
            self.image = None;
        }
        self
    }
}
#[derive(Clone, Debug)]
enum ModuleOrigin {
    Standalone { context: usize },
    Library { context: usize, owner: Arc<()> },
}
impl ModuleOrigin {
    fn context(&self) -> usize {
        match *self {
            Self::Standalone { context } | Self::Library { context, .. } => context,
        }
    }
}
#[derive(Clone, Debug)]
pub(crate) struct RecordedAllocation {
    pub address: u64,
    pub nbytes: u64,
    pub memory: String,
    pub context: Option<usize>,
}
#[derive(Clone, Debug)]
struct CachedFunctionLayout {
    module: usize,
    inserted_epoch: u64,
    layout: Vec<(usize, usize)>,
}
#[derive(Default)]
struct State {
    cubins: HashMap<u64, Vec<Weak<Cubin>>>,
    images: BTreeMap<(usize, u32), Arc<Image>>,
    modules: BTreeMap<usize, Binding>,
    libraries: BTreeMap<usize, Binding>,
    library_owners: HashMap<usize, Arc<()>>,
    module_origins: HashMap<usize, ModuleOrigin>,
    functions: BTreeMap<usize, Arc<Image>>,
    kernels: BTreeMap<usize, Arc<Image>>,
    pending: HashMap<ThreadId, Vec<(String, Vec<Arc<Image>>)>>,
    allocations: BTreeMap<u64, RecordedAllocation>,
    graphs: BTreeMap<usize, Arc<super::capture::RecordedGraph>>,
    templates: BTreeMap<usize, Arc<super::capture::RecordedGraph>>,
    template_sequence: usize,
    function_layouts: HashMap<(usize, usize), CachedFunctionLayout>,
    unload_epoch: u64,
    error: Option<String>,
}
struct CallbackState {
    state: Mutex<State>,
    inflight: Mutex<usize>,
    drained: Condvar,
}
impl CallbackState {
    fn new() -> Self {
        Self {
            state: Mutex::new(State::default()),
            inflight: Mutex::new(0),
            drained: Condvar::new(),
        }
    }
}
fn query(name: &str) -> Option<(bool, usize)> {
    match name {
        "cuKernelGetAttribute" => Some((true, 2)),
        "cuFuncGetAttribute"
        | "cuOccupancyMaxPotentialBlockSize"
        | "cuOccupancyMaxPotentialBlockSizeWithFlags" => Some((false, 2)),
        "cuOccupancyMaxActiveBlocksPerMultiprocessor"
        | "cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags"
        | "cuOccupancyAvailableDynamicSMemPerBlock"
        | "cuOccupancyMaxPotentialClusterSize"
        | "cuOccupancyMaxActiveClusters" => Some((false, 1)),
        _ => None,
    }
}
fn materializer(name: &str) -> bool {
    query(name).is_some()
        || matches!(
            name,
            "cuModuleLoad"
                | "cuModuleLoadData"
                | "cuModuleLoadDataEx"
                | "cuModuleLoadFatBinary"
                | "cuModuleGetFunction"
                | "cuLibraryLoadData"
                | "cuLibraryLoadFromFile"
                | "cuLibraryGetModule"
                | "cuLibraryGetKernel"
                | "cuKernelGetFunction"
                | "cuKernelSetAttribute"
                | "cuFuncSetAttribute"
                | "cuFuncLoad"
                | "cuLaunchKernel"
                | "cuLaunchKernel_ptsz"
                | "cuLaunchKernelEx"
                | "cuLaunchKernelEx_ptsz"
                | "cuLaunchCooperativeKernel"
                | "cuLaunchCooperativeKernel_ptsz"
        )
}
impl State {
    fn cubin(&mut self, bytes: &[u8]) -> Arc<Cubin> {
        let mut hash = std::collections::hash_map::DefaultHasher::new();
        bytes.hash(&mut hash);
        let bucket = self.cubins.entry(hash.finish()).or_default();
        let mut matched = None;
        bucket.retain(|weak| {
            let Some(cubin) = weak.upgrade() else {
                return false;
            };
            if matched.is_none() && cubin.bytes.as_ref() == bytes {
                matched = Some(cubin);
            }
            true
        });
        if let Some(cubin) = matched {
            return cubin;
        }
        let cubin = Arc::new(Cubin {
            bytes: Arc::from(bytes),
        });
        bucket.push(Arc::downgrade(&cubin));
        cubin
    }
    fn bump_epoch(&mut self) -> u64 {
        self.unload_epoch = self
            .unload_epoch
            .checked_add(1)
            .expect("unload epoch overflow");
        self.unload_epoch
    }
    fn invalidate_all_layouts(&mut self) {
        let _ = self.bump_epoch();
        self.function_layouts.clear();
    }
    fn invalidate_context_layouts(&mut self, context: usize) {
        let _ = self.bump_epoch();
        self.function_layouts.retain(|&(ctx, _), _| ctx != context);
    }
    fn invalidate_module_layouts(&mut self, module: usize) {
        let _ = self.bump_epoch();
        self.function_layouts.retain(|_, entry| entry.module != module);
    }
    fn invalidate_library_layouts(&mut self, handle: usize) {
        let _ = self.bump_epoch();
        let target_owner = self.library_owners.get(&handle).cloned().or_else(|| {
            self.libraries.get(&handle).map(|library| library.owner.clone())
        });
        let module_origins = &self.module_origins;
        let library_owners = &self.library_owners;
        self.function_layouts
            .retain(|_, entry| match module_origins.get(&entry.module) {
                Some(ModuleOrigin::Standalone { .. }) => true,
                Some(ModuleOrigin::Library { owner, .. }) => {
                    let Some(ref target) = target_owner else {
                        return false;
                    };
                    if Arc::ptr_eq(owner, target) {
                        return false;
                    }
                    library_owners
                        .iter()
                        .any(|(&h, live_owner)| h != handle && Arc::ptr_eq(live_owner, owner))
                }
                None => false,
            });
        if let Some(ref target) = target_owner {
            self.module_origins.retain(|_, origin| {
                !matches!(origin, ModuleOrigin::Library { owner, .. } if Arc::ptr_eq(owner, target))
            });
        }
    }
    fn drop_module(&mut self, context: usize, module_id: u32) {
        let _ = self.bump_epoch();
        let image = self.images.remove(&(context, module_id));
        if let Some(image) = image {
            let modules = &self.modules;
            let images = &self.images;
            self.function_layouts.retain(|&(ctx, _), entry| {
                if ctx != context {
                    return true;
                }
                if let Some(binding) = modules.get(&entry.module) {
                    if let Some(ref other) = binding.image {
                        if !Arc::ptr_eq(other, &image)
                            && images
                                .get(&(other.context, other.module_id))
                                .is_some_and(|live| Arc::ptr_eq(live, other))
                        {
                            return true;
                        }
                    }
                }
                false
            });
            let module_origins = &mut self.module_origins;
            self.modules.retain(|&handle, binding| {
                let matches = binding
                    .image
                    .as_ref()
                    .is_some_and(|i| Arc::ptr_eq(i, &image));
                if matches {
                    module_origins.remove(&handle);
                }
                !matches
            });
            for binding in self.libraries.values_mut() {
                if binding
                    .image
                    .as_ref()
                    .is_some_and(|i| Arc::ptr_eq(i, &image))
                {
                    binding.image = None;
                }
            }
        } else {
            let modules = &self.modules;
            let images = &self.images;
            self.function_layouts.retain(|&(ctx, _), entry| {
                if ctx != context {
                    return true;
                }
                if let Some(binding) = modules.get(&entry.module) {
                    if let Some(ref other) = binding.image {
                        if images
                            .get(&(other.context, other.module_id))
                            .is_some_and(|live| Arc::ptr_eq(live, other))
                        {
                            return true;
                        }
                    }
                }
                false
            });
        }
        self.functions
            .retain(|_, i| i.context != context || i.module_id != module_id);
        self.kernels
            .retain(|_, i| i.context != context || i.module_id != module_id);
    }
    fn live(&self, image: &Arc<Image>) -> bool {
        self.images
            .get(&(image.context, image.module_id))
            .is_some_and(|i| Arc::ptr_eq(i, image))
    }
    fn bind_module(&mut self, handle: usize, image: &Arc<Image>) {
        if self.live(image) {
            let mut binding = Binding::materialized(image);
            if let Some(previous) = self.modules.get(&handle) {
                binding.owner = previous.owner.clone();
            }
            self.modules.insert(handle, binding);
        }
    }
    fn bind_library(&mut self, handle: usize, image: &Arc<Image>) {
        if self.live(image) {
            let owner = self
                .library_owners
                .entry(handle)
                .or_insert_with(|| {
                    self.libraries
                        .get(&handle)
                        .map_or_else(|| Arc::new(()), |previous| previous.owner.clone())
                })
                .clone();
            let mut binding = Binding::materialized(image);
            binding.owner = owner;
            self.libraries.insert(handle, binding);
        }
    }
    fn drop_library(&mut self, handle: usize) {
        let mut owner = self.library_owners.remove(&handle);
        if let Some(library) = self.libraries.remove(&handle) {
            owner.get_or_insert(library.owner);
        }
        if let Some(owner) = owner {
            self.modules
                .retain(|_, binding| !Arc::ptr_eq(&binding.owner, &owner));
            self.module_origins.retain(|_, origin| {
                !matches!(origin, ModuleOrigin::Library { owner: mod_owner, .. } if Arc::ptr_eq(mod_owner, &owner))
            });
        }
    }
    fn bind(&mut self, kernel: bool, handle: usize, image: &Arc<Image>) {
        // Module unload can precede the exit of a materializing driver call.
        if self
            .images
            .get(&(image.context, image.module_id))
            .is_some_and(|i| Arc::ptr_eq(i, image))
        {
            if kernel {
                &mut self.kernels
            } else {
                &mut self.functions
            }
            .insert(handle, image.clone());
        }
    }
    unsafe fn resource(&mut self, callback: u32, data: *const c_void) -> ExportResult<()> {
        let resource = unsafe { &*data.cast::<Resource>() };
        if callback == 2 {
            self.invalidate_context_layouts(resource.context);
            let keys: Vec<_> = self
                .images
                .keys()
                .copied()
                .filter(|key| key.0 == resource.context)
                .collect();
            for (c, m) in keys {
                self.drop_module(c, m);
            }
            self.allocations
                .retain(|_, a| a.context != Some(resource.context));
            self.graphs
                .retain(|_, graph| graph.context != resource.context);
            self.templates
                .retain(|_, graph| graph.context != resource.context);
            self.modules.retain(|_, i| i.context != resource.context);
            self.module_origins
                .retain(|_, origin| origin.context() != resource.context);
            // Libraries can retain the same cubin in another CUDA context.
            for binding in self.libraries.values_mut() {
                if binding
                    .image
                    .as_ref()
                    .is_some_and(|i| i.context == resource.context)
                {
                    binding.image = None;
                }
            }
            return Ok(());
        }
        if !matches!(callback, 6 | 7) {
            return Ok(());
        }
        if resource.descriptor.is_null() {
            return Err(invalid("CUPTI returned a module without its descriptor"));
        }
        let module = unsafe { &*resource.descriptor };
        if callback == 7 {
            self.drop_module(resource.context, module.id);
            return Ok(());
        }
        if module.image.is_null() || module.size == 0 {
            return Err(invalid("CUPTI returned a module without its cubin"));
        }
        let image = Arc::new(Image {
            context: resource.context,
            module_id: module.id,
            cubin: self.cubin(unsafe { std::slice::from_raw_parts(module.image, module.size) }),
        });
        self.images
            .insert((image.context, image.module_id), image.clone());
        if let Some(stack) = self.pending.get_mut(&std::thread::current().id()) {
            if let Some((_, images)) = stack.last_mut() {
                images.push(image);
            }
        }
        Ok(())
    }
    unsafe fn driver(&mut self, call: &Call) -> ExportResult<()> {
        if call.name.is_null() {
            return Err(invalid("CUPTI returned a driver callback without a name"));
        }
        let name = unsafe { CStr::from_ptr(call.name) }.to_str()?;
        let thread = std::thread::current().id();
        let mut images = Vec::new();
        if materializer(name) {
            if call.site == 0 {
                self.pending
                    .entry(thread)
                    .or_default()
                    .push((name.into(), vec![]));
                return Ok(());
            }
            let stack = self
                .pending
                .get_mut(&thread)
                .ok_or_else(|| invalid("unbalanced CUDA driver callbacks"))?;
            let (entered, loaded) = stack
                .pop()
                .ok_or_else(|| invalid("unbalanced CUDA driver callbacks"))?;
            if entered != name {
                return Err(invalid("unbalanced CUDA driver callbacks"));
            }
            images = loaded;
            if stack.is_empty() {
                self.pending.remove(&thread);
            }
        }
        if call.site == 0 && matches!(name, "cuModuleUnload" | "cuLibraryUnload") {
            if call.params.is_null() {
                self.invalidate_all_layouts();
            } else {
                let handle = unsafe { *call.params };
                if name == "cuModuleUnload" {
                    self.invalidate_module_layouts(handle);
                    self.module_origins.remove(&handle);
                } else {
                    self.invalidate_library_layouts(handle);
                }
            }
            return Ok(());
        }
        if call.site != 1 {
            return Ok(());
        }
        if call.params.is_null() || call.result.is_null() {
            return Err(invalid("incomplete CUDA driver callback"));
        }
        let value = |i| unsafe { *call.params.add(i) };
        let output = |i| -> ExportResult<usize> {
            let p = value(i) as *const usize;
            if p.is_null() {
                Err(invalid("null CUDA driver output"))
            } else {
                Ok(unsafe { *p })
            }
        };
        if images.len() == 1 {
            if let Some((kernel, index)) = query(name) {
                self.bind(kernel, value(index), &images[0]);
            }
        }
        if unsafe { *call.result } != 0 {
            return Ok(());
        }
        if images.len() == 1 {
            let image = &images[0];
            if name.starts_with("cuLaunchKernelEx") {
                self.bind(false, value(1), image);
            } else if name.starts_with("cuLaunchKernel")
                || name.starts_with("cuLaunchCooperativeKernel")
                || matches!(name, "cuFuncLoad" | "cuFuncSetAttribute")
            {
                self.bind(false, value(0), image);
            } else if name == "cuKernelSetAttribute" {
                self.bind(true, value(1), image);
            } else if name == "cuKernelGetFunction" {
                self.bind(false, output(0)?, image);
            } else if name == "cuModuleGetFunction" {
                self.bind_module(value(1), image);
            } else if matches!(name, "cuLibraryGetKernel" | "cuLibraryGetModule") {
                self.bind_library(value(1), image);
            }
        }
        match name {
            "cuModuleLoadData"
            | "cuModuleLoadDataEx"
            | "cuModuleLoadFatBinary"
            | "cuLibraryLoadData"
            | "cuModuleLoad"
            | "cuLibraryLoadFromFile" => {
                let handle = output(0)?;
                let is_library = name.starts_with("cuLibrary");
                let all_live = images.iter().all(|image| self.live(image));
                let owner = Arc::new(());
                if is_library {
                    if all_live {
                        self.library_owners.insert(handle, owner.clone());
                    }
                } else if all_live && call.context != 0 {
                    self.module_origins.insert(
                        handle,
                        ModuleOrigin::Standalone {
                            context: call.context,
                        },
                    );
                } else {
                    self.module_origins.remove(&handle);
                }
                let cubin = if matches!(name, "cuModuleLoad" | "cuLibraryLoadFromFile") {
                    let path = unsafe { CStr::from_ptr(value(1) as *const c_char) }.to_str()?;
                    Some(std::fs::read(path)?)
                } else if name == "cuModuleLoadFatBinary" {
                    None
                } else {
                    unsafe { elf_image(value(1) as *const u8) }?
                };
                let cubin = cubin
                    .filter(|i| i.starts_with(b"\x7fELF"))
                    .map(|image| self.cubin(&image))
                    .or_else(|| {
                        if images.len() == 1 {
                            Some(images[0].cubin.clone())
                        } else {
                            None
                        }
                    });
                if let Some(cubin) = cubin {
                    let target = if is_library {
                        &mut self.libraries
                    } else {
                        &mut self.modules
                    };
                    target.insert(handle, Binding::with_owner(cubin, call.context, owner));
                }
            }
            "cuLibraryGetModule" => {
                let mod_handle = output(0)?;
                let lib_handle = value(1);
                if images.iter().all(|image| self.live(image)) {
                    let owner = self.library_owners.get(&lib_handle).cloned().or_else(|| {
                        self.libraries
                            .get(&lib_handle)
                            .map(|library| library.owner.clone())
                    });
                    if let Some(owner) = owner {
                        self.module_origins.insert(
                            mod_handle,
                            ModuleOrigin::Library {
                                context: call.context,
                                owner,
                            },
                        );
                    } else {
                        self.module_origins.remove(&mod_handle);
                    }
                    if let Some(image) = self.libraries.get(&lib_handle).cloned() {
                        self.modules
                            .insert(mod_handle, image.in_context(call.context));
                    }
                }
            }
            "cuGraphExecDestroy" => {
                self.graphs.remove(&value(0));
            }
            "cuModuleUnload" => {
                self.invalidate_module_layouts(value(0));
                self.modules.remove(&value(0));
                self.module_origins.remove(&value(0));
            }
            "cuLibraryUnload" => {
                self.invalidate_library_layouts(value(0));
                self.drop_library(value(0));
            }
            "cuMemAlloc_v2"
            | "cuMemAllocAsync"
            | "cuMemAllocAsync_ptsz"
            | "cuMemAllocFromPoolAsync"
            | "cuMemAllocFromPoolAsync_ptsz" => {
                let address = output(0)? as u64;
                self.allocations.insert(
                    address,
                    RecordedAllocation {
                        address,
                        nbytes: value(1) as u64,
                        memory: "device".into(),
                        context: Some(call.context),
                    },
                );
            }
            "cuMemFree_v2"
            | "cuMemFreeAsync"
            | "cuMemFreeAsync_ptsz"
            | "cuMemUnmap"
            | "cuMemFreeHost"
            | "cuMemHostUnregister" => {
                self.allocations.remove(&(value(0) as u64));
            }
            "cuMemMap" => {
                let address = value(0) as u64;
                self.allocations.insert(
                    address,
                    RecordedAllocation {
                        address,
                        nbytes: value(1) as u64,
                        memory: "device".into(),
                        context: Some(call.context),
                    },
                );
            }
            "cuMemHostAlloc" | "cuMemHostAlloc_v2" | "cuMemAllocHost_v2" => {
                let address = output(0)? as u64;
                self.allocations.insert(
                    address,
                    RecordedAllocation {
                        address,
                        nbytes: value(1) as u64,
                        memory: "mapped_host".into(),
                        context: None,
                    },
                );
            }
            "cuMemHostRegister" | "cuMemHostRegister_v2" => {
                let address = value(0) as u64;
                self.allocations.insert(
                    address,
                    RecordedAllocation {
                        address,
                        nbytes: value(1) as u64,
                        memory: "mapped_host".into(),
                        context: None,
                    },
                );
            }
            _ => {}
        }
        Ok(())
    }
}
unsafe fn elf_image(address: *const u8) -> ExportResult<Option<Vec<u8>>> {
    if address.is_null() {
        return Ok(None);
    }
    // Check the 6-byte ELF64 little-endian magic one byte at a time so a short
    // NUL-terminated PTX string (< 64 bytes) stops before reading past its end.
    const ELF64_LE_MAGIC: [u8; 6] = *b"\x7fELF\x02\x01";
    for (index, expected) in ELF64_LE_MAGIC.iter().enumerate() {
        if unsafe { *address.add(index) } != *expected {
            return Ok(None);
        }
    }
    let header = unsafe { std::slice::from_raw_parts(address, 64) };
    let u16at = |p| u16::from_le_bytes(header[p..p + 2].try_into().unwrap()) as usize;
    let u64at = |p| u64::from_le_bytes(header[p..p + 8].try_into().unwrap()) as usize;
    let offset = u64at(40);
    let count = u16at(60);
    if u16at(58) != 64 || count == 0 || offset < 64 {
        return Err(invalid("unsupported cubin ELF section table"));
    }
    let mut end = offset
        .checked_add(count * 64)
        .ok_or_else(|| invalid("invalid cubin extent"))?
        .max(
            u64at(32)
                .checked_add(u16at(54) * u16at(56))
                .ok_or_else(|| invalid("invalid cubin extent"))?,
        );
    let sections = unsafe { std::slice::from_raw_parts(address.add(offset), count * 64) };
    for s in sections.chunks_exact(64) {
        if u32::from_le_bytes(s[4..8].try_into().unwrap()) != 8 {
            let start = u64::from_le_bytes(s[24..32].try_into().unwrap()) as usize;
            let size = u64::from_le_bytes(s[32..40].try_into().unwrap()) as usize;
            end = end.max(
                start
                    .checked_add(size)
                    .ok_or_else(|| invalid("invalid cubin extent"))?,
            );
        }
    }
    Ok(Some(
        unsafe { std::slice::from_raw_parts(address, end) }.to_vec(),
    ))
}
unsafe extern "C" fn callback(user: *mut c_void, domain: i32, id: u32, data: *const c_void) {
    let owner = unsafe { &*user.cast::<CallbackState>() };
    *owner.inflight.lock().unwrap_or_else(|e| e.into_inner()) += 1;
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut state = owner.state.lock().unwrap_or_else(|e| e.into_inner());
        let result = if data.is_null() {
            Err(invalid("CUPTI returned null callback data"))
        } else if domain == 1 {
            unsafe { state.driver(&*data.cast::<Call>()) }
        } else if domain == 3 {
            unsafe { state.resource(id, data) }
        } else {
            Ok(())
        };
        if let Err(error) = result {
            if state.error.is_none() {
                state.error = Some(error.to_string());
            }
        }
    }));
    if outcome.is_err() {
        owner.state.lock().unwrap_or_else(|e| e.into_inner()).error =
            Some("panic in CUPTI module callback".into());
    }
    let mut inflight = owner.inflight.lock().unwrap_or_else(|e| e.into_inner());
    *inflight -= 1;
    if *inflight == 0 {
        owner.drained.notify_all();
    }
}
type Subscribe = unsafe extern "C" fn(
    *mut usize,
    unsafe extern "C" fn(*mut c_void, i32, u32, *const c_void),
    *mut c_void,
) -> i32;
type Enable = unsafe extern "C" fn(u32, usize, i32, u32) -> i32;
type Unsubscribe = unsafe extern "C" fn(usize) -> i32;
type GetGraphNodeId = unsafe extern "C" fn(usize, *mut u64) -> i32;

pub(crate) struct Recorder {
    library: Option<Library>,
    state: Option<Box<CallbackState>>,
    subscriber: usize,
    graph_node_id: OnceLock<GetGraphNodeId>,
    cuda: OnceLock<super::capture::Cuda>,
}
impl Recorder {
    pub(crate) fn new(path: &str) -> ExportResult<Self> {
        Ok(Self {
            library: Some(unsafe { Library::new(path) }?),
            state: Some(Box::new(CallbackState::new())),
            subscriber: 0,
            graph_node_id: OnceLock::new(),
            cuda: OnceLock::new(),
        })
    }
    fn state(&self) -> &CallbackState {
        self.state.as_deref().unwrap()
    }
    pub(crate) fn is_active(&self) -> bool {
        self.subscriber != 0
    }
    pub(crate) fn cuda(&self) -> ExportResult<&super::capture::Cuda> {
        if let Some(cuda) = self.cuda.get() {
            return Ok(cuda);
        }
        let loaded = super::capture::Cuda::new()?;
        let _ = self.cuda.set(loaded);
        Ok(self.cuda.get().unwrap())
    }
    pub(crate) fn unload_epoch(&self) -> u64 {
        self.state()
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .unload_epoch
    }
    /// Copy kernel arguments under the callback mutex when `(context, function)`
    /// has remained continuously live since `pre_epoch`.
    ///
    /// CUPTI delivers `cuModuleUnload` (`site == 0`), `cuLibraryUnload`
    /// (`site == 0`), `RESOURCE_MODULE_UNLOAD_STARTING`, and
    /// `RESOURCE_CONTEXT_DESTROY_STARTING` synchronously before CUDA frees or
    /// reuses `CUfunction` handles, and every callback acquires `state.lock()`.
    /// Holding that lock across lookup and `copy` prevents a concurrent unload
    /// from invalidating the cached parameter layout while raw launch pointers
    /// are read, without making any CUDA calls inside the lock.
    pub(crate) fn with_cached_function_layout<F, T>(
        &self,
        context: usize,
        function: usize,
        pre_epoch: u64,
        copy: F,
    ) -> Option<ExportResult<(Vec<(usize, usize)>, T)>>
    where
        F: FnOnce(&[(usize, usize)]) -> ExportResult<T>,
    {
        if self.subscriber == 0 {
            return None;
        }
        let state = self.state().state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(error) = &state.error {
            return Some(Err(invalid(format!("module image callback failed: {error}"))));
        }
        let entry = state.function_layouts.get(&(context, function))?;
        if entry.inserted_epoch > pre_epoch {
            return None;
        }
        let layout = entry.layout.clone();
        let copied = match copy(&layout) {
            Ok(value) => value,
            Err(error) => return Some(Err(error)),
        };
        Some(Ok((layout, copied)))
    }
    /// Validate that zero unload events occurred since `pre_epoch`, copy kernel
    /// arguments under `state.lock()`, and cache `layout` for `(context, function)`.
    /// Returns `Ok(None)` if any module, library, or context unload began since
    /// `pre_epoch` (preventing ABA handle-reuse reads on `params` read at `pre_epoch`),
    /// allowing the caller to retry before touching raw argument pointers.
    pub(crate) fn finish_missed_function_layout<F, T>(
        &self,
        context: usize,
        module: usize,
        function: usize,
        pre_epoch: u64,
        layout: Vec<(usize, usize)>,
        copy: F,
    ) -> ExportResult<Option<(Vec<(usize, usize)>, T)>>
    where
        F: FnOnce(&[(usize, usize)]) -> ExportResult<T>,
    {
        let mut state = self.state().state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(error) = &state.error {
            return Err(invalid(format!("module image callback failed: {error}")));
        }
        if state.unload_epoch != pre_epoch {
            return Ok(None);
        }
        let copied = copy(&layout)?;
        if self.subscriber != 0 {
            let inserted_epoch = state.unload_epoch;
            state.function_layouts.insert(
                (context, function),
                CachedFunctionLayout {
                    module,
                    inserted_epoch,
                    layout: layout.clone(),
                },
            );
        }
        Ok(Some((layout, copied)))
    }
    fn check(&self, name: &str, status: i32) -> ExportResult<()> {
        if status == 0 {
            return Ok(());
        }
        let mut message = std::ptr::null();
        type GetString = unsafe extern "C" fn(i32, *mut *const c_char) -> i32;
        let description = unsafe {
            self.library
                .as_ref()
                .and_then(|library| library.get::<GetString>(b"cuptiGetResultString\0").ok())
                .and_then(|f| {
                    if f(status, &mut message) == 0 && !message.is_null() {
                        Some(CStr::from_ptr(message).to_string_lossy().into_owned())
                    } else {
                        None
                    }
                })
        };
        Err(invalid(format!(
            "{name}: CUPTI {status}: {}",
            description.unwrap_or_default()
        )))
    }
    pub(crate) fn start(&mut self) -> ExportResult<()> {
        if self.subscriber != 0 {
            return Err(invalid("module image recorder is already active"));
        }
        self.state()
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .invalidate_all_layouts();
        let library = self
            .library
            .as_ref()
            .ok_or_else(|| invalid("CUPTI library is not loaded"))?;
        let subscribe = unsafe { *library.get::<Subscribe>(b"cuptiSubscribe\0")? };
        let enable = unsafe { *library.get::<Enable>(b"cuptiEnableCallback\0")? };
        let user = self.state.as_deref_mut().unwrap() as *mut CallbackState;
        let status = unsafe { subscribe(&mut self.subscriber, callback, user.cast()) };
        self.check("cuptiSubscribe", status)?;
        let result = (|| {
            for id in [2, 6, 7] {
                self.check("cuptiEnableCallback", unsafe {
                    enable(1, self.subscriber, 3, id)
                })?;
            }
            for id in [
                18, 19, 20, 22, 23, 678, 679, 680, 681, 682, 683, 687, 742, 85, 686, 374, 384, 451,
                452, 543, 675, 676, 307, 442, 477, 478, 481, 652, 653, 243, 245, 38, 39, 271, 294,
                301, 302, 379, 551, 552, 598, 599, 600, 601, 611, 612, 516,
            ] {
                self.check("cuptiEnableCallback", unsafe {
                    enable(1, self.subscriber, 1, id)
                })?;
            }
            Ok(())
        })();
        if result.is_err() {
            let _ = self.stop();
        }
        result
    }
    pub(crate) fn stop(&mut self) -> ExportResult<()> {
        if self.subscriber != 0 {
            let unsubscribe = unsafe {
                *self
                    .library
                    .as_ref()
                    .ok_or_else(|| invalid("CUPTI library is not loaded"))?
                    .get::<Unsubscribe>(b"cuptiUnsubscribe\0")?
            };
            self.check("cuptiUnsubscribe", unsafe { unsubscribe(self.subscriber) })?;
            self.subscriber = 0;
            let state = self.state();
            let mut count = state.inflight.lock().unwrap_or_else(|e| e.into_inner());
            while *count > 0 {
                count = state.drained.wait(count).unwrap_or_else(|e| e.into_inner());
            }
            state
                .state
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .invalidate_all_layouts();
        }
        self.check_error()
    }
    pub(crate) fn check_error(&self) -> ExportResult<()> {
        if let Some(error) = &self
            .state()
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .error
        {
            Err(invalid(format!("module image callback failed: {error}")))
        } else {
            Ok(())
        }
    }
    pub(crate) fn recorded_allocations(&self) -> ExportResult<Vec<RecordedAllocation>> {
        self.check_error()?;
        Ok(self
            .state()
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .allocations
            .values()
            .cloned()
            .collect())
    }
    pub(crate) fn graph_node_id(&self, node: usize) -> ExportResult<u64> {
        self.check_error()?;
        let get = match self.graph_node_id.get() {
            Some(&get) => get,
            None => {
                let library = self
                    .library
                    .as_ref()
                    .ok_or_else(|| invalid("graph node ordering requires CUPTI"))?;
                let resolved = unsafe { *library.get::<GetGraphNodeId>(b"cuptiGetGraphNodeId\0")? };
                let _ = self.graph_node_id.set(resolved);
                resolved
            }
        };
        let mut id = 0;
        self.check("cuptiGetGraphNodeId", unsafe { get(node, &mut id) })?;
        Ok(id)
    }

    fn record_graph(&self, graph: usize, executable: usize) -> ExportResult<()> {
        self.release_graph(executable);
        self.check_error()?;
        let recorded = Arc::new(super::capture::record_prepared_graph(
            graph, executable, self,
        )?);
        self.state()
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .graphs
            .insert(executable, recorded);
        Ok(())
    }
    pub(crate) fn recorded_graph(
        &self,
        executable: usize,
    ) -> ExportResult<Arc<super::capture::RecordedGraph>> {
        self.check_error()?;
        self.state()
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .graphs
            .get(&executable)
            .cloned()
            .ok_or_else(|| invalid("executable has no retained graph metadata"))
    }
    fn release_graph(&self, executable: usize) {
        self.state()
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .graphs
            .remove(&executable);
    }

    fn record_template(&self, graph: usize, flags: u64) -> ExportResult<usize> {
        self.check_error()?;
        let recorded = Arc::new(super::capture::record_prepared_template(graph, flags, self)?);
        let mut state = self.state().state.lock().unwrap_or_else(|e| e.into_inner());
        let id = state.template_sequence.checked_add(1)
            .ok_or_else(|| invalid("graph metadata identifier overflow"))?;
        state.template_sequence = id;
        state.templates.insert(id, recorded);
        Ok(id)
    }

    pub(crate) fn recorded_template(&self, id: usize) -> ExportResult<Arc<super::capture::RecordedGraph>> {
        self.check_error()?;
        self.state().state.lock().unwrap_or_else(|e| e.into_inner())
            .templates.get(&id).cloned()
            .ok_or_else(|| invalid("graph export metadata has been released"))
    }

    fn release_template(&self, id: usize) {
        self.state().state.lock().unwrap_or_else(|e| e.into_inner()).templates.remove(&id);
    }

    pub(crate) fn image_for(&self, function: usize) -> ExportResult<Arc<[u8]>> {
        self.check_error()?;
        let api = self.cuda()?.api()?;
        let check = |name: &str, status: i32| -> ExportResult<()> {
            if status == 0 {
                Ok(())
            } else {
                Err(invalid(format!("{name} failed with CUDA status {status}")))
            }
        };
        let mut context_ptr = std::ptr::null_mut();
        check("cuCtxGetCurrent", unsafe {
            (api.ctx_get_current)(&mut context_ptr)
        })?;
        let context = context_ptr as usize;
        let mut module_ptr = std::ptr::null_mut();
        check("cuFuncGetModule", unsafe {
            (api.func_get_module)(&mut module_ptr, function as *mut c_void)
        })?;
        let module = module_ptr as usize;
        {
            let state = self.state().state.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(image) = state.modules.get(&module) {
                return Ok(image.cubin.bytes.clone());
            }
        }
        let (kernels, mut functions, libraries) = {
            let state = self.state().state.lock().unwrap_or_else(|e| e.into_inner());
            (
                state.kernels.clone(),
                state.functions.clone(),
                state.libraries.clone(),
            )
        };
        for (kernel, image) in kernels {
            let mut handle = std::ptr::null_mut();
            check("cuKernelGetFunction", unsafe {
                (api.kernel_get_function)(&mut handle, kernel as *mut c_void)
            })?;
            functions.insert(handle as usize, image);
        }
        let mut resolved = Vec::new();
        for (handle, image) in functions {
            let mut parent = std::ptr::null_mut();
            let status = unsafe { (api.func_get_module)(&mut parent, handle as *mut c_void) };
            if status == 400 {
                let mut function_ptr = std::ptr::null_mut();
                check("cuKernelGetFunction", unsafe {
                    (api.kernel_get_function)(&mut function_ptr, handle as *mut c_void)
                })?;
                check("cuFuncGetModule", unsafe {
                    (api.func_get_module)(&mut parent, function_ptr)
                })?;
            } else {
                check("cuFuncGetModule", status)?;
            }
            resolved.push((parent as usize, Binding::materialized(&image), false));
        }
        for (handle, image) in libraries {
            let mut parent = std::ptr::null_mut();
            check("cuLibraryGetModule", unsafe {
                (api.library_get_module)(&mut parent, handle as *mut c_void)
            })?;
            resolved.push((parent as usize, image.in_context(context), true));
        }
        {
            let mut state = self.state().state.lock().unwrap_or_else(|e| e.into_inner());
            for (handle, mut binding, from_library) in resolved {
                if !from_library {
                    if let Some(previous) = state.modules.get(&handle) {
                        binding.owner = previous.owner.clone();
                    }
                }
                let live = binding.image.as_ref().map_or_else(
                    || {
                        state
                            .libraries
                            .values()
                            .any(|library| Arc::ptr_eq(&library.owner, &binding.owner))
                    },
                    |image| state.live(image),
                );
                if live {
                    if from_library {
                        let library_live = state
                            .library_owners
                            .values()
                            .any(|live_owner| Arc::ptr_eq(live_owner, &binding.owner));
                        if library_live {
                            state.module_origins.insert(
                                handle,
                                ModuleOrigin::Library {
                                    context,
                                    owner: binding.owner.clone(),
                                },
                            );
                        } else {
                            state.module_origins.remove(&handle);
                        }
                    }
                    state.modules.insert(handle, binding);
                }
            }
            if let Some(image) = state.modules.get(&module) {
                return Ok(image.cubin.bytes.clone());
            }
        }
        let mut name = std::ptr::null();
        check("cuFuncGetName", unsafe {
            (api.func_get_name)(&mut name, function as *mut c_void)
        })?;
        if name.is_null() {
            return Err(invalid("CUDA returned a kernel without its name"));
        }
        let needle = unsafe { CStr::from_ptr(name) }.to_bytes_with_nul();
        let mut state = self.state().state.lock().unwrap_or_else(|e| e.into_inner());
        let mut matches: Vec<Arc<Image>> = vec![];
        for image in state.images.values() {
            if image.cubin.windows(needle.len()).any(|w| w == needle)
                && !matches.iter().any(|other| other.cubin == image.cubin)
            {
                matches.push(image.clone());
            }
        }
        if matches.len() != 1 {
            return Err(invalid(format!(
                "cannot uniquely associate captured kernel {:?} with its loaded cubin",
                unsafe { CStr::from_ptr(name) }
            )));
        }
        let image = matches.pop().unwrap();
        if !state.live(&image) {
            return Err(invalid(
                "captured function's module was unloaded during export",
            ));
        }
        state.bind_module(module, &image);
        Ok(image.cubin.bytes.clone())
    }
}
#[cfg(test)]
impl Recorder {
    pub(crate) fn test_active(
        cuda: super::capture::Cuda,
        node_id: unsafe extern "C" fn(usize, *mut u64) -> i32,
    ) -> Self {
        let recorder = Self {
            library: None,
            state: Some(Box::new(CallbackState::new())),
            subscriber: 1,
            graph_node_id: OnceLock::new(),
            cuda: OnceLock::new(),
        };
        let _ = recorder.graph_node_id.set(node_id);
        let _ = recorder.cuda.set(cuda);
        recorder
    }
    pub(crate) fn test_register_standalone_module(&self, handle: usize, context: usize) {
        let mut state = self.state().state.lock().unwrap();
        let cubin = state.cubin(b"\x7fELF\x02\x01standalone");
        state
            .modules
            .insert(handle, Binding::new(cubin, context));
        state
            .module_origins
            .insert(handle, ModuleOrigin::Standalone { context });
    }
    pub(crate) fn test_unload_module_enter(&self, module: usize, context: usize) {
        tests::call_public(self.state(), "cuModuleUnload", 0, &[module], 0, context);
    }
    pub(crate) fn test_unload_module_exit(&self, module: usize, context: usize) {
        tests::call_public(self.state(), "cuModuleUnload", 1, &[module], 0, context);
    }
    pub(crate) fn test_unload_library_enter(&self, library: usize, context: usize) {
        tests::call_public(self.state(), "cuLibraryUnload", 0, &[library], 0, context);
    }
    pub(crate) fn test_destroy_context(&self, context: usize) {
        tests::resource_public(self.state(), context, 0, 2, &[]);
    }
}
impl Drop for Recorder {
    fn drop(&mut self) {
        {
            let mut state = self.state().state.lock().unwrap_or_else(|e| e.into_inner());
            state.graphs.clear();
            state.templates.clear();
            state.invalidate_all_layouts();
        }
        if self.stop().is_err() && self.subscriber != 0 {
            // Failed unsubscription leaves CUDA free to invoke the retained callback state.
            if let Some(state) = self.state.take() {
                Box::leak(state);
            }
            if let Some(library) = self.library.take() {
                std::mem::forget(library);
            }
        }
    }
}

#[pyclass]
pub(crate) struct NativeModuleRecorder {
    pub(crate) recorder: Mutex<Recorder>,
}
#[pymethods]
impl NativeModuleRecorder {
    #[new]
    fn new(path: &str) -> PyResult<Self> {
        Ok(Self {
            recorder: Mutex::new(Recorder::new(path).map_err(py_error)?),
        })
    }
    fn start(&self, py: Python<'_>) -> PyResult<()> {
        py.detach(|| self.recorder.lock().unwrap().start())
            .map_err(py_error)
    }
    fn stop(&self, py: Python<'_>) -> PyResult<()> {
        py.detach(|| self.recorder.lock().unwrap().stop())
            .map_err(py_error)
    }
    fn check_error(&self) -> PyResult<()> {
        self.recorder
            .lock()
            .unwrap()
            .check_error()
            .map_err(py_error)
    }
    fn record_graph(&self, py: Python<'_>, graph: usize, executable: usize) -> PyResult<()> {
        py.detach(|| {
            self.recorder
                .lock()
                .unwrap()
                .record_graph(graph, executable)
        })
        .map_err(py_error)
    }
    fn release_graph(&self, executable: usize) {
        self.recorder.lock().unwrap().release_graph(executable);
    }
    fn record_template(&self, py: Python<'_>, graph: usize, flags: u64) -> PyResult<usize> {
        py.detach(|| self.recorder.lock().unwrap().record_template(graph, flags)).map_err(py_error)
    }
    fn release_template(&self, id: usize) {
        self.recorder.lock().unwrap().release_template(id);
    }
    fn allocations(&self) -> PyResult<BTreeMap<u64, (u64, String)>> {
        Ok(self
            .recorder
            .lock()
            .unwrap()
            .recorded_allocations()
            .map_err(py_error)?
            .into_iter()
            .map(|a| (a.address, (a.nbytes, a.memory)))
            .collect())
    }
    fn allocation_contexts(&self) -> PyResult<BTreeMap<u64, usize>> {
        Ok(self
            .recorder
            .lock()
            .unwrap()
            .recorded_allocations()
            .map_err(py_error)?
            .into_iter()
            .filter_map(|a| a.context.map(|context| (a.address, context)))
            .collect())
    }
}
fn py_error(error: Box<dyn std::error::Error + Send + Sync>) -> PyErr {
    PyRuntimeError::new_err(error.to_string())
}
#[pyfunction]
fn cubin_strip_debug<'py>(py: Python<'py>, image: &[u8]) -> PyResult<Bound<'py, PyBytes>> {
    Ok(PyBytes::new(
        py,
        &super::cubin::strip_debug(image).map_err(|e| PyValueError::new_err(e.to_string()))?,
    ))
}
#[pyfunction]
fn cubin_strip_global_source<'py>(
    py: Python<'py>,
    symbol: &str,
    data: &[u8],
) -> PyResult<Bound<'py, PyBytes>> {
    Ok(PyBytes::new(
        py,
        &super::cubin::strip_global_source(symbol, data)
            .map_err(|e| PyValueError::new_err(e.to_string()))?,
    ))
}
#[pyfunction]
fn cubin_global_symbols(image: &[u8]) -> PyResult<Vec<String>> {
    super::cubin::global_symbols(image).map_err(|e| PyValueError::new_err(e.to_string()))
}
pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<NativeModuleRecorder>()?;
    module.add_function(wrap_pyfunction!(cubin_strip_debug, module)?)?;
    module.add_function(wrap_pyfunction!(cubin_strip_global_source, module)?)?;
    module.add_function(wrap_pyfunction!(cubin_global_symbols, module)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CString;

    fn call(
        owner: &CallbackState,
        name: &str,
        site: i32,
        params: &[usize],
        status: i32,
        context: usize,
    ) {
        let name = CString::new(name).unwrap();
        let call = Call {
            site,
            name: name.as_ptr(),
            params: params.as_ptr(),
            result: &status,
            symbol: std::ptr::null(),
            context,
            context_id: 0,
            correlation: std::ptr::null_mut(),
            correlation_id: 0,
        };
        unsafe {
            callback(
                owner as *const _ as *mut c_void,
                1,
                0,
                &call as *const _ as *const c_void,
            );
        }
    }
    fn resource(owner: &CallbackState, context: usize, id: u32, kind: u32, image: &[u8]) {
        let module = Module {
            id,
            size: image.len(),
            image: image.as_ptr(),
        };
        let resource = Resource {
            context,
            handle: 0,
            descriptor: &module,
        };
        unsafe {
            callback(
                owner as *const _ as *mut c_void,
                3,
                kind,
                &resource as *const _ as *const c_void,
            );
        }
    }
    fn launch(owner: &CallbackState, name: &str, handle: usize, context: usize, id: u32) {
        call(owner, name, 0, &[], 0, context);
        resource(owner, context, id, 6, b"native cubin");
        let params = if name == "cuLaunchKernel" {
            vec![handle, 0]
        } else {
            vec![0, handle]
        };
        call(owner, name, 1, &params, 0, context);
    }
    pub(super) fn call_public(
        owner: &CallbackState,
        name: &str,
        site: i32,
        params: &[usize],
        status: i32,
        context: usize,
    ) {
        call(owner, name, site, params, status, context);
    }
    pub(super) fn resource_public(
        owner: &CallbackState,
        context: usize,
        id: u32,
        kind: u32,
        image: &[u8],
    ) {
        resource(owner, context, id, kind, image);
    }
    fn graph_recorder() -> Recorder {
        Recorder {
            library: None,
            state: Some(Box::new(CallbackState::new())),
            subscriber: 0,
            graph_node_id: OnceLock::new(),
            cuda: OnceLock::new(),
        }
    }

    #[test]
    fn graph_metadata_survives_stop_and_releases_idempotently() {
        let mut recorder = graph_recorder();
        let graph = Arc::new(super::super::capture::RecordedGraph::empty(0x1000));
        let weak = Arc::downgrade(&graph);
        recorder
            .state()
            .state
            .lock()
            .unwrap()
            .graphs
            .insert(0x55, graph);
        recorder.stop().unwrap();
        assert!(recorder.recorded_graph(0x55).is_ok());
        recorder.release_graph(0x55);
        recorder.release_graph(0x55);
        assert!(recorder.recorded_graph(0x55).is_err());
        assert!(weak.upgrade().is_none());
    }

    #[test]
    fn template_metadata_survives_graph_destruction_until_its_owner_releases_it() {
        let mut recorder = graph_recorder();
        let graph = Arc::new(super::super::capture::RecordedGraph::empty(0x1000));
        let weak = Arc::downgrade(&graph);
        recorder.state().state.lock().unwrap().templates.insert(1, graph);
        call(recorder.state(), "cuGraphExecDestroy", 1, &[1], 0, 0x1000);
        recorder.stop().unwrap();
        let retained = recorder.recorded_template(1).unwrap();
        recorder.release_template(1);
        recorder.release_template(1);
        assert!(recorder.recorded_template(1).is_err());
        assert!(weak.upgrade().is_some());
        drop(retained);
        assert!(weak.upgrade().is_none());
    }

    #[test]
    fn graph_metadata_tracks_successful_executable_and_context_destruction() {
        let owner = CallbackState::new();
        owner.state.lock().unwrap().graphs.insert(
            0x55,
            Arc::new(super::super::capture::RecordedGraph::empty(0x1000)),
        );
        owner.state.lock().unwrap().graphs.insert(
            0x66,
            Arc::new(super::super::capture::RecordedGraph::empty(0x2000)),
        );
        call(&owner, "cuGraphExecDestroy", 1, &[0x55], 1, 0x1000);
        assert_eq!(owner.state.lock().unwrap().graphs.len(), 2);
        call(&owner, "cuGraphExecDestroy", 1, &[0x55], 0, 0x1000);
        assert!(!owner.state.lock().unwrap().graphs.contains_key(&0x55));
        resource(&owner, 0x2000, 0, 2, &[]);
        assert!(owner.state.lock().unwrap().graphs.is_empty());
    }

    #[test]
    fn failed_graph_recording_discards_replaced_metadata_and_drop_releases_records() {
        let recorder = graph_recorder();
        recorder.state().state.lock().unwrap().graphs.insert(
            0x55,
            Arc::new(super::super::capture::RecordedGraph::empty(0x1000)),
        );
        assert!(recorder.record_graph(0, 0x55).is_err());
        assert!(recorder.recorded_graph(0x55).is_err());
        let graph = Arc::new(super::super::capture::RecordedGraph::empty(0x1000));
        let weak = Arc::downgrade(&graph);
        recorder
            .state()
            .state
            .lock()
            .unwrap()
            .graphs
            .insert(0x55, graph);
        drop(recorder);
        assert!(weak.upgrade().is_none());
    }
    #[test]
    fn occupancy_queries_bind_even_when_configuration_fails() {
        for name in [
            "cuFuncGetAttribute",
            "cuKernelGetAttribute",
            "cuOccupancyMaxActiveBlocksPerMultiprocessor",
            "cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags",
            "cuOccupancyMaxPotentialBlockSize",
            "cuOccupancyMaxPotentialBlockSizeWithFlags",
            "cuOccupancyAvailableDynamicSMemPerBlock",
            "cuOccupancyMaxPotentialClusterSize",
            "cuOccupancyMaxActiveClusters",
        ] {
            for status in [0, 1] {
                let owner = CallbackState::new();
                let (kernel, index) = query(name).unwrap();
                let mut values = vec![0; index + 1];
                values[index] = 0x1234;
                call(&owner, name, 0, &[], 0, 0x1000);
                resource(&owner, 0x1000, 7, 6, b"queried cubin");
                call(&owner, name, 1, &values, status, 0x1000);
                {
                    let state = owner.state.lock().unwrap();
                    assert!(state.error.is_none(), "{:?}", state.error);
                    let bindings = if kernel {
                        &state.kernels
                    } else {
                        &state.functions
                    };
                    assert_eq!(&**bindings[&0x1234].cubin, b"queried cubin");
                }
                resource(&owner, 0x1000, 7, 7, &[]);
                let state = owner.state.lock().unwrap();
                assert!(state.functions.is_empty());
                assert!(state.kernels.is_empty());
            }
        }
    }
    #[test]
    fn rebinding_preserves_other_modules_and_contexts() {
        let owner = CallbackState::new();
        launch(&owner, "cuKernelSetAttribute", 0x11, 0x1000, 7);
        launch(&owner, "cuLaunchKernelEx", 0x11, 0x1000, 7);
        launch(&owner, "cuLaunchKernelEx", 0x11, 0x1000, 9);
        launch(&owner, "cuLaunchKernel", 0x22, 0x2000, 7);
        resource(&owner, 0x1000, 7, 7, &[]);
        let state = owner.state.lock().unwrap();
        assert!(state.kernels.is_empty());
        assert_eq!(state.functions[&0x11].module_id, 9);
        assert_eq!(state.functions[&0x22].context, 0x2000);
        assert_eq!(state.images.len(), 2);
    }
    #[test]
    fn unloaded_cubin_is_released() {
        let owner = CallbackState::new();
        launch(&owner, "cuLaunchKernel", 0x11, 0x1000, 7);
        let discarded = {
            let state = owner.state.lock().unwrap();
            Arc::downgrade(&state.images[&(0x1000, 7)])
        };
        resource(&owner, 0x1000, 7, 7, &[]);
        assert!(discarded.upgrade().is_none());
    }
    #[test]
    fn nested_and_concurrent_materializers_have_disjoint_stacks() {
        let owner = Arc::new(CallbackState::new());
        std::thread::scope(|scope| {
            for i in 1..=8 {
                let owner = &owner;
                scope.spawn(move || {
                    call(owner, "cuFuncLoad", 0, &[], 0, i);
                    launch(owner, "cuLaunchKernel", i, i, i as u32);
                    resource(owner, i, 100 + i as u32, 6, b"outer cubin");
                    call(owner, "cuFuncLoad", 1, &[100 + i], 0, i);
                });
            }
        });
        let state = owner.state.lock().unwrap();
        assert!(state.error.is_none(), "{:?}", state.error);
        assert!(state.pending.is_empty());
        assert_eq!(state.functions.len(), 16);
        for i in 1..=8 {
            assert_eq!(&**state.functions[&i].cubin, b"native cubin");
            assert_eq!(&**state.functions[&(100 + i)].cubin, b"outer cubin");
        }
    }
    #[test]
    fn context_destruction_removes_only_its_device_allocations_and_modules() {
        let owner = CallbackState::new();
        launch(&owner, "cuLaunchKernel", 0x11, 0x1000, 7);
        launch(&owner, "cuLaunchKernel", 0x22, 0x2000, 7);
        let device = 0x8000usize;
        call(
            &owner,
            "cuMemAlloc_v2",
            1,
            &[&device as *const _ as usize, 4096],
            0,
            0x1000,
        );
        let host = 0x9000usize;
        call(
            &owner,
            "cuMemHostAlloc",
            1,
            &[&host as *const _ as usize, 4096],
            0,
            0x1000,
        );
        resource(&owner, 0x1000, 0, 2, &[]);
        let state = owner.state.lock().unwrap();
        assert!(!state.allocations.contains_key(&0x8000));
        assert_eq!(state.allocations[&0x9000].context, None);
        assert_eq!(state.images.len(), 1);
        assert_eq!(state.functions.len(), 1);
        assert!(state.functions.contains_key(&0x22));
    }
    #[test]
    fn allocation_and_mapping_lifetimes_follow_successful_calls() {
        let owner = CallbackState::new();
        let address = 0x8000usize;
        call(
            &owner,
            "cuMemAllocAsync",
            1,
            &[&address as *const _ as usize, 4096, 0],
            1,
            0x1000,
        );
        assert!(owner.state.lock().unwrap().allocations.is_empty());
        call(&owner, "cuMemMap", 1, &[address, 8192, 0, 0, 0], 0, 0x1000);
        assert_eq!(
            owner.state.lock().unwrap().allocations[&(address as u64)].nbytes,
            8192
        );
        call(&owner, "cuMemUnmap", 1, &[address, 8192], 0, 0x1000);
        assert!(owner.state.lock().unwrap().allocations.is_empty());
    }
    #[test]
    fn callback_failure_is_retained_without_crossing_ffi_boundary() {
        let owner = CallbackState::new();
        call(&owner, "cuFuncLoad", 1, &[123], 0, 0);
        assert!(
            owner
                .state
                .lock()
                .unwrap()
                .error
                .as_ref()
                .unwrap()
                .contains("unbalanced")
        );
        resource(&owner, 1, 1, 6, &[]);
        assert!(
            owner
                .state
                .lock()
                .unwrap()
                .error
                .as_ref()
                .unwrap()
                .contains("unbalanced")
        );
        assert_eq!(*owner.inflight.lock().unwrap(), 0);
    }
    #[test]
    fn unload_and_bind_are_serialized() {
        for _ in 0..30 {
            let owner = Arc::new(CallbackState::new());
            launch(&owner, "cuLaunchKernel", 0x11, 0x1000, 7);
            let image = owner.state.lock().unwrap().images[&(0x1000, 7)].clone();
            std::thread::scope(|scope| {
                scope.spawn(|| {
                    let mut state = owner.state.lock().unwrap();
                    state.bind(false, 0x22, &image);
                    state.bind_module(0x33, &image);
                });
                scope.spawn(|| resource(&owner, 0x1000, 7, 7, &[]));
            });
            let state = owner.state.lock().unwrap();
            assert!(state.images.is_empty());
            assert!(state.functions.is_empty());
            assert!(state.modules.is_empty());
        }
    }
    fn retained_cubin_bytes(state: &State) -> usize {
        state
            .images
            .values()
            .map(|image| &image.cubin)
            .chain(state.modules.values().map(|binding| &binding.cubin))
            .chain(state.libraries.values().map(|binding| &binding.cubin))
            .map(|cubin| (cubin.as_ptr(), cubin.len()))
            .collect::<BTreeMap<_, _>>()
            .values()
            .sum()
    }
    fn library_image(tag: u8) -> Vec<u8> {
        let mut image = vec![0; 128];
        image[..6].copy_from_slice(b"\x7fELF\x02\x01");
        image[9] = tag;
        image[40..48].copy_from_slice(&64u64.to_le_bytes());
        image[58..60].copy_from_slice(&64u16.to_le_bytes());
        image[60..62].copy_from_slice(&1u16.to_le_bytes());
        image[68..72].copy_from_slice(&8u32.to_le_bytes());
        image
    }
    #[test]
    fn eager_load_shares_original_and_resource_cubin() {
        let owner = CallbackState::new();
        let image = library_image(1);
        let module = 0x10usize;
        call(&owner, "cuModuleLoadData", 0, &[], 0, 0x1000);
        resource(&owner, 0x1000, 7, 6, &image);
        call(
            &owner,
            "cuModuleLoadData",
            1,
            &[&module as *const _ as usize, image.as_ptr() as usize],
            0,
            0x1000,
        );
        let (original, materialized) = {
            let state = owner.state.lock().unwrap();
            assert!(state.error.is_none(), "{:?}", state.error);
            let original = &state.modules[&module].cubin;
            let materialized = &state.images[&(0x1000, 7)].cubin;
            assert_eq!(original, materialized);
            assert!(Arc::ptr_eq(original, materialized));
            assert_eq!(retained_cubin_bytes(&state), image.len());
            (Arc::downgrade(original), Arc::downgrade(materialized))
        };
        resource(&owner, 0x1000, 7, 7, &[]);
        assert!(materialized.upgrade().is_some());
        assert!(original.upgrade().is_some());
        call(&owner, "cuModuleUnload", 1, &[module], 0, 0x1000);
        assert!(original.upgrade().is_none());
        assert_eq!(retained_cubin_bytes(&owner.state.lock().unwrap()), 0);
    }
    #[test]
    fn identical_resource_cubins_share_bytes_across_contexts() {
        let owner = CallbackState::new();
        let image = library_image(1);
        resource(&owner, 0x1000, 7, 6, &image);
        resource(&owner, 0x2000, 8, 6, &image);
        let state = owner.state.lock().unwrap();
        assert_eq!(retained_cubin_bytes(&state), image.len());
        assert!(Arc::ptr_eq(
            &state.images[&(0x1000, 7)].cubin,
            &state.images[&(0x2000, 8)].cubin
        ));
        let payload = state.images[&(0x1000, 7)].cubin.bytes.clone();
        assert_eq!(Arc::weak_count(&payload), 0);
        drop(state);
        resource(&owner, 0x1000, 0, 2, &[]);
        {
            let state = owner.state.lock().unwrap();
            assert_eq!(state.images.len(), 1);
            assert_eq!(&**state.images[&(0x2000, 8)].cubin, &image);
        }
        assert_eq!(Arc::strong_count(&payload), 2);
        resource(&owner, 0x2000, 8, 7, &[]);
        let state = owner.state.lock().unwrap();
        assert!(!state.cubins.is_empty());
        assert!(
            state
                .cubins
                .values()
                .flatten()
                .all(|weak| weak.upgrade().is_none())
        );
        assert_eq!(Arc::strong_count(&payload), 1);
        assert_eq!(Arc::weak_count(&payload), 0);
    }
    #[test]
    fn original_and_resource_cubins_keep_different_bytes() {
        let owner = CallbackState::new();
        let original = library_image(1);
        let materialized = library_image(2);
        let module = 0x10usize;
        call(&owner, "cuModuleLoadData", 0, &[], 0, 0x1000);
        resource(&owner, 0x1000, 7, 6, &materialized);
        call(
            &owner,
            "cuModuleLoadData",
            1,
            &[&module as *const _ as usize, original.as_ptr() as usize],
            0,
            0x1000,
        );
        let state = owner.state.lock().unwrap();
        assert!(state.error.is_none(), "{:?}", state.error);
        let binding = &state.modules[&module].cubin;
        let resource = &state.images[&(0x1000, 7)].cubin;
        assert_eq!(binding.bytes.as_ref(), original);
        assert_eq!(resource.bytes.as_ref(), materialized);
        assert!(!Arc::ptr_eq(binding, resource));
        assert_eq!(
            retained_cubin_bytes(&state),
            original.len() + materialized.len()
        );
    }
    #[test]
    fn cubin_hash_matches_require_equal_bytes() {
        let owner = CallbackState::new();
        let first = library_image(1);
        let second = library_image(2);
        resource(&owner, 0x1000, 7, 6, &first);
        {
            let mut state = owner.state.lock().unwrap();
            let mut hash = std::collections::hash_map::DefaultHasher::new();
            second.hash(&mut hash);
            let image = Arc::downgrade(&state.images[&(0x1000, 7)].cubin);
            state.cubins.entry(hash.finish()).or_default().push(image);
        }
        resource(&owner, 0x1000, 8, 6, &second);
        let state = owner.state.lock().unwrap();
        assert_eq!(&**state.images[&(0x1000, 7)].cubin, first);
        assert_eq!(&**state.images[&(0x1000, 8)].cubin, second);
        assert!(!Arc::ptr_eq(
            &state.images[&(0x1000, 7)].cubin,
            &state.images[&(0x1000, 8)].cubin
        ));
    }
    fn load_library(owner: &CallbackState, library: usize, image: &[u8], context: usize) {
        call(owner, "cuLibraryLoadData", 0, &[], 0, context);
        call(
            owner,
            "cuLibraryLoadData",
            1,
            &[&library as *const _ as usize, image.as_ptr() as usize],
            0,
            context,
        );
    }
    fn library_module(
        owner: &CallbackState,
        library: usize,
        module: usize,
        context: usize,
        image: Option<(u32, &[u8])>,
    ) {
        call(owner, "cuLibraryGetModule", 0, &[], 0, context);
        if let Some((id, image)) = image {
            resource(owner, context, id, 6, image);
        }
        call(
            owner,
            "cuLibraryGetModule",
            1,
            &[&module as *const _ as usize, library],
            0,
            context,
        );
    }
    #[test]
    fn library_unload_removes_lazy_aliases_and_reused_handles_get_their_cubin() {
        let owner = CallbackState::new();
        let first = library_image(1);
        let replacement = library_image(2);
        load_library(&owner, 0x10, &first, 0x1000);
        load_library(&owner, 0x20, &first, 0x1000);
        library_module(&owner, 0x10, 0x100, 0x1000, None);
        library_module(&owner, 0x20, 0x200, 0x1000, None);
        {
            let state = owner.state.lock().unwrap();
            assert!(state.modules[&0x100].image.is_none());
            assert!(!Arc::ptr_eq(
                &state.modules[&0x100].owner,
                &state.modules[&0x200].owner
            ));
            assert!(Arc::ptr_eq(
                &state.modules[&0x100].cubin,
                &state.modules[&0x200].cubin
            ));
        }
        call(&owner, "cuLibraryUnload", 1, &[0x10], 0, 0x1000);
        {
            let state = owner.state.lock().unwrap();
            assert!(!state.modules.contains_key(&0x100));
            assert_eq!(&**state.modules[&0x200].cubin, first);
            assert!(state.libraries.contains_key(&0x20));
        }
        load_library(&owner, 0x10, &replacement, 0x1000);
        library_module(&owner, 0x10, 0x100, 0x1000, None);
        let state = owner.state.lock().unwrap();
        assert!(state.error.is_none(), "{:?}", state.error);
        assert_eq!(&**state.modules[&0x100].cubin, replacement);
        assert_eq!(&**state.modules[&0x200].cubin, first);
    }
    #[test]
    fn module_unload_invalidates_only_its_materialized_aliases() {
        let owner = CallbackState::new();
        let image = library_image(1);
        load_library(&owner, 0x10, &image, 0x1000);
        load_library(&owner, 0x20, &image, 0x1000);
        library_module(&owner, 0x10, 0x100, 0x1000, Some((7, &image)));
        library_module(&owner, 0x20, 0x200, 0x1000, Some((9, &image)));
        resource(&owner, 0x1000, 7, 7, &[]);
        {
            let state = owner.state.lock().unwrap();
            assert!(!state.modules.contains_key(&0x100));
            assert!(state.modules.contains_key(&0x200));
            assert!(state.libraries[&0x10].image.is_none());
            assert!(state.libraries[&0x20].image.is_some());
        }
        library_module(&owner, 0x10, 0x100, 0x1000, Some((11, &image)));
        resource(&owner, 0x1000, 7, 7, &[]);
        let state = owner.state.lock().unwrap();
        assert!(state.error.is_none(), "{:?}", state.error);
        assert_eq!(state.modules[&0x100].image.as_ref().unwrap().module_id, 11);
        assert_eq!(state.modules[&0x200].image.as_ref().unwrap().module_id, 9);
    }
    #[test]
    fn context_unload_preserves_library_ownership_and_other_context_aliases() {
        let owner = CallbackState::new();
        let image = library_image(1);
        load_library(&owner, 0x10, &image, 0);
        library_module(&owner, 0x10, 0x100, 0x1000, Some((7, &image)));
        library_module(&owner, 0x10, 0x200, 0x2000, Some((9, &image)));
        resource(&owner, 0x1000, 0, 2, &[]);
        {
            let state = owner.state.lock().unwrap();
            assert!(!state.modules.contains_key(&0x100));
            assert_eq!(state.modules[&0x200].context, 0x2000);
            assert!(state.libraries.contains_key(&0x10));
        }
        call(&owner, "cuLibraryUnload", 1, &[0x10], 0, 0);
        let state = owner.state.lock().unwrap();
        assert!(state.error.is_none(), "{:?}", state.error);
        assert!(state.modules.is_empty());
        assert!(state.libraries.is_empty());
    }
    #[test]
    fn unload_before_materializer_exit_cannot_resurrect_module_alias() {
        let owner = CallbackState::new();
        let image = library_image(1);
        load_library(&owner, 0x10, &image, 0x1000);
        call(&owner, "cuLibraryGetModule", 0, &[], 0, 0x1000);
        resource(&owner, 0x1000, 7, 6, &image);
        resource(&owner, 0x1000, 7, 7, &[]);
        let module = 0x100usize;
        call(
            &owner,
            "cuLibraryGetModule",
            1,
            &[&module as *const _ as usize, 0x10],
            0,
            0x1000,
        );
        let state = owner.state.lock().unwrap();
        assert!(state.error.is_none(), "{:?}", state.error);
        assert!(state.modules.is_empty());
        assert!(state.libraries[&0x10].image.is_none());
    }

    #[test]
    fn elf_image_stops_on_short_non_elf_buffers() {
        assert!(unsafe { elf_image(std::ptr::null()) }.unwrap().is_none());
        let empty_ptx = [0u8; 1];
        assert!(unsafe { elf_image(empty_ptx.as_ptr()) }.unwrap().is_none());
        let short_ptx = b".version 8.0\0";
        assert!(unsafe { elf_image(short_ptx.as_ptr()) }.unwrap().is_none());
        let partial_magic = b"\x7fELF\x01\0";
        assert!(unsafe { elf_image(partial_magic.as_ptr()) }.unwrap().is_none());
    }

    #[test]
    fn function_layout_cache_scopes_unloads_by_module_library_and_context() {
        let mut recorder = graph_recorder();
        let layout_a = vec![(0, 8), (8, 4)];
        let layout_b = vec![(0, 16)];
        let layout_other_ctx = vec![(0, 32)];

        // Without an active CUPTI subscription, layouts are neither stored nor served.
        assert!(
            recorder
                .with_cached_function_layout(0x1000, 0x11, 0, |_| Ok(()))
                .is_none()
        );
        let stored_inactive = recorder
            .finish_missed_function_layout(0x1000, 0x100, 0x11, 0, layout_a.clone(), |l| {
                Ok(l.len())
            })
            .unwrap();
        assert_eq!(stored_inactive, Some((layout_a.clone(), 2)));
        assert!(
            recorder
                .with_cached_function_layout(0x1000, 0x11, 0, |_| Ok(()))
                .is_none()
        );

        recorder.subscriber = 1;
        let image_a = library_image(1);
        let image_b = library_image(2);
        load_library(recorder.state(), 0x10, &image_a, 0x1000);
        load_library(recorder.state(), 0x20, &image_b, 0x1000);
        library_module(recorder.state(), 0x10, 0x100, 0x1000, Some((7, &image_a)));
        library_module(recorder.state(), 0x20, 0x200, 0x1000, Some((9, &image_b)));
        recorder.test_register_standalone_module(0x300, 0x1000);
        recorder.test_register_standalone_module(0x400, 0x2000);

        let epoch = recorder.unload_epoch();
        assert!(
            recorder
                .finish_missed_function_layout(0x1000, 0x100, 0x11, epoch, layout_a.clone(), |l| {
                    Ok(l.len())
                })
                .unwrap()
                .is_some()
        );
        assert!(
            recorder
                .finish_missed_function_layout(0x1000, 0x200, 0x22, epoch, layout_b.clone(), |l| {
                    Ok(l.len())
                })
                .unwrap()
                .is_some()
        );
        assert!(
            recorder
                .finish_missed_function_layout(0x1000, 0x300, 0x33, epoch, layout_a.clone(), |l| {
                    Ok(l.len())
                })
                .unwrap()
                .is_some()
        );
        assert!(
            recorder
                .finish_missed_function_layout(
                    0x2000,
                    0x400,
                    0x44,
                    epoch,
                    layout_other_ctx.clone(),
                    |l| Ok(l.len()),
                )
                .unwrap()
                .is_some()
        );

        // Unloading module 0x100 at API entry evicts 0x11 while keeping sibling modules warm.
        call(recorder.state(), "cuModuleUnload", 0, &[0x100], 0, 0x1000);
        let after_mod = recorder.unload_epoch();
        assert!(
            recorder
                .with_cached_function_layout(0x1000, 0x11, after_mod, |_| Ok(()))
                .is_none()
        );
        assert_eq!(
            recorder
                .with_cached_function_layout(0x1000, 0x22, after_mod, |l| Ok(l.to_vec()))
                .unwrap()
                .unwrap()
                .1,
            layout_b
        );
        assert_eq!(
            recorder
                .with_cached_function_layout(0x1000, 0x33, after_mod, |l| Ok(l.to_vec()))
                .unwrap()
                .unwrap()
                .1,
            layout_a
        );

        // Unloading library 0x20 evicts its module 0x200 without evicting standalone module 0x300
        // or context 0x2000.
        call(recorder.state(), "cuLibraryUnload", 0, &[0x20], 0, 0x1000);
        let after_lib = recorder.unload_epoch();
        assert!(
            recorder
                .with_cached_function_layout(0x1000, 0x22, after_lib, |_| Ok(()))
                .is_none()
        );
        assert!(
            recorder
                .with_cached_function_layout(0x1000, 0x33, after_lib, |_| Ok(()))
                .is_some()
        );
        assert!(
            recorder
                .with_cached_function_layout(0x2000, 0x44, after_lib, |_| Ok(()))
                .is_some()
        );

        // Destroying context 0x2000 evicts only context 0x2000 while keeping context 0x1000 warm.
        resource(recorder.state(), 0x2000, 0, 2, &[]);
        let after_ctx = recorder.unload_epoch();
        assert!(
            recorder
                .with_cached_function_layout(0x2000, 0x44, after_ctx, |_| Ok(()))
                .is_none()
        );
        assert!(
            recorder
                .with_cached_function_layout(0x1000, 0x33, after_ctx, |_| Ok(()))
                .is_some()
        );

        // ABA check on both miss and hit paths: any unload after `pre_epoch` causes
        // `finish_missed_function_layout` to reject `pre_epoch` without invoking `copy`,
        // and an entry inserted at `rebound_epoch` is treated as a miss for `stale_pre_epoch`.
        let stale_pre_epoch = recorder.unload_epoch();
        call(recorder.state(), "cuModuleUnload", 0, &[0x300], 0, 0x1000);
        let rebound_epoch = recorder.unload_epoch();
        assert!(
            recorder
                .finish_missed_function_layout(
                    0x1000,
                    0x301,
                    0x33,
                    stale_pre_epoch,
                    vec![(0, 64)],
                    |_| -> ExportResult<()> {
                        panic!("must not copy missed layout across an intervening unload")
                    },
                )
                .unwrap()
                .is_none()
        );
        assert!(
            recorder
                .finish_missed_function_layout(
                    0x1000,
                    0x301,
                    0x33,
                    rebound_epoch,
                    vec![(0, 64)],
                    |_| Ok(()),
                )
                .unwrap()
                .is_some()
        );
        assert!(
            recorder
                .with_cached_function_layout(
                    0x1000,
                    0x33,
                    stale_pre_epoch,
                    |_| -> ExportResult<()> {
                        panic!("must not feed post-unload layout to pre-unload params")
                    },
                )
                .is_none()
        );

        recorder.subscriber = 0;
    }

    #[test]
    fn fatbin_library_unload_evicts_lazy_and_implicit_module_layouts_at_entry() {
        let mut recorder = graph_recorder();
        recorder.subscriber = 1;

        // CUDA fatbin header (`0xBA55ED50` magic) produces `elf_image(...) == Ok(None)`
        // and zero eager CUPTI module-load callbacks under lazy loading.
        let fatbin = [
            0x50u8, 0xED, 0x55, 0xBA, 0x01, 0x00, 0x10, 0x00, 0, 0, 0, 0, 0, 0, 0, 0,
        ];
        let mut lib_a = 0x50usize;
        call(recorder.state(), "cuLibraryLoadData", 0, &[], 0, 0x1000);
        call(
            recorder.state(),
            "cuLibraryLoadData",
            1,
            &[(&mut lib_a as *mut usize) as usize, fatbin.as_ptr() as usize],
            0,
            0x1000,
        );
        let mut lib_b = 0x60usize;
        call(recorder.state(), "cuLibraryLoadData", 0, &[], 0, 0x1000);
        call(
            recorder.state(),
            "cuLibraryLoadData",
            1,
            &[(&mut lib_b as *mut usize) as usize, fatbin.as_ptr() as usize],
            0,
            0x1000,
        );

        // `mod_a` (0x500) and `mod_b` (0x600) are obtained via `cuLibraryGetModule`, then
        // `mod_a` materializes lazily on `cuModuleGetFunction` (`bind_module`).
        library_module(recorder.state(), lib_a, 0x500, 0x1000, None);
        library_module(recorder.state(), lib_b, 0x600, 0x1000, None);
        let lazy_img_a = library_image(51);
        let mut func_a = 0x51usize;
        call(recorder.state(), "cuModuleGetFunction", 0, &[], 0, 0x1000);
        resource(recorder.state(), 0x1000, 51, 6, &lazy_img_a);
        call(
            recorder.state(),
            "cuModuleGetFunction",
            1,
            &[(&mut func_a as *mut usize) as usize, 0x500],
            0,
            0x1000,
        );

        // `mod_implicit` (0x700) is materialized without `cuLibraryGetModule` (e.g. via
        // `cuLibraryGetKernel` -> `cuKernelGetFunction` -> `cuFuncGetModule` / `bind_module`).
        let implicit_img = library_image(71);
        let mut func_implicit = 0x71usize;
        call(recorder.state(), "cuModuleGetFunction", 0, &[], 0, 0x1000);
        resource(recorder.state(), 0x1000, 71, 6, &implicit_img);
        call(
            recorder.state(),
            "cuModuleGetFunction",
            1,
            &[(&mut func_implicit as *mut usize) as usize, 0x700],
            0,
            0x1000,
        );

        // `mod_standalone` (0x800) is loaded via `cuModuleLoadFatBinary`.
        let mut mod_standalone = 0x800usize;
        call(recorder.state(), "cuModuleLoadFatBinary", 0, &[], 0, 0x1000);
        call(
            recorder.state(),
            "cuModuleLoadFatBinary",
            1,
            &[
                (&mut mod_standalone as *mut usize) as usize,
                fatbin.as_ptr() as usize,
            ],
            0,
            0x1000,
        );

        let epoch = recorder.unload_epoch();
        for (module, func) in [
            (0x500usize, 0x51usize),
            (0x600, 0x61),
            (0x700, 0x71),
            (0x800, 0x81),
        ] {
            assert!(
                recorder
                    .finish_missed_function_layout(
                        0x1000,
                        module,
                        func,
                        epoch,
                        vec![(0, 8)],
                        |_| Ok(()),
                    )
                    .unwrap()
                    .is_some()
            );
        }

        // Unloading fatbin library `lib_a` at `site == 0` must immediately evict both
        // `mod_a` (0x500) and `mod_implicit` (0x700) while keeping sibling `lib_b` (`0x600`)
        // and standalone `cuModuleLoadFatBinary` (`0x800`) warm.
        call(recorder.state(), "cuLibraryUnload", 0, &[lib_a], 0, 0x1000);
        let after_unload = recorder.unload_epoch();
        assert!(
            recorder
                .with_cached_function_layout(0x1000, 0x51, after_unload, |_| Ok(()))
                .is_none()
        );
        assert!(
            recorder
                .with_cached_function_layout(0x1000, 0x71, after_unload, |_| Ok(()))
                .is_none()
        );
        assert!(
            recorder
                .with_cached_function_layout(0x1000, 0x61, after_unload, |_| Ok(()))
                .is_some()
        );
        assert!(
            recorder
                .with_cached_function_layout(0x1000, 0x81, after_unload, |_| Ok(()))
                .is_some()
        );

        // `cuModuleUnload` at `site == 0` clears `Standalone` origin immediately so a
        // module handle reused implicitly before `site == 1` is still evicted by `cuLibraryUnload`.
        call(recorder.state(), "cuModuleUnload", 0, &[0x800], 0, 0x1000);
        let reused_epoch = recorder.unload_epoch();
        assert!(
            recorder
                .finish_missed_function_layout(
                    0x1000,
                    0x800,
                    0x82,
                    reused_epoch,
                    vec![(0, 8)],
                    |_| Ok(()),
                )
                .unwrap()
                .is_some()
        );
        // `cuLibraryGetModule` for an unknown library must not create a phantom
        // `library_owners` entry that exempts its module from future `cuLibraryUnload`s.
        let mut mod_unknown_lib = 0x900usize;
        call(recorder.state(), "cuLibraryGetModule", 0, &[], 0, 0x1000);
        call(
            recorder.state(),
            "cuLibraryGetModule",
            1,
            &[(&mut mod_unknown_lib as *mut usize) as usize, 0xDEAD],
            0,
            0x1000,
        );
        assert!(
            !recorder
                .state()
                .state
                .lock()
                .unwrap()
                .library_owners
                .contains_key(&0xDEAD)
        );
        assert!(
            recorder
                .finish_missed_function_layout(
                    0x1000,
                    0x900,
                    0x91,
                    reused_epoch,
                    vec![(0, 8)],
                    |_| Ok(()),
                )
                .unwrap()
                .is_some()
        );
        call(recorder.state(), "cuLibraryUnload", 0, &[lib_b], 0, 0x1000);
        let after_lib_b = recorder.unload_epoch();
        assert!(
            recorder
                .with_cached_function_layout(0x1000, 0x82, after_lib_b, |_| Ok(()))
                .is_none()
        );
        assert!(
            recorder
                .with_cached_function_layout(0x1000, 0x91, after_lib_b, |_| Ok(()))
                .is_none()
        );

        // `cuLibraryUnload` at `site == 0` with null params and `context == 0`
        // invalidates cached layouts across every context.
        recorder.test_register_standalone_module(0xA00, 0x1000);
        let before_null = recorder.unload_epoch();
        assert!(
            recorder
                .finish_missed_function_layout(
                    0x1000,
                    0xA00,
                    0xA1,
                    before_null,
                    vec![(0, 8)],
                    |_| Ok(()),
                )
                .unwrap()
                .is_some()
        );
        let null_name = CString::new("cuLibraryUnload").unwrap();
        let status = 0i32;
        let null_call = Call {
            site: 0,
            name: null_name.as_ptr(),
            params: std::ptr::null(),
            result: &status,
            symbol: std::ptr::null(),
            context: 0,
            context_id: 0,
            correlation: std::ptr::null_mut(),
            correlation_id: 0,
        };
        unsafe {
            callback(
                recorder.state() as *const _ as *mut c_void,
                1,
                0,
                &null_call as *const _ as *const c_void,
            );
        }
        let after_null = recorder.unload_epoch();
        assert!(
            recorder
                .with_cached_function_layout(0x1000, 0xA1, after_null, |_| Ok(()))
                .is_none()
        );

        recorder.subscriber = 0;
    }

    #[test]
    fn graph_node_id_invokes_cached_cupti_function_pointer() {
        unsafe extern "C" fn stub_node_id(node: usize, out: *mut u64) -> i32 {
            if node == 0 {
                return 99;
            }
            unsafe {
                *out = (node as u64) ^ 0xA5A5_0000;
            }
            0
        }
        let recorder = graph_recorder();
        assert!(recorder.graph_node_id(1).is_err());
        recorder.graph_node_id.set(stub_node_id).unwrap();
        assert_eq!(recorder.graph_node_id(0x42).unwrap(), 0xA5A5_0042);
        assert_eq!(recorder.graph_node_id(0x99).unwrap(), 0xA5A5_0099);
        assert!(recorder.graph_node_id(0).is_err());
    }
}
