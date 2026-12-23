/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Hardware revision selection and desktop GPU inventory.

#[path = "hardware_monitor.rs"]
mod monitor;
pub use monitor::{HardwareMonitor, HardwareSnapshot};

use std::cell::OnceCell;
use std::ffi::{CString, c_int};
use std::fmt::Write;

use flare_helios::core::naming::PLATFORMS;
use flare_helios::nvml::{NOT_SUPPORTED as NVML_ERROR_NOT_SUPPORTED, Nvml};
use flare_helios::runtime_core::{
    DeviceCapability, MemorySnapshot, NativeResources, NvmlDeviceIdentity,
    driver::Driver,
    has_tegra_igpu_device, host_ram_bytes, is_disabled_cuda_visible_devices,
    policy::{GpuTopology, HubHardwarePlan, VisibleGpu, plan_hub_hardware},
    probe_device_memory_class,
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn platform(pci_id: u32) -> Option<&'static str> {
    // Single mapping table shared with core export naming.
    flare_helios::core::naming::platform_from_pci(pci_id)
}

fn platform_from_capability(major: i32, minor: i32) -> Option<&'static str> {
    (major > 0 && minor >= 0)
        .then(|| flare_helios::core::naming::platform_from_capability(major as u32, minor as u32))
        .flatten()
}

fn visible_gpu_from_capability(ordinal: i32, cap: DeviceCapability) -> VisibleGpu {
    VisibleGpu {
        ordinal,
        architecture: cap.architecture,
        platform: platform_from_capability(cap.architecture[0], cap.architecture[1]),
        memory_class: cap.memory_class,
        total_bytes: cap.memory.total,
        free_bytes: cap.memory.free,
    }
}

fn fallback_visible_topology(nvml_ok: bool, caps: &[DeviceCapability]) -> Option<GpuTopology> {
    let gpus: Vec<_> = (0..caps.len())
        .map(|i| visible_gpu_from_capability(i as i32, caps[i]))
        .collect();
    if !gpus.is_empty()
        && (gpus.iter().all(|g| g.platform.is_some())
            || (nvml_ok && gpus.iter().all(|g| g.platform.is_none())))
    {
        return Some(GpuTopology {
            gpus,
            nvlink_pairs: Vec::new(),
        });
    }
    nvml_ok.then(Default::default)
}

fn no_pci_cuda_ordinal(uuid: &str, single_nvml: bool, cuda: &[String]) -> Option<i32> {
    let empty = single_nvml && strip_gpu_uuid_prefix(uuid).is_empty() && cuda.len() == 1;
    unique_uuid(uuid, cuda)
        .ok()
        .map(|i| i as i32)
        .or(empty.then_some(0))
}

fn cuda_uuid_platform(
    uuid: &str,
    single_nvml: bool,
    cached: &OnceCell<Option<Vec<String>>>,
) -> Option<&'static str> {
    let cuda = cached.get_or_init(|| cuda_uuids().ok()).as_deref()?;
    let ord = no_pci_cuda_ordinal(uuid, single_nvml, cuda)?;
    let [a, b] = NativeResources::device_capability_before_context(ord)
        .ok()?
        .architecture;
    platform_from_capability(a, b)
}

fn collect_uuid_candidates<T: Copy>(
    total: u32,
    mut handle: impl FnMut(u32) -> std::result::Result<T, c_int>,
    mut uuid: impl FnMut(T) -> std::result::Result<String, c_int>,
) -> Result<Vec<(String, T)>> {
    (0..total)
        .filter_map(|i| match handle(i) {
            Err(e) => Some(Err(nvml_error("nvmlDeviceGetHandleByIndex_v2", e))),
            Ok(d) => match uuid(d) {
                Ok(id) => Some(Ok((id, d))),
                Err(NVML_ERROR_NOT_SUPPORTED) => None,
                Err(e) => Some(Err(nvml_error("nvmlDeviceGetUUID", e))),
            },
        })
        .collect()
}

pub fn detect(count: usize) -> Result<&'static str> {
    if count == 0 {
        return detect_hub_plan(None).map(|plan| plan.platform);
    }
    let indices: Vec<_> = (0..count as i32).collect();
    detect_devices(&indices)
}

/// Return true when NVML indices `0..devices.len()` are guaranteed to match CUDA visible ordinals
/// without calling `cuInit(0)`.
fn nvml_topology_matches_cuda(
    nvml_total_count: u32,
    devices: &[GpuInfo],
    identities: &[Option<NvmlDeviceIdentity>],
    has_visibility_mask: bool,
    device_order: Option<&str>,
    has_tegra_igpu: bool,
) -> bool {
    if has_tegra_igpu || has_visibility_mask || devices.len() != nvml_total_count as usize {
        return false;
    }
    if identities.len() != devices.len() || identities.iter().any(Option::is_none) {
        return false;
    }
    let concrete: Vec<_> = identities.iter().filter_map(|id| *id).collect();
    if !concrete
        .iter()
        .all(|dev| (dev.architecture[0], dev.architecture[1]) >= (7, 5))
    {
        return false;
    }
    flare_helios::runtime_core::nvml_indices_match_cuda_order(&concrete, device_order)
}

/// Build a pure [`GpuTopology`] from NVML device records, mapping each GPU to its exact CUDA
/// visible ordinal when `cuda_order` is supplied and backfilling omitted devices or architectures.
fn build_visible_gpu_topology(
    devices: &[GpuInfo],
    single_nvml: bool,
    cuda_order: Option<&[String]>,
    host_ram: MemorySnapshot,
    mut is_nvlink_pair: impl FnMut(u32, u32) -> bool,
    mut fallback_capability: impl FnMut(i32) -> Option<DeviceCapability>,
) -> GpuTopology {
    let mut visible: Vec<(Option<u32>, VisibleGpu)> = Vec::new();
    for (index, gpu) in devices.iter().enumerate() {
        let Some(vis_ord) = cuda_order.map_or(Some(index as i32), |cuda| {
            no_pci_cuda_ordinal(&gpu.uuid, single_nvml, cuda)
        }) else {
            continue;
        };
        let cap = gpu
            .architecture
            .is_none()
            .then(|| fallback_capability(vis_ord))
            .flatten();
        let Some(architecture) = gpu
            .architecture
            .map(|[a, b]| [a as i32, b as i32])
            .or(cap.map(|c| c.architecture))
        else {
            continue;
        };
        let platform_slug = gpu
            .platform
            .as_deref()
            .and_then(|s| PLATFORMS.iter().copied().find(|&p| p == s))
            .or_else(|| platform_from_capability(architecture[0], architecture[1]));
        // NVML exposes no integrated-device flag; unified-memory SoCs lack discrete NVML memory
        // totals (`total_memory_bytes.is_none()`), and isolated capability probes overlay CUDA's
        // authoritative `CU_DEVICE_ATTRIBUTE_INTEGRATED`.
        let memory_class = cap.map_or_else(
            || {
                let integrated = gpu.total_memory_bytes.is_none()
                    || matches!(platform_slug, Some("gb10" | "gb10b" | "ga10b"));
                probe_device_memory_class(integrated, architecture)
            },
            |c| c.memory_class,
        );
        let def_mem = cap
            .map(|c| c.memory)
            .or_else(|| memory_class.is_unified().then_some(host_ram))
            .unwrap_or_default();
        visible.push((
            Some(gpu.ordinal),
            VisibleGpu {
                ordinal: vis_ord,
                architecture,
                platform: platform_slug,
                memory_class,
                total_bytes: gpu.total_memory_bytes.unwrap_or(def_mem.total),
                free_bytes: gpu.free_memory_bytes.unwrap_or(def_mem.free),
            },
        ));
    }
    if let Some(cuda) = cuda_order {
        for ord in 0..cuda.len() as i32 {
            if !visible.iter().any(|(_, g)| g.ordinal == ord)
                && let Some(cap) = fallback_capability(ord)
            {
                visible.push((None, visible_gpu_from_capability(ord, cap)));
            }
        }
    }
    visible.sort_by_key(|(_, g)| g.ordinal);

    let mut nvlink_pairs = Vec::new();
    for i in 0..visible.len() {
        for j in (i + 1)..visible.len() {
            if let (Some(nvml_a), Some(nvml_b)) = (visible[i].0, visible[j].0)
                && is_nvlink_pair(nvml_a, nvml_b)
            {
                nvlink_pairs.push((i, j));
            }
        }
    }

    GpuTopology {
        gpus: visible.into_iter().map(|(_, g)| g).collect(),
        nvlink_pairs,
    }
}

/// Build a pure [`GpuTopology`] for GPUs visible under `CUDA_VISIBLE_DEVICES` in CUDA visible
/// ordinal order without creating a CUDA context.
pub fn visible_gpu_topology() -> Result<GpuTopology> {
    if std::env::var("CUDA_VISIBLE_DEVICES").is_ok_and(|m| is_disabled_cuda_visible_devices(&m)) {
        return Ok(GpuTopology::default());
    }
    let (nvml_total_count, devices, identities) = match nvml_inventory_with_identities() {
        Ok((count, devices, identities)) if !devices.is_empty() => (count, devices, identities),
        res => {
            let caps = NativeResources::visible_device_capabilities(&[]).unwrap_or_default();
            return fallback_visible_topology(res.is_ok(), &caps)
                .map_or_else(|| res.map(|_| Default::default()), Ok);
        }
    };
    let device_order = std::env::var("CUDA_DEVICE_ORDER").ok();
    let cuda = if nvml_topology_matches_cuda(
        nvml_total_count,
        &devices,
        &identities,
        has_visibility_mask(),
        device_order.as_deref(),
        has_tegra_igpu_device(),
    ) {
        None
    } else {
        Some(cuda_uuids()?)
    };
    let nvml = Nvml::load().ok();
    let handles: std::collections::HashMap<u32, _> = nvml
        .as_ref()
        .map(|nvml| {
            devices
                .iter()
                .filter_map(|gpu| {
                    nvml.device_by_index(gpu.ordinal)
                        .ok()
                        .map(|handle| (gpu.ordinal, handle))
                })
                .collect()
        })
        .unwrap_or_default();
    Ok(build_visible_gpu_topology(
        &devices,
        nvml_total_count == 1,
        cuda.as_deref(),
        host_ram_bytes().unwrap_or_default(),
        |nvml_a, nvml_b| {
            let (Some(nvml), Some(&a), Some(&b)) =
                (nvml.as_ref(), handles.get(&nvml_a), handles.get(&nvml_b))
            else {
                return false;
            };
            let fwd = nvml.device_p2p_status(a, b, flare_helios::nvml::P2P_CAPS_INDEX_NVLINK);
            let rev = nvml.device_p2p_status(b, a, flare_helios::nvml::P2P_CAPS_INDEX_NVLINK);
            fwd == Some(Ok(flare_helios::nvml::P2P_STATUS_OK))
                && rev == Some(Ok(flare_helios::nvml::P2P_STATUS_OK))
        },
        |ordinal| NativeResources::device_capability_before_context(ordinal).ok(),
    ))
}

/// Derive the Hugging Face platform slug, compatible GPU count, and `<platform>-tp<K>` fallbacks
/// through the pure serving policy engine (skipping incompatible display GPUs automatically).
pub fn detect_hub_plan(explicit_gpus: Option<&[i32]>) -> Result<HubHardwarePlan> {
    let topology = visible_gpu_topology()?;
    plan_hub_hardware(&topology.gpus, explicit_gpus).map_err(Into::into)
}

pub fn detect_devices(indices: &[i32]) -> Result<&'static str> {
    let inherited = std::env::var("CUDA_VISIBLE_DEVICES").ok();
    let visible = crate::environment::visibility(indices, inherited.as_deref())?;
    let nvml_res: Result<(&Nvml, u32)> = Nvml::load()
        .map_err(|e| {
            format!("cannot detect hardware without NVIDIA NVML: {e}; specify --revision").into()
        })
        .and_then(|n| match n.device_count() {
            Ok(c) if c > 0 => Ok((n, c)),
            Ok(_) => {
                Err("hardware detection: NVML reported no NVIDIA GPUs; specify --revision".into())
            }
            Err(c) => Err(nvml_error("nvmlDeviceGetCount_v2", c)),
        });
    let (nvml, total) = match nvml_res {
        Ok(pair) => pair,
        Err(err) => {
            let caps = NativeResources::visible_device_capabilities(indices).unwrap_or_default();
            let t = fallback_visible_topology(false, &caps).ok_or(err)?;
            return Ok(plan_hub_hardware(&t.gpus, None)?.platform);
        }
    };
    let tegra_has_pcie_peer = has_tegra_igpu_device()
        && (total > 1
            || nvml.device_by_index(0).is_ok_and(|dev| {
                !matches!(nvml.device_pci_info(dev), Err(NVML_ERROR_NOT_SUPPORTED))
            }));
    let (mut topo, mut cands, cuda) = (None, None, OnceCell::new());
    let mut selected = None;
    for (&cuda_ord, entry) in indices.iter().zip(visible.split(',')) {
        let device = if let Ok(index) = entry.parse::<u32>() {
            if tegra_has_pcie_peer {
                let t = match &topo {
                    Some(t) => t,
                    None => topo.insert(visible_gpu_topology()?),
                };
                Err(plan_hub_hardware(&t.gpus, Some(&[cuda_ord]))?.platform)
            } else {
                Ok(nvml
                    .device_by_index(index)
                    .map_err(|e| nvml_error("nvmlDeviceGetHandleByIndex_v2", e))?)
            }
        } else if entry.len() == 40
            && let Ok(uuid) = CString::new(entry)
            && let Ok(dev) = nvml.device_by_uuid(&uuid)
        {
            Ok(dev)
        } else {
            let list = match &cands {
                Some(c) => c,
                None => cands.insert(collect_uuid_candidates(
                    total,
                    |i| nvml.device_by_index(i),
                    |c| nvml.device_uuid(c),
                )?),
            };
            match unique_uuid(entry, list.iter().map(|(u, _)| u)) {
                Ok(idx) => Ok(list[idx].1),
                Err(err) => Err(cuda_uuid_platform(entry, false, &cuda).ok_or(err)?),
            }
        };
        let detected = match device {
            Err(plat) => plat,
            Ok(device) => match nvml.device_pci_info(device) {
                Err(NVML_ERROR_NOT_SUPPORTED) => match nvml
                    .device_cuda_compute_capability(device)
                    .and_then(std::result::Result::ok)
                    .filter(|&(a, b)| a > 0 && b >= 0)
                {
                    Some((a, b)) => platform_from_capability(a, b),
                    None => cuda_uuid_platform(
                        &nvml.device_uuid(device).unwrap_or_default(),
                        total == 1,
                        &cuda,
                    ),
                }
                .ok_or_else(|| {
                    format!(
                        "GPU {entry} does not report a PCI ID and has unsupported compute capability; specify --revision"
                    )
                })?,
                Err(code) => return Err(nvml_error("nvmlDeviceGetPciInfo_v3", code)),
                Ok(pci) => platform(pci.device_id).ok_or_else(|| {
                    format!(
                        "GPU {entry} has unsupported PCI ID {:#010x}; specify --revision",
                        pci.device_id
                    )
                })?,
            },
        };
        if selected.is_some_and(|value| value != detected) {
            return Err(
                "selected GPUs span multiple platforms; select one platform or specify --revision"
                    .into(),
            );
        }
        selected = Some(detected);
    }
    selected.ok_or_else(|| "select at least one GPU or specify --revision".into())
}

/// Driver-reported GPU metadata; querying NVML creates no CUDA context.
#[derive(Clone, Debug, Default)]
pub struct GpuInfo {
    pub ordinal: u32,
    /// The index shown in desktop settings, which can differ from the CUDA ordinal.
    pub visible_ordinal: Option<u32>,
    pub name: String,
    pub uuid: String,
    pub total_memory_bytes: Option<u64>,
    pub free_memory_bytes: Option<u64>,
    pub architecture: Option<[u32; 2]>,
    pub platform: Option<String>,
}

/// Enumerate actual NVIDIA devices and their inherited visibility without changing process policy.
pub fn inventory() -> Result<Vec<GpuInfo>> {
    let mut devices = nvml_inventory()?;
    let cuda = if has_visibility_mask() {
        Some(cuda_uuids()?)
    } else {
        None
    };
    assign_visibility(&mut devices, cuda.as_deref());
    Ok(devices)
}

pub(crate) fn desktop_platform(index: i32) -> Result<String> {
    let devices = inventory()?;
    let gpu = selected_gpu(&devices, index)?;
    gpu.platform.clone().ok_or_else(|| {
        format!(
            "No published platform is known for GPU {index} ({})",
            gpu.name
        )
        .into()
    })
}

pub(crate) fn desktop_cuda_ordinal(index: i32) -> Result<i32> {
    let mut devices = nvml_inventory()?;
    let cuda = cuda_uuids()?;
    assign_visibility(
        &mut devices,
        has_visibility_mask().then_some(cuda.as_slice()),
    );
    let gpu = selected_gpu(&devices, index)?;
    cuda_ordinal(gpu, &cuda).ok_or_else(|| {
        format!(
            "{} is unavailable to CUDA. Choose a visible GPU in Settings.",
            gpu.name
        )
        .into()
    })
}

fn has_visibility_mask() -> bool {
    std::env::var_os("CUDA_VISIBLE_DEVICES").is_some()
}

fn selected_gpu(devices: &[GpuInfo], index: i32) -> Result<&GpuInfo> {
    devices
        .iter()
        .find(|gpu| gpu.visible_ordinal == Some(index as u32))
        .ok_or_else(|| {
            format!("Serving GPU {index} is unavailable. Choose a visible GPU in Settings.").into()
        })
}

fn strip_gpu_uuid_prefix(uuid: &str) -> &str {
    uuid.get(..4)
        .filter(|p| p.eq_ignore_ascii_case("gpu-"))
        .map_or(uuid, |_| &uuid[4..])
}

fn cuda_ordinal_for_uuid(uuid: &str, cuda: &[String]) -> Option<i32> {
    let target = strip_gpu_uuid_prefix(uuid);
    (!target.is_empty()).then(|| {
        cuda.iter()
            .position(|c| strip_gpu_uuid_prefix(c).eq_ignore_ascii_case(target))
            .map(|i| i as i32)
    })?
}

fn cuda_ordinal(gpu: &GpuInfo, cuda: &[String]) -> Option<i32> {
    cuda_ordinal_for_uuid(&gpu.uuid, cuda)
}

fn cuda_uuids() -> Result<Vec<String>> {
    Ok(Driver::load()?
        .visible_device_uuids()?
        .iter()
        .map(|bytes| {
            let mut uuid = String::from("GPU-");
            for (index, byte) in bytes.iter().enumerate() {
                if matches!(index, 4 | 6 | 8 | 10) {
                    uuid.push('-');
                }
                write!(uuid, "{byte:02x}").expect("writing to a String cannot fail");
            }
            uuid
        })
        .collect())
}

fn nvml_inventory() -> Result<Vec<GpuInfo>> {
    nvml_inventory_with_identities().map(|(_, devices, _)| devices)
}

fn nvml_inventory_with_identities() -> Result<(u32, Vec<GpuInfo>, Vec<Option<NvmlDeviceIdentity>>)>
{
    let nvml = Nvml::load()
        .map_err(|error| format!("NVIDIA device information is unavailable: {error}"))?;
    let count = nvml
        .device_count()
        .map_err(|code| format!("NVIDIA device enumeration failed with NVML error {code}"))?;
    let mut devices = Vec::new();
    let mut identities = Vec::new();
    for ordinal in 0..count {
        let device = nvml
            .device_by_index(ordinal)
            .map_err(|code| format!("Cannot query NVIDIA GPU {ordinal}: NVML error {code}"))?;
        let name = nvml
            .device_name(device)
            .unwrap_or_else(|_| format!("NVIDIA GPU {ordinal}"));
        let uuid = nvml.device_uuid(device).unwrap_or_default();
        let memory = nvml.device_memory_info(device).ok();
        let memory_known = memory.is_some_and(|info| info.total > 0 && info.total != u64::MAX);
        let architecture = nvml
            .device_cuda_compute_capability(device)
            .and_then(|res| res.ok())
            .and_then(|(major, minor)| {
                (major > 0 && minor >= 0).then_some([major as u32, minor as u32])
            });
        let pci = nvml.device_pci_info(device).ok();
        let platform = pci
            .as_ref()
            .and_then(|pci| platform(pci.device_id))
            .or_else(|| {
                architecture.and_then(|[a, b]| platform_from_capability(a as i32, b as i32))
            })
            .map(str::to_owned);
        // NVML also enumerates accelerators without CUDA capability or a supported GPU identity.
        if architecture.is_none() && platform.is_none() {
            continue;
        }
        let identity = match (pci, architecture, memory.filter(|_| memory_known)) {
            (Some(pci), Some([major, minor]), Some(mem)) => Some(NvmlDeviceIdentity {
                pci_location: pci.pci_location(),
                pci_device_id: pci.device_id,
                pci_subsystem_id: pci.subsystem_id(),
                architecture: [major as i32, minor as i32],
                total_memory: mem.total,
            }),
            _ => None,
        };
        devices.push(GpuInfo {
            ordinal,
            visible_ordinal: None,
            name,
            uuid,
            total_memory_bytes: memory.filter(|_| memory_known).map(|info| info.total),
            free_memory_bytes: memory
                .filter(|info| memory_known && info.free <= info.total)
                .map(|info| info.free),
            architecture,
            platform,
        });
        identities.push(identity);
    }
    Ok((count, devices, identities))
}

fn assign_visibility(devices: &mut [GpuInfo], cuda: Option<&[String]>) {
    for (index, gpu) in devices.iter_mut().enumerate() {
        // Preserve existing desktop selections in NVML order on unmasked hosts.
        gpu.visible_ordinal = match cuda {
            None => Some(index as u32),
            Some(visible) => cuda_ordinal(gpu, visible).map(|ordinal| ordinal as u32),
        };
    }
}

fn unique_uuid<S: AsRef<str>>(prefix: &str, uuids: impl IntoIterator<Item = S>) -> Result<usize> {
    let needle = strip_gpu_uuid_prefix(prefix);
    let mut matches = uuids.into_iter().enumerate().filter(|(_, uuid)| {
        !needle.is_empty()
            && strip_gpu_uuid_prefix(uuid.as_ref())
                .get(..needle.len())
                .is_some_and(|head| head.eq_ignore_ascii_case(needle))
    });
    match (matches.next(), matches.next()) {
        (Some((index, _)), None) => Ok(index),
        _ => {
            Err(format!("CUDA_VISIBLE_DEVICES entry {prefix} must identify exactly one GPU").into())
        }
    }
}

fn nvml_error(operation: &str, code: c_int) -> Box<dyn std::error::Error> {
    format!("hardware detection: {operation} failed with NVML error {code}; specify --revision")
        .into()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn desktop_selection_resolves_the_same_card_when_cuda_reorders_devices() {
        let mut devices = [
            GpuInfo {
                ordinal: 0,
                uuid: "GPU-aaaa".into(),
                platform: Some("gb202".into()),
                ..Default::default()
            },
            GpuInfo {
                ordinal: 1,
                uuid: "GPU-bbbb".into(),
                platform: Some("gb300".into()),
                ..Default::default()
            },
        ];
        let cuda = ["GPU-bbbb".into(), "GPU-aaaa".into()];
        assign_visibility(&mut devices, None);
        let selected = selected_gpu(&devices, 1).unwrap();
        assert_eq!(selected.platform.as_deref(), Some("gb300"));
        assert_eq!(cuda_ordinal(selected, &cuda), Some(0));
        let selected = selected_gpu(&devices, 0).unwrap();
        assert_eq!(selected.platform.as_deref(), Some("gb202"));
        assert_eq!(cuda_ordinal(selected, &cuda), Some(1));
    }

    #[test]
    fn desktop_inventory_uses_cuda_visibility_when_a_mask_is_inherited() {
        let mut devices = [
            GpuInfo {
                ordinal: 1,
                uuid: "GPU-bbbb".into(),
                ..Default::default()
            },
            GpuInfo {
                ordinal: 3,
                uuid: "GPU-dddd".into(),
                ..Default::default()
            },
        ];
        let cuda = ["GPU-dddd".into()];
        assign_visibility(&mut devices, Some(&cuda));
        assert_eq!(selected_gpu(&devices, 0).unwrap().ordinal, 3);
        assert!(selected_gpu(&devices, 1).is_err());
        assert_eq!(cuda_ordinal(&devices[0], &cuda), None);

        assign_visibility(&mut devices, Some(&[]));
        assert!(selected_gpu(&devices, 0).is_err());
    }

    #[test]
    fn uuid_selection_requires_an_unambiguous_prefix() {
        let candidates = ["GPU-abcdef01", "GPU-abcdef02", "GPU-12345678"];
        assert_eq!(unique_uuid("GPU-abcdef01", candidates).unwrap(), 0);
        assert_eq!(unique_uuid("GPU-123", candidates).unwrap(), 2);
        assert!(unique_uuid("GPU-abcdef0", candidates).is_err());
        assert!(unique_uuid("GPU-999", candidates).is_err());
    }

    #[test]
    fn pci_ids_select_the_chip_without_matching_marketing_names() {
        assert_eq!(platform(0x2e1210de), Some("gb10"));
        assert_eq!(platform(0x2e0610de), Some("gb10"));
        assert_eq!(platform(0x2bb410de), Some("gb202"));
        assert_eq!(platform(0x2bb110de), Some("gb202"));
        assert_eq!(platform(0x2bb510de), Some("gb202"));
        assert_eq!(platform(0x2b8510de), Some("gb202"));
        assert_eq!(platform(0x31c210de), Some("gb300"));
        assert_eq!(platform(0x31c310de), Some("gb300"));
        assert_eq!(platform(0x26b110de), None);
        assert_eq!(platform(0x2bb41234), None);
    }

    #[test]
    fn visible_gpu_topology_uses_cuda_fastest_first_ordinals_on_heterogeneous_workstation() {
        use flare_helios::runtime_core::{
            MemorySnapshot, NvmlDeviceIdentity,
            policy::{DeploymentCandidate, select_deployment_and_gpus},
        };

        // NVML PCI_BUS_ID order: ordinal 0 is an older SM8.6 display card on PCI slot 1,
        // ordinal 1 is an SM12.0 compute card on PCI slot 2.
        let devices = vec![
            GpuInfo {
                ordinal: 0,
                uuid: "GPU-sm86-display".into(),
                total_memory_bytes: Some(12 << 30),
                free_memory_bytes: Some(10 << 30),
                architecture: Some([8, 6]),
                platform: None,
                ..Default::default()
            },
            GpuInfo {
                ordinal: 1,
                uuid: "GPU-sm120-compute".into(),
                total_memory_bytes: Some(32 << 30),
                free_memory_bytes: Some(31 << 30),
                architecture: Some([12, 0]),
                platform: Some("gb202".into()),
                ..Default::default()
            },
        ];
        let identities = vec![
            Some(NvmlDeviceIdentity {
                pci_location: (0, 1, 0),
                pci_device_id: 0x2504_10de,
                pci_subsystem_id: 0x1000_10de,
                architecture: [8, 6],
                total_memory: 12 << 30,
            }),
            Some(NvmlDeviceIdentity {
                pci_location: (0, 2, 0),
                pci_device_id: 0x2bb4_10de,
                pci_subsystem_id: 0x2000_10de,
                architecture: [12, 0],
                total_memory: 32 << 30,
            }),
        ];

        // Under default FASTEST_FIRST, NVML order cannot be assumed to match CUDA ordinals.
        assert!(!nvml_topology_matches_cuda(
            2,
            &devices,
            &identities,
            false,
            None,
            false
        ));
        // Under explicit PCI_BUS_ID with modern GPUs in ascending PCI order, it matches.
        assert!(nvml_topology_matches_cuda(
            2,
            &devices,
            &identities,
            false,
            Some("PCI_BUS_ID"),
            false,
        ));
        // An inherited CUDA_VISIBLE_DEVICES mask always requires CUDA UUID mapping.
        assert!(!nvml_topology_matches_cuda(
            2,
            &devices,
            &identities,
            true,
            Some("PCI_BUS_ID"),
            false,
        ));
        // Presence of a Tegra nvgpu node requires CUDA UUID enumeration even for 1 PCIe GPU.
        assert!(!nvml_topology_matches_cuda(
            1,
            &devices[1..],
            &identities[1..],
            false,
            Some("PCI_BUS_ID"),
            true,
        ));

        // CUDA FASTEST_FIRST puts SM12.0 at ordinal 0 and SM8.6 at ordinal 1.
        let cuda_order = vec![
            "GPU-sm120-compute".to_owned(),
            "GPU-sm86-display".to_owned(),
        ];
        let topo = build_visible_gpu_topology(
            &devices,
            false,
            Some(&cuda_order),
            MemorySnapshot::default(),
            |_, _| false,
            |_| None,
        );
        assert_eq!(topo.gpus.len(), 2);
        assert_eq!(topo.gpus[0].ordinal, 0);
        assert_eq!(topo.gpus[0].architecture, [12, 0]);
        assert_eq!(topo.gpus[1].ordinal, 1);
        assert_eq!(topo.gpus[1].architecture, [8, 6]);

        let cand = DeploymentCandidate {
            id: "sm120-tp1".into(),
            tensor_parallel: 1,
            architecture: [12, 0],
            resident: true,
            min_per_gpu_bytes: 20 << 30,
        };
        let sel = select_deployment_and_gpus(&topo, &[cand], None, None, None, None).unwrap();
        assert_eq!(sel.gpus, vec![0]);
        assert_eq!(
            crate::environment::visibility(&sel.gpus, None).unwrap(),
            "0"
        );
    }

    #[test]
    fn visible_gpu_topology_remaps_nvlink_pairs_after_cuda_reordering() {
        use flare_helios::runtime_core::MemorySnapshot;

        // NVML 0 = SM8.6 display, NVML 1 & 2 = dual SM12.0 linked by NVLink.
        let devices = vec![
            GpuInfo {
                ordinal: 0,
                uuid: "GPU-display".into(),
                total_memory_bytes: Some(12 << 30),
                free_memory_bytes: Some(10 << 30),
                architecture: Some([8, 6]),
                ..Default::default()
            },
            GpuInfo {
                ordinal: 1,
                uuid: "GPU-5090-a".into(),
                total_memory_bytes: Some(32 << 30),
                free_memory_bytes: Some(31 << 30),
                architecture: Some([12, 0]),
                platform: Some("gb202".into()),
                ..Default::default()
            },
            GpuInfo {
                ordinal: 2,
                uuid: "GPU-5090-b".into(),
                total_memory_bytes: Some(32 << 30),
                free_memory_bytes: Some(31 << 30),
                architecture: Some([12, 0]),
                platform: Some("gb202".into()),
                ..Default::default()
            },
        ];
        // Under FASTEST_FIRST, CUDA puts both SM12.0 GPUs at ordinals 0 and 1, SM8.6 at ordinal 2.
        let cuda_order = vec![
            "GPU-5090-a".to_owned(),
            "GPU-5090-b".to_owned(),
            "GPU-display".to_owned(),
        ];
        let topo = build_visible_gpu_topology(
            &devices,
            false,
            Some(&cuda_order),
            MemorySnapshot::default(),
            |nvml_a, nvml_b| matches!((nvml_a, nvml_b), (1, 2) | (2, 1)),
            |_| None,
        );
        assert_eq!(
            topo.gpus
                .iter()
                .map(|g| (g.ordinal, g.architecture))
                .collect::<Vec<_>>(),
            vec![(0, [12, 0]), (1, [12, 0]), (2, [8, 6])]
        );
        assert_eq!(topo.nvlink_pairs, vec![(0, 1)]);
    }

    #[test]
    fn tegra_uuid_normalization_soc_classification_and_cuda_fallbacks() {
        use flare_helios::runtime_core::DeviceMemoryClass;

        let host_ram = MemorySnapshot {
            free: 6 << 30,
            total: 8 << 30,
        };
        let cap = |architecture: [i32; 2], integrated: bool| DeviceCapability {
            architecture,
            memory_class: probe_device_memory_class(integrated, architecture),
            memory: host_ram,
            multi_processor_count: Some(8),
        };
        let gpu =
            |uuid: &str, arch: Option<[u32; 2]>, slug: Option<&str>, mem: Option<u64>| GpuInfo {
                uuid: uuid.into(),
                total_memory_bytes: mem,
                free_memory_bytes: mem,
                architecture: arch,
                platform: slug.map(Into::into),
                ..Default::default()
            };
        let plan = |t: &GpuTopology, g: Option<&[i32]>| plan_hub_hardware(&t.gpus, g);
        let tegra_bare = "d99a24e8-4e7d-576d-8865-d2ec524d015c";
        let tegra_gpu = "GPU-d99a24e8-4e7d-576d-8865-d2ec524d015c";
        let pcie_gpu = "GPU-50900000-0000-0000-0000-000000000000";
        let cuda_tegra = [tegra_gpu.to_owned()];

        // 1. Bare Tegra NVML UUID matches CUDA "GPU-..." UUID across topology, ordinal, and prefix lookup.
        let topo = build_visible_gpu_topology(
            &[gpu(tegra_bare, Some([8, 7]), Some("ga10b"), None)],
            true,
            Some(&cuda_tegra),
            host_ram,
            |_, _| false,
            |_| None,
        );
        assert!(topo.gpus[0].is_unified());
        assert_eq!(
            topo.gpus[0].memory_class,
            DeviceMemoryClass::UnifiedDedicated
        );
        assert_eq!(plan(&topo, None).unwrap().platform, "ga10b");

        let candidates = [tegra_bare];
        assert_eq!(unique_uuid(tegra_gpu, candidates).unwrap(), 0);
        assert_eq!(unique_uuid("GPU-D99A", candidates).unwrap(), 0);
        for bad in ["", "GPU-", "gpu-"] {
            assert!(unique_uuid(bad, candidates).is_err(), "{bad:?}");
            assert_eq!(cuda_ordinal_for_uuid(bad, &cuda_tegra), None, "{bad:?}");
        }
        assert_eq!(
            cuda_ordinal_for_uuid("gpu-d99a24e8-4e7d-576d-8865-d2ec524d015c", &cuda_tegra),
            Some(0),
        );

        // 2. Unified-memory SoCs remain unified even when NVML reports memory totals.
        for (slug, arch, expect_unified) in [
            ("ga10b", [8, 7], true),
            ("gb10b", [11, 0], true),
            ("gb10", [12, 1], true),
            ("gb202", [12, 0], false),
        ] {
            let built = build_visible_gpu_topology(
                &[gpu("GPU-1111", Some(arch), Some(slug), Some(8 << 30))],
                true,
                None,
                host_ram,
                |_, _| false,
                |_| None,
            );
            assert_eq!(built.gpus[0].is_unified(), expect_unified, "{slug}");
            assert_eq!(
                built.gpus[0].memory_class,
                probe_device_memory_class(expect_unified, [arch[0] as i32, arch[1] as i32]),
                "{slug}",
            );
        }

        // 3. Heterogeneous Tegra+PCIe backfill (unmasked mixed, masked Tegra, SM75 display+Tegra, missing arch).
        let pcie = [gpu(pcie_gpu, Some([12, 0]), Some("gb202"), Some(32 << 30))];
        let mixed = build_visible_gpu_topology(
            &pcie,
            true,
            Some(&[pcie_gpu.to_owned(), tegra_gpu.to_owned()]),
            host_ram,
            |_, _| false,
            |ord| (ord == 1).then_some(cap([8, 7], true)),
        );
        assert!(
            plan(&mixed, None)
                .unwrap_err()
                .contains("multiple platforms")
        );
        assert_eq!(plan(&mixed, Some(&[0])).unwrap().platform, "gb202");
        assert_eq!(plan(&mixed, Some(&[1])).unwrap().platform, "ga10b");

        let masked = build_visible_gpu_topology(
            &pcie,
            true,
            Some(&cuda_tegra),
            host_ram,
            |_, _| false,
            |ord| (ord == 0).then_some(cap([8, 7], true)),
        );
        assert_eq!(plan(&masked, None).unwrap().platform, "ga10b");

        let with_display = build_visible_gpu_topology(
            &[gpu("GPU-sm75", Some([7, 5]), None, Some(8 << 30))],
            true,
            Some(&["GPU-sm75".to_owned(), tegra_gpu.to_owned()]),
            host_ram,
            |_, _| false,
            |ord| (ord == 1).then_some(cap([8, 7], true)),
        );
        assert_eq!(plan(&with_display, None).unwrap().platform, "ga10b");

        let backfilled = build_visible_gpu_topology(
            &[gpu(pcie_gpu, None, Some("gb202"), Some(32 << 30))],
            true,
            None,
            host_ram,
            |_, _| false,
            |_| Some(cap([12, 0], false)),
        );
        assert_eq!(backfilled.gpus[0].architecture, [12, 0]);
        assert_eq!(backfilled.gpus[0].platform, Some("gb202"));
        assert!(!backfilled.gpus[0].is_unified());
        assert_eq!(backfilled.gpus[0].memory_class, DeviceMemoryClass::Discrete);

        let shared_cap = DeviceCapability {
            architecture: [12, 1],
            memory_class: DeviceMemoryClass::UnifiedShared,
            memory: host_ram,
            multi_processor_count: Some(48),
        };
        let preserved = build_visible_gpu_topology(
            &[gpu("GPU-spark", None, Some("gb10"), None)],
            true,
            None,
            MemorySnapshot::default(),
            |_, _| false,
            |_| Some(shared_cap),
        );
        assert_eq!(
            preserved.gpus[0].memory_class,
            DeviceMemoryClass::UnifiedShared
        );
        assert_eq!(preserved.gpus[0].total_bytes, host_ram.total);

        // 4. CUDA capability fallbacks and no-PCI ordinal matching preserve NVML error contracts.
        for (arch, slug) in [([8, 7], "ga10b"), ([11, 0], "gb10b")] {
            let t = fallback_visible_topology(false, &[cap(arch, true)]).unwrap();
            assert_eq!(plan(&t, None).unwrap().platform, slug);
        }
        let two_tegra =
            fallback_visible_topology(false, &[cap([8, 7], true), cap([11, 0], true)]).unwrap();
        assert!(plan(&two_tegra, None).unwrap_err().contains("--revision"));
        for rejected in [
            vec![cap([12, 0], false)],
            vec![cap([12, 1], true)],
            vec![cap([0, 0], true)],
            vec![cap([8, -1], true)],
            vec![cap([8, 7], true), cap([12, 0], false)],
            Vec::new(),
        ] {
            assert!(
                fallback_visible_topology(false, &rejected).is_none(),
                "{rejected:?}"
            );
        }
        assert!(
            fallback_visible_topology(true, &[cap([8, 7], true), cap([12, 0], false)])
                .unwrap()
                .gpus
                .is_empty()
        );
        assert!(
            fallback_visible_topology(true, &[])
                .unwrap()
                .gpus
                .is_empty()
        );
        assert_eq!(
            fallback_visible_topology(true, &[cap([11, 0], true)])
                .unwrap()
                .gpus[0]
                .platform,
            Some("gb10b"),
        );

        for (maj, min) in [(12, 1), (12, 0), (0, 0), (8, -1), (-1, 0)] {
            assert_eq!(platform_from_capability(maj, min), None);
        }
        assert_eq!(
            no_pci_cuda_ordinal(tegra_bare, false, &[pcie_gpu.into(), tegra_gpu.into()]),
            Some(1),
        );
        assert_eq!(no_pci_cuda_ordinal("", true, &[tegra_gpu.into()]), Some(0));
        assert_eq!(
            no_pci_cuda_ordinal("GPU-", true, &[tegra_gpu.into()]),
            Some(0)
        );
        assert_eq!(no_pci_cuda_ordinal("", false, &[tegra_gpu.into()]), None);
        assert_eq!(
            no_pci_cuda_ordinal("", true, &[pcie_gpu.into(), tegra_gpu.into()]),
            None
        );

        // 5. Shortened UUID prefixes, ambiguous-prefix rejection, and unsupported NVML UUID tolerance.
        let mixed_cuda = [pcie_gpu.to_owned(), tegra_gpu.to_owned()];
        for prefix in ["GPU-d99a24e8", "gpu-D99A24E8", "d99a24e8"] {
            assert_eq!(no_pci_cuda_ordinal(prefix, false, &mixed_cuda), Some(1));
        }
        assert_eq!(
            no_pci_cuda_ordinal("GPU-50900000", false, &mixed_cuda),
            Some(0)
        );
        assert_eq!(
            no_pci_cuda_ordinal("GPU-deadbeef", false, &mixed_cuda),
            None
        );
        let ambiguous_cuda = [
            "GPU-d99a24e8-4e7d-576d-8865-d2ec524d015c".to_owned(),
            "GPU-d99a9999-4e7d-576d-8865-d2ec524d015c".to_owned(),
        ];
        assert_eq!(
            no_pci_cuda_ordinal("GPU-d99a", false, &ambiguous_cuda),
            None
        );
        assert_eq!(no_pci_cuda_ordinal("GPU-d99a", true, &ambiguous_cuda), None);
        assert_eq!(
            no_pci_cuda_ordinal("GPU-d99a24e8", false, &ambiguous_cuda),
            Some(0)
        );
        assert_eq!(
            no_pci_cuda_ordinal("GPU-d99a9999", false, &ambiguous_cuda),
            Some(1)
        );

        let partial = collect_uuid_candidates(2, Ok, |i| {
            if i == 0 {
                Err(NVML_ERROR_NOT_SUPPORTED)
            } else {
                Ok(pcie_gpu.to_owned())
            }
        })
        .unwrap();
        assert_eq!(partial, vec![(pcie_gpu.to_owned(), 1)]);
        assert_eq!(
            unique_uuid("GPU-50900000", partial.iter().map(|(u, _)| u)).unwrap(),
            0
        );
        assert!(unique_uuid("GPU-d99a24e8", partial.iter().map(|(u, _)| u)).is_err());
        assert!(
            collect_uuid_candidates(1, Ok, |_| Err(NVML_ERROR_NOT_SUPPORTED))
                .unwrap()
                .is_empty()
        );
        assert!(
            collect_uuid_candidates(2, Ok, |i| if i == 1 {
                Err(999)
            } else {
                Ok(pcie_gpu.to_owned())
            })
            .unwrap_err()
            .to_string()
            .contains("nvmlDeviceGetUUID failed with NVML error 999")
        );
        assert!(
            collect_uuid_candidates(1, |_| Err(999), |()| unreachable!())
                .unwrap_err()
                .to_string()
                .contains("nvmlDeviceGetHandleByIndex_v2 failed with NVML error 999")
        );

        // 6. Empty-UUID topology fallback uses unfiltered NVML total count (`single_nvml`).
        let empty_uuid = [gpu("", Some([8, 7]), Some("ga10b"), None)];
        assert_eq!(
            build_visible_gpu_topology(
                &empty_uuid,
                true,
                Some(&cuda_tegra),
                host_ram,
                |_, _| false,
                |_| None
            )
            .gpus
            .len(),
            1
        );
        assert!(
            build_visible_gpu_topology(
                &empty_uuid,
                false,
                Some(&cuda_tegra),
                host_ram,
                |_, _| false,
                |_| None
            )
            .gpus
            .is_empty()
        );
    }
}
