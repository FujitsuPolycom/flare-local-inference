//! Terminal launcher hardware discovery.
pub use flare::hardware::detect;
use flare_helios::runtime_core::{
    DeviceCapability, DeviceMemoryClass, MemorySnapshot, NativeResources, host_ram_bytes,
};
use serde::{Deserialize, Serialize};
use std::{
    io::Read,
    path::Path,
    process::{Child, Command, ExitStatus, Output, Stdio},
    sync::mpsc,
    thread::JoinHandle,
    time::{Duration, Instant},
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const PROBE_TIMEOUT: Duration = Duration::from_secs(30);
const DRAIN_GRACE: Duration = Duration::from_secs(1);

/// Serializable snapshot of one visible GPU for subprocess capability probing.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProbedVisibleGpu {
    pub ordinal: i32,
    pub architecture: [i32; 2],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub platform: Option<String>,
    #[serde(default)]
    pub memory_class: DeviceMemoryClass,
    pub total_bytes: u64,
    pub free_bytes: u64,
}

/// Serializable host GPU topology (visible GPUs + NVLink P2P pairs).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProbedTopology {
    pub gpus: Vec<ProbedVisibleGpu>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub nvlink_pairs: Vec<(usize, usize)>,
}

impl ProbedTopology {
    pub fn from_policy(topology: &flare_helios::runtime_core::policy::GpuTopology) -> Self {
        Self {
            gpus: topology
                .gpus
                .iter()
                .map(|g| ProbedVisibleGpu {
                    ordinal: g.ordinal,
                    architecture: g.architecture,
                    platform: g.platform.map(str::to_owned),
                    memory_class: g.memory_class,
                    total_bytes: g.total_bytes,
                    free_bytes: g.free_bytes,
                })
                .collect(),
            nvlink_pairs: topology.nvlink_pairs.clone(),
        }
    }

    pub fn to_policy(&self) -> flare_helios::runtime_core::policy::GpuTopology {
        use flare_helios::runtime_core::policy::{GpuTopology, VisibleGpu};
        GpuTopology {
            gpus: self
                .gpus
                .iter()
                .map(|g| VisibleGpu {
                    ordinal: g.ordinal,
                    architecture: g.architecture,
                    platform: g.platform.as_deref().and_then(|slug| {
                        flare_helios::core::naming::PLATFORMS
                            .iter()
                            .copied()
                            .find(|&p| p == slug)
                    }),
                    memory_class: g.memory_class,
                    total_bytes: g.total_bytes,
                    free_bytes: g.free_bytes,
                })
                .collect(),
            nvlink_pairs: self.nvlink_pairs.clone(),
        }
    }
}

/// Serializable result of the isolated `hardware-plan` probe.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProbedHubPlan {
    pub platform: String,
    pub compatible_gpu_count: usize,
}

/// Pre-context device capabilities and host RAM observed inside a short-lived probe process.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProbedCapabilities {
    pub devices: Vec<DeviceCapability>,
    pub host_ram: Option<MemorySnapshot>,
    /// Driver or NVML probe error when device discovery failed, distinct from an empty mask.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub probe_error: Option<String>,
    /// Visible GPU topology and NVLink P2P pairs for zero-argument placement.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub topology: Option<ProbedTopology>,
}

/// Overlay CUDA driver-reported memory class and memory snapshots onto a CUDA-ordered topology.
fn overlay_device_capabilities(
    topo: &mut flare_helios::runtime_core::policy::GpuTopology,
    devices: &[DeviceCapability],
) {
    for gpu in &mut topo.gpus {
        if let Ok(idx) = usize::try_from(gpu.ordinal)
            && let Some(cap) = devices.get(idx)
            && cap.architecture == gpu.architecture
        {
            let was_unified = gpu.is_unified();
            gpu.memory_class = cap.memory_class;
            if cap.is_unified() || was_unified || gpu.total_bytes == 0 {
                gpu.total_bytes = cap.memory.total;
                gpu.free_bytes = cap.memory.free;
            }
        }
    }
}

/// Probe pre-context device capabilities and host RAM in the current process.
/// Intended for the hidden `device-capabilities` subprocess so neither NVML background threads nor
/// early `cuInit(0)` driver state enter the parent launcher before `environment::configure`.
pub fn probe_capabilities(ordinals: &[i32]) -> ProbedCapabilities {
    let (devices, probe_error) = match NativeResources::visible_device_capabilities(ordinals) {
        Ok(devices) => (devices, None),
        Err(err) => (Vec::new(), Some(err.to_string())),
    };
    let topology = if ordinals.is_empty() && !devices.is_empty() {
        flare::hardware::visible_gpu_topology()
            .ok()
            .filter(|topo| !topo.gpus.is_empty())
            .map(|mut topo| {
                overlay_device_capabilities(&mut topo, &devices);
                ProbedTopology::from_policy(&topo)
            })
    } else {
        None
    };
    ProbedCapabilities {
        devices,
        host_ram: host_ram_bytes(),
        probe_error,
        topology,
    }
}

/// Probe the Hub platform slug and compatible GPU count in the current process.
pub fn probe_hub_plan(requested_revision: Option<&str>) -> Result<ProbedHubPlan> {
    if let Some(rev) = requested_revision {
        let topology = flare::hardware::visible_gpu_topology()?;
        let count = topology
            .gpus
            .iter()
            .filter(|gpu| gpu.platform == Some(rev))
            .count();
        return Ok(ProbedHubPlan {
            platform: rev.to_owned(),
            compatible_gpu_count: count,
        });
    }
    let plan = flare::hardware::detect_hub_plan(None)?;
    Ok(ProbedHubPlan {
        platform: plan.platform.to_owned(),
        compatible_gpu_count: plan.compatible_gpu_count,
    })
}

struct PipeReader {
    rx: mpsc::Receiver<std::io::Result<Vec<u8>>>,
    handle: JoinHandle<()>,
}

fn drain_pipe(mut pipe: impl Read + Send + 'static) -> std::io::Result<PipeReader> {
    let (tx, rx) = mpsc::channel();
    let handle = std::thread::Builder::new().spawn(move || {
        let mut bytes = Vec::new();
        let result = pipe.read_to_end(&mut bytes).map(|_| bytes);
        let _ = tx.send(result);
    })?;
    Ok(PipeReader { rx, handle })
}

fn recv_pipe(
    reader: PipeReader,
    deadline: Instant,
    label: &str,
    stream: &str,
    status: ExitStatus,
) -> Result<Vec<u8>> {
    match reader
        .rx
        .recv_timeout(deadline.saturating_duration_since(Instant::now()))
    {
        Ok(Ok(bytes)) => {
            // The reader has already sent its final value; join so normal calls leave no threads.
            let _ = reader.handle.join();
            Ok(bytes)
        }
        Ok(Err(err)) => {
            let _ = reader.handle.join();
            Err(format!("{label} failed to read {stream} ({status}): {err}").into())
        }
        Err(mpsc::RecvTimeoutError::Timeout) => {
            Err(format!("{label} timed out draining {stream} ({status})").into())
        }
        Err(mpsc::RecvTimeoutError::Disconnected) => {
            let _ = reader.handle.join();
            Err(format!("{label} {stream} reader disconnected ({status})").into())
        }
    }
}

fn kill_and_reap(mut child: Child) {
    let _ = child.kill();
    let reap_deadline = Instant::now() + Duration::from_millis(50);
    loop {
        match child.try_wait() {
            Ok(Some(_)) | Err(_) => return,
            Ok(None) => {
                let remaining = reap_deadline.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(5).min(remaining));
            }
        }
    }
    // A driver call can delay process exit even after a kill request.
    let _ = std::thread::Builder::new().spawn(move || {
        let _ = child.wait();
    });
}

/// Runs a probe subprocess with an exit timeout and a bounded pipe drain.
/// Descendants can keep pipes open after the probe exits; both readers share one drain deadline.
fn run_probe(
    command: &mut Command,
    timeout: Duration,
    drain_grace: Duration,
    label: &str,
) -> Result<Output> {
    let mut child = command
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    let deadline = Instant::now() + timeout;
    let stdout = match child
        .stdout
        .take()
        .ok_or_else(|| std::io::Error::other("missing probe stdout pipe"))
        .and_then(drain_pipe)
    {
        Ok(reader) => reader,
        Err(err) => {
            kill_and_reap(child);
            return Err(err.into());
        }
    };
    let stderr = match child
        .stderr
        .take()
        .ok_or_else(|| std::io::Error::other("missing probe stderr pipe"))
        .and_then(drain_pipe)
    {
        Ok(reader) => reader,
        Err(err) => {
            kill_and_reap(child);
            return Err(err.into());
        }
    };
    let failure = loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                let drain_deadline = Instant::now() + drain_grace;
                let stdout_result = recv_pipe(stdout, drain_deadline, label, "stdout", status);
                let stderr_result = recv_pipe(stderr, drain_deadline, label, "stderr", status);
                return Ok(Output {
                    status,
                    stdout: stdout_result?,
                    stderr: stderr_result?,
                });
            }
            Ok(None) => {
                let remaining = deadline.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    break Err(
                        format!("{label} timed out after {}s", timeout.as_secs_f64()).into(),
                    );
                }
                std::thread::sleep(Duration::from_millis(10).min(remaining));
            }
            Err(err) => break Err(err.into()),
        }
    };
    kill_and_reap(child);
    failure
}

fn format_failure(label: &str, status: ExitStatus, stderr: &[u8]) -> String {
    match String::from_utf8_lossy(stderr).trim() {
        "" => format!("{label} failed: {status}"),
        detail => format!("{label} failed: {detail}"),
    }
}

/// Detect the Hub platform and compatible GPU count in a short-lived subprocess so NVML threads
/// stay out of the launcher process before `environment::configure`.
pub fn detect_hub_plan_isolated(requested_revision: Option<&str>) -> Result<ProbedHubPlan> {
    detect_hub_plan_with_exe(
        &std::env::current_exe()?,
        requested_revision,
        PROBE_TIMEOUT,
        DRAIN_GRACE,
    )
}

fn detect_hub_plan_with_exe(
    executable: &Path,
    requested_revision: Option<&str>,
    timeout: Duration,
    drain_grace: Duration,
) -> Result<ProbedHubPlan> {
    let mut command = Command::new(executable);
    command.arg("hardware-plan");
    if let Some(rev) = requested_revision {
        command.arg("--revision").arg(rev);
    }
    let label = "hardware detection";
    let output = run_probe(&mut command, timeout, drain_grace, label)?;
    if !output.status.success() {
        return Err(format_failure(label, output.status, &output.stderr).into());
    }
    Ok(serde_json::from_slice(&output.stdout)?)
}

/// Keep NVML's background threads out of the process that sets CUDA visibility.
pub fn detect_isolated(count: usize) -> Result<String> {
    detect_with_exe(&std::env::current_exe()?, count, PROBE_TIMEOUT, DRAIN_GRACE)
}

fn detect_with_exe(
    executable: &Path,
    count: usize,
    timeout: Duration,
    drain_grace: Duration,
) -> Result<String> {
    let mut command = Command::new(executable);
    command.arg("hardware-revision").arg(count.to_string());
    let label = "hardware detection";
    let output = run_probe(&mut command, timeout, drain_grace, label)?;
    if !output.status.success() {
        return Err(format_failure(label, output.status, &output.stderr).into());
    }
    Ok(String::from_utf8(output.stdout)?.trim().to_owned())
}

/// Keep NVML's background threads and any fallback `cuInit(0)` driver state out of the launcher
/// process before `environment::configure` finalizes `CUDA_VISIBLE_DEVICES`.
pub fn probe_capabilities_isolated(ordinals: &[i32]) -> Result<ProbedCapabilities> {
    probe_capabilities_with_exe(&std::env::current_exe()?, ordinals, PROBE_TIMEOUT)
}

fn probe_capabilities_with_exe(
    executable: &Path,
    ordinals: &[i32],
    timeout: Duration,
) -> Result<ProbedCapabilities> {
    let mut command = Command::new(executable);
    command.arg("device-capabilities");
    for ordinal in ordinals {
        command.arg(ordinal.to_string());
    }
    let label = "device capability detection";
    let output = run_probe(&mut command, timeout, DRAIN_GRACE, label)?;
    if !output.status.success() {
        return Err(format_failure(label, output.status, &output.stderr).into());
    }
    Ok(serde_json::from_slice(&output.stdout)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probed_capabilities_round_trip_json() {
        let sample = ProbedCapabilities {
            devices: vec![DeviceCapability {
                architecture: [12, 1],
                memory_class: DeviceMemoryClass::UnifiedShared,
                memory: MemorySnapshot {
                    free: 112 << 30,
                    total: 128 << 30,
                },
                multi_processor_count: Some(48),
            }],
            host_ram: Some(MemorySnapshot {
                free: 112 << 30,
                total: 128 << 30,
            }),
            probe_error: None,
            topology: None,
        };
        let encoded = serde_json::to_vec(&sample).unwrap();
        let value: serde_json::Value = serde_json::from_slice(&encoded).unwrap();
        assert!(value.get("probe_error").is_none());
        let decoded: ProbedCapabilities = serde_json::from_slice(&encoded).unwrap();
        assert_eq!(decoded, sample);
        let mut legacy = value;
        legacy["devices"][0]
            .as_object_mut()
            .unwrap()
            .remove("memory_class");
        let legacy: ProbedCapabilities = serde_json::from_value(legacy).unwrap();
        assert_eq!(legacy.devices[0].memory_class, DeviceMemoryClass::Discrete);

        let with_err = ProbedCapabilities {
            devices: Vec::new(),
            host_ram: sample.host_ram,
            probe_error: Some("cuInit failed".into()),
            topology: None,
        };
        let decoded_err: ProbedCapabilities =
            serde_json::from_slice(&serde_json::to_vec(&with_err).unwrap()).unwrap();
        assert_eq!(decoded_err, with_err);
    }

    #[test]
    fn probe_capabilities_with_exe_reports_spawn_exit_json_and_timeout_errors() {
        let missing = probe_capabilities_with_exe(
            Path::new("/nonexistent-flare-probe-binary"),
            &[0],
            Duration::from_secs(1),
        );
        assert!(missing.is_err());

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;

            let dir = tempfile::tempdir().unwrap();
            let write_script = |name: &str, body: &str| {
                let path = dir.path().join(name);
                std::fs::write(&path, format!("#!/bin/sh\n{body}\n")).unwrap();
                std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o700)).unwrap();
                path
            };

            let failing = write_script("fail.sh", "echo 'driver fault' >&2; exit 2");
            let silent = write_script("silent.sh", "exit 7");
            let bad_json = write_script("bad_json.sh", "printf 'not-json'");
            let hanging = write_script("hang.sh", "sleep 3");
            let waiting = write_script("wait.sh", "sleep 3 &\nwait");
            let exited = write_script("exit.sh", "sleep 3 &\nexit 0");
            let exited_fail = write_script("exit_fail.sh", "sleep 3 &\nexit 9");
            let detect = write_script(
                "detect.sh",
                r#"case "$#:$1:$2:$3" in
    3:hardware-plan:--revision:gb202) echo '{"platform":"gb202","compatible_gpu_count":2}' ;;
    2:hardware-revision:2:) echo ' gb202 ' ;;
    *) exit 2 ;;
esac"#,
            );

            let timeout = Duration::from_secs(5);
            let short = Duration::from_millis(100);
            let err = probe_capabilities_with_exe(&failing, &[0], timeout)
                .unwrap_err()
                .to_string();
            assert!(err.contains("driver fault"), "{err}");
            assert!(probe_capabilities_with_exe(&bad_json, &[0], timeout).is_err());

            for script in [&hanging, &waiting] {
                let started = Instant::now();
                let timeout_err = probe_capabilities_with_exe(script, &[0], short)
                    .unwrap_err()
                    .to_string();
                assert!(timeout_err.contains("timed out"), "{timeout_err}");
                assert!(started.elapsed() < Duration::from_secs(2), "{script:?}");
            }

            for (script, expected_status) in [
                (&exited, "exit status: 0"),
                (&exited_fail, "exit status: 9"),
            ] {
                let started = Instant::now();
                let err = run_probe(
                    &mut Command::new(script),
                    Duration::from_secs(2),
                    short,
                    "hardware detection",
                )
                .unwrap_err();
                assert_eq!(
                    err.to_string(),
                    format!("hardware detection timed out draining stdout ({expected_status})")
                );
                assert!(started.elapsed() < Duration::from_secs(2), "{script:?}");
            }

            let started = Instant::now();
            let err = detect_hub_plan_with_exe(&hanging, None, short, DRAIN_GRACE).unwrap_err();
            assert_eq!(err.to_string(), "hardware detection timed out after 0.1s");
            assert!(started.elapsed() < Duration::from_secs(2));

            let started = Instant::now();
            let err = detect_with_exe(&hanging, 2, short, DRAIN_GRACE).unwrap_err();
            assert_eq!(err.to_string(), "hardware detection timed out after 0.1s");
            assert!(started.elapsed() < Duration::from_secs(2));

            let plan =
                detect_hub_plan_with_exe(&detect, Some("gb202"), timeout, DRAIN_GRACE).unwrap();
            assert_eq!(plan.platform, "gb202");
            assert_eq!(plan.compatible_gpu_count, 2);
            assert_eq!(
                detect_with_exe(&detect, 2, timeout, DRAIN_GRACE).unwrap(),
                "gb202"
            );

            for (script, detail) in [(&failing, "driver fault"), (&silent, "exit status: 7")] {
                let expected = format!("hardware detection failed: {detail}");
                let err = detect_hub_plan_with_exe(script, None, timeout, DRAIN_GRACE).unwrap_err();
                assert_eq!(err.to_string(), expected);
                let err = detect_with_exe(script, 2, timeout, DRAIN_GRACE).unwrap_err();
                assert_eq!(err.to_string(), expected);
            }
        }
    }

    #[test]
    fn overlay_device_capabilities_matches_cuda_fastest_first_order_and_guards_architecture() {
        use flare_helios::runtime_core::policy::{GpuTopology, VisibleGpu};

        // CUDA FASTEST_FIRST order: ordinal 0 is discrete SM12.0, ordinal 1 is integrated SM12.1.
        let mut topo = GpuTopology {
            gpus: vec![
                VisibleGpu {
                    ordinal: 0,
                    architecture: [12, 0],
                    platform: Some("gb202"),
                    memory_class: DeviceMemoryClass::Discrete,
                    total_bytes: 32 << 30,
                    free_bytes: 31 << 30,
                },
                VisibleGpu {
                    ordinal: 1,
                    architecture: [12, 1],
                    platform: Some("gb10"),
                    memory_class: DeviceMemoryClass::Discrete,
                    total_bytes: 0,
                    free_bytes: 0,
                },
            ],
            nvlink_pairs: Vec::new(),
        };
        let devices = vec![
            DeviceCapability {
                architecture: [12, 0],
                memory_class: DeviceMemoryClass::Discrete,
                memory: MemorySnapshot {
                    free: 31 << 30,
                    total: 32 << 30,
                },
                multi_processor_count: Some(170),
            },
            DeviceCapability {
                architecture: [12, 1],
                memory_class: DeviceMemoryClass::UnifiedShared,
                memory: MemorySnapshot {
                    free: 112 << 30,
                    total: 128 << 30,
                },
                multi_processor_count: Some(48),
            },
        ];
        overlay_device_capabilities(&mut topo, &devices);
        assert!(!topo.gpus[0].is_unified());
        assert_eq!(topo.gpus[0].total_bytes, 32 << 30);
        assert!(topo.gpus[1].is_unified());
        assert_eq!(topo.gpus[1].memory_class, DeviceMemoryClass::UnifiedShared);
        let bytes = serde_json::to_vec(&ProbedTopology::from_policy(&topo)).unwrap();
        let round_trip: ProbedTopology = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(round_trip.to_policy(), topo);
        assert_eq!(topo.gpus[1].total_bytes, 128 << 30);
        assert_eq!(topo.gpus[1].free_bytes, 112 << 30);

        // Even if a caller passes a mismatched device slice, architecture guard prevents stamping
        // unified/memory metadata onto the wrong GPU.
        let swapped = vec![devices[1], devices[0]];
        let mut mismatch = GpuTopology {
            gpus: vec![VisibleGpu {
                ordinal: 0,
                architecture: [8, 6],
                platform: None,
                memory_class: DeviceMemoryClass::Discrete,
                total_bytes: 12 << 30,
                free_bytes: 10 << 30,
            }],
            nvlink_pairs: Vec::new(),
        };
        overlay_device_capabilities(&mut mismatch, &swapped);
        assert!(!mismatch.gpus[0].is_unified());
        assert_eq!(mismatch.gpus[0].total_bytes, 12 << 30);

        // When NVML memory query fails on a discrete GPU, `visible_gpu_topology` tentatively marks
        // unified memory with host RAM; overlaying a discrete `DeviceCapability` must replace
        // those host-RAM totals with the GPU's actual VRAM instead of leaving host RAM behind.
        let mut nvml_failed_discrete = GpuTopology {
            gpus: vec![
                VisibleGpu {
                    ordinal: 0,
                    architecture: [12, 0],
                    platform: Some("gb202"),
                    memory_class: DeviceMemoryClass::UnifiedDedicated,
                    total_bytes: 256 << 30,
                    free_bytes: 240 << 30,
                },
                VisibleGpu {
                    ordinal: 1,
                    architecture: [12, 0],
                    platform: Some("gb202"),
                    memory_class: DeviceMemoryClass::Discrete,
                    total_bytes: 0,
                    free_bytes: 0,
                },
                VisibleGpu {
                    ordinal: 2,
                    architecture: [12, 0],
                    platform: Some("gb202"),
                    memory_class: DeviceMemoryClass::Discrete,
                    total_bytes: 32 << 30,
                    free_bytes: 18 << 30,
                },
            ],
            nvlink_pairs: Vec::new(),
        };
        let discrete_caps = vec![
            DeviceCapability {
                architecture: [12, 0],
                memory_class: DeviceMemoryClass::Discrete,
                memory: MemorySnapshot {
                    free: 23 << 30,
                    total: 24 << 30,
                },
                multi_processor_count: Some(170),
            },
            DeviceCapability {
                architecture: [12, 0],
                memory_class: DeviceMemoryClass::Discrete,
                memory: MemorySnapshot {
                    free: 24 << 30,
                    total: 24 << 30,
                },
                multi_processor_count: Some(170),
            },
            DeviceCapability {
                architecture: [12, 0],
                memory_class: DeviceMemoryClass::Discrete,
                memory: MemorySnapshot {
                    free: 32 << 30,
                    total: 32 << 30,
                },
                multi_processor_count: Some(170),
            },
        ];
        overlay_device_capabilities(&mut nvml_failed_discrete, &discrete_caps);
        assert!(!nvml_failed_discrete.gpus[0].is_unified());
        assert_eq!(nvml_failed_discrete.gpus[0].total_bytes, 24 << 30);
        assert_eq!(nvml_failed_discrete.gpus[0].free_bytes, 23 << 30);
        assert!(!nvml_failed_discrete.gpus[1].is_unified());
        assert_eq!(nvml_failed_discrete.gpus[1].total_bytes, 24 << 30);
        assert_eq!(nvml_failed_discrete.gpus[1].free_bytes, 24 << 30);
        // Healthy discrete NVML entry retains its observed NVML `free_bytes` instead of adopting
        // a CUDA-fallback `free == total` snapshot.
        assert_eq!(nvml_failed_discrete.gpus[2].total_bytes, 32 << 30);
        assert_eq!(nvml_failed_discrete.gpus[2].free_bytes, 18 << 30);
    }
}
