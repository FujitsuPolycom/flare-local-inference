/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! The manager's shared-memory regions, mapped and registered by the client.
//!
//! Windows are slices of these regions. The protocol, not the type system,
//! decides which side may touch a window at any moment, so slices are handed
//! out only for the span of one check, hash or copy submission.

use flare_eos as os;

use crate::{Error, Registration, Result};

use super::wire;

enum Owner {
    #[cfg(unix)]
    Mapped,
    /// Private anonymous memory this process owns: the staging of a session
    /// without shared memory.
    Anonymous,
    #[cfg(test)]
    Heap,
}

/// One mapped region. Dropping it unregisters the range, then unmaps it.
pub(crate) struct Region {
    // Declared first so it drops first: unregister before unmapping.
    registration: Option<Box<dyn Registration>>,
    base: usize,
    len: usize,
    owner: Owner,
}

const SHM_ROOT: &str = "/dev/shm/selene";
const SHM_ROOT_PREFIX: &str = "/dev/shm/selene/";

/// Validate POSIX shared-memory path syntax and return the relative path
/// components under `/dev/shm/selene` without OS-dependent `Path` parsing.
pub(crate) fn validate_shm_path_syntax(path: &str) -> std::result::Result<Vec<&str>, String> {
    if path.is_empty() || path.contains('\0') {
        return Err("shared memory path is empty or contains NUL".into());
    }
    if !path.starts_with('/') {
        return Err(format!("shared memory path {path} must be absolute"));
    }
    if path
        .split('/')
        .any(|segment| segment == "." || segment == "..")
    {
        return Err(format!(
            "shared memory path {path} must not contain '.' or '..' components"
        ));
    }
    let Some(remainder) = path.strip_prefix(SHM_ROOT_PREFIX) else {
        return Err(format!(
            "shared memory path {path} must be under {SHM_ROOT}"
        ));
    };
    if remainder.is_empty() {
        return Err(format!("shared memory path {path} has no file name"));
    }
    let components: Vec<&str> = remainder.split('/').collect();
    if components.iter().any(|segment| segment.is_empty()) {
        return Err(format!(
            "shared memory path {path} must not contain empty path components"
        ));
    }
    Ok(components)
}

#[cfg(unix)]
fn validate_root_dir_mode(mode: u32, uid: u32, euid: u32) -> Result<()> {
    if (mode & (libc::S_IFMT as u32)) != (libc::S_IFDIR as u32) {
        return Err(Error::new(format!("{SHM_ROOT} is not a directory")));
    }
    let sticky_root = uid == 0 && (mode & (libc::S_ISVTX as u32)) != 0;
    if uid != euid && !sticky_root {
        return Err(Error::new(format!(
            "{SHM_ROOT} is owned by uid {uid}, expected {euid}"
        )));
    }
    Ok(())
}

#[cfg(unix)]
fn validate_subdir_mode(mode: u32, uid: u32, comp: &str, euid: u32) -> Result<()> {
    if (mode & (libc::S_IFMT as u32)) != (libc::S_IFDIR as u32) {
        return Err(Error::new(format!(
            "shared memory parent {comp} is not a directory"
        )));
    }
    if uid != euid {
        return Err(Error::new(format!(
            "shared memory directory {comp} is owned by uid {uid}, expected {euid}"
        )));
    }
    if (mode & 0o022) != 0 {
        return Err(Error::new(format!(
            "shared memory directory {comp} has unsafe mode {:o} (group/world writable)",
            mode & 0o7777
        )));
    }
    Ok(())
}

#[cfg(unix)]
fn validate_shm_file_mode(mode: u32, uid: u32, path: &str, euid: u32) -> Result<()> {
    if (mode & (libc::S_IFMT as u32)) != (libc::S_IFREG as u32) {
        return Err(Error::new(format!(
            "shared memory {path} is not a regular file"
        )));
    }
    if uid != euid {
        return Err(Error::new(format!(
            "shared memory {path} is owned by uid {uid}, expected {euid}"
        )));
    }
    if (mode & 0o022) != 0 {
        return Err(Error::new(format!(
            "shared memory {path} has unsafe mode {:o} (group/world writable)",
            mode & 0o7777
        )));
    }
    Ok(())
}

fn validate_region_len(
    bytes: u64,
    empty_msg: &'static str,
    large_msg: &'static str,
) -> Result<usize> {
    if bytes == 0 {
        return Err(Error::new(empty_msg));
    }
    let len = usize::try_from(bytes).map_err(|_| Error::new(large_msg))?;
    if len > isize::MAX as usize {
        return Err(Error::new(large_msg));
    }
    Ok(len)
}

#[cfg(unix)]
fn stat_fd(fd: std::os::fd::RawFd, label: &str) -> Result<libc::stat> {
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    if unsafe { libc::fstat(fd, &mut st) } != 0 {
        return Err(Error::caused_by(
            format!("cannot stat {label}"),
            std::io::Error::last_os_error(),
        ));
    }
    Ok(st)
}

#[cfg(unix)]
fn open_shm_file_anchored(path: &str) -> Result<std::fs::File> {
    use std::{
        ffi::CString,
        os::fd::{AsRawFd, FromRawFd, OwnedFd},
    };

    let components = validate_shm_path_syntax(path).map_err(Error::new)?;
    let (file_name, dir_components) = components
        .split_last()
        .ok_or_else(|| Error::new(format!("shared memory path {path} has no file name")))?;

    let euid = unsafe { libc::geteuid() };
    let root_cstr =
        CString::new(SHM_ROOT).map_err(|_| Error::new("shared memory root contains NUL"))?;
    let root_fd = unsafe {
        libc::open(
            root_cstr.as_ptr(),
            libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
        )
    };
    if root_fd < 0 {
        return Err(Error::caused_by(
            format!("cannot open {SHM_ROOT}"),
            std::io::Error::last_os_error(),
        ));
    }
    let mut cur_dir = unsafe { OwnedFd::from_raw_fd(root_fd) };
    let root_stat = stat_fd(cur_dir.as_raw_fd(), SHM_ROOT)?;
    validate_root_dir_mode(root_stat.st_mode as u32, root_stat.st_uid, euid)?;

    for &comp in dir_components {
        let c_comp = CString::new(comp)
            .map_err(|_| Error::new(format!("shared memory component {comp} contains NUL")))?;
        let next_fd = unsafe {
            libc::openat(
                cur_dir.as_raw_fd(),
                c_comp.as_ptr(),
                libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
            )
        };
        if next_fd < 0 {
            return Err(Error::caused_by(
                format!("cannot open shared memory directory {comp} under {path}"),
                std::io::Error::last_os_error(),
            ));
        }
        let next_dir = unsafe { OwnedFd::from_raw_fd(next_fd) };
        let dir_stat = stat_fd(next_dir.as_raw_fd(), comp)?;
        validate_subdir_mode(dir_stat.st_mode as u32, dir_stat.st_uid, comp, euid)?;
        cur_dir = next_dir;
    }

    let c_file = CString::new(*file_name)
        .map_err(|_| Error::new(format!("shared memory path {path} contains NUL")))?;
    let file_fd = unsafe {
        libc::openat(
            cur_dir.as_raw_fd(),
            c_file.as_ptr(),
            libc::O_RDWR | libc::O_NOFOLLOW | libc::O_CLOEXEC | libc::O_NONBLOCK,
        )
    };
    if file_fd < 0 {
        return Err(Error::caused_by(
            format!("cannot open shared memory {path}"),
            std::io::Error::last_os_error(),
        ));
    }
    Ok(unsafe { std::fs::File::from_raw_fd(file_fd) })
}

#[cfg(unix)]
fn open_validated_shm_file(path: &str, bytes: u64) -> Result<(std::fs::File, usize, (u64, u64))> {
    use std::os::unix::fs::MetadataExt;

    let len = validate_region_len(
        bytes,
        "shared region cannot be empty",
        "shared region too large",
    )?;
    let file = open_shm_file_anchored(path)?;
    let metadata = file
        .metadata()
        .map_err(|e| Error::caused_by(format!("cannot stat {path}"), e))?;
    let euid = unsafe { libc::geteuid() };
    validate_shm_file_mode(metadata.mode(), metadata.uid(), path, euid)?;
    let size = metadata.len();
    if size < bytes {
        return Err(Error::new(format!(
            "shared memory {path} has {size} bytes, expected {bytes}"
        )));
    }
    Ok((file, len, (metadata.dev(), metadata.ino())))
}

impl Region {
    #[cfg(unix)]
    fn map_open_file(path: &str, file: &std::fs::File, len: usize) -> Result<Self> {
        let address = crate::shared::region::map_file(file, len)
            .map_err(|e| Error::caused_by(format!("cannot map shared memory {path}"), e))?;
        Ok(Self {
            registration: None,
            base: address as usize,
            len,
            owner: Owner::Mapped,
        })
    }

    /// Map `bytes` of the file at `path` shared and writable. The file must
    /// exist and be at least that long; the client never creates, truncates or
    /// unlinks it.
    #[cfg(all(test, unix))]
    pub(crate) fn map(path: &str, bytes: u64) -> Result<Self> {
        let (file, len, _) = open_validated_shm_file(path, bytes)?;
        Self::map_open_file(path, &file, len)
    }

    #[cfg(not(unix))]
    pub(crate) fn map(_path: &str, _bytes: u64) -> Result<Self> {
        Err(Error::new("shared memory needs a Unix host"))
    }

    /// `bytes` of zeroed private memory.
    pub(crate) fn anonymous(bytes: usize) -> Result<Self> {
        let len = validate_region_len(
            bytes as u64,
            "a staging region needs some bytes",
            "staging region too large",
        )?;
        let base = os::map_host(len)
            .map_err(|e| Error::caused_by("cannot map the data channel's staging memory", e))?;
        Ok(Self {
            registration: None,
            base,
            len,
            owner: Owner::Anonymous,
        })
    }

    /// A zeroed private region, for tests.
    #[cfg(test)]
    pub(crate) fn heap(bytes: usize) -> Self {
        let base = os::allocate_aligned(bytes).unwrap();
        unsafe { std::ptr::write_bytes(base as *mut u8, 0, bytes) };
        Self {
            registration: None,
            base,
            len: bytes,
            owner: Owner::Heap,
        }
    }

    pub(crate) fn register(
        &mut self,
        registrar: &dyn crate::HostRegistrar,
        context: usize,
    ) -> Result<()> {
        if self.registration.is_some() {
            return Err(Error::new("shared memory region is already registered"));
        }
        self.registration = Some(registrar.register(context, self.base, self.len)?);
        Ok(())
    }

    pub(crate) fn base(&self) -> usize {
        self.base
    }

    pub(crate) fn len(&self) -> usize {
        self.len
    }

    /// The address of `[offset, offset + len)` if it lies inside the region.
    pub(crate) fn address(&self, offset: u64, len: u64) -> Option<usize> {
        let end = usize::try_from(offset.checked_add(len)?).ok()?;
        if end > self.len {
            return None;
        }
        self.base.checked_add(end)?;
        Some(self.base + offset as usize)
    }

    fn window(&self, offset: u64, len: u64) -> Option<(usize, usize)> {
        let len_usize = usize::try_from(len)
            .ok()
            .filter(|&n| n <= isize::MAX as usize)?;
        let address = self.address(offset, len)?;
        Some((address, len_usize))
    }

    /// The bytes of a window the caller owns under the protocol.
    pub(crate) fn bytes(&self, offset: u64, len: u64) -> Option<&[u8]> {
        let (address, len_usize) = self.window(offset, len)?;
        Some(unsafe { std::slice::from_raw_parts(address as *const u8, len_usize) })
    }

    /// Mutable access, to fill a window in tests.
    #[cfg(test)]
    #[allow(clippy::mut_from_ref)]
    pub(crate) fn bytes_mut(&self, offset: u64, len: u64) -> Option<&mut [u8]> {
        let (address, len_usize) = self.window(offset, len)?;
        Some(unsafe { std::slice::from_raw_parts_mut(address as *mut u8, len_usize) })
    }
}

impl Drop for Region {
    fn drop(&mut self) {
        self.registration.take();
        match self.owner {
            #[cfg(unix)]
            Owner::Mapped => unsafe {
                libc::munmap(self.base as *mut _, self.len);
            },
            // SAFETY: made by `map_host`, unregistered just above, referenced by nothing else.
            Owner::Anonymous => unsafe { os::unmap_host(self.base, self.len) },
            #[cfg(test)]
            Owner::Heap => unsafe { os::free_aligned(self.base, self.len) },
        }
    }
}

unsafe impl Send for Region {}
unsafe impl Sync for Region {}

/// The two regions of a session.
pub(crate) struct Regions {
    pub(crate) arena: Region,
    pub(crate) staging: Region,
}

impl Regions {
    #[cfg(unix)]
    pub(crate) fn map(shared: &wire::SharedMemory) -> Result<Self> {
        let (arena_file, arena_len, arena_id) =
            open_validated_shm_file(&shared.arena_path, shared.arena_bytes)?;
        let (staging_file, staging_len, staging_id) =
            open_validated_shm_file(&shared.staging_path, shared.staging_bytes)?;
        if arena_id == staging_id {
            return Err(Error::new(
                "arena and staging shared memory must be distinct files",
            ));
        }
        Ok(Self {
            arena: Region::map_open_file(&shared.arena_path, &arena_file, arena_len)?,
            staging: Region::map_open_file(&shared.staging_path, &staging_file, staging_len)?,
        })
    }

    #[cfg(not(unix))]
    pub(crate) fn map(shared: &wire::SharedMemory) -> Result<Self> {
        Ok(Self {
            arena: Region::map(&shared.arena_path, shared.arena_bytes)?,
            staging: Region::map(&shared.staging_path, shared.staging_bytes)?,
        })
    }

    pub(crate) fn get(&self, region: wire::Region) -> Option<&Region> {
        match crate::shared::region::Region::from_u8(region as u8)? {
            crate::shared::region::Region::Arena => Some(&self.arena),
            crate::shared::region::Region::Staging => Some(&self.staging),
        }
    }
}

/// What the first connect attached this process to. It is decided once, while registration is
/// open, and every later connect must find the same.
pub(crate) enum Attachment {
    /// The manager's shared files, mapped and registered.
    Shm {
        shared: wire::SharedMemory,
        regions: std::sync::Arc<Regions>,
    },
    /// This process's own registered staging, for a manager on another host.
    Net,
}

#[cfg(test)]
mod syntax_tests {
    use super::*;

    #[test]
    fn validate_shm_path_syntax_checks_posix_root_and_segments() {
        assert_eq!(
            validate_shm_path_syntax("/dev/shm/selene/pool-a/arena").unwrap(),
            vec!["pool-a", "arena"]
        );
        for bad in [
            "",
            "dev/shm/selene/pool-a/arena",
            "/dev/shm/selene",
            "/dev/shm/selene/",
            "/dev/shm/selene-other/arena",
            "/dev/shm/selene/pool-a/",
            "/dev/shm/selene/pool-a//arena",
            "/dev/shm/selene/./arena",
            "/dev/shm/selene/pool-a/../arena",
            "/dev/shm/selene/pool-a/arena\0extra",
            "/etc/passwd",
        ] {
            assert!(
                validate_shm_path_syntax(bad).is_err(),
                "expected syntax rejection for {bad:?}"
            );
        }
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::path::PathBuf;

    struct DirGuard(PathBuf);
    impl Drop for DirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn region_map_rejects_symlinks_traversal_and_outside_paths_and_maps_regular_file() {
        use std::os::unix::fs::DirBuilderExt;

        let _ = std::fs::DirBuilder::new().mode(0o700).create(SHM_ROOT);
        let dir = std::path::Path::new(SHM_ROOT).join(format!(
            "selene-shm-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::DirBuilder::new()
            .mode(0o700)
            .recursive(true)
            .create(&dir)
            .unwrap();
        let _guard = DirGuard(dir.clone());

        let sub = dir.join("sub");
        std::fs::DirBuilder::new().mode(0o700).create(&sub).unwrap();
        let target = sub.join("arena");
        std::fs::write(&target, vec![0u8; 4096]).unwrap();
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&target, std::fs::Permissions::from_mode(0o600)).unwrap();
        let symlink = dir.join("arena-link");
        std::os::unix::fs::symlink(&target, &symlink).unwrap();
        let dir_symlink = dir.join("sub-link");
        std::os::unix::fs::symlink(&sub, &dir_symlink).unwrap();

        assert!(Region::map(symlink.to_str().unwrap(), 4096).is_err());
        assert!(Region::map(dir_symlink.join("arena").to_str().unwrap(), 4096).is_err());
        assert!(Region::map(&format!("{}/../{}", dir.display(), "arena"), 4096).is_err());
        assert!(Region::map("/etc/passwd", 64).is_err());

        let mapped = Region::map(target.to_str().unwrap(), 4096).unwrap();
        assert_eq!(mapped.len(), 4096);
    }

    #[test]
    fn mode_validators_enforce_ownership_and_permissions() {
        let dir = libc::S_IFDIR as u32;
        let reg = libc::S_IFREG as u32;
        let euid = 1000u32;

        // Root directory: matches `selene-manager/src/local.rs` (euid-owned preserving
        // existing mode such as 0o775/0o770 under umask 0002, or sticky root-owned 1777).
        assert!(validate_root_dir_mode(dir | 0o700, euid, euid).is_ok());
        assert!(validate_root_dir_mode(dir | 0o755, euid, euid).is_ok());
        assert!(validate_root_dir_mode(dir | 0o775, euid, euid).is_ok());
        assert!(validate_root_dir_mode(dir | 0o770, euid, euid).is_ok());
        assert!(validate_root_dir_mode(dir | 0o1777, euid, euid).is_ok());
        assert!(validate_root_dir_mode(dir | 0o1777, 0, euid).is_ok());
        assert!(validate_root_dir_mode(dir | 0o755, 0, euid).is_err());
        assert!(validate_root_dir_mode(dir | 0o777, 0, euid).is_err());
        assert!(validate_root_dir_mode(dir | 0o1777, euid + 1, euid).is_err());
        assert!(validate_root_dir_mode(dir | 0o700, euid + 1, euid).is_err());
        assert!(validate_root_dir_mode(reg | 0o700, euid, euid).is_err());

        // Subdirectories: must be euid-owned directories without group/world write bits.
        assert!(validate_subdir_mode(dir | 0o700, euid, "pool", euid).is_ok());
        assert!(validate_subdir_mode(dir | 0o755, euid, "pool", euid).is_ok());
        assert!(validate_subdir_mode(dir | 0o770, euid, "pool", euid).is_err());
        assert!(validate_subdir_mode(dir | 0o702, euid, "pool", euid).is_err());
        assert!(validate_subdir_mode(dir | 0o700, euid + 1, "pool", euid).is_err());
        assert!(validate_subdir_mode(reg | 0o700, euid, "pool", euid).is_err());

        // Backing files: must be euid-owned regular files without group/world write bits.
        assert!(validate_shm_file_mode(reg | 0o600, euid, "arena", euid).is_ok());
        assert!(validate_shm_file_mode(reg | 0o644, euid, "arena", euid).is_ok());
        assert!(validate_shm_file_mode(reg | 0o660, euid, "arena", euid).is_err());
        assert!(validate_shm_file_mode(reg | 0o602, euid, "arena", euid).is_err());
        assert!(validate_shm_file_mode(reg | 0o600, euid + 1, "arena", euid).is_err());
        assert!(validate_shm_file_mode(dir | 0o600, euid, "arena", euid).is_err());
    }

    #[test]
    fn region_map_rejects_unsafe_modes_short_and_oversized_and_regions_reject_aliases() {
        use std::os::unix::fs::{DirBuilderExt, PermissionsExt};

        let _ = std::fs::DirBuilder::new().mode(0o700).create(SHM_ROOT);
        let dir = std::path::Path::new(SHM_ROOT).join(format!(
            "selene-shm-guard-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::DirBuilder::new()
            .mode(0o700)
            .recursive(true)
            .create(&dir)
            .unwrap();
        let _guard = DirGuard(dir.clone());

        let arena = dir.join("arena");
        let staging = dir.join("staging");
        let hardlink = dir.join("staging-alias");
        std::fs::write(&arena, vec![0x11u8; 4096]).unwrap();
        std::fs::write(&staging, vec![0x22u8; 4096]).unwrap();
        std::fs::set_permissions(&arena, std::fs::Permissions::from_mode(0o600)).unwrap();
        std::fs::set_permissions(&staging, std::fs::Permissions::from_mode(0o600)).unwrap();
        std::fs::hard_link(&arena, &hardlink).unwrap();

        // Reject empty, short, and > isize::MAX map sizes.
        assert!(
            Region::map(arena.to_str().unwrap(), 0)
                .err()
                .unwrap()
                .to_string()
                .contains("cannot be empty")
        );
        assert!(
            Region::map(arena.to_str().unwrap(), 8192)
                .err()
                .unwrap()
                .to_string()
                .contains("expected 8192")
        );
        assert!(
            Region::map(arena.to_str().unwrap(), (isize::MAX as u64) + 1)
                .err()
                .unwrap()
                .to_string()
                .contains("too large")
        );

        // Reject group-writable or world-writable backing files.
        std::fs::set_permissions(&arena, std::fs::Permissions::from_mode(0o660)).unwrap();
        assert!(Region::map(arena.to_str().unwrap(), 4096).is_err());
        std::fs::set_permissions(&arena, std::fs::Permissions::from_mode(0o600)).unwrap();

        // Reject group-writable parent directory.
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o770)).unwrap();
        assert!(Region::map(arena.to_str().unwrap(), 4096).is_err());
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700)).unwrap();

        // Reject Regions::map when arena and staging point to the same path or hardlink.
        let same_path = wire::SharedMemory {
            arena_path: arena.to_str().unwrap().to_owned(),
            arena_bytes: 4096,
            staging_path: arena.to_str().unwrap().to_owned(),
            staging_bytes: 4096,
            regions_generation: 1,
        };
        assert!(
            Regions::map(&same_path)
                .err()
                .unwrap()
                .to_string()
                .contains("distinct files")
        );

        let hardlinked = wire::SharedMemory {
            arena_path: arena.to_str().unwrap().to_owned(),
            arena_bytes: 4096,
            staging_path: hardlink.to_str().unwrap().to_owned(),
            staging_bytes: 4096,
            regions_generation: 1,
        };
        assert!(
            Regions::map(&hardlinked)
                .err()
                .unwrap()
                .to_string()
                .contains("distinct files")
        );

        // Distinct files map cleanly and stay isolated.
        let distinct = wire::SharedMemory {
            arena_path: arena.to_str().unwrap().to_owned(),
            arena_bytes: 4096,
            staging_path: staging.to_str().unwrap().to_owned(),
            staging_bytes: 4096,
            regions_generation: 1,
        };
        let regions = Regions::map(&distinct).unwrap();
        assert_eq!(
            regions
                .get(wire::Region::Arena)
                .unwrap()
                .bytes(0, 4)
                .unwrap(),
            &[0x11; 4]
        );
        assert_eq!(
            regions
                .get(wire::Region::Staging)
                .unwrap()
                .bytes(0, 4)
                .unwrap(),
            &[0x22; 4]
        );
        assert!(regions.get(wire::Region::Unspecified).is_none());
    }
}

#[cfg(test)]
mod cross_platform_tests {
    use super::*;

    #[test]
    fn region_anonymous_bounds_and_double_register_guards() {
        use std::sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        };

        struct CountingReg(Arc<AtomicUsize>);
        impl Registration for CountingReg {
            fn device_address(&self) -> u64 {
                0
            }
        }
        impl Drop for CountingReg {
            fn drop(&mut self) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }

        struct MockRegistrar {
            calls: Arc<AtomicUsize>,
            drops: Arc<AtomicUsize>,
        }
        impl crate::HostRegistrar for MockRegistrar {
            fn register(
                &self,
                _context: usize,
                _address: usize,
                _bytes: usize,
            ) -> Result<Box<dyn Registration>> {
                self.calls.fetch_add(1, Ordering::SeqCst);
                Ok(Box::new(CountingReg(self.drops.clone())))
            }

            fn map_split(
                &self,
                _requests: &[(usize, i32, usize)],
            ) -> Result<Box<dyn crate::SplitMapping>> {
                Err(Error::new("unused"))
            }
        }

        assert_eq!(
            validate_region_len(0, "empty", "too large")
                .unwrap_err()
                .to_string(),
            "empty"
        );
        assert_eq!(validate_region_len(1, "empty", "too large").unwrap(), 1);
        assert_eq!(
            validate_region_len(isize::MAX as u64, "empty", "too large").unwrap(),
            isize::MAX as usize
        );
        assert_eq!(
            validate_region_len((isize::MAX as u64) + 1, "empty", "too large")
                .unwrap_err()
                .to_string(),
            "too large"
        );
        assert_eq!(
            validate_region_len(u64::MAX, "empty", "too large")
                .unwrap_err()
                .to_string(),
            "too large"
        );

        assert!(
            Region::anonymous(0)
                .err()
                .unwrap()
                .to_string()
                .contains("needs some bytes")
        );
        assert!(
            Region::anonymous((isize::MAX as usize) + 1)
                .err()
                .unwrap()
                .to_string()
                .contains("too large")
        );

        let mut region = Region::anonymous(4096).unwrap();
        assert_eq!(region.len(), 4096);
        assert_ne!(region.base(), 0);
        assert_eq!(region.address(0, 4096), Some(region.base()));
        assert_eq!(region.address(4096, 0), Some(region.base() + 4096));
        assert_eq!(region.address(4096, 1), None);
        assert_eq!(region.address(u64::MAX, 1), None);
        assert_eq!(region.bytes(0, 4).unwrap(), &[0u8; 4]);
        assert!(region.bytes(1, 4096).is_none());
        assert!(region.bytes(0, (isize::MAX as u64) + 1).is_none());
        region.bytes_mut(8, 4).unwrap().copy_from_slice(b"test");
        assert_eq!(region.bytes(8, 4).unwrap(), b"test");
        assert!(region.bytes_mut(4096, 1).is_none());

        let calls = Arc::new(AtomicUsize::new(0));
        let drops = Arc::new(AtomicUsize::new(0));
        let registrar = MockRegistrar {
            calls: calls.clone(),
            drops: drops.clone(),
        };
        region.register(&registrar, 7).unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert!(
            region
                .register(&registrar, 7)
                .unwrap_err()
                .to_string()
                .contains("already registered")
        );
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(drops.load(Ordering::SeqCst), 0);
        drop(region);
        assert_eq!(drops.load(Ordering::SeqCst), 1);
    }
}
