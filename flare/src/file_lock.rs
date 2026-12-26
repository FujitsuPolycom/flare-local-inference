/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! RAII file locks with explicit Unix `flock(LOCK_UN)` on drop.
//!
//! On Unix, a concurrent `fork()` inherits open file descriptions until `execve` closes `O_CLOEXEC`
//! descriptors. Closing the parent's descriptor alone does not release an `flock` while the child
//! still holds a duplicate descriptor to the same open file description. Unlocking explicitly in
//! `Drop` releases the lock immediately when the guard ends.

use std::fs::{self, File};
use std::io;
#[cfg(unix)]
use std::os::fd::{AsRawFd, RawFd};
use std::path::Path;

/// Process-owned advisory file lock that unlocks explicitly on drop on Unix.
pub(crate) struct FileLock(File);

#[cfg(unix)]
impl Drop for FileLock {
    fn drop(&mut self) {
        let _ = flock_retry(self.0.as_raw_fd(), libc::LOCK_UN);
    }
}

impl FileLock {
    /// Blocking exclusive lock on `path`, creating parent directories and a private lock file.
    pub(crate) fn exclusive(path: &Path) -> io::Result<Self> {
        Self::lock_path(path, true, true)
    }

    /// Blocking shared lock on `path`, creating parent directories and a private lock file.
    pub(crate) fn shared(path: &Path) -> io::Result<Self> {
        Self::lock_path(path, false, true)
    }

    /// Non-blocking exclusive lock on `path`, creating parent directories and a private lock file.
    /// Returns `Ok(None)` when another holder owns the lock.
    pub(crate) fn try_exclusive(path: &Path) -> io::Result<Option<Self>> {
        Self::nonblocking(Self::lock_path(path, true, false))
    }

    /// Non-blocking exclusive lock on an already-opened descriptor.
    /// Returns `Ok(None)` when another holder owns the lock.
    pub(crate) fn try_exclusive_file(file: File) -> io::Result<Option<Self>> {
        Self::nonblocking(lock_file(&file, true, false).map(|()| Self(file)))
    }

    /// Non-blocking shared lock on `path` for tests.
    #[cfg(test)]
    pub(crate) fn try_shared(path: &Path) -> io::Result<Option<Self>> {
        Self::nonblocking(Self::lock_path(path, false, false))
    }

    fn nonblocking(result: io::Result<Self>) -> io::Result<Option<Self>> {
        match result {
            Ok(lock) => Ok(Some(lock)),
            Err(error) if error.kind() == io::ErrorKind::WouldBlock => Ok(None),
            Err(error) => Err(error),
        }
    }

    fn lock_path(path: &Path, exclusive: bool, blocking: bool) -> io::Result<Self> {
        let acquire = || -> io::Result<Self> {
            let file = open_lock_file(path, true)?;
            lock_file(&file, exclusive, blocking)?;
            Ok(Self(file))
        };
        #[cfg(windows)]
        {
            acquire()
        }
        #[cfg(unix)]
        {
            const MAX_LOCK_PATH_RETRIES: usize = 64;
            // The name can disappear or refer to another inode while flock waits.
            for _ in 0..=MAX_LOCK_PATH_RETRIES {
                let lock = acquire()?;
                if same_file_identity(&lock.0, path)? {
                    return Ok(lock);
                }
            }
            Err(io::Error::other(format!(
                "lock path keeps changing: {}",
                path.display()
            )))
        }
    }
}

#[cfg(unix)]
fn same_file_identity(file: &File, path: &Path) -> io::Result<bool> {
    use std::os::unix::fs::MetadataExt;
    let held = file.metadata()?;
    let named = match fs::symlink_metadata(path) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(false),
        Err(error) => return Err(error),
    };
    Ok((held.dev(), held.ino()) == (named.dev(), named.ino()))
}

pub(crate) fn open_lock_file(path: &Path, create: bool) -> io::Result<File> {
    if create && let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    #[cfg(unix)]
    let file = {
        use std::os::unix::fs::OpenOptionsExt;
        let mut options = fs::OpenOptions::new();
        options
            .read(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
        if create {
            options.write(true).create(true).truncate(false).mode(0o600);
        }
        options.open(path)?
    };
    #[cfg(windows)]
    let file = if create {
        crate::windows::private_file(path, false)?
    } else {
        File::open(path)?
    };
    if !file.metadata()?.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("lock path is not a regular file: {}", path.display()),
        ));
    }
    Ok(file)
}

#[cfg(unix)]
fn lock_file(file: &File, exclusive: bool, blocking: bool) -> io::Result<()> {
    let mut mode = if exclusive {
        libc::LOCK_EX
    } else {
        libc::LOCK_SH
    };
    if !blocking {
        mode |= libc::LOCK_NB;
    }
    flock_retry(file.as_raw_fd(), mode)
}

#[cfg(unix)]
fn flock_retry(fd: RawFd, mode: libc::c_int) -> io::Result<()> {
    loop {
        #[cfg(test)]
        tests::record_flock_attempt(mode);
        if unsafe { libc::flock(fd, mode) } == 0 {
            return Ok(());
        }
        let error = io::Error::last_os_error();
        if error.kind() != io::ErrorKind::Interrupted {
            return Err(error);
        }
    }
}

#[cfg(windows)]
fn lock_file(file: &File, exclusive: bool, blocking: bool) -> io::Result<()> {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Foundation::ERROR_LOCK_VIOLATION;
    use windows_sys::Win32::Storage::FileSystem::{
        LOCKFILE_EXCLUSIVE_LOCK, LOCKFILE_FAIL_IMMEDIATELY, LockFileEx,
    };
    use windows_sys::Win32::System::IO::OVERLAPPED;
    let mut operation: OVERLAPPED = unsafe { std::mem::zeroed() };
    let mut flags = 0u32;
    if exclusive {
        flags |= LOCKFILE_EXCLUSIVE_LOCK;
    }
    if !blocking {
        flags |= LOCKFILE_FAIL_IMMEDIATELY;
    }
    if unsafe { LockFileEx(file.as_raw_handle(), flags, 0, 1, 0, &mut operation) } == 0 {
        let error = io::Error::last_os_error();
        if !blocking && error.raw_os_error() == Some(ERROR_LOCK_VIOLATION as i32) {
            return Err(io::ErrorKind::WouldBlock.into());
        }
        return Err(error);
    }
    Ok(())
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::cell::OnceCell;
    use std::ffi::CString;
    use std::os::unix::fs::symlink;
    use std::os::unix::thread::JoinHandleExt;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
    use std::thread::{self, JoinHandle};
    use std::time::{Duration, Instant};

    const TIMEOUT: Duration = Duration::from_secs(5);

    thread_local! {
        static ATTEMPTS: OnceCell<Sender<libc::c_int>> = const { OnceCell::new() };
    }

    // Observe the waiter's open descriptor and each retry without guessing when it runs.
    pub(super) fn record_flock_attempt(mode: libc::c_int) {
        ATTEMPTS.with(|attempts| {
            if let Some(sender) = attempts.get() {
                let _ = sender.send(mode);
            }
        });
    }

    fn spawn_waiter(
        path: &Path,
        mode: libc::c_int,
    ) -> (JoinHandle<io::Result<FileLock>>, Receiver<libc::c_int>) {
        let path = path.to_owned();
        let (sender, attempts) = mpsc::channel();
        let waiter = thread::spawn(move || {
            ATTEMPTS.with(|attempts| attempts.set(sender).unwrap());
            if mode == libc::LOCK_EX {
                FileLock::exclusive(&path)
            } else {
                FileLock::shared(&path)
            }
        });
        assert_eq!(attempts.recv_timeout(TIMEOUT).unwrap(), mode);
        (waiter, attempts)
    }

    static SIGNALS: AtomicUsize = AtomicUsize::new(0);

    extern "C" fn count_signal(_: libc::c_int) {
        SIGNALS.fetch_add(1, Ordering::Relaxed);
    }

    struct SignalGuard(libc::sigaction);

    impl SignalGuard {
        fn install() -> Self {
            unsafe {
                let mut action: libc::sigaction = std::mem::zeroed();
                action.sa_sigaction = count_signal as *const () as libc::sighandler_t;
                action.sa_flags = 0;
                libc::sigemptyset(&mut action.sa_mask);
                let mut previous = std::mem::zeroed();
                assert_eq!(libc::sigaction(libc::SIGUSR1, &action, &mut previous), 0);
                Self(previous)
            }
        }
    }

    impl Drop for SignalGuard {
        fn drop(&mut self) {
            unsafe {
                assert_eq!(
                    libc::sigaction(libc::SIGUSR1, &self.0, std::ptr::null_mut()),
                    0
                );
            }
        }
    }

    #[test]
    fn blocking_exclusive_and_shared_locks_retry_eintr() {
        let _guard = SignalGuard::install();
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("contended.lock");
        for mode in [libc::LOCK_EX, libc::LOCK_SH] {
            let holder = FileLock::exclusive(&path).unwrap();
            let (waiter, attempts) = spawn_waiter(&path, mode);
            let before = SIGNALS.load(Ordering::Relaxed);
            let deadline = Instant::now() + TIMEOUT;
            // A signal can arrive between the first notification and the syscall.
            loop {
                assert!(
                    Instant::now() < deadline,
                    "flock did not retry after SIGUSR1"
                );
                assert_eq!(
                    unsafe { libc::pthread_kill(waiter.as_pthread_t(), libc::SIGUSR1) },
                    0
                );
                match attempts.recv_timeout(Duration::from_millis(10)) {
                    Ok(retry) => {
                        assert_eq!(retry, mode);
                        break;
                    }
                    Err(RecvTimeoutError::Timeout) => continue,
                    Err(RecvTimeoutError::Disconnected) => {
                        panic!("waiter returned while contended")
                    }
                }
            }
            assert!(SIGNALS.load(Ordering::Relaxed) > before);
            assert!(!waiter.is_finished());
            drop(holder);
            let lock = waiter.join().unwrap().unwrap();
            assert!(FileLock::try_exclusive(&path).unwrap().is_none());
            drop(lock);
        }
    }

    #[test]
    fn open_lock_file_and_locks_reject_symlinks() {
        let temp = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let path = temp.path().join("link.lock");
        let target = outside.path().join("target");
        symlink(&target, &path).unwrap();
        assert!(FileLock::exclusive(&path).is_err());
        assert!(open_lock_file(&path, true).is_err());
        assert!(!target.try_exists().unwrap());

        fs::write(&target, b"contents").unwrap();
        assert!(open_lock_file(&path, true).is_err());
        assert!(open_lock_file(&path, false).is_err());
        assert!(FileLock::try_exclusive(&path).is_err());
        assert!(FileLock::try_exclusive(&target).unwrap().is_some());
        assert_eq!(fs::read(&target).unwrap(), b"contents");
    }

    #[test]
    fn open_lock_file_rejects_fifo_and_directory_without_blocking() {
        let temp = tempfile::tempdir().unwrap();
        let fifo = temp.path().join("fifo");
        let name = CString::new(fifo.as_os_str().as_encoded_bytes()).unwrap();
        assert_eq!(unsafe { libc::mkfifo(name.as_ptr(), 0o600) }, 0);
        let dir = temp.path().join("dir");
        fs::create_dir(&dir).unwrap();
        let (done, finished) = mpsc::channel();
        let worker = thread::spawn(move || {
            for result in [
                open_lock_file(&fifo, false).map(drop),
                open_lock_file(&fifo, true).map(drop),
                FileLock::exclusive(&fifo).map(drop),
                open_lock_file(&dir, false).map(drop),
            ] {
                assert_eq!(result.unwrap_err().kind(), io::ErrorKind::InvalidInput);
            }
            done.send(()).unwrap();
        });
        finished.recv_timeout(TIMEOUT).expect("lock open blocked");
        worker.join().unwrap();
    }

    #[test]
    fn path_locks_reacquire_live_inode_after_unlink_or_replace() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("live.lock");
        for (mode, replace) in [
            (libc::LOCK_EX, false),
            (libc::LOCK_EX, true),
            (libc::LOCK_SH, false),
        ] {
            let holder = FileLock::exclusive(&path).unwrap();
            let (waiter, attempts) = spawn_waiter(&path, mode);
            if replace {
                let replacement = temp.path().join("replacement");
                File::create(&replacement).unwrap();
                fs::rename(replacement, &path).unwrap();
            } else {
                fs::remove_file(&path).unwrap();
            }
            drop(holder);
            let lock = waiter.join().unwrap().unwrap();
            assert_eq!(attempts.recv_timeout(TIMEOUT).unwrap(), libc::LOCK_UN);
            assert_eq!(attempts.recv_timeout(TIMEOUT).unwrap(), mode);
            assert!(FileLock::try_exclusive(&path).unwrap().is_none());
            assert_eq!(
                FileLock::try_shared(&path).unwrap().is_some(),
                mode == libc::LOCK_SH
            );
            drop(lock);
        }
    }

    #[test]
    fn drop_releases_flock_even_when_duplicate_descriptor_stays_open() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("fork-inherited.lock");
        let lock = FileLock::exclusive(&path).unwrap();
        // Simulate a concurrent `fork()` inheriting the same open file description pre-`execve`.
        let inherited = lock.0.try_clone().unwrap();
        assert!(FileLock::try_exclusive(&path).unwrap().is_none());
        drop(lock);
        // Even while the duplicated descriptor remains open, `Drop` called `LOCK_UN`, so a new
        // opener acquires the lock immediately.
        let reacquired = FileLock::try_exclusive(&path).unwrap();
        assert!(
            reacquired.is_some(),
            "dropping FileLock must unlock the open file description despite inherited descriptors"
        );
        drop(reacquired);
        drop(inherited);
    }
}
