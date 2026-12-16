/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Host operating-system operations for native serving.

pub(crate) use flare_eos::*;

/// Process-wide once-cell whose initialization stays retryable on transient errors.
/// Each static owns its own cold-path mutex so nested caches (driver wrappers calling
/// `cuda_library()`) form a strict lock hierarchy without re-entering the same lock.
pub(crate) struct RetryableOnce<T> {
    value: std::sync::OnceLock<T>,
    init: std::sync::Mutex<()>,
}

impl<T> RetryableOnce<T> {
    pub(crate) const fn new() -> Self {
        Self {
            value: std::sync::OnceLock::new(),
            init: std::sync::Mutex::new(()),
        }
    }

    pub(crate) fn get_or_try_init<E>(
        &self,
        init: impl FnOnce() -> Result<T, E>,
    ) -> Result<&T, E> {
        if let Some(value) = self.value.get() {
            return Ok(value);
        }
        let _guard = self
            .init
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(value) = self.value.get() {
            return Ok(value);
        }
        let value = init()?;
        assert!(
            self.value.set(value).is_ok(),
            "RetryableOnce initialized while holding its init mutex"
        );
        Ok(self.value.get().expect("RetryableOnce was just initialized"))
    }
}

static CUDA_LIBRARY: RetryableOnce<libloading::Library> = RetryableOnce::new();

#[cfg(target_os = "linux")]
fn open_pinned_linux_library(name: &str) -> Result<libloading::Library, libloading::Error> {
    // SAFETY: Caller supplies a valid shared library name or path. Passing `RTLD_NODELETE`
    // prevents `dlclose` from unloading the DSO mid-process even if another in-process
    // component opens and closes a separate handle (NVIDIA's `libcuda.so.1` exports
    // `INIT`/`FINI` entries without `DF_1_NODELETE`).
    unsafe {
        libloading::os::unix::Library::open(
            Some(name),
            libc::RTLD_LAZY | libc::RTLD_LOCAL | libc::RTLD_NODELETE,
        )
        .map(Into::into)
    }
}

#[cfg(target_os = "linux")]
fn open_cuda_library() -> Result<libloading::Library, libloading::Error> {
    open_pinned_linux_library("libcuda.so.1")
}

#[cfg(all(unix, not(target_os = "linux")))]
fn open_cuda_library() -> Result<libloading::Library, libloading::Error> {
    // SAFETY: Retaining the returned `Library` inside `CUDA_LIBRARY` ensures `helios`
    // never drops the handle or calls `dlclose` on it.
    unsafe { libloading::Library::new("libcuda.so.1") }
}

#[cfg(windows)]
fn open_cuda_library() -> Result<libloading::Library, libloading::Error> {
    // SAFETY: Restricting lookup to System32 prevents DLL search-order hijacking, and
    // retaining the returned `Library` inside `CUDA_LIBRARY` prevents `helios` from
    // calling `FreeLibrary` on `nvcuda.dll`.
    unsafe {
        libloading::os::windows::Library::load_with_flags(
            "nvcuda.dll",
            windows_sys::Win32::System::LibraryLoader::LOAD_LIBRARY_SEARCH_SYSTEM32,
        )
        .map(Into::into)
    }
}

/// Load the NVIDIA CUDA driver shared library at most once and keep it pinned for the
/// lifetime of the process so production `helios` paths never drop the handle or invoke
/// `dlclose("libcuda.so.1")` / `FreeLibrary("nvcuda.dll")`.
pub(crate) fn cuda_library() -> Result<&'static libloading::Library, libloading::Error> {
    CUDA_LIBRARY.get_or_try_init(open_cuda_library)
}

#[cfg(unix)]
pub(crate) fn terminal_size() -> (usize, usize) {
    let mut size: libc::winsize = unsafe { std::mem::zeroed() };
    unsafe {
        libc::ioctl(libc::STDERR_FILENO, libc::TIOCGWINSZ, &mut size);
    }
    (
        if size.ws_col == 0 {
            80
        } else {
            size.ws_col as usize
        },
        if size.ws_row == 0 {
            24
        } else {
            size.ws_row as usize
        },
    )
}

#[cfg(windows)]
pub(crate) fn terminal_size() -> (usize, usize) {
    use windows_sys::Win32::System::Console::{
        CONSOLE_SCREEN_BUFFER_INFO, GetConsoleScreenBufferInfo, GetStdHandle, STD_ERROR_HANDLE,
    };
    let mut info: CONSOLE_SCREEN_BUFFER_INFO = unsafe { std::mem::zeroed() };
    if unsafe { GetConsoleScreenBufferInfo(GetStdHandle(STD_ERROR_HANDLE), &mut info) } == 0 {
        return (80, 24);
    }
    (
        (info.srWindow.Right - info.srWindow.Left + 1) as usize,
        (info.srWindow.Bottom - info.srWindow.Top + 1) as usize,
    )
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;
    use std::ffi::CString;

    fn is_loaded(name: &str) -> bool {
        let c_name = CString::new(name).unwrap();
        // SAFETY: `RTLD_NOLOAD` queries residency without loading the DSO.
        let handle = unsafe { libc::dlopen(c_name.as_ptr(), libc::RTLD_LAZY | libc::RTLD_NOLOAD) };
        if handle.is_null() {
            false
        } else {
            // Balance the reference count increment from `RTLD_NOLOAD`.
            unsafe { libc::dlclose(handle) };
            true
        }
    }

    #[cfg(target_env = "gnu")]
    struct ProbeDirGuard(std::path::PathBuf);

    #[cfg(target_env = "gnu")]
    impl Drop for ProbeDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(self.0.join("library.so"));
            let _ = std::fs::remove_dir(&self.0);
        }
    }

    /// A fresh DSO has no pre-existing loader references, unlike a system library.
    #[cfg(target_env = "gnu")]
    fn compile_probe_library() -> ProbeDirGuard {
        use std::os::unix::fs::DirBuilderExt;
        use std::time::{SystemTime, UNIX_EPOCH};

        let nonce = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let directory = std::env::temp_dir().join(format!("flare-pin-{}-{nonce}", std::process::id()));
        std::fs::DirBuilder::new()
            .mode(0o700)
            .create(&directory)
            .expect("create private probe directory");
        let guard = ProbeDirGuard(directory);
        let status = std::process::Command::new("cc")
            .args(["-shared", "-fPIC", "-nostdlib", "-x", "c", "/dev/null", "-o"])
            .arg(guard.0.join("library.so"))
            .status()
            .expect("`cc` is required to compile the library this test loads");
        assert!(status.success(), "compiling the probe library failed");
        guard
    }

    #[test]
    #[cfg(target_env = "gnu")]
    fn linux_pinned_library_stays_resident_after_handle_drop() {
        // glibc unmaps a shared object once its last handle closes. musl keeps every object
        // mapped because its `dlclose` does nothing, so pinning cannot be observed there.
        let directory = compile_probe_library();
        let library = directory.0.join("library.so");
        let name = library
            .to_str()
            .expect("temporary directory path must be UTF-8");

        // Negative control: the loader unloads the probe when its only handle closes, so the
        // residency check fails if `open_pinned_linux_library` stops passing `RTLD_NODELETE`.
        // SAFETY: The probe was compiled by this test and has no constructors.
        let unpinned = unsafe {
            libloading::os::unix::Library::open(Some(name), libc::RTLD_LAZY | libc::RTLD_LOCAL)
        }
        .expect("open probe library without RTLD_NODELETE");
        assert!(is_loaded(name), "probe must be visible while its handle is open");
        drop(unpinned);
        assert!(
            !is_loaded(name),
            "probe library must unload when opened without RTLD_NODELETE"
        );

        let pinned = open_pinned_linux_library(name).expect("open pinned probe library");
        drop(pinned);
        assert!(
            is_loaded(name),
            "library opened by open_pinned_linux_library must stay mapped after its handle is dropped"
        );
    }

    #[test]
    fn cuda_library_returns_same_static_handle() {
        let Ok(first) = cuda_library() else {
            // Driverless CPU host: `libcuda.so.1` is absent.
            return;
        };
        let second = cuda_library().expect("cached CUDA library must succeed");
        assert!(std::ptr::eq(first, second));
        assert!(
            is_loaded("libcuda.so.1"),
            "libcuda.so.1 must remain mapped while cached in CUDA_LIBRARY"
        );
    }
}

#[cfg(test)]
mod retryable_once_tests {
    use super::RetryableOnce;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn retryable_once_retries_after_error_and_panic_then_caches_value() {
        let cell = RetryableOnce::new();
        let attempts = AtomicUsize::new(0);

        let err = cell.get_or_try_init(|| {
            attempts.fetch_add(1, Ordering::Relaxed);
            Err::<u64, _>("transient failure")
        });
        assert_eq!(err, Err("transient failure"));

        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = cell.get_or_try_init(|| -> Result<u64, &'static str> {
                attempts.fetch_add(1, Ordering::Relaxed);
                panic!("poison init mutex");
            });
        }));
        assert!(panicked.is_err());

        let first = cell
            .get_or_try_init(|| {
                attempts.fetch_add(1, Ordering::Relaxed);
                Ok::<u64, &'static str>(42)
            })
            .expect("retry after transient failure and poison must succeed");
        let second = cell
            .get_or_try_init(|| {
                attempts.fetch_add(1, Ordering::Relaxed);
                Ok::<u64, &'static str>(99)
            })
            .expect("cached lookup must return stored value");
        assert_eq!(*first, 42);
        assert!(std::ptr::eq(first, second));
        assert_eq!(attempts.load(Ordering::Relaxed), 3);
    }
}

/// Connect a TCP stream to `addr` before `deadline`, polling `stop` every `<= 20 ms` so
/// shutdown cancels pre-establishment stalls (such as a full accept queue) promptly.
pub(crate) fn connect_tcp_interruptible(
    addr: std::net::SocketAddr,
    deadline: std::time::Instant,
    stop: Option<&std::sync::atomic::AtomicBool>,
) -> std::io::Result<std::net::TcpStream> {
    use std::{
        io,
        sync::atomic::Ordering,
        time::{Duration, Instant},
    };
    const SLICE: Duration = Duration::from_millis(20);
    if stop.is_some_and(|flag| flag.load(Ordering::Acquire)) {
        return Err(io::Error::new(
            io::ErrorKind::Interrupted,
            "connection cancelled during shutdown",
        ));
    }
    #[cfg(unix)]
    {
        use std::os::fd::{AsRawFd as _, FromRawFd as _, OwnedFd};
        let domain = match addr {
            std::net::SocketAddr::V4(_) => libc::AF_INET,
            std::net::SocketAddr::V6(_) => libc::AF_INET6,
        };
        #[cfg(target_os = "linux")]
        let raw_fd = {
            // SAFETY: Atomic non-blocking close-on-exec TCP socket creation on Linux.
            unsafe {
                libc::socket(
                    domain,
                    libc::SOCK_STREAM | libc::SOCK_NONBLOCK | libc::SOCK_CLOEXEC,
                    0,
                )
            }
        };
        #[cfg(not(target_os = "linux"))]
        let raw_fd = {
            // SAFETY: Standard POSIX TCP socket creation.
            unsafe { libc::socket(domain, libc::SOCK_STREAM, 0) }
        };
        if raw_fd < 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: `raw_fd` is a newly created, exclusively owned valid socket descriptor.
        let owned = unsafe { OwnedFd::from_raw_fd(raw_fd) };
        let fd = owned.as_raw_fd();
        #[cfg(not(target_os = "linux"))]
        // SAFETY: `fd` is owned by `owned`; set `FD_CLOEXEC` and `O_NONBLOCK`.
        unsafe {
            let fd_flags = libc::fcntl(fd, libc::F_GETFD);
            if fd_flags < 0 || libc::fcntl(fd, libc::F_SETFD, fd_flags | libc::FD_CLOEXEC) < 0 {
                return Err(io::Error::last_os_error());
            }
            let fl_flags = libc::fcntl(fd, libc::F_GETFL);
            if fl_flags < 0 || libc::fcntl(fd, libc::F_SETFL, fl_flags | libc::O_NONBLOCK) < 0 {
                return Err(io::Error::last_os_error());
            }
        }
        let rc = match addr {
            std::net::SocketAddr::V4(v4) => {
                // SAFETY: Zero-initialized `sockaddr_in` populated with network-order fields.
                let mut raw: libc::sockaddr_in = unsafe { std::mem::zeroed() };
                raw.sin_family = libc::AF_INET as libc::sa_family_t;
                raw.sin_port = v4.port().to_be();
                raw.sin_addr = libc::in_addr {
                    s_addr: u32::from_ne_bytes(v4.ip().octets()),
                };
                unsafe {
                    libc::connect(
                        fd,
                        (&raw as *const libc::sockaddr_in).cast::<libc::sockaddr>(),
                        std::mem::size_of::<libc::sockaddr_in>() as libc::socklen_t,
                    )
                }
            }
            std::net::SocketAddr::V6(v6) => {
                // SAFETY: Zero-initialized `sockaddr_in6` populated with network-order fields.
                let mut raw: libc::sockaddr_in6 = unsafe { std::mem::zeroed() };
                raw.sin6_family = libc::AF_INET6 as libc::sa_family_t;
                raw.sin6_port = v6.port().to_be();
                raw.sin6_flowinfo = v6.flowinfo();
                raw.sin6_addr = libc::in6_addr {
                    s6_addr: v6.ip().octets(),
                };
                raw.sin6_scope_id = v6.scope_id();
                unsafe {
                    libc::connect(
                        fd,
                        (&raw as *const libc::sockaddr_in6).cast::<libc::sockaddr>(),
                        std::mem::size_of::<libc::sockaddr_in6>() as libc::socklen_t,
                    )
                }
            }
        };
        if rc != 0 {
            let err = io::Error::last_os_error();
            if err.raw_os_error() != Some(libc::EINPROGRESS) {
                return Err(err);
            }
            loop {
                if stop.is_some_and(|flag| flag.load(Ordering::Acquire)) {
                    return Err(io::Error::new(
                        io::ErrorKind::Interrupted,
                        "connection cancelled during shutdown",
                    ));
                }
                let rem = deadline.saturating_duration_since(Instant::now());
                if rem.is_zero() {
                    return Err(io::Error::new(io::ErrorKind::TimedOut, "timed out"));
                }
                let wait_ms = rem.min(SLICE).as_millis().clamp(1, i32::MAX as u128) as libc::c_int;
                let mut pfd = libc::pollfd {
                    fd,
                    events: libc::POLLOUT,
                    revents: 0,
                };
                // SAFETY: `pfd` points to one valid `pollfd` entry for open socket `fd`.
                let pr = unsafe { libc::poll(&mut pfd, 1, wait_ms) };
                if pr == 0 {
                    continue;
                }
                if pr < 0 {
                    let perr = io::Error::last_os_error();
                    if perr.kind() == io::ErrorKind::Interrupted {
                        continue;
                    }
                    return Err(perr);
                }
                let mut so_err: libc::c_int = 0;
                let mut opt_len = std::mem::size_of::<libc::c_int>() as libc::socklen_t;
                // SAFETY: Queries `SO_ERROR` on valid open socket `fd`.
                let grc = unsafe {
                    libc::getsockopt(
                        fd,
                        libc::SOL_SOCKET,
                        libc::SO_ERROR,
                        (&mut so_err as *mut libc::c_int).cast::<libc::c_void>(),
                        &mut opt_len,
                    )
                };
                if grc < 0 {
                    return Err(io::Error::last_os_error());
                }
                if so_err != 0 {
                    return Err(io::Error::from_raw_os_error(so_err));
                }
                break;
            }
        }
        let stream = std::net::TcpStream::from(owned);
        Ok(stream)
    }
    #[cfg(windows)]
    {
        const MAX_CONNECT_INFLIGHT: usize = 64;
        static CONNECT_SLOTS: BoundedSlots = BoundedSlots::new(MAX_CONNECT_INFLIGHT);
        let guard = CONNECT_SLOTS.acquire(deadline, stop)?;
        let rem = deadline.saturating_duration_since(Instant::now());
        if rem.is_zero() {
            return Err(io::Error::new(io::ErrorKind::TimedOut, "timed out"));
        }
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        std::thread::Builder::new()
            .name("flare-tcp-connect".into())
            .spawn(move || {
                let _guard = guard;
                let _ = tx.send(std::net::TcpStream::connect_timeout(&addr, rem));
            })?;
        loop {
            if stop.is_some_and(|flag| flag.load(Ordering::Acquire)) {
                return Err(io::Error::new(
                    io::ErrorKind::Interrupted,
                    "connection cancelled during shutdown",
                ));
            }
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return Err(io::Error::new(io::ErrorKind::TimedOut, "timed out"));
            }
            match rx.recv_timeout(left.min(SLICE)) {
                Ok(result) => return result,
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => continue,
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                    return Err(io::Error::other(
                        "connect worker terminated unexpectedly",
                    ));
                }
            }
        }
    }
}

/// Concurrency slot limiter that waits within a caller deadline while honoring cancellation.
/// Guards stay occupied until the detached worker exits even if a caller cancels or times out.
pub(crate) struct BoundedSlots {
    cap: usize,
    active: std::sync::Mutex<usize>,
    ready: std::sync::Condvar,
}

pub(crate) struct BoundedSlotGuard<'a> {
    slots: &'a BoundedSlots,
}

impl Drop for BoundedSlotGuard<'_> {
    fn drop(&mut self) {
        let mut active = self
            .slots
            .active
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        *active = active.saturating_sub(1);
        self.slots.ready.notify_one();
    }
}

impl BoundedSlots {
    pub(crate) const fn new(cap: usize) -> Self {
        Self {
            cap,
            active: std::sync::Mutex::new(0),
            ready: std::sync::Condvar::new(),
        }
    }

    pub(crate) fn acquire(
        &self,
        deadline: std::time::Instant,
        stop: Option<&std::sync::atomic::AtomicBool>,
    ) -> std::io::Result<BoundedSlotGuard<'_>> {
        use std::{
            io,
            sync::atomic::Ordering,
            time::{Duration, Instant},
        };
        const WAIT_SLICE: Duration = Duration::from_millis(20);
        let mut active = self
            .active
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        loop {
            if stop.is_some_and(|flag| flag.load(Ordering::Acquire)) {
                return Err(io::Error::new(
                    io::ErrorKind::Interrupted,
                    "connection cancelled during shutdown",
                ));
            }
            let rem = deadline.saturating_duration_since(Instant::now());
            if rem.is_zero() {
                return Err(io::Error::new(
                    io::ErrorKind::TimedOut,
                    "timed out waiting for connection worker slot",
                ));
            }
            if *active < self.cap {
                *active += 1;
                return Ok(BoundedSlotGuard { slots: self });
            }
            active = self
                .ready
                .wait_timeout(active, rem.min(WAIT_SLICE))
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .0;
        }
    }

    #[cfg(test)]
    pub(crate) fn in_flight(&self) -> usize {
        *self
            .active
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }
}

/// Enable bounded OS TCP keepalive on an accepted socket so silently powered-off peers release
/// their connection slot while healthy idle readers remain connected indefinitely.
pub(crate) fn enable_tcp_keepalive(
    stream: &std::net::TcpStream,
    idle: std::time::Duration,
    interval: std::time::Duration,
    probes: u32,
) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::fd::AsRawFd as _;
        let fd = stream.as_raw_fd();
        let enable: libc::c_int = 1;
        // SAFETY: `fd` is an open TCP socket owned by `stream`; `enable` is a valid `c_int`.
        if unsafe {
            libc::setsockopt(
                fd,
                libc::SOL_SOCKET,
                libc::SO_KEEPALIVE,
                (&enable as *const libc::c_int).cast(),
                std::mem::size_of::<libc::c_int>() as libc::socklen_t,
            )
        } != 0
        {
            return Err(std::io::Error::last_os_error());
        }
        let idle_secs = idle.as_secs().clamp(1, i32::MAX as u64) as libc::c_int;
        let interval_secs = interval.as_secs().clamp(1, i32::MAX as u64) as libc::c_int;
        let probe_count = probes.clamp(1, i32::MAX as u32) as libc::c_int;
        #[cfg(any(target_os = "linux", target_os = "macos"))]
        {
            #[cfg(target_os = "linux")]
            const KEEP_IDLE_OPT: libc::c_int = libc::TCP_KEEPIDLE;
            #[cfg(target_os = "macos")]
            const KEEP_IDLE_OPT: libc::c_int = libc::TCP_KEEPALIVE;
            for (opt, val) in [
                (KEEP_IDLE_OPT, idle_secs),
                (libc::TCP_KEEPINTVL, interval_secs),
                (libc::TCP_KEEPCNT, probe_count),
            ] {
                // SAFETY: `fd` is an open TCP socket; `val` is a valid `c_int`.
                if unsafe {
                    libc::setsockopt(
                        fd,
                        libc::IPPROTO_TCP,
                        opt,
                        (&val as *const libc::c_int).cast(),
                        std::mem::size_of::<libc::c_int>() as libc::socklen_t,
                    )
                } != 0
                {
                    return Err(std::io::Error::last_os_error());
                }
            }
        }
        #[cfg(not(any(target_os = "linux", target_os = "macos")))]
        let _ = (idle_secs, interval_secs, probe_count);
        Ok(())
    }
    #[cfg(windows)]
    {
        use std::os::windows::io::AsRawSocket as _;
        use windows_sys::Win32::Networking::WinSock::{
            SIO_KEEPALIVE_VALS, SOCKET_ERROR, WSAGetLastError, WSAIoctl, tcp_keepalive,
        };
        let _ = probes;
        let keepalive = tcp_keepalive {
            onoff: 1,
            keepalivetime: idle.as_millis().clamp(1_000, u32::MAX as u128) as u32,
            keepaliveinterval: interval.as_millis().clamp(1_000, u32::MAX as u128) as u32,
        };
        let mut bytes_returned = 0u32;
        // SAFETY: `stream` owns the open Winsock descriptor; `keepalive` and `bytes_returned`
        // point to valid stack values for `SIO_KEEPALIVE_VALS`.
        let rc = unsafe {
            WSAIoctl(
                stream.as_raw_socket() as usize,
                SIO_KEEPALIVE_VALS,
                (&keepalive as *const tcp_keepalive).cast(),
                std::mem::size_of::<tcp_keepalive>() as u32,
                std::ptr::null_mut(),
                0,
                &mut bytes_returned,
                std::ptr::null_mut(),
                None,
            )
        };
        if rc == SOCKET_ERROR {
            // SAFETY: Reads the thread-local Winsock error immediately after `SOCKET_ERROR`.
            let code = unsafe { WSAGetLastError() };
            return Err(std::io::Error::from_raw_os_error(code));
        }
        Ok(())
    }
}

/// Wait for a non-blocking TCP stream to become readable (`writable == false`) or writable
/// (`writable == true`) for up to `timeout` while honoring `stop`, without ever relying on
/// blocking socket timeouts. Returns `Ok(true)` when ready or errored/hung-up, `Ok(false)` on
/// timeout, and `Err(Interrupted)` when cancelled via `stop`.
pub(crate) fn wait_socket_ready(
    stream: &std::net::TcpStream,
    writable: bool,
    timeout: std::time::Duration,
    stop: Option<&std::sync::atomic::AtomicBool>,
) -> std::io::Result<bool> {
    use std::{
        io,
        sync::atomic::Ordering,
        time::{Duration, Instant},
    };
    const SLICE: Duration = Duration::from_millis(20);
    let deadline = Instant::now() + timeout;
    loop {
        if stop.is_some_and(|flag| flag.load(Ordering::Acquire)) {
            return Err(io::Error::new(
                io::ErrorKind::Interrupted,
                "socket readiness wait cancelled",
            ));
        }
        let rem = deadline.saturating_duration_since(Instant::now());
        let step = if timeout.is_zero() {
            Duration::ZERO
        } else if rem.is_zero() {
            return Ok(false);
        } else {
            rem.min(SLICE)
        };
        let wait_ms = if step.is_zero() {
            0
        } else {
            step.as_millis().clamp(1, i32::MAX as u128) as i32
        };

        #[cfg(unix)]
        {
            use std::os::fd::AsRawFd as _;
            let mut pfd = libc::pollfd {
                fd: stream.as_raw_fd(),
                events: if writable { libc::POLLOUT } else { libc::POLLIN },
                revents: 0,
            };
            // SAFETY: `pfd` points to one valid `pollfd` entry for an open socket owned by `stream`.
            let rc = unsafe { libc::poll(&mut pfd, 1, wait_ms as libc::c_int) };
            if rc < 0 {
                let err = io::Error::last_os_error();
                if err.kind() == io::ErrorKind::Interrupted {
                    if timeout.is_zero() {
                        return Ok(false);
                    }
                    continue;
                }
                return Err(err);
            }
            if rc > 0 {
                return Ok(true);
            }
        }
        #[cfg(windows)]
        {
            use std::os::windows::io::AsRawSocket as _;
            use windows_sys::Win32::Networking::WinSock::{
                POLLERR, POLLHUP, POLLNVAL, POLLRDNORM, POLLWRNORM, SOCKET_ERROR, WSAGetLastError,
                WSAPoll, WSAPOLLFD,
            };
            let want = if writable { POLLWRNORM } else { POLLRDNORM };
            let mut pfd = WSAPOLLFD {
                fd: stream.as_raw_socket() as usize,
                events: want as i16,
                revents: 0,
            };
            // SAFETY: `pfd` points to one valid `WSAPOLLFD` entry for an open socket owned by `stream`.
            let rc = unsafe { WSAPoll(&mut pfd, 1, wait_ms) };
            if rc == SOCKET_ERROR {
                // SAFETY: Reads the thread-local Winsock error immediately after `SOCKET_ERROR`.
                let code = unsafe { WSAGetLastError() };
                return Err(io::Error::from_raw_os_error(code));
            }
            if rc > 0 {
                let revents = pfd.revents as i32;
                if (revents & (POLLNVAL as i32)) != 0 {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "WSAPoll reported invalid socket descriptor",
                    ));
                }
                if (revents & ((want as i32) | (POLLERR as i32) | (POLLHUP as i32))) != 0 {
                    return Ok(true);
                }
            }
        }
        if timeout.is_zero() {
            return Ok(false);
        }
    }
}

#[cfg(all(test, unix))]
mod socket_cloexec_tests {
    use super::*;
    use std::{
        net::{SocketAddr, TcpListener},
        os::fd::AsRawFd as _,
        time::{Duration, Instant},
    };

    #[test]
    fn sf3_connect_tcp_sets_cloexec_ipv4_and_ipv6() {
        for bind_addr in ["127.0.0.1:0", "[::1]:0"] {
            let Ok(listener) = TcpListener::bind(bind_addr) else {
                // Skip IPv6 only when the container/host disables IPv6 loopback.
                if bind_addr.starts_with('[') {
                    continue;
                }
                panic!("failed to bind {bind_addr}");
            };
            let addr: SocketAddr = listener.local_addr().unwrap();
            let stream =
                connect_tcp_interruptible(addr, Instant::now() + Duration::from_secs(2), None)
                    .unwrap();
            // SAFETY: Queries descriptor flags on the open socket owned by `stream`.
            let flags = unsafe { libc::fcntl(stream.as_raw_fd(), libc::F_GETFD) };
            assert!(
                flags >= 0 && (flags & libc::FD_CLOEXEC) != 0,
                "expected FD_CLOEXEC on {addr}, got flags={flags}"
            );
        }
    }
}

#[cfg(test)]
mod socket_readiness_and_slots_tests {
    use super::*;
    use std::{
        io::Write as _,
        net::{TcpListener, TcpStream},
        sync::{
            Arc,
            atomic::{AtomicBool, AtomicUsize, Ordering},
        },
        thread,
        time::{Duration, Instant},
    };

    #[test]
    fn s2_bounded_slots_wait_above_dns_and_connect_caps_and_preserve_detached_lifetime() {
        for cap in [32usize, 64usize] {
            let slots = Arc::new(BoundedSlots::new(cap));
            let total_callers = cap + 16;
            let completed = Arc::new(AtomicUsize::new(0));
            let mut handles = Vec::with_capacity(total_callers);
            for _ in 0..total_callers {
                let s = slots.clone();
                let done = completed.clone();
                handles.push(thread::spawn(move || {
                    let guard = s
                        .acquire(Instant::now() + Duration::from_secs(2), None)
                        .expect("waiting caller above cap must succeed once slots free");
                    assert!(s.in_flight() <= cap);
                    thread::sleep(Duration::from_millis(15));
                    drop(guard);
                    done.fetch_add(1, Ordering::Relaxed);
                }));
            }
            for h in handles {
                h.join().unwrap();
            }
            assert_eq!(completed.load(Ordering::Relaxed), total_callers);
            assert_eq!(slots.in_flight(), 0);
        }

        // Verify cancellation aborts waiting caller promptly while detached worker keeps slot
        // occupied until it finishes.
        let slots = Arc::new(BoundedSlots::new(1));
        let held = slots
            .acquire(Instant::now() + Duration::from_secs(1), None)
            .unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = stop.clone();
        let stopper = thread::spawn(move || {
            thread::sleep(Duration::from_millis(30));
            stop_bg.store(true, Ordering::Release);
        });
        let t0 = Instant::now();
        let err = slots
            .acquire(Instant::now() + Duration::from_secs(2), Some(&stop))
            .err()
            .expect("cancelled slot wait must return Interrupted");
        assert_eq!(err.kind(), std::io::ErrorKind::Interrupted);
        assert!(t0.elapsed() < Duration::from_millis(400));
        assert_eq!(
            slots.in_flight(),
            1,
            "occupied worker slot must stay held until worker drops guard"
        );
        stopper.join().unwrap();
        drop(held);
        assert_eq!(slots.in_flight(), 0);
    }

    #[test]
    fn s2_wait_socket_ready_handles_idle_readable_writable_and_cancelled() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let client = TcpStream::connect(addr).unwrap();
        let (mut server, _) = listener.accept().unwrap();
        client.set_nonblocking(true).unwrap();
        server.set_nonblocking(true).unwrap();

        // Idle socket with no incoming bytes times out cleanly (`false`).
        assert!(!wait_socket_ready(&client, false, Duration::from_millis(30), None).unwrap());
        // Fresh connected socket is writable (`true`).
        assert!(wait_socket_ready(&client, true, Duration::from_millis(200), None).unwrap());
        // Writing a byte from server makes client readable (`true`).
        server.write_all(b"x").unwrap();
        assert!(wait_socket_ready(&client, false, Duration::from_millis(200), None).unwrap());
        // Draining the byte returns socket to idle; cancelling aborts a long wait promptly.
        let mut b = [0u8; 1];
        std::io::Read::read_exact(&mut &client, &mut b).unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = stop.clone();
        let stopper = thread::spawn(move || {
            thread::sleep(Duration::from_millis(30));
            stop_bg.store(true, Ordering::Release);
        });
        let t0 = Instant::now();
        let err = wait_socket_ready(&client, false, Duration::from_secs(5), Some(&stop))
            .err()
            .expect("cancelled readiness wait must return Interrupted");
        stopper.join().unwrap();
        assert_eq!(err.kind(), std::io::ErrorKind::Interrupted);
        assert!(t0.elapsed() < Duration::from_millis(400));
    }

    #[test]
    fn s3_enable_tcp_keepalive_configures_socket_options() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let _client = TcpStream::connect(addr).unwrap();
        let (server, _) = listener.accept().unwrap();
        enable_tcp_keepalive(
            &server,
            Duration::from_secs(30),
            Duration::from_secs(10),
            3,
        )
        .unwrap();

        #[cfg(target_os = "linux")]
        {
            use std::os::fd::AsRawFd as _;
            let get_opt = |level: libc::c_int, opt: libc::c_int| -> libc::c_int {
                let mut val: libc::c_int = 0;
                let mut len = std::mem::size_of::<libc::c_int>() as libc::socklen_t;
                // SAFETY: Queries integer socket option on open socket owned by `server`.
                let rc = unsafe {
                    libc::getsockopt(
                        server.as_raw_fd(),
                        level,
                        opt,
                        (&mut val as *mut libc::c_int).cast(),
                        &mut len,
                    )
                };
                assert_eq!(rc, 0);
                val
            };
            assert_ne!(get_opt(libc::SOL_SOCKET, libc::SO_KEEPALIVE), 0);
            assert_eq!(get_opt(libc::IPPROTO_TCP, libc::TCP_KEEPIDLE), 30);
            assert_eq!(get_opt(libc::IPPROTO_TCP, libc::TCP_KEEPINTVL), 10);
            assert_eq!(get_opt(libc::IPPROTO_TCP, libc::TCP_KEEPCNT), 3);
        }
    }

    #[test]
    fn r6_s2_bounded_slots_rejects_expired_deadline_on_idle_and_on_release() {
        use std::sync::Arc;
        use std::time::{Duration, Instant};

        let slots = Arc::new(BoundedSlots::new(1));

        // 1. An already-expired deadline on an idle free slot must fail TimedOut without granting.
        let past = Instant::now() - Duration::from_secs(1);
        let err = slots
            .acquire(past, None)
            .err()
            .expect("expired deadline on idle slot must return TimedOut");
        assert_eq!(err.kind(), std::io::ErrorKind::TimedOut);
        assert_eq!(slots.in_flight(), 0);

        // 2. A waiter whose deadline expires right as the held slot releases must not steal it.
        let held = slots.acquire(Instant::now() + Duration::from_secs(1), None).unwrap();
        assert_eq!(slots.in_flight(), 1);
        let waiter_slots = Arc::clone(&slots);
        let waiter_deadline = Instant::now() + Duration::from_millis(40);
        let waiter = std::thread::spawn(move || waiter_slots.acquire(waiter_deadline, None).err());
        std::thread::sleep(Duration::from_millis(70));
        drop(held);
        let waiter_err = waiter
            .join()
            .unwrap()
            .expect("waiter woken after expiry must return TimedOut");
        assert_eq!(waiter_err.kind(), std::io::ErrorKind::TimedOut);
        assert_eq!(slots.in_flight(), 0);
    }
}
