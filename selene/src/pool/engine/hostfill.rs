/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! The worker for host window fills, rank-record reads and hashing.
//! Started on first use; jobs retain what they read until completion.

use std::{
    sync::{Arc, mpsc},
    thread,
};

use tokio::sync::Notify;

use crate::Result;

use super::super::exporter::Checksums;

/// Whose window a fill is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FillOwner {
    Export(u64),
    Put(u64),
}

/// Fills a window with the bytes the owner serves and returns their checksums.
pub(crate) type Work = Box<dyn FnOnce() -> Result<Checksums> + Send>;

pub(crate) struct FillJob<O = FillOwner> {
    pub owner: O,
    pub window: u32,
    pub work: Work,
}

pub(crate) struct FillDone<O = FillOwner> {
    pub owner: O,
    pub window: u32,
    pub result: Result<Checksums>,
}

pub(crate) struct HostFiller<O = FillOwner> {
    jobs: Option<mpsc::Sender<FillJob<O>>>,
    done: mpsc::Receiver<FillDone<O>>,
    thread: Option<thread::JoinHandle<()>>,
}

impl<O> HostFiller<O> {
    /// Wait for reads of slots that their owner is about to free.
    pub(crate) fn join(&mut self) {
        self.jobs.take();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }

    /// Stop accepting new jobs and detach the worker thread without joining it.
    /// Used by quarantined teardown after its memory and pins have been retained.
    pub(crate) fn abandon(&mut self) {
        self.jobs.take();
        self.thread.take();
    }
}

impl<O> Drop for HostFiller<O> {
    fn drop(&mut self) {
        self.join();
    }
}

impl<O: Send + 'static> HostFiller<O> {
    pub(crate) fn start(wake: Arc<Notify>) -> std::io::Result<Self> {
        let (jobs, rx) = mpsc::channel::<FillJob<O>>();
        let (tx, done) = mpsc::channel();
        let thread = thread::Builder::new()
            .name("selene-host-fill".into())
            .spawn(move || {
                while let Ok(job) = rx.recv() {
                    let result =
                        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(job.work)) {
                            Ok(result) => result,
                            Err(payload) => {
                                if let Err(secondary) =
                                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                        drop(payload)
                                    }))
                                {
                                    std::mem::forget(secondary);
                                }
                                Err(crate::Error::new("host fill worker panicked"))
                            }
                        };
                    let _ = tx.send(FillDone {
                        owner: job.owner,
                        window: job.window,
                        result,
                    });
                    wake.notify_one();
                }
            })?;
        Ok(Self {
            jobs: Some(jobs),
            done,
            thread: Some(thread),
        })
    }

    pub(crate) fn submit(&self, job: FillJob<O>) -> bool {
        self.jobs
            .as_ref()
            .is_some_and(|jobs| jobs.send(job).is_ok())
    }

    pub(crate) fn collect(&self, out: &mut Vec<FillDone<O>>) {
        while let Ok(done) = self.done.try_recv() {
            out.push(done);
        }
    }
}

/// Owner of an off-loop rank-0 packed metadata synthesis job.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MetaOwner {
    Put(u64),
    Export(u64),
}

pub(crate) struct MetaJob {
    pub owner: MetaOwner,
    pub query: u64,
    pub work: Box<dyn FnOnce() -> Result<Vec<(usize, super::super::wire::PackedOffer)>> + Send>,
}

pub(crate) struct MetaDone {
    pub owner: MetaOwner,
    pub query: u64,
    pub result: Result<Vec<(usize, super::super::wire::PackedOffer)>>,
}

const MAX_META_JOBS: usize = 64;

/// Bounded background worker for rank-0 literal offer metadata reads (off the single-thread
/// session event loop). Joined on drop so pins and files never outlive the engine.
pub(crate) struct MetaWorker {
    jobs: Option<mpsc::SyncSender<MetaJob>>,
    done: mpsc::Receiver<MetaDone>,
    thread: Option<thread::JoinHandle<()>>,
}

impl MetaWorker {
    pub(crate) fn start(wake: Arc<Notify>) -> std::io::Result<Self> {
        let (jobs, rx) = mpsc::sync_channel::<MetaJob>(MAX_META_JOBS);
        let (tx, done) = mpsc::channel();
        let thread = thread::Builder::new()
            .name("selene-meta-worker".into())
            .spawn(move || {
                while let Ok(job) = rx.recv() {
                    let result = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(
                        job.work,
                    )) {
                        Ok(res) => res,
                        Err(_) => Err(crate::Error::new(
                            "rank zero packed metadata worker panicked",
                        )),
                    };
                    let _ = tx.send(MetaDone {
                        owner: job.owner,
                        query: job.query,
                        result,
                    });
                    wake.notify_one();
                }
            })?;
        Ok(Self {
            jobs: Some(jobs),
            done,
            thread: Some(thread),
        })
    }

    pub(crate) fn submit(&self, job: MetaJob) -> bool {
        self.jobs
            .as_ref()
            .is_some_and(|jobs| jobs.try_send(job).is_ok())
    }

    pub(crate) fn collect(&self, out: &mut Vec<MetaDone>) {
        while let Ok(done) = self.done.try_recv() {
            out.push(done);
        }
    }

    /// Stop accepting new jobs and detach the metadata worker for quarantined teardown.
    pub(crate) fn abandon(&mut self) {
        self.jobs.take();
        self.thread.take();
    }
}

impl Drop for MetaWorker {
    fn drop(&mut self) {
        self.jobs.take();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        sync::atomic::{AtomicBool, Ordering},
        time::Duration,
    };

    #[test]
    fn host_filler_catches_panics_notifies_and_continues_serving_subsequent_jobs() {
        struct PanicOnDrop;
        impl Drop for PanicOnDrop {
            fn drop(&mut self) {
                panic!("secondary panic while dropping payload");
            }
        }

        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .build()
            .unwrap();
        let wake = Arc::new(Notify::new());
        let mut filler = HostFiller::start(Arc::clone(&wake)).unwrap();

        // 1. Standard panic is caught, enqueues error before notifying wake, and survives.
        let notified = wake.notified();
        assert!(filler.submit(FillJob {
            owner: FillOwner::Put(1),
            window: 0,
            work: Box::new(|| panic!("simulated host fill panic")),
        }));
        rt.block_on(async { tokio::time::timeout(Duration::from_secs(5), notified).await })
            .expect("host fill panic must notify wake");
        let mut done = Vec::new();
        filler.collect(&mut done);
        assert_eq!(done.len(), 1);
        assert_eq!(done[0].owner, FillOwner::Put(1));
        assert_eq!(done[0].window, 0);
        let err = done[0].result.as_ref().unwrap_err().to_string();
        assert!(err.contains("panicked"), "unexpected error: {err}");

        // 2. A panic payload whose Drop also panics is contained without killing the worker.
        let notified = wake.notified();
        assert!(filler.submit(FillJob {
            owner: FillOwner::Put(2),
            window: 1,
            work: Box::new(|| std::panic::panic_any(PanicOnDrop)),
        }));
        rt.block_on(async { tokio::time::timeout(Duration::from_secs(5), notified).await })
            .expect("secondary drop panic must still notify wake");
        done.clear();
        filler.collect(&mut done);
        assert_eq!(done.len(), 1);
        assert_eq!(done[0].owner, FillOwner::Put(2));
        assert_eq!(done[0].window, 1);
        let err = done[0].result.as_ref().unwrap_err().to_string();
        assert!(err.contains("panicked"), "unexpected error: {err}");

        // 3. Subsequent healthy job still executes, enqueues before notify, and returns checksums.
        let notified = wake.notified();
        assert!(filler.submit(FillJob {
            owner: FillOwner::Export(3),
            window: 2,
            work: Box::new(|| {
                Ok(Checksums {
                    pages: vec![42],
                    row: Some(99),
                })
            }),
        }));
        rt.block_on(async { tokio::time::timeout(Duration::from_secs(5), notified).await })
            .expect("subsequent job must notify wake");
        done.clear();
        filler.collect(&mut done);
        assert_eq!(done.len(), 1);
        assert_eq!(done[0].owner, FillOwner::Export(3));
        assert_eq!(done[0].window, 2);
        let sums = done[0].result.as_ref().unwrap();
        assert_eq!(sums.pages, vec![42]);
        assert_eq!(sums.row, Some(99));

        filler.join();
        assert!(!filler.submit(FillJob {
            owner: FillOwner::Put(4),
            window: 3,
            work: Box::new(|| {
                Ok(Checksums {
                    pages: Vec::new(),
                    row: None,
                })
            }),
        }));
    }

    #[test]
    fn host_filler_drop_joins_in_flight_job_before_returning() {
        let finished = Arc::new(AtomicBool::new(false));
        let mark = Arc::clone(&finished);
        let check_after_drop = Arc::clone(&finished);
        let filler = HostFiller::start(Arc::new(Notify::new())).unwrap();
        let (started_tx, started_rx) = mpsc::sync_channel::<()>(1);
        let (gate_tx, gate_rx) = mpsc::sync_channel::<()>(1);
        let (dropping_tx, dropping_rx) = mpsc::sync_channel::<()>(1);
        let (drop_done_tx, drop_done_rx) = mpsc::sync_channel::<bool>(1);

        assert!(filler.submit(FillJob {
            owner: FillOwner::Put(7),
            window: 0,
            work: Box::new(move || {
                started_tx.send(()).unwrap();
                let _ = gate_rx.recv();
                mark.store(true, Ordering::SeqCst);
                Ok(Checksums {
                    pages: Vec::new(),
                    row: None,
                })
            }),
        }));

        // Confirm the worker is actively executing the job before dropping HostFiller.
        started_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("worker must start in-flight job");

        let dropper = thread::spawn(move || {
            dropping_tx.send(()).unwrap();
            drop(filler);
            let saw_finished = check_after_drop.load(Ordering::SeqCst);
            drop_done_tx.send(saw_finished).unwrap();
        });

        // Confirm the dropper thread has started before checking that drop blocks.
        dropping_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("dropper thread must start");

        // Drop must remain blocked while the job is gated.
        assert!(
            matches!(
                drop_done_rx.recv_timeout(Duration::from_millis(50)),
                Err(mpsc::RecvTimeoutError::Timeout)
            ),
            "HostFiller::drop returned before in-flight job completed"
        );

        // Release the job and verify drop observed `finished == true` immediately on return.
        gate_tx.send(()).unwrap();
        let saw_finished = drop_done_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("HostFiller::drop must finish after in-flight job unblocks");
        dropper.join().unwrap();
        assert!(
            saw_finished,
            "HostFiller::drop must join its worker thread before returning"
        );
    }

    #[test]
    fn host_filler_abandon_returns_without_blocking_on_gated_job() {
        let mut filler = HostFiller::start(Arc::new(Notify::new())).unwrap();
        let (started_tx, started_rx) = mpsc::sync_channel::<()>(1);
        let (gate_tx, gate_rx) = mpsc::sync_channel::<()>(1);
        let (done_tx, done_rx) = mpsc::sync_channel::<()>(1);

        assert!(filler.submit(FillJob {
            owner: FillOwner::Put(8),
            window: 0,
            work: Box::new(move || {
                started_tx.send(()).unwrap();
                let _ = gate_rx.recv();
                done_tx.send(()).unwrap();
                Ok(Checksums {
                    pages: Vec::new(),
                    row: None,
                })
            }),
        }));

        started_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("worker must start gated job");

        let (drop_tx, drop_rx) = mpsc::sync_channel::<bool>(1);
        let dropper = thread::spawn(move || {
            filler.abandon();
            let submitted_after = filler.submit(FillJob {
                owner: FillOwner::Put(9),
                window: 1,
                work: Box::new(|| {
                    Ok(Checksums {
                        pages: Vec::new(),
                        row: None,
                    })
                }),
            });
            drop(filler);
            drop_tx.send(submitted_after).unwrap();
        });
        let submitted_after = drop_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("abandon + HostFiller::drop must not block on a gated job");
        assert!(!submitted_after);
        dropper.join().unwrap();

        gate_tx.send(()).unwrap();
        done_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("abandoned worker should finish once released");
    }
}
