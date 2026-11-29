/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use std::{fmt::Write as _, time::Duration};

use super::{ExecutionManifest, Fence, FrameCompletion, Result, VecDeque, invalid};
use crate::execution::GraphKind;

pub(crate) trait PendingFrame {
    fn fence(&self) -> Fence;
    fn graph(&self) -> usize;
    fn grammar(&self) -> bool;
    fn committed(&self) -> bool;
    fn ready(&self) -> &[bool];
    fn ready_mut(&mut self) -> &mut [bool];
    fn completions(&self) -> &[Option<FrameCompletion>];
    fn completions_mut(&mut self) -> &mut [Option<FrameCompletion>];
}

pub(crate) fn can_submit_pending<P: PendingFrame>(
    pending: &VecDeque<P>,
    barrier: bool,
    manifest: &ExecutionManifest,
) -> bool {
    pending.len() < 2
        && pending.back().is_none_or(|frame| frame.committed())
        && (!barrier || pending.is_empty())
        && !pending.iter().any(|frame| {
            frame.grammar()
                || !matches!(
                    manifest.graphs[frame.graph()].kind,
                    GraphKind::Decode | GraphKind::Speculative
                )
        })
}

pub(crate) fn record_ready<P: PendingFrame>(
    pending: &mut VecDeque<P>,
    peer: usize,
    fence: Fence,
    graph: usize,
) -> Result<()> {
    let frame = pending
        .iter_mut()
        .find(|frame| frame.fence() == fence)
        .ok_or_else(|| invalid("unexpected rank readiness fence"))?;
    if frame.graph() != graph || frame.ready()[peer] || frame.committed() {
        return Err(invalid("rank readiness identity or state differs"));
    }
    frame.ready_mut()[peer] = true;
    Ok(())
}

pub(crate) fn record_local_completion<P: PendingFrame>(
    pending: &mut VecDeque<P>,
    completion: FrameCompletion,
) -> Result<()> {
    let frame = pending
        .iter_mut()
        .find(|frame| frame.fence() == completion.fence)
        .ok_or_else(|| invalid("unexpected rank-zero completion fence"))?;
    if !frame.committed() || frame.graph() != completion.graph_index {
        return Err(invalid("rank-zero completion identity or state differs"));
    }
    if frame.completions()[0].is_some() {
        return Err(invalid("duplicate rank-zero completion"));
    }
    frame.completions_mut()[0] = Some(completion);
    Ok(())
}

pub(crate) fn record_peer_completion<P: PendingFrame>(
    pending: &mut VecDeque<P>,
    peer: usize,
    completion: FrameCompletion,
) -> Result<()> {
    let expected = pending
        .iter_mut()
        .find(|frame| frame.completions()[peer + 1].is_none())
        .ok_or_else(|| invalid("unexpected rank completion"))?;
    if !expected.committed()
        || expected.fence() != completion.fence
        || expected.graph() != completion.graph_index
    {
        return Err(invalid("rank completion order or identity differs"));
    }
    expected.completions_mut()[peer + 1] = Some(completion);
    Ok(())
}

pub(crate) fn ready_to_commit<P: PendingFrame>(frame: &P) -> bool {
    !frame.committed() && frame.ready().iter().all(|ready| *ready)
}

pub(crate) fn dispatch_commit<P>(
    peers: &mut [P],
    mut send: impl FnMut(&mut P) -> Result<()>,
) -> Result<()> {
    for peer in peers {
        send(peer)?;
    }
    Ok(())
}

pub(crate) fn commit_and_launch<P>(
    peers: &mut [P],
    send: impl FnMut(&mut P) -> Result<()>,
    local_submit: impl FnOnce() -> Result<()>,
) -> Result<()> {
    dispatch_commit(peers, send)?;
    local_submit()
}

pub(crate) fn pop_completed_front<P: PendingFrame>(pending: &mut VecDeque<P>) -> Option<P> {
    if !pending
        .front()
        .is_some_and(|frame| frame.completions().iter().all(Option::is_some))
    {
        return None;
    }
    pending.pop_front()
}

pub(crate) fn format_completion_deadline_error<P: PendingFrame>(
    frame: &P,
    manifest: &ExecutionManifest,
    elapsed: Duration,
    pending_count: usize,
) -> String {
    let mut message = String::from("tensor-parallel graph completion deadline expired:");
    match manifest.graphs.get(frame.graph()) {
        Some(graph) => {
            let _ = write!(
                message,
                " graph={} (index={}, kind={:?}, batch={}, tokens={}, packed={})",
                graph.name,
                frame.graph(),
                graph.kind,
                graph.batch_capacity,
                graph.token_capacity,
                graph.packed_tokens(),
            );
        }
        None => {
            let _ = write!(message, " graph=<unknown> (index={})", frame.graph());
        }
    }
    let mut ranks_done = Vec::new();
    let mut ranks_pending = Vec::new();
    for (rank, completion) in frame.completions().iter().enumerate() {
        if completion.is_some() {
            ranks_done.push(rank);
        } else {
            ranks_pending.push(rank);
        }
    }
    let _ = write!(
        message,
        " fence={} grammar={} committed={} pending={} elapsed_ms={} ranks_done={ranks_done:?} ranks_pending={ranks_pending:?}",
        frame.fence().0,
        frame.grammar(),
        frame.committed(),
        pending_count,
        elapsed.as_millis(),
    );
    if !frame.committed() && !frame.ready().is_empty() {
        let mut peers_ready = Vec::new();
        let mut peers_not_ready = Vec::new();
        for (peer, ready) in frame.ready().iter().enumerate() {
            if *ready {
                peers_ready.push(peer + 1);
            } else {
                peers_not_ready.push(peer + 1);
            }
        }
        let _ = write!(
            message,
            " peers_ready={peers_ready:?} peers_not_ready={peers_not_ready:?}",
        );
    }
    message
}
