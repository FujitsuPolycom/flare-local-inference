# Remote expert storage over TCP

This experimental fork lets a machine with spare RAM supply the weights that
a prepared core would otherwise read from local storage during inference.
The serving GPUs run all expert computation. The storage process needs no
GPU and does not join the serving ranks. Embedding tables, prefix checkpoints,
and RoCE topology are unchanged.

**Use only on an isolated, trusted network.** TCP connections have no peer
authentication or encryption. Anyone with network access and a matching
catalog digest can retrieve weights. Bind to a private address and restrict
access to the serving hosts. SHA-256 checks detect incorrect bytes but provide
no confidentiality or client authorization.

## Requirements

- Build the same revision on both hosts using the [build guide](../AGENTS.md#build-run-and-test).
  The ordinary CLI build includes TCP support. A RoCE build is only needed
  when the serving ranks themselves use RoCE.
- Keep a complete local copy of the same signed payload-format core on each
  host. Select a deployment whose asynchronous transfer channels each have a
  nonempty external extent table. A resident-only core cannot use this option.
  The fork does not convert weights or change the graph contract.
- Allow RAM for the sum of all declared extent lengths across ranks, plus
  metadata, connection buffers, the OS, and other services. Repeated ranges
  count toward the limit each time. The mirror uses ordinary process memory,
  which can swap under pressure.

## Start the mirror

For a single-deployment core, an example with a 64 GiB weight-data ceiling is

```sh
flare expert-serve /srv/models/core --listen 192.0.2.10:7200 --memory-limit 64G
```

Replace the documentation address with the storage host's private IP.
For a multi-deployment core, specify the pooled deployment with
`--deployment ID` on both machines. Use the same
[publisher trust process](signing.md) as local serving. The storage command
accepts `--publisher-keys PATH` and `--trust-store PATH`. It verifies the
weights and reads only the declared ranges into the mirror before listening.
Stop the mirror after the inference processes have drained.

## Use it for a serving run

Add `--expert-offload-remote 192.0.2.10:7200` to the equivalent local
`flare run` invocation. Every rank must reach that address. A hostname is
resolved to one address by the launcher. A literal IP avoids differences in
host name resolution. Existing `--pool-ram` and `--pool-vram` limits still
control local capacity. Omit the remote address to return to local reads.

The serving host verifies the stored weights and scans the selected ranges
at startup to compute a SHA-256 digest per extent. This costs local reads at
startup and does not save disk space. After startup, the existing transfer
worker requests individual extents over one TCP connection per channel.
Prepared graphs still determine demand, prefetch and cache residency.
A channel opens only if the peer has the same ordered extent lengths and
digests. The mirror permits up to 64 simultaneous connections.

Each read has a ten-second deadline from submission, including queue time.
The client checks each response against the local digest before publishing
a successful completion. A short read, mismatched digest, connection loss
during a read or timeout fails the transfer channel. There is no silent
fallback. Restore the mirror and restart the affected serving process.
Where sleep is supported, draining closes each connection and wake negotiates
the catalog again.

## Scope of verification

CPU tests exercise the signed directory, RAM limit, loopback TCP reads,
byte equality, partial-read cancellation, reconnect, rejection of incorrect
catalogs and corrupt responses, and selection of pooled deployments.
GPU serving, host-to-host performance, and recovery under real workloads
require [hardware qualification](TODO.txt). The transport provides no
RDMA, remote computation, or diskless core loading.
