# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Rank zero admits each peer rank once, from its own host, running rank zero's sources."""

import atexit
import os
import shutil
import tempfile
import threading
from pathlib import Path

import pytest

from ignition.preparation import host_ranks
from ignition.preparation.host_ranks import HostRendezvous, knock

_TEST_TOKEN_DIR = Path(tempfile.mkdtemp(prefix="flare-test-host-ranks-"))
atexit.register(lambda: shutil.rmtree(_TEST_TOKEN_DIR, ignore_errors=True))
_TEST_TOKEN_FILE = _TEST_TOKEN_DIR / "agent.token"
_TEST_TOKEN_FILE.write_bytes(b"test-rendezvous-shared-secret-key-0123456789abcdef")
os.chmod(_TEST_TOKEN_FILE, 0o600)


def _write_token(path: Path, secret: bytes) -> Path:
    path.write_bytes(secret)
    os.chmod(path, 0o600)
    return path


def topology(boot):
    return {"host": boot, "boot_id": boot, "rdma": [],
            "gpu": {"name": "NVIDIA GB10", "uuid": f"GPU-{boot}", "total_bytes": 1 << 37,
                    "free_bytes": 1 << 36, "capability": [12, 1]}}


def rendezvous(world=2, *, checkpoint_token_file=_TEST_TOKEN_FILE):
    owner = HostRendezvous(
        "127.0.0.1:0", world, identity="same", topology=topology("zero"),
        checkpoint_token_file=checkpoint_token_file,
    )
    return owner, f"127.0.0.1:{owner.listener.getsockname()[1]}"


def join(address, rank, world=2, *, identity="same", boot=None, results=None,
         checkpoint_token_file=_TEST_TOKEN_FILE):
    try:
        sockets = knock(
            address, rank, world, identity=identity,
            topology=topology(boot or f"peer{rank}"),
            checkpoint_token_file=checkpoint_token_file,
            timeout=10,
        )
        if results is not None:
            results.append(sockets)
    except (RuntimeError, ValueError) as error:
        if results is not None:
            results.append(error)


@pytest.mark.parametrize("world", [2, 3, 4, 6, 8, 16])
def test_admits_every_peer_rank_with_its_executor_connection(world):
    owner, address = rendezvous(world)
    results = []
    peers = [threading.Thread(target=join, args=(address, rank, world), kwargs={"results": results})
             for rank in reversed(range(1, world))]
    try:
        for peer in peers:
            peer.start()
        topologies = owner.accept(timeout=10)
        for peer in peers:
            peer.join()
        expected = ("zero", *(f"peer{rank}" for rank in range(1, world)))
        assert tuple(item["boot_id"] for item in topologies) == expected
        assert owner.hosts == expected
        assert len(results) == world - 1
        assert all(isinstance(result, tuple) for result in results)
        group = host_ranks.HostRankGroup.__new__(host_ranks.HostRankGroup)
        group.rendezvous = owner
        assert len(group.connections) == len(group.controls) == world - 1
    finally:
        owner.listener.close()
        for peer in owner.peers.values():
            for sock in (peer.control, peer.executor):
                if sock is not None:
                    sock.close()
        for result in results:
            if isinstance(result, tuple):
                result[0].close()
                result[1].close()


@pytest.mark.parametrize("world", [0, 1, -2, 17, True, False, 8.0, "8", None])
def test_rejects_invalid_world_sizes(world):
    with pytest.raises(ValueError, match="between 2 and 16 ranks"):
        HostRendezvous(
            "127.0.0.1:0", world, identity="same", topology=topology("zero"),
            checkpoint_token_file=_TEST_TOKEN_FILE,
        )


@pytest.mark.parametrize("arguments, reason", [
    ({"identity": "other"}, "source identity"),
    ({"world": 4}, "world size"),
])
def test_rejects_peers_that_differ_from_rank_zero(arguments, reason):
    owner, address = rendezvous()
    results = []
    peer = threading.Thread(target=join, args=(address, 1), kwargs={**arguments, "results": results})
    peer.start()
    with pytest.raises(TimeoutError):
        owner.accept(timeout=2)
    peer.join()
    assert isinstance(results[0], RuntimeError) and reason in str(results[0])


def test_rejects_a_second_process_for_an_admitted_rank():
    owner, address = rendezvous(4)
    failures = []

    def admit():
        try:
            owner.accept(timeout=3)
        except TimeoutError as error:
            failures.append(error)

    accepting = threading.Thread(target=admit)
    accepting.start()
    results = []
    join(address, 1, 4, results=results)
    join(address, 1, 4, results=results)
    accepting.join()
    assert isinstance(results[0], tuple) and failures
    assert isinstance(results[1], RuntimeError) and "already joined" in str(results[1])


def test_requires_one_rank_per_host():
    owner, address = rendezvous()
    peer = threading.Thread(target=join, args=(address, 1), kwargs={"boot": "zero"})
    peer.start()
    with pytest.raises(ValueError, match="different host"):
        owner.accept(timeout=10)
    peer.join()


def test_finds_the_interface_holding_an_address():
    assert host_ranks.interface_of("127.0.0.1") == "lo"
    with pytest.raises(RuntimeError):
        host_ranks.interface_of("203.0.113.7")


def test_multi_host_preparation_requires_a_hub_checkpoint(tmp_path):
    from types import SimpleNamespace

    owner, _ = rendezvous()
    owner.listener.close()
    with pytest.raises(ValueError, match="hub cache"):
        owner.prepare(tmp_path / "local-model", None, None,
                      checkpoint=SimpleNamespace(repository="org/model", revision="rev"))


def test_local_checkpoint_source_must_match_its_declared_directory(tmp_path):
    from types import SimpleNamespace

    owner, _ = rendezvous()
    owner.listener.close()
    with pytest.raises(ValueError, match="declared source"):
        owner.prepare(tmp_path / "source", None, None,
                      checkpoint=SimpleNamespace(repository=str(tmp_path / "other"), revision="path-id"))



def test_export_manifest_transfers_only_absent_files(tmp_path):
    from ignition.preparation.core_file import container_header, read_sources, write_sources
    from ignition.preparation.runtime_core_pb2 import ModelIndex, BundleIndex, Span
    from tests.preparation.test_export_transfer import transfer
    import hashlib

    data = container_header(8) + b'weights!'
    weights = tmp_path / (hashlib.sha256(data).hexdigest() + '.safetensors')
    weights.write_bytes(data)
    code = tmp_path / 'code.bin'
    code.write_bytes(b'kernel')
    bundle = BundleIndex(resources={'weights': Span(nbytes=8), 'kernel': Span(offset=4096, nbytes=6)})
    bundle.allocations.add(name='weights', file='weights')
    bundle.modules.add(name='kernel', file='kernel')
    manifest = tmp_path / 'rank.json'
    write_sources(manifest, ModelIndex(version=4, ranks=[bundle]),
                  [(0, weights, 4096, 8), (4096, code, 0, 6)])
    for iteration in range(2):
        destination = tmp_path / f'received-{iteration}' / 'rank.json'
        report = transfer(manifest, destination, tmp_path / 'cache', streams=2, no_weights=iteration == 1)
        assert report['files'] == (2 if iteration == 0 else 1)
        assert report['payload_bytes'] == (len(data) + 6 if iteration == 0 else 6)
        index, locate = read_sources(destination)
        for name, expected in [('weights', b'weights!'), ('kernel', b'kernel')]:
            path, offset, count = locate(index.ranks[0].resources[name])[0]
            assert path.read_bytes()[offset:offset + count] == expected


def test_export_subprocess_reopens_more_sources_than_descriptor_limit(tmp_path):
    import subprocess
    import sys
    from contextlib import ExitStack
    from tests.preparation.test_export_transfer import channels, manifest, receive, sockets, assert_contents

    path, contents = manifest(tmp_path / 'peer', 256, blob=False)
    code = """
import resource, socket, sys
from ignition.preparation.host_ranks import send_export_sources
from ignition.preparation.checkpoint_source import Channel
from tests.preparation.test_export_transfer import core
resource.setrlimit(resource.RLIMIT_NOFILE, (64, resource.getrlimit(resource.RLIMIT_NOFILE)[1]))
with socket.socket(fileno=int(sys.argv[1])) as control:
    control.settimeout(10)
    connections = [socket.socket(fileno=int(fd)) for fd in sys.argv[3:]]
    channels = [Channel(connection, b'k' * 32, server=False) for connection in connections]
    send_export_sources(control, core(sys.argv[2]), {}, channels=channels)
"""
    with ExitStack() as stack:
        control, peer = sockets(stack)
        roots, peers = channels(stack, 2)
        inherited = (peer.fileno(), *(channel.connection.fileno() for channel in peers))
        child = subprocess.Popen([sys.executable, '-c', code, str(peer.fileno()), str(path),
                                  *(str(channel.connection.fileno()) for channel in peers)],
                                 pass_fds=inherited, stderr=subprocess.PIPE)
        peer.close()
        for channel in peers:
            channel.connection.close()
        try:
            report = receive(control, roots, tmp_path / 'received.json', tmp_path / 'cache')
            _, errors = child.communicate(timeout=10)
            assert child.returncode == 0, errors.decode()
            assert report['files'] == 256
            assert_contents(tmp_path / 'received.json', contents)
        finally:
            if child.poll() is None:
                child.kill()
            child.communicate(timeout=10)


def test_cluster_export_combines_received_sources_into_payload_core(tmp_path):
    from helios.tests.signing import publisher
    from ignition.preparation.core_file import combine
    from ignition.preparation.core_snapshot import export_options
    from tests.preparation.test_export_transfer import transfer
    from tests.preparation.payload_fixture import rank_source, manifest, schema
    from safetensors import safe_open

    local = rank_source(tmp_path / 'local', data=b'weights-0')
    remote = rank_source(tmp_path / 'remote', data=b'weights-1')
    received = tmp_path / 'received' / 'rank-1.json'
    report = transfer(remote, received, tmp_path / 'cache', streams=2)
    assert report['files'] == 3
    output = tmp_path / 'core'
    with export_options(tmp_path / 'cache'):
        combine(output, [local, received], [], publisher=publisher(), cluster=(2, 'fixture-cluster'))
    envelope = manifest(output)
    deployment = schema()('DeploymentBody').FromString(envelope.deployments[0].body)
    assert deployment.deployment_id == 'gb202-tp2-cluster'
    assert deployment.cluster.world == 2 and deployment.cluster.export_id == 'fixture-cluster'
    assert len(envelope.ranks) == 2
    contents = set()
    for path in output.rglob('*.safetensors'):
        with safe_open(path, framework='numpy') as file:
            for key in file.keys():
                contents.add(file.get_tensor(key).tobytes())
    assert {b'weights-0', b'weights-1'} <= contents


def test_host_export_cache_only_uses_native_workspace_and_staging(tmp_path, monkeypatch):
    """Cache-only host export passes no destination, propagates staging, and sets cache_only."""
    from pathlib import Path
    from types import SimpleNamespace

    import flare_heliopause
    from ignition.preparation import host_ranks, core_file, runtime_core

    calls = {}

    class Stage:
        def __init__(self, destination, staging, cache):
            calls['stage'] = (destination, staging, cache)
            self.path = str(tmp_path / 'workspace')
            (tmp_path / 'workspace').mkdir(exist_ok=True)

        def rank_path(self, rank):
            return str(tmp_path / 'workspace' / f'rank-{rank}.json')

        def retain_sources(self, paths):
            calls.setdefault('retained', []).append(list(paths))

        def close(self):
            calls['closed'] = True

    def fake_export_model(model, images, storage, path, **kwargs):
        Path(path).write_text('{}')
        return SimpleNamespace(memory_inventory={})

    def fake_combine(destination, roots, peers, **kwargs):
        calls['combine'] = (destination, list(roots), kwargs)
        return SimpleNamespace(model='m', entry='e')

    monkeypatch.setattr(flare_heliopause, 'NativeExportStage', Stage)
    monkeypatch.setattr(runtime_core, 'export_model', fake_export_model)
    monkeypatch.setattr(core_file, 'combine', fake_combine)
    monkeypatch.setattr(host_ranks, 'send_json', lambda control, value: None)
    from ignition.preparation import memory_inventory
    monkeypatch.setattr(memory_inventory, 'print_inventory', lambda *args, **kwargs: None)
    monkeypatch.setattr(host_ranks, '_export_channels', lambda channels: [])
    monkeypatch.setattr(
        flare_heliopause, 'export_receive_ranks',
        lambda requests, cache, no_weights, owners, stage: __import__('json').dumps(
            [{'inventory': {}, 'channels': [{'sent': 0, 'received': 0}], 'stats': {
                'payload_bytes': 0, 'payload_seconds': 0.0, 'payload_gbps': 0.0,
                'streams': 1, 'transport': 'fabric-tcp'}}]))

    group = object.__new__(host_ranks.HostRankGroup)
    control = SimpleNamespace(fileno=lambda: 7)
    group.rendezvous = SimpleNamespace(world=2, peers={1: SimpleNamespace(control=control)})
    group.model = object()
    channel = SimpleNamespace(sent=0, received=0)
    group.checkpoint_fabric = SimpleNamespace(
        readers={(1, 0): SimpleNamespace(channel=channel)}, streams=1, close=lambda: None)
    group._started = False
    group._closed = False
    group._close_checkpoint_fabric = lambda: None
    group.close = lambda: None
    storage = SimpleNamespace(host_regions=[])
    staging = tmp_path / 'staging'

    options = {}

    from ignition.preparation.core_snapshot import export_options
    with export_options(tmp_path / 'cache'):
        result = host_ranks.HostRankGroup.export(
            group, None, options=options, export_id='export', images=None,
            storage=storage, publisher=object(), staging=staging, form='directory')
    assert calls['stage'] == (None, staging, tmp_path / 'cache')
    assert calls['closed'] is True
    destination, _roots, kwargs = calls['combine']
    assert destination is None
    assert kwargs['cache_only'] is True
    assert result.model == 'm'


def test_host_export_without_configured_cache_fails_before_peer_commands(tmp_path, monkeypatch):
    """Missing core-cache configuration fails before any workspace or peer side effect."""
    from types import SimpleNamespace

    import flare_heliopause
    from ignition.preparation import host_ranks

    side_effects = []

    class Stage:
        def __init__(self, *args):
            side_effects.append(('stage', args))

    monkeypatch.setattr(flare_heliopause, 'NativeExportStage', Stage)
    monkeypatch.setattr(host_ranks, 'send_json',
                        lambda control, value: side_effects.append(('send', value)))

    control = SimpleNamespace(fileno=lambda: 7)
    group = object.__new__(host_ranks.HostRankGroup)
    group.rendezvous = SimpleNamespace(world=2, peers={1: SimpleNamespace(control=control)})
    group.model = object()
    group.checkpoint_fabric = SimpleNamespace(readers={}, streams=1, close=lambda: None)
    group._started = False
    group._closed = False

    # No export_options context: settings are absent.
    with pytest.raises(RuntimeError, match='configured core cache'):
        host_ranks.HostRankGroup.export(
            group, None, options={}, export_id='export', images=None,
            storage=SimpleNamespace(host_regions=[]), publisher=object())
    assert side_effects == [], f"peer or workspace side effects: {side_effects}"


def test_host_rendezvous_validates_and_transmits_b12x_environment():
    import hmac
    import secrets
    import socket

    expected = {"B12X_W4A16_A4_PREFILL": "1"}
    owner = HostRendezvous("127.0.0.1:0", 2, identity="same", topology=topology("zero"),
                           checkpoint_token_file=_TEST_TOKEN_FILE,
                           b12x_environment=expected)
    address = f"127.0.0.1:{owner.listener.getsockname()[1]}"
    assert owner.b12x_environment == expected

    results = []
    peer = threading.Thread(target=join, args=(address, 1), kwargs={"results": results})
    peer.start()
    try:
        owner.accept(timeout=10)
        peer.join(timeout=10)
        assert len(results) == 1 and isinstance(results[0], tuple)
        control, executor, received = results[0]
        try:
            assert received == expected
        finally:
            control.close()
            executor.close()
    finally:
        for admitted in owner.peers.values():
            for sock in (admitted.control, admitted.executor):
                if sock is not None:
                    sock.close()
        owner.listener.close()

    for bad in ({"OTHER_VAR": "1"}, {"B12X_COMPILE_CACHE_DIR": "/tmp/x"}, {"B12X_FLAG": 1}):
        with pytest.raises(ValueError, match="b12x environment"):
            HostRendezvous("127.0.0.1:0", 2, identity="same", topology=topology("zero"),
                           checkpoint_token_file=_TEST_TOKEN_FILE,
                           b12x_environment=bad)

    # knock rejects malformed b12x_environment from an authenticated rank zero and closes its control socket.
    listener = socket.create_server(("127.0.0.1", 0))
    port = listener.getsockname()[1]
    key = _TEST_TOKEN_FILE.read_bytes().strip()

    def bad_server():
        conn, _ = listener.accept()
        with conn:
            hello = host_ranks._receive_raw_json(conn)
            server_nonce = secrets.token_hex(32)
            host_ranks._send_raw_json(conn, {
                "protocol": host_ranks.PROTOCOL,
                "channel": "control",
                "rank": hello["rank"],
                "world": hello["world"],
                "identity": hello["identity"],
                "nonce": server_nonce,
            })
            reply = host_ranks._receive_raw_json(conn)
            peer_nonce = reply["nonce"]
            expected_peer = host_ranks._handshake_proof(
                key, b"rendezvous-peer", protocol=host_ranks.PROTOCOL, channel="control",
                rank=1, world=2, identity="same", server_nonce=server_nonce, peer_nonce=peer_nonce,
                topology_sha256=host_ranks._topology_digest(hello["topology"]),
            )
            assert hmac.compare_digest(reply["proof"], expected_peer)
            server_proof = host_ranks._handshake_proof(
                key, b"rendezvous-root", protocol=host_ranks.PROTOCOL, channel="control",
                rank=1, world=2, identity="same", server_nonce=server_nonce, peer_nonce=peer_nonce,
                topology_sha256=host_ranks._topology_digest(hello["topology"]),
            )
            host_ranks._send_raw_json(conn, {"proof": server_proof})
            session_key = host_ranks._handshake_session_key(
                key, protocol=host_ranks.PROTOCOL, channel="control",
                rank=1, world=2, identity="same", server_nonce=server_nonce, peer_nonce=peer_nonce,
                topology_sha256=host_ranks._topology_digest(hello["topology"]),
            )
            auth = host_ranks.AuthChannel(conn, session_key, server=True)
            auth.send_json({
                "accepted": True,
                "session": "s",
                "b12x_environment": {"B12X_COMPILE_CACHE_DIR": "/bad"},
            })

    server = threading.Thread(target=bad_server)
    server.start()
    try:
        with pytest.raises(ValueError, match="b12x environment"):
            knock(
                f"127.0.0.1:{port}", 1, 2, identity="same", topology=topology("peer1"),
                checkpoint_token_file=_TEST_TOKEN_FILE, timeout=5,
            )
    finally:
        server.join(timeout=5)
        listener.close()


def test_join_applies_b12x_environment_after_knock_before_importing_b12x(tmp_path, monkeypatch):
    from pathlib import Path
    from types import SimpleNamespace

    from ignition.cli import serve
    from ignition.cli.config import Configuration

    peer_cache = tmp_path / "peer-kernels"
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(f'[paths]\nkernel_cache = "{peer_cache.as_posix()}"\n')
    config = Configuration.load(cfg_path)
    gpu = SimpleNamespace(index=0, name="NVIDIA GB10", uuid="GPU-peer", total_bytes=1 << 37,
                          free_bytes=1 << 36, capability=(12, 1))
    events = []

    class FakeSocket:
        def __init__(self):
            self.closed = False

        def close(self):
            self.closed = True

    control, executor = FakeSocket(), FakeSocket()
    monkeypatch.setattr(serve.Configuration, "load", lambda path: config)
    monkeypatch.setattr(serve.Host, "discover", lambda: SimpleNamespace(gpus=(gpu,)))
    monkeypatch.setattr(host_ranks, "source_identity", lambda: (events.append("source_identity") or "id"))
    monkeypatch.setattr(host_ranks, "local_topology", lambda g: {"host": "peer"})

    def fake_knock(*args, **kwargs):
        events.append("knock")
        return control, executor, {"B12X_W4A16_A4_PREFILL": "1"}

    def fake_apply(cfg, gpus, b12x=()):
        events.append(("environment.apply", tuple(gpus), dict(b12x)))

    def fake_serve_peer(ctrl, exec_, rank, world, **kwargs):
        events.append(("serve_peer", Path(kwargs["kernel_cache"])))

    monkeypatch.setattr(host_ranks, "knock", fake_knock)
    monkeypatch.setattr(serve.environment, "apply", fake_apply)
    monkeypatch.setattr(host_ranks, "serve_peer", fake_serve_peer)

    args = SimpleNamespace(config=cfg_path, gpu=0, rendezvous="127.0.0.1:29630", rank=1, ranks=2)
    assert serve.join(args) == 0
    assert events == [
        "source_identity",
        "knock",
        ("environment.apply", (gpu,), {"B12X_W4A16_A4_PREFILL": "1"}),
        ("serve_peer", peer_cache),
    ]

    # If environment.apply fails after knock, join closes both rendezvous sockets.
    control2, executor2 = FakeSocket(), FakeSocket()
    monkeypatch.setattr(host_ranks, "knock", lambda *a, **kw: (control2, executor2, {"B12X_W4A16_A4_PREFILL": "1"}))
    monkeypatch.setattr(serve.environment, "apply", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("apply boom")))
    with pytest.raises(RuntimeError, match="apply boom"):
        serve.join(args)
    assert control2.closed and executor2.closed


def test_join_does_not_import_b12x_or_torch_before_environment_apply(tmp_path):
    import subprocess
    import sys

    code = r'''
import sys
from pathlib import Path
from types import SimpleNamespace
from ignition.cli import serve
from ignition.cli.config import Configuration
from ignition.preparation import host_ranks

tmp = Path(sys.argv[1])
cfg = Configuration.load(tmp / "config.toml")
gpu = SimpleNamespace(index=0, name="NVIDIA GB10", uuid="GPU-peer", total_bytes=1 << 37,
                      free_bytes=1 << 36, capability=(12, 1))
serve.Configuration.load = lambda path: cfg
serve.Host.discover = lambda: SimpleNamespace(gpus=(gpu,))
host_ranks.source_identity = lambda: "id"
host_ranks.local_topology = lambda g: {"host": "peer"}
host_ranks.knock = lambda *a, **kw: (SimpleNamespace(close=lambda: None), SimpleNamespace(close=lambda: None),
                                     {"B12X_W4A16_A4_PREFILL": "1"})

def check_apply(configuration, gpus, b12x=()):
    assert "torch" not in sys.modules, "torch imported before environment.apply"
    assert "b12x" not in sys.modules, "b12x imported before environment.apply"
    assert "flashinfer" not in sys.modules, "flashinfer imported before environment.apply"
    assert dict(b12x) == {"B12X_W4A16_A4_PREFILL": "1"}

serve.environment.apply = check_apply
host_ranks.serve_peer = lambda *a, **kw: None
args = SimpleNamespace(config=tmp / "config.toml", gpu=0, rendezvous="127.0.0.1:29630", rank=1, ranks=2)
assert serve.join(args) == 0
'''
    (tmp_path / "config.toml").write_text("")
    result = subprocess.run([sys.executable, "-c", code, str(tmp_path)],
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr


def test_serve_peer_remaps_kernel_cache_and_forwards_export_options(tmp_path, monkeypatch):
    import contextlib
    import signal
    from pathlib import Path
    from types import SimpleNamespace
    import flare_heliopause
    import torch.distributed as dist

    from ignition.preparation import checkpoint_source as transport, core_snapshot, runtime_core
    from ignition.preparation.bootstrap import BasePreparationConfig

    rank0_cache = tmp_path / "rank0-host" / "kernels"
    peer_cache = tmp_path / "peer-host" / "kernels"
    observed = {}

    def prepare(snapshot, config, *, rank, group, progress=None):
        observed["rank"] = rank
        observed["kernel_cache"] = config.kernel_cache
        return SimpleNamespace(memory_report={}, manifest=lambda: None, close=lambda: None)

    class FakeSource:
        def __init__(self, *args, **kwargs):
            self.stats = {"payload_bytes": 0}
            self.streams = 1
            self.channel_stats = []

        def activate(self):
            return contextlib.nullcontext(tmp_path)

        def finish(self, *, keep_transport=False):
            pass

        def report(self):
            return {"transport": "test", "payload_seconds": 0.0, "payload_gbps": 0.0}

        def close_transport(self):
            pass

        def close(self):
            pass

    class FakeStage:
        def __init__(self, destination, staging, cache):
            self.path = str(tmp_path / "stage")
            (tmp_path / "stage").mkdir(exist_ok=True)

        def rank_path(self, rank):
            return str(tmp_path / "stage" / f"rank-{rank}.json")

        def close(self):
            pass

    class Control:
        def getsockname(self):
            return "127.0.0.1", 0

        def close(self):
            pass

    def fake_export_model(*args, **kwargs):
        active = core_snapshot._OPTIONS.get()
        observed["export_kernel_cache"] = active.kernel_cache
        observed["export_remote_cache"] = active.remote_cache
        observed["export_no_weights"] = active.no_weights
        return SimpleNamespace(memory_inventory={}, native_output=None)

    config = BasePreparationConfig(kernel_cache=rank0_cache)
    assignment = {
        "config": config,
        "prepare": prepare,
        "store": ("127.0.0.1", 1234),
        "exporting": False,
    }
    commands = iter((
        {"cmd": "checkpoint-source", "repository": "org/model", "revision": "rev"},
        {"cmd": "export", "options": {}, "settings": host_ranks._encode_export_options(
            core_snapshot.ExportOptions(tmp_path / "rank0-core", no_weights=True, kernel_cache=rank0_cache)
        )},
        {"cmd": "close"},
    ))

    monkeypatch.setattr(transport, "RemoteSource", FakeSource)
    monkeypatch.setattr(transport, "token", lambda path: b"test" * 8)
    monkeypatch.setattr(host_ranks, "_watch_until_closed", lambda *args, **kwargs: None)
    monkeypatch.setattr(host_ranks, "_use_interface", lambda *args: None)
    monkeypatch.setattr(host_ranks, "receive_json", lambda *args: next(commands))
    monkeypatch.setattr(host_ranks, "receive_assignment", lambda *args: assignment)
    monkeypatch.setattr(host_ranks, "send_json", lambda *args: None)
    monkeypatch.setattr(host_ranks, "send_export_sources", lambda *args, **kwargs: None)
    monkeypatch.setattr(flare_heliopause, "NativeExportStage", FakeStage)
    monkeypatch.setattr(runtime_core, "export_model", fake_export_model)
    monkeypatch.setattr(dist, "TCPStore", lambda *args, **kwargs: None)
    monkeypatch.setattr(dist, "init_process_group", lambda *args, **kwargs: None)
    monkeypatch.setattr(dist, "destroy_process_group", lambda: None)

    previous = signal.getsignal(signal.SIGINT)
    try:
        host_ranks.serve_peer(
            Control(), SimpleNamespace(close=lambda: None), 1, 2,
            hub_cache=tmp_path, export_staging=tmp_path, core_cache=tmp_path / "peer-core",
            kernel_cache=peer_cache, identity="test",
        )
    finally:
        signal.signal(signal.SIGINT, previous)

    assert observed == {
        "rank": 1,
        "kernel_cache": Path(peer_cache),
        "export_kernel_cache": peer_cache,
        "export_remote_cache": True,
        "export_no_weights": True,
    }


@pytest.mark.parametrize("cache_enabled", [True, False])
def test_serve_peer_binds_lcm_export_options_before_prepare_and_during_export(tmp_path, monkeypatch, cache_enabled):
    import contextlib
    import signal
    from pathlib import Path
    from types import SimpleNamespace
    import flare_heliopause
    import torch.distributed as dist

    from ignition.preparation import checkpoint_source as transport, core_snapshot, runtime_core
    from ignition.preparation.bootstrap import BasePreparationConfig

    rank0_cache = tmp_path / "rank0-host" / "kernels"
    peer_cache = tmp_path / "peer-host" / "kernels"
    atom_dir = tmp_path / "atoms"
    observed = {"events": []}

    def prepare(snapshot, config, *, rank, group, progress=None):
        active = core_snapshot._OPTIONS.get()
        observed["prep_cache"] = None if active is None else active.cache
        observed["prep_lcm_shards"] = core_snapshot.current_lcm_shards()
        observed["prep_atom_dir"] = None if active is None else active.lcm_atom_dir
        observed["prep_kernel_cache"] = None if active is None else active.kernel_cache
        observed["prep_reserve_kv_codec_sms"] = core_snapshot.should_reserve_kv_codec_sms()
        return SimpleNamespace(
            memory_report={},
            manifest=lambda: None,
            close=lambda: observed["events"].append("model_close"),
        )

    class FakeSource:
        def __init__(self, *args, **kwargs):
            self.stats = {"payload_bytes": 0}
            self.streams = 1
            self.channel_stats = []

        def activate(self):
            return contextlib.nullcontext(tmp_path)

        def finish(self, *, keep_transport=False):
            pass

        def report(self):
            return {"transport": "test", "payload_seconds": 0.0, "payload_gbps": 0.0}

        def close_transport(self):
            pass

        def close(self):
            pass

    class FakeStage:
        def __init__(self, destination, staging, cache):
            self.path = str(tmp_path / "stage")
            (tmp_path / "stage").mkdir(exist_ok=True)

        def rank_path(self, rank):
            return str(tmp_path / "stage" / f"rank-{rank}.json")

        def close(self):
            pass

    class Control:
        def getsockname(self):
            return "127.0.0.1", 0

        def close(self):
            pass

    def fake_export_model(*args, **kwargs):
        active = core_snapshot._OPTIONS.get()
        observed["export_cache"] = active.cache
        observed["export_lcm_shards"] = active.lcm_shards
        observed["export_atom_dir"] = active.lcm_atom_dir
        observed["export_remote_cache"] = active.remote_cache
        observed["export_kernel_cache"] = active.kernel_cache
        observed["export_reserve_kv_codec_sms"] = core_snapshot.should_reserve_kv_codec_sms()
        observed["export_progress"] = kwargs.get("progress")
        return SimpleNamespace(memory_inventory={}, native_output=None, owners=("model",))

    opts = core_snapshot.ExportOptions(
        tmp_path / "rank0-core" if cache_enabled else None,
        no_weights=False,
        kernel_cache=rank0_cache,
        remote_cache=cache_enabled,
        lcm_atom_dir=atom_dir,
        lcm_shards=4,
        reserve_kv_codec_sms=True,
    )
    assignment = {
        "config": BasePreparationConfig(kernel_cache=rank0_cache),
        "prepare": prepare,
        "store": ("127.0.0.1", 1234),
        "exporting": False,
        "export_options": opts,
    }
    commands = iter((
        {"cmd": "checkpoint-source", "repository": "org/model", "revision": "rev"},
        {"cmd": "export", "options": {}, "settings": host_ranks._encode_export_options(opts)},
        {"cmd": "close"},
    ))

    monkeypatch.setattr(transport, "RemoteSource", FakeSource)
    monkeypatch.setattr(transport, "token", lambda path: b"test" * 8)
    monkeypatch.setattr(host_ranks, "_watch_until_closed", lambda *args, **kwargs: None)
    monkeypatch.setattr(host_ranks, "_use_interface", lambda *args: None)
    monkeypatch.setattr(host_ranks, "receive_json", lambda *args: next(commands))
    monkeypatch.setattr(host_ranks, "receive_assignment", lambda *args: assignment)
    monkeypatch.setattr(host_ranks, "send_json", lambda *args: None)
    monkeypatch.setattr(
        host_ranks,
        "send_export_sources",
        lambda _control, core, _inv, **_kw: observed["events"].append(("send_sources", core.owners)),
    )
    monkeypatch.setattr(flare_heliopause, "NativeExportStage", FakeStage)
    monkeypatch.setattr(runtime_core, "export_model", fake_export_model)
    monkeypatch.setattr(dist, "TCPStore", lambda *args, **kwargs: None)
    monkeypatch.setattr(dist, "init_process_group", lambda *args, **kwargs: None)
    monkeypatch.setattr(dist, "destroy_process_group", lambda: None)

    peer_core_cache = tmp_path / "peer-core"
    staging_arg = tmp_path if cache_enabled else None
    expected_atom_parent = tmp_path if cache_enabled else peer_core_cache
    peer_messages = []
    peer_progress = peer_messages.append
    previous = signal.getsignal(signal.SIGINT)
    try:
        host_ranks.serve_peer(
            Control(), SimpleNamespace(close=lambda: None), 1, 2,
            hub_cache=tmp_path, export_staging=staging_arg, core_cache=peer_core_cache,
            kernel_cache=peer_cache, identity="test", progress=peer_progress,
        )
    finally:
        signal.signal(signal.SIGINT, previous)

    assert (observed["prep_cache"] is not None) is cache_enabled
    assert observed["prep_lcm_shards"] == 4
    assert observed["prep_kernel_cache"] == Path(peer_cache)
    assert observed["prep_reserve_kv_codec_sms"] is True
    assert observed["export_lcm_shards"] == 4
    assert observed["export_reserve_kv_codec_sms"] is True
    assert observed["export_progress"] is peer_progress
    assert (observed["export_cache"] is not None) is cache_enabled
    assert observed["export_remote_cache"] is cache_enabled
    assert observed["export_kernel_cache"] == Path(peer_cache)
    assert observed["events"].index("model_close") < observed["events"].index(("send_sources", ()))
    # Peer hosts must remap rank zero's lcm_atom_dir to a shared peer-local transient directory
    # under export_staging (falling back to core_cache when export_staging is unset) and reclaim it.
    assert observed["prep_atom_dir"] is not None
    assert observed["prep_atom_dir"] == observed["export_atom_dir"]
    assert observed["prep_atom_dir"] != atom_dir
    assert observed["prep_atom_dir"].parent == expected_atom_parent
    assert not observed["prep_atom_dir"].exists()


def test_host_export_preserves_lcm_and_remote_cache_options_on_rank_zero(tmp_path, monkeypatch):
    from pathlib import Path
    from types import SimpleNamespace

    import flare_heliopause
    from ignition.preparation import core_file, core_snapshot, host_ranks, memory_inventory, runtime_core

    observed = {}

    class Stage:
        def __init__(self, destination, staging, cache):
            self.path = str(tmp_path / "workspace")
            (tmp_path / "workspace").mkdir(exist_ok=True)

        def rank_path(self, rank):
            return str(tmp_path / "workspace" / f"rank-{rank}.json")

        def retain_sources(self, paths):
            pass

        def close(self):
            pass

    def fake_export_model(model, images, storage, path, **kwargs):
        active = core_snapshot._OPTIONS.get()
        observed["active"] = active
        Path(path).write_text("{}")
        return SimpleNamespace(memory_inventory={})

    monkeypatch.setattr(flare_heliopause, "NativeExportStage", Stage)
    monkeypatch.setattr(runtime_core, "export_model", fake_export_model)
    monkeypatch.setattr(core_file, "combine", lambda *a, **kw: SimpleNamespace(model="m", entry="e"))
    monkeypatch.setattr(host_ranks, "send_json", lambda control, value: None)
    monkeypatch.setattr(memory_inventory, "print_inventory", lambda *a, **kw: None)
    monkeypatch.setattr(host_ranks, "_export_channels", lambda channels: [])
    monkeypatch.setattr(
        flare_heliopause, "export_receive_ranks",
        lambda requests, cache, no_weights, owners, stage, lcm_atom_dir=None: (
            observed.update({"receive_lcm_atom_dir": lcm_atom_dir})
            or __import__("json").dumps(
                [{"inventory": {}, "channels": [{"sent": 0, "received": 0}], "stats": {
                    "payload_bytes": 0, "payload_seconds": 0.0, "payload_gbps": 0.0,
                    "streams": 1, "transport": "fabric-tcp"}}])
        ),
    )

    group = object.__new__(host_ranks.HostRankGroup)
    control = SimpleNamespace(fileno=lambda: 7)
    group.rendezvous = SimpleNamespace(world=2, peers={1: SimpleNamespace(control=control)})
    group.model = object()
    group.checkpoint_fabric = SimpleNamespace(
        readers={(1, 0): SimpleNamespace(channel=SimpleNamespace(
            connection=SimpleNamespace(fileno=lambda: 8),
            key=b"\x00" * 32,
            send_role=b"send",
            receive_role=b"recv",
            sent=0,
            received=0,
        ))},
        streams=1,
        close=lambda: None,
    )
    group._started = False
    group._closed = False
    group._close_checkpoint_fabric = lambda: None
    group.close = lambda: None
    storage = SimpleNamespace(host_regions=[])

    atom_dir = tmp_path / "atoms"
    kernel_cache = tmp_path / "kernels"
    with core_snapshot.export_options(
        tmp_path / "cache",
        kernel_cache=kernel_cache,
        remote_cache=True,
        lcm_atom_dir=atom_dir,
        lcm_shards=4,
    ):
        host_ranks.HostRankGroup.export(
            group, None, options={}, export_id="export", images=None,
            storage=storage, publisher=object(), staging=tmp_path / "staging", form="directory",
        )

    assert observed["active"].lcm_shards == 4
    assert observed["active"].lcm_atom_dir == atom_dir
    assert observed["active"].remote_cache is True
    assert observed["active"].kernel_cache == kernel_cache
    assert observed["receive_lcm_atom_dir"] == atom_dir

    # Throwaway child directory export (`path != None`) may omit core_cache while preserving lcm_atom_dir.
    observed.clear()
    child_dest = tmp_path / "child-core"
    with core_snapshot.export_options(
        None,
        kernel_cache=kernel_cache,
        remote_cache=True,
        lcm_atom_dir=atom_dir,
        lcm_shards=12,
    ):
        host_ranks.HostRankGroup.export(
            group, child_dest, options={}, export_id="export-child", images=None,
            storage=storage, publisher=object(), staging=tmp_path / "staging", form="directory",
        )
    assert observed["active"].cache is None
    assert observed["active"].lcm_shards == 12
    assert observed["receive_lcm_atom_dir"] == atom_dir

    with core_snapshot.export_options(None), pytest.raises(RuntimeError, match="configured core cache"):
        host_ranks.HostRankGroup.export(
            group, None, options={}, export_id="export", images=None,
            storage=storage, publisher=object(),
        )


def test_host_session_rendezvous_dispatches_subset_and_full_tp_children():
    import threading
    from ignition.preparation.host_ranks import HostSessionRendezvous, knock, serve_peer_session

    def topo(name):
        return {
            "host": name,
            "boot_id": f"boot-{name}",
            "gpu": {"name": "NVIDIA GB10", "uuid": f"GPU-{name}", "total_bytes": 128 << 30,
                    "free_bytes": 120 << 30, "capability": [12, 1], "integrated": True},
            "rdma": [],
        }

    session = HostSessionRendezvous(
        "127.0.0.1:0", 4, identity="same-src", topology=topo("zero"),
        checkpoint_token_file=_TEST_TOKEN_FILE,
    )
    port = session.listener.getsockname()[1]
    address = f"127.0.0.1:{port}"

    peer_invocations = {1: [], 2: [], 3: []}
    peer_codes = {}

    def peer_main(rank):
        control, executor, b12x_env = knock(
            address, rank, 4, identity="same-src", topology=topo(f"peer-{rank}"),
            checkpoint_token_file=_TEST_TOKEN_FILE,
        )
        assert executor is None
        assert b12x_env is None

        def fake_runner(cmd, *, label):
            peer_invocations[rank].append((label, list(cmd)))
            return 0

        peer_codes[rank] = serve_peer_session(
            control, rank=rank, gpu=0, config="/tmp/cfg.toml",
            checkpoint_token_file="/tmp/tok", runner=fake_runner,
        )

    threads = [threading.Thread(target=peer_main, args=(r,)) for r in (1, 2, 3)]
    for t in threads:
        t.start()

    try:
        topologies = session.accept(timeout=10.0)
        assert [t["host"] for t in topologies] == ["zero", "peer-1", "peer-2", "peer-3"]

        root_runs = []
        # Child 1: TP3 uses ranks 1 and 2 only; rank 3 stays idle.
        session.run_child(
            3, "127.0.0.1:39003", label="tp3",
            root_runner=lambda: root_runs.append(("tp3", 3)),
        )
        # Child 2: TP4 uses ranks 1, 2, and 3.
        session.run_child(
            4, "127.0.0.1:39004", label="tp4",
            root_runner=lambda: root_runs.append(("tp4", 4)),
        )
        session.finish()
    finally:
        session.abort()
        for t in threads:
            t.join(timeout=10.0)

    assert root_runs == [("tp3", 3), ("tp4", 4)]
    assert peer_codes == {1: 0, 2: 0, 3: 0}
    assert [lbl for lbl, _ in peer_invocations[1]] == ["tp3", "tp4"]
    assert [lbl for lbl, _ in peer_invocations[2]] == ["tp3", "tp4"]
    assert [lbl for lbl, _ in peer_invocations[3]] == ["tp4"]
    # Verify child join CLI args carry the exact per-child rendezvous and world size.
    tp3_cmd = peer_invocations[1][0][1]
    assert "127.0.0.1:39003" in tp3_cmd and "--ranks" in tp3_cmd
    assert tp3_cmd[tp3_cmd.index("--ranks") + 1] == "3"
    tp4_cmd = peer_invocations[3][0][1]
    assert "127.0.0.1:39004" in tp4_cmd and tp4_cmd[tp4_cmd.index("--ranks") + 1] == "4"
    assert "--config" in tp4_cmd and "--checkpoint-token-file" in tp4_cmd


def test_host_export_releases_local_model_before_receiving_peers(tmp_path, monkeypatch):
    """Rank zero retains local leases and closes its prepared model/host regions before receiving peers."""
    import json
    from types import SimpleNamespace

    import flare_heliopause
    from ignition.preparation import core_file, core_snapshot, host_ranks, runtime_core

    events = []

    class Stage:
        def __init__(self, destination, staging, cache):
            self.path = str(tmp_path / "stage")
            (tmp_path / "stage").mkdir(parents=True, exist_ok=True)

        def rank_path(self, rank):
            return str(tmp_path / f"rank-{rank}.json")

        def retain_sources(self, roots):
            events.append(("retain", [str(r) for r in roots]))

        def close(self):
            events.append(("stage_close",))

    class FakeModel:
        def close(self):
            events.append(("model_close",))

    class FakeRegion:
        def close(self):
            events.append(("region_close",))

    fake_core = SimpleNamespace(memory_inventory={"rank": 0}, owners=("model", "storage"))

    monkeypatch.setattr(flare_heliopause, "NativeExportStage", Stage)
    monkeypatch.setattr(host_ranks, "send_json", lambda _control, value: events.append(("send", value["cmd"])))
    monkeypatch.setattr(runtime_core, "export_model", lambda *_a, **_kw: fake_core)
    monkeypatch.setattr(
        flare_heliopause,
        "export_receive_ranks",
        lambda *_a, **_kw: (
            events.append(("receive_ranks", fake_core.owners))
            or json.dumps(
                [{"inventory": {"rank": 1}, "channels": [{"sent": 0, "received": 0}], "stats": {
                    "payload_bytes": 0, "payload_seconds": 0.0, "payload_gbps": 0.0,
                    "streams": 1, "transport": "fabric-tcp"}}]
            )
        ),
    )
    monkeypatch.setattr(core_file, "combine", lambda *_a, **_kw: SimpleNamespace(entry_path=tmp_path / "out"))
    monkeypatch.setattr("ignition.preparation.memory_inventory.print_inventory", lambda *_a, **_kw: None)

    group = object.__new__(host_ranks.HostRankGroup)
    group.rendezvous = SimpleNamespace(world=2, peers={1: SimpleNamespace(control=SimpleNamespace(fileno=lambda: 7))})
    group.model = FakeModel()
    group.checkpoint_fabric = SimpleNamespace(
        readers={(1, 0): SimpleNamespace(channel=SimpleNamespace(
            connection=SimpleNamespace(fileno=lambda: 8),
            key=b"\x00" * 32,
            send_role=b"send",
            receive_role=b"recv",
            sent=0,
            received=0,
        ))},
        streams=1,
        close=lambda: None,
    )
    group._started = False
    group._closed = False
    group._close_checkpoint_fabric = lambda: None
    group.close = lambda: events.append(("group_close",))
    storage = SimpleNamespace(host_regions=[FakeRegion()])

    with core_snapshot.export_options(tmp_path / "cache"):
        host_ranks.HostRankGroup.export(
            group, None, options={}, export_id="exp", images=None,
            storage=storage, publisher=object(), staging=tmp_path / "staging", form="directory",
        )

    assert events.index(("retain", [str(tmp_path / "rank-0.json")])) < events.index(("model_close",))
    assert events.index(("model_close",)) < events.index(("receive_ranks", ()))
    assert events.index(("region_close",)) < events.index(("receive_ranks", ()))
    assert events.index(("receive_ranks", ())) < events.index(("group_close",))


def test_host_session_run_child_cancels_root_and_aborts_immediately_on_early_peer_failure():
    import threading
    import time
    from ignition.preparation.host_ranks import HostSessionRendezvous, knock, serve_peer_session

    def topo(name):
        return {
            "host": name,
            "boot_id": f"boot-{name}",
            "gpu": {"name": "NVIDIA GB10", "uuid": f"GPU-{name}", "total_bytes": 128 << 30,
                    "free_bytes": 120 << 30, "capability": [12, 1], "integrated": True},
            "rdma": [],
        }

    session = HostSessionRendezvous(
        "127.0.0.1:0", 3, identity="same-src", topology=topo("zero"),
        checkpoint_token_file=_TEST_TOKEN_FILE,
    )
    address = f"127.0.0.1:{session.listener.getsockname()[1]}"
    peer2_stopped = threading.Event()
    peer_codes = {}

    def peer_main(rank):
        control, executor, _ = knock(
            address, rank, 3, identity="same-src", topology=topo(f"peer-{rank}"),
            checkpoint_token_file=_TEST_TOKEN_FILE,
        )
        assert executor is None

        def fake_runner(cmd, *, label):
            if rank == 1:
                return 7
            # Peer 2 blocks until the session aborts and disconnects it.
            peer2_stopped.wait(timeout=5.0)
            return 0

        peer_codes[rank] = serve_peer_session(control, rank=rank, gpu=0, runner=fake_runner)
        if rank == 2:
            peer2_stopped.set()

    threads = [threading.Thread(target=peer_main, args=(r,)) for r in (1, 2)]
    for t in threads:
        t.start()

    root_cancelled = threading.Event()
    t0 = time.monotonic()
    try:
        session.accept(timeout=10.0)

        def blocking_root():
            if not root_cancelled.wait(timeout=5.0):
                raise AssertionError("root_runner was never cancelled on peer failure")
            raise RuntimeError("root terminated after cancel")

        with pytest.raises(RuntimeError, match="rank 1: exited with code 7"):
            session.run_child(
                3, "127.0.0.1:39099", label="tp3",
                root_runner=blocking_root,
                cancel_root=root_cancelled.set,
            )
    finally:
        peer2_stopped.set()
        session.abort()
        for t in threads:
            t.join(timeout=5.0)

    elapsed = time.monotonic() - t0
    assert root_cancelled.is_set()
    assert elapsed < 3.0, f"run_child should abort immediately on peer failure, took {elapsed:.2f}s"
    assert peer_codes[1] == 7


def test_serve_peer_session_terminates_child_process_group_on_sigterm_and_checks_parent_pid(tmp_path):
    import os
    import signal
    import socket
    import subprocess
    import sys
    import time

    from ignition.preparation import host_ranks

    # Dead parent PID fails closed immediately.
    assert host_ranks.bind_parent_death_signal(os.getppid()) is True
    assert host_ranks.bind_parent_death_signal(os.getpid() + 999999) is False

    # Spawn a real outer subprocess running serve_peer_session that spawns a sleeping child process,
    # send SIGTERM to the outer process (mirroring Orbit agent teardown), and confirm the detached
    # child process is terminated promptly without surviving as an orphan.
    pid_file = tmp_path / "child.pid"
    sock_a, sock_b = socket.socketpair()
    try:
        child_script = (
            f"import os, time; open({str(pid_file)!r}, 'w').write(str(os.getpid())); time.sleep(60)"
        )
        outer_script = f"""
import socket, sys
from ignition.preparation import host_ranks
host_ranks.ignition_child_command = lambda _argv: [sys.executable, '-c', {child_script!r}]
sock = socket.socket(fileno={sock_b.fileno()})
raise SystemExit(host_ranks.serve_peer_session(sock, rank=1, gpu=0))
"""
        os.set_inheritable(sock_b.fileno(), True)
        outer = subprocess.Popen(
            [sys.executable, "-c", outer_script],
            pass_fds=(sock_b.fileno(),),
        )
        sock_b.close()
        host_ranks.send_json(sock_a, {"cmd": "run_child", "rendezvous": "127.0.0.1:39999", "world": 2, "label": "tp2"})
        deadline = time.monotonic() + 5.0
        while not pid_file.exists() or not pid_file.read_text().strip():
            assert time.monotonic() < deadline, "child subprocess did not start"
            time.sleep(0.02)
        child_pid = int(pid_file.read_text().strip())

        outer.send_signal(signal.SIGTERM)
        outer.wait(timeout=3.0)
        # Child process must exit promptly (no orphan surviving SIGTERM).
        deadline = time.monotonic() + 2.0
        alive = True
        while time.monotonic() < deadline:
            try:
                os.kill(child_pid, 0)
            except ProcessLookupError:
                alive = False
                break
            time.sleep(0.02)
        assert not alive, f"detached child {child_pid} survived SIGTERM of serve_peer_session"
    finally:
        sock_a.close()
        try:
            sock_b.close()
        except OSError:
            pass


def test_bind_rendezvous_socket_hands_off_bound_listener_fd_to_host_rendezvous():
    import os
    import threading
    from ignition.preparation.host_ranks import HostRendezvous, bind_rendezvous_socket, knock

    def topo(name):
        return {
            "host": name,
            "boot_id": f"boot-{name}",
            "gpu": {"name": "NVIDIA GB10", "uuid": f"GPU-{name}", "total_bytes": 128 << 30,
                    "free_bytes": 120 << 30, "capability": [12, 1], "integrated": True},
            "rdma": [],
        }

    sock, address = bind_rendezvous_socket("127.0.0.1")
    dup_fd = os.dup(sock.fileno())
    sock.close()
    rendezvous = HostRendezvous(
        address, 2, identity="same-src", topology=topo("zero"),
        checkpoint_token_file=_TEST_TOKEN_FILE, listener_fd=dup_fd,
    )
    assert f"{rendezvous.address[0]}:{rendezvous.address[1]}" == address

    peer_sockets = []

    def peer_connect():
        control, executor, _ = knock(
            address, 1, 2, identity="same-src", topology=topo("peer-1"),
            checkpoint_token_file=_TEST_TOKEN_FILE,
        )
        peer_sockets.extend([control, executor])

    thread = threading.Thread(target=peer_connect)
    thread.start()
    try:
        topologies = rendezvous.accept(timeout=5.0)
        assert [t["host"] for t in topologies] == ["zero", "peer-1"]
    finally:
        thread.join(timeout=5.0)
        for peer in rendezvous.peers.values():
            for s in (peer.control, peer.executor):
                if s is not None:
                    s.close()
        for s in peer_sockets:
            s.close()


def test_serve_peer_session_sigterm_terminates_child_once_even_when_sigterm_ignored(tmp_path):
    import os
    import signal
    import socket
    import subprocess
    import sys
    import time

    from ignition.preparation import host_ranks

    pid_file = tmp_path / "child.pid"
    calls_file = tmp_path / "terminate_calls.txt"
    sock_a, sock_b = socket.socketpair()
    try:
        # Child ignores SIGTERM so _terminate_process_group must escalate to SIGKILL and reap it.
        child_script = (
            "import os, signal, time; "
            "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
            f"open({str(pid_file)!r}, 'w').write(str(os.getpid())); "
            "time.sleep(60)"
        )
        outer_script = f"""
import socket, sys
from pathlib import Path
from ignition.preparation import host_ranks

orig_term = host_ranks._terminate_process_group
calls = []
def counting_term(proc, *, grace_seconds=5.0):
    calls.append(grace_seconds)
    Path({str(calls_file)!r}).write_text(str(len(calls)))
    return orig_term(proc, grace_seconds=grace_seconds)

host_ranks._terminate_process_group = counting_term
host_ranks.ignition_child_command = lambda _argv: [sys.executable, '-c', {child_script!r}]
sock = socket.socket(fileno={sock_b.fileno()})
raise SystemExit(host_ranks.serve_peer_session(sock, rank=1, gpu=0))
"""
        os.set_inheritable(sock_b.fileno(), True)
        outer = subprocess.Popen(
            [sys.executable, "-c", outer_script],
            pass_fds=(sock_b.fileno(),),
        )
        sock_b.close()
        host_ranks.send_json(sock_a, {"cmd": "run_child", "rendezvous": "127.0.0.1:39998", "world": 2, "label": "tp2"})
        deadline = time.monotonic() + 5.0
        while not pid_file.exists() or not pid_file.read_text().strip():
            assert time.monotonic() < deadline, "child subprocess did not start"
            time.sleep(0.02)
        child_pid = int(pid_file.read_text().strip())

        t0 = time.monotonic()
        outer.send_signal(signal.SIGTERM)
        rc = outer.wait(timeout=3.0)
        elapsed = time.monotonic() - t0
        assert rc == 128 + signal.SIGTERM
        assert calls_file.read_text().strip() == "1", "SIGTERM unwind must terminate the child process group exactly once"
        assert elapsed < 1.5, f"SIGTERM teardown should complete promptly, took {elapsed:.2f}s"

        deadline = time.monotonic() + 2.0
        alive = True
        while time.monotonic() < deadline:
            try:
                os.kill(child_pid, 0)
            except ProcessLookupError:
                alive = False
                break
            time.sleep(0.02)
        assert not alive, f"SIGKILL escalation failed to terminate child {child_pid}"
    finally:
        sock_a.close()
        try:
            sock_b.close()
        except OSError:
            pass


def test_host_session_run_child_aborts_dispatched_peers_if_dispatch_fails():
    import socket
    from ignition.preparation.host_ranks import HostSessionRendezvous, _Peer

    def topo(name):
        return {
            "host": name,
            "boot_id": f"boot-{name}",
            "gpu": {"name": "NVIDIA GB10", "uuid": f"GPU-{name}", "total_bytes": 128 << 30,
                    "free_bytes": 120 << 30, "capability": [12, 1], "integrated": True},
            "rdma": [],
        }

    session = HostSessionRendezvous(
        "127.0.0.1:0", 3, identity="same-src", topology=topo("zero"),
        checkpoint_token_file=_TEST_TOKEN_FILE,
    )
    s1_a, s1_b = socket.socketpair()
    s2_a, s2_b = socket.socketpair()
    try:
        # Close peer 2's socket before dispatch so sending to rank 2 fails after rank 1 was sent.
        s2_a.close()
        s2_b.close()
        session.peers[1] = _Peer(1, topo("peer-1"), s1_a)
        session.peers[2] = _Peer(2, topo("peer-2"), s2_a)
        with pytest.raises(OSError):
            session.run_child(3, "127.0.0.1:39099", label="tp3", root_runner=lambda: None)
        assert session._closed is True
        # Rank 1's peer socket sees EOF once dispatch failed and aborted the session.
        s1_b.settimeout(2.0)
        # Drain the dispatched run_child frame, then expect EOF.
        data = b""
        while True:
            chunk = s1_b.recv(4096)
            if not chunk:
                break
            data += chunk
        assert b"run_child" in data
    finally:
        session.abort()
        for s in (s1_a, s1_b):
            try:
                s.close()
            except OSError:
                pass


def test_unauthenticated_peer_rejected_before_prepare_or_fabric(tmp_path):
    """Unauthenticated or wrong-token peers cannot join HostRendezvous or trigger pickle/fabric."""
    import socket
    import struct

    server_token = _write_token(tmp_path / "server.token", b"A" * 40)
    wrong_token = _write_token(tmp_path / "wrong.token", b"B" * 40)
    owner, address = rendezvous(2, checkpoint_token_file=server_token)
    host, port = host_ranks.parse_address(address)

    wrong_results = []
    wrong_peer = threading.Thread(
        target=join,
        args=(address, 1),
        kwargs={"results": wrong_results, "checkpoint_token_file": wrong_token},
    )
    wrong_peer.start()

    # Also send a pre-auth raw pickle frame directly to the listener.
    raw_sock = socket.create_connection((host, port), timeout=5)
    raw_sock.sendall(b"P" + struct.pack("<Q", 4) + b"cos\n")
    raw_sock.close()

    with pytest.raises(TimeoutError):
        owner.accept(timeout=1.0)
    wrong_peer.join(timeout=5)
    owner.listener.close()
    assert owner.peers == {}
    assert len(wrong_results) == 1
    assert isinstance(wrong_results[0], RuntimeError)
    assert "rank authentication failed" in str(wrong_results[0])


def test_knock_rejects_unauthenticated_server_before_b12x_environment(tmp_path):
    """A rogue server without the shared token fails authentication before b12x_environment is accepted."""
    import socket

    peer_token = _write_token(tmp_path / "peer.token", b"C" * 40)
    listener = socket.create_server(("127.0.0.1", 0))
    port = listener.getsockname()[1]

    def rogue_server():
        conn, _ = listener.accept()
        with conn:
            host_ranks._receive_raw_json(conn)
            # Attempt to skip challenge-response and inject b12x_environment directly.
            host_ranks._send_raw_json(conn, {
                "accepted": True,
                "session": "forged",
                "b12x_environment": {"B12X_INJECTED": "1"},
            })

    server = threading.Thread(target=rogue_server)
    server.start()
    try:
        with pytest.raises(ValueError, match="handshake parameters differ"):
            knock(
                f"127.0.0.1:{port}", 1, 2, identity="same", topology=topology("peer1"),
                checkpoint_token_file=peer_token, timeout=5,
            )
    finally:
        server.join(timeout=5)
        listener.close()


def test_host_session_rendezvous_requires_auth_and_serve_peer_session_rejects_redirection_or_flags(tmp_path):
    """HostSessionRendezvous enforces HMAC admission and serve_peer_session rejects foreign IPs and flags."""
    from ignition.preparation.host_ranks import HostSessionRendezvous, serve_peer_session

    server_token = _write_token(tmp_path / "server.token", b"S" * 40)
    wrong_token = _write_token(tmp_path / "wrong.token", b"W" * 40)
    session = HostSessionRendezvous(
        "127.0.0.1:0", 2, identity="same-src", topology=topology("zero"),
        checkpoint_token_file=server_token,
    )
    address = f"127.0.0.1:{session.listener.getsockname()[1]}"

    wrong_results = []
    bad_peer = threading.Thread(
        target=join,
        args=(address, 1),
        kwargs={"identity": "same-src", "results": wrong_results, "checkpoint_token_file": wrong_token},
    )
    bad_peer.start()
    with pytest.raises(TimeoutError):
        session.accept(timeout=1.0)
    bad_peer.join(timeout=5)
    assert session.peers == {}
    assert len(wrong_results) == 1
    assert isinstance(wrong_results[0], RuntimeError)
    assert "rank authentication failed" in str(wrong_results[0])
    session.abort()

    # Now establish a real authenticated session channel and inject invalid run_child commands.
    for bad_cmd, match in [
        ({"cmd": "run_child", "rendezvous": "192.0.2.50:39000", "world": 2, "label": "tp2"}, "differs from rank zero peer"),
        ({"cmd": "run_child", "rendezvous": "--config:39000", "world": 2, "label": "tp2"}, "IPv4:PORT"),
        ({"cmd": "run_child", "rendezvous": "127.0.0.1:39000", "world": 3, "label": "tp3"}, "exceeds session world"),
        ({"cmd": "run_child", "rendezvous": "127.0.0.1:39000", "world": 1, "label": "tp1"}, "invalid child world"),
    ]:
        session2 = HostSessionRendezvous(
            "127.0.0.1:0", 2, identity="same-src", topology=topology("zero"),
            checkpoint_token_file=server_token,
        )
        addr2 = f"127.0.0.1:{session2.listener.getsockname()[1]}"
        peer_conn = []

        def connect_peer():
            ctrl, exec_, _ = knock(
                addr2, 1, 2, identity="same-src", topology=topology("peer1"),
                checkpoint_token_file=server_token, timeout=5,
            )
            assert exec_ is None
            peer_conn.append(ctrl)

        t = threading.Thread(target=connect_peer)
        t.start()
        try:
            session2.accept(timeout=5)
            t.join(timeout=5)
            host_ranks.send_json(session2.peers[1].control, bad_cmd)
            with pytest.raises(ValueError, match=match):
                serve_peer_session(peer_conn[0], rank=1, gpu=0, world=2, runner=lambda *a, **kw: 0)
        finally:
            session2.abort()
            for c in peer_conn:
                c.close()


def test_malformed_hello_does_not_crash_accept_loop_and_subsequent_peer_succeeds():
    """Malformed and deeply nested hello payloads are rejected cleanly so valid peers still join."""
    import json
    import socket

    with pytest.raises(ValueError, match="nesting depth"):
        host_ranks._loads_json(b"[" * 10000 + b"]" * 10000)

    owner, address = rendezvous(2)
    host, port = host_ranks.parse_address(address)

    def send_bad_hellos():
        bad_payloads = [
            b"not-json",
            b"[" * 10000 + b"]" * 10000,
            json.dumps([1, 2, 3]).encode(),
            json.dumps({"protocol": True, "channel": "control", "rank": 1, "world": 2,
                        "identity": "same", "topology": topology("bad")}).encode(),
            json.dumps({"protocol": host_ranks.PROTOCOL, "channel": "control", "rank": 1, "world": True,
                        "identity": "same", "topology": topology("bad")}).encode(),
            json.dumps({"protocol": host_ranks.PROTOCOL, "channel": "control", "rank": 1, "world": 2,
                        "identity": "same"}).encode(),
            json.dumps({"protocol": host_ranks.PROTOCOL, "channel": "control", "rank": 1, "world": 2,
                        "identity": "same", "topology": None}).encode(),
            json.dumps({"protocol": host_ranks.PROTOCOL, "channel": "control", "rank": 1, "world": 2,
                        "identity": "same", "topology": {"boot_id": "b", "gpu": {}, "rdma": []}}).encode(),
            json.dumps({"protocol": host_ranks.PROTOCOL, "channel": "control", "rank": 1, "world": 2,
                        "identity": "same", "topology": {"host": "h", "gpu": {}, "rdma": []}}).encode(),
            json.dumps({"protocol": host_ranks.PROTOCOL, "channel": "control", "rank": 1, "world": 2,
                        "identity": "same", "topology": {"host": "h", "boot_id": "b", "gpu": [], "rdma": []}}).encode(),
            json.dumps({"protocol": host_ranks.PROTOCOL, "channel": "control", "rank": 1, "world": 2,
                        "identity": "same", "topology": {"host": "h", "boot_id": "b",
                                                         "gpu": {"name": "GPU", "uuid": "U"}, "rdma": []}}).encode(),
            json.dumps({"protocol": host_ranks.PROTOCOL, "channel": "control", "rank": 1, "world": 2,
                        "identity": "same", "topology": {"host": "h", "boot_id": "b",
                                                         "gpu": topology("x")["gpu"], "rdma": "eth0"}}).encode(),
        ]
        for raw in bad_payloads:
            with socket.create_connection((host, port), timeout=5) as s:
                host_ranks._send(s, host_ranks._JSON, raw)
                try:
                    s.recv(4096)
                except OSError:
                    pass
        # Legitimate peer joins cleanly right after the malformed attempts.
        join(address, 1, 2, results=[])

    thread = threading.Thread(target=send_bad_hellos)
    thread.start()
    try:
        topologies = owner.accept(timeout=10)
        assert [t["boot_id"] for t in topologies] == ["zero", "peer1"]
    finally:
        thread.join(timeout=10)
        for peer in owner.peers.values():
            for s in (peer.control, peer.executor):
                if s is not None:
                    s.close()
        owner.listener.close()


def test_trickle_client_times_out_within_handshake_deadline(monkeypatch):
    """A 1-byte-trickle pre-auth client cannot reset the handshake timeout indefinitely."""
    import socket
    import struct
    import time

    monkeypatch.setattr(host_ranks, "_HANDSHAKE_SECONDS", 0.2)
    owner, address = rendezvous(2)
    host, port = host_ranks.parse_address(address)

    def trickle_then_join():
        # Send header claiming 100 bytes and trickle 1 byte every 50 ms so per-recv never stalls for 0.2 s,
        # forcing the cumulative handshake deadline to fire.
        with socket.create_connection((host, port), timeout=5) as s:
            s.sendall(host_ranks._JSON + struct.pack("<Q", 100))
            for _ in range(10):
                try:
                    s.sendall(b"{")
                except OSError:
                    break
                time.sleep(0.05)
        join(address, 1, 2, results=[])

    thread = threading.Thread(target=trickle_then_join)
    thread.start()
    try:
        topologies = owner.accept(timeout=5)
        assert [t["boot_id"] for t in topologies] == ["zero", "peer1"]
    finally:
        thread.join(timeout=5)
        for peer in owner.peers.values():
            for s in (peer.control, peer.executor):
                if s is not None:
                    s.close()
        owner.listener.close()


def test_restricted_assignment_unpickler_blocks_disallowed_globals_and_allows_preparation_configs(tmp_path, monkeypatch):
    """_RestrictedAssignmentUnpickler blocks arbitrary globals while allowing Ignition and bound recipe objects."""
    import functools
    import importlib
    import pickle
    import subprocess
    import sys
    import torch
    from ignition.declaration import Checkpoint, CheckpointOverlay, RankCosts
    from ignition.preparation.bootstrap import BasePreparationConfig
    from ignition.preparation.core_snapshot import ExportOptions
    from ignition.preparation.source_identity import source_roots

    # Create a temporary bound external recipe module with a private _prepare_* callback.
    recipe_root = tmp_path / "bound_recipe_pkg"
    recipe_root.mkdir()
    (recipe_root / "__init__.py").write_text("")
    (recipe_root / "worker.py").write_text(
        "def _prepare_rank_worker(snapshot, config, *, rank, group, progress=None):\n"
        "    return rank\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    worker_mod = importlib.import_module("bound_recipe_pkg.worker")
    try:
        checkpoint = Checkpoint(
            alias="demo",
            repository="org/demo",
            revision="rev1",
            architecture="test",
            stored_bytes=1024,
            device_bytes=1024,
            scale_compressed_device_bytes={"fp4": 512},
            online_quantized_device_bytes={"all": 512},
            ranks={2: RankCosts(state_row_bytes=64, page_bytes=128)},
            overlay=CheckpointOverlay(manifest="overlay.json", schema="v1", required_files=("meta.json",)),
        )
        # Allowed payload: BasePreparationConfig, Checkpoint (__reduce__ -> _restore_checkpoint),
        # ExportOptions, Path, torch.dtype, Ignition private callable, and bound recipe _prepare_* callback.
        with source_roots([("bound_recipe_pkg", recipe_root)]):
            allowed_payload = pickle.dumps({
                "store": ("127.0.0.1", 29500),
                "config": BasePreparationConfig(kernel_cache=tmp_path / "kernels"),
                "checkpoint": checkpoint,
                "dtype": torch.bfloat16,
                "prepare": worker_mod._prepare_rank_worker,
                "ignition_helper": host_ranks._validate_b12x_environment,
                "exporting": True,
                "export_options": ExportOptions(tmp_path / "core", kernel_cache=tmp_path / "kernels"),
            })
            loaded = host_ranks._loads_restricted_assignment(allowed_payload)
            assert loaded["config"].kernel_cache == tmp_path / "kernels"
            assert loaded["checkpoint"] == checkpoint
            assert loaded["dtype"] is torch.bfloat16
            assert loaded["prepare"] is worker_mod._prepare_rank_worker
            assert loaded["ignition_helper"] is host_ranks._validate_b12x_environment
            assert loaded["export_options"].cache == tmp_path / "core"

        # Without source_roots binding, external recipe modules remain blocked.
        with pytest.raises(pickle.UnpicklingError, match="blocked pickle module"):
            host_ranks._loads_restricted_assignment(pickle.dumps(worker_mod._prepare_rank_worker))
    finally:
        sys.modules.pop("bound_recipe_pkg.worker", None)
        sys.modules.pop("bound_recipe_pkg", None)

    # Blocked payloads: os.system, subprocess.Popen, eval, functools.partial, torch callables, and re-exports.
    class DisallowedOsCall:
        def __reduce__(self):
            return (os.system, ("true",))

    class DisallowedSubprocessCall:
        def __reduce__(self):
            return (subprocess.Popen, (["true"],))

    class DisallowedEvalCall:
        def __reduce__(self):
            return (eval, ("1+1",))

    class DisallowedPartialCall:
        def __reduce__(self):
            return (functools.partial, (int, "1"))

    class DisallowedTorchLoad:
        def __reduce__(self):
            return (torch.load, ("/tmp/x.pt",))

    for payload in (
        DisallowedOsCall(),
        DisallowedSubprocessCall(),
        DisallowedEvalCall(),
        DisallowedPartialCall(),
        DisallowedTorchLoad(),
    ):
        with pytest.raises(pickle.UnpicklingError, match="blocked pickle"):
            host_ranks._loads_restricted_assignment(pickle.dumps(payload))

    # Re-exported stdlib module/function inside ignition.* must also be rejected.
    reexport_payload = b"\x80\x04\x8c\x1fignition.preparation.host_ranks\x8c\x09os.system\x93."
    with pytest.raises(pickle.UnpicklingError, match="blocked re-exported pickle global"):
        host_ranks._loads_restricted_assignment(reexport_payload)

    reexport_module = b"\x80\x04\x8c\x1fignition.preparation.host_ranks\x8c\x02os\x93."
    with pytest.raises(pickle.UnpicklingError, match="blocked pickle module reference"):
        host_ranks._loads_restricted_assignment(reexport_module)

    # ignition.cli.* and dunder traversal inside ignition.* must be rejected.
    cli_payload = b"\x80\x04\x8c\x12ignition.cli.serve\x8c\x04join\x93."
    with pytest.raises(pickle.UnpicklingError, match="blocked pickle cli module"):
        host_ranks._loads_restricted_assignment(cli_payload)

    dunder_payload = b"\x80\x04\x8c\x1fignition.preparation.host_ranks\x8c\x0c__builtins__\x93."
    with pytest.raises(pickle.UnpicklingError, match="blocked pickle symbol"):
        host_ranks._loads_restricted_assignment(dunder_payload)


def test_executor_non_pickle_structured_framing_round_trip(monkeypatch):
    """Direct and benchmark executors exchange binary upload steps over AuthChannel without pickle."""
    import socket
    from types import SimpleNamespace
    from ignition.bench import executor as bench_exec
    from ignition.direct import executor as direct_exec

    # Verify raw AuthChannel tampered frame rejection and clean round-trip on direct.executor.
    s_root, s_peer = socket.socketpair()
    key = b"k" * 32
    ch_root = host_ranks.AuthChannel(s_root, key, server=True)
    ch_peer = host_ranks.AuthChannel(s_peer, key, server=False)

    observed_uploads = []

    class DirectRunner:
        def run(self, step):
            observed_uploads.append(step["uploads"])
            return 4_200_000

        def close(self):
            pass

    monkeypatch.setattr(direct_exec, "StepRunner", lambda model, eager: DirectRunner())
    t = threading.Thread(target=direct_exec.serve_peer, args=(None, ch_peer), kwargs={"eager": False})
    t.start()
    steps = object.__new__(direct_exec.RankSteps)
    steps.runner = SimpleNamespace(run=lambda step: 1_000_000, close=lambda: None)
    steps.peers = (ch_root,)
    steps.stopped = False
    try:
        elapsed = steps.run({
            "graph": "decode",
            "uploads": [("input_ids", 8, b"\x01\x02\x03\x04"), ("positions", 0, b"\x05\x06")],
            "frame": 0,
            "sequence": 7,
        })
        assert elapsed == 4_200_000
        assert observed_uploads == [[("input_ids", 8, b"\x01\x02\x03\x04"), ("positions", 0, b"\x05\x06")]]
        steps.stop()
        t.join(timeout=5)
        assert not t.is_alive()
    finally:
        ch_root.close()
        ch_peer.close()

    # Verify bench.executor round-trips commands with binary uploads over AuthChannel.
    b_root, b_peer = socket.socketpair()
    bch_root = host_ranks.AuthChannel(b_root, key, server=True)
    bch_peer = host_ranks.AuthChannel(b_peer, key, server=False)
    bench_seen = []

    class BenchRank:
        benchmark_state = {"x": 1}
        runner = SimpleNamespace(device="cpu", stream=None, records=lambda f: f)

        def execute(self, command):
            bench_seen.append(command)
            if command["operation"] == "run":
                return {"graph_ns": 5_500_000}
            return {}

    monkeypatch.setattr(bench_exec, "_RankBenchmark", lambda model: BenchRank())
    bt = threading.Thread(target=bench_exec.serve_peer, args=(None, bch_peer))
    bt.start()
    prepared = SimpleNamespace(model=BenchRank(), start_benchmark=lambda: (bch_root,))
    b_exec = bench_exec.BenchmarkExecutor(prepared)
    try:
        assert b_exec.run({
            "graph": "round",
            "uploads": (("buf", 0, b"abcd"),),
            "frame": 1,
            "sequence": 3,
        }) == 5_500_000
        b_exec.close()
        bt.join(timeout=5)
        assert not bt.is_alive()
        assert bench_seen[0]["step"]["uploads"] == (("buf", 0, b"abcd"),)
        assert bench_seen[-1] == {"operation": "close"}
    finally:
        bch_root.close()
        bch_peer.close()

    # Tampering with an AuthChannel frame or sending a boolean sequence fails verification.
    import hmac as _hmac
    import json as _json
    import struct as _struct

    t_root, t_peer = socket.socketpair()
    tch_root = host_ranks.AuthChannel(t_root, key, server=True)
    tch_peer = host_ranks.AuthChannel(t_peer, b"z" * 32, server=False)
    try:
        host_ranks.send_structured(tch_root, {"graph": "decode", "uploads": [], "frame": 0, "sequence": 1})
        with pytest.raises(ValueError, match="authentication failed"):
            host_ranks.receive_structured(tch_peer)
    finally:
        tch_root.close()
        tch_peer.close()

    b_root2, b_peer2 = socket.socketpair()
    bch_peer2 = host_ranks.AuthChannel(b_peer2, key, server=False)
    try:
        bad_header = _json.dumps({"kind": "json", "sequence": False, "bytes": 2}).encode()
        bad_payload = b"{}"
        bad_sig = _hmac.digest(key, b"root" + _struct.pack("<I", len(bad_header)) + bad_header + bad_payload, "sha256")
        b_root2.sendall(_struct.pack("<I", len(bad_header)) + bad_header + bad_payload + bad_sig)
        with pytest.raises(ValueError, match="sequence differs"):
            bch_peer2.receive_json()
    finally:
        b_root2.close()
        bch_peer2.close()


def test_parse_address_and_serve_peer_store_host_validation(tmp_path, monkeypatch):
    """parse_address rejects non-ASCII digits and serve_peer rejects foreign store hosts."""
    import contextlib
    import signal
    from types import SimpleNamespace
    from ignition.preparation import checkpoint_source as transport

    with pytest.raises(ValueError, match="IPv4:PORT"):
        host_ranks.parse_address("127.0.0.1:\u0662\u0663")

    class FakeSource:
        def __init__(self, *args, **kwargs):
            self.stats = {"payload_bytes": 0}
            self.streams = 1
            self.channel_stats = []

        def activate(self):
            return contextlib.nullcontext(tmp_path)

        def close(self):
            pass

    class Control:
        def getsockname(self):
            return ("127.0.0.1", 40000)

        def getpeername(self):
            return ("127.0.0.1", 29630)

        def close(self):
            pass

    commands = iter(({"cmd": "checkpoint-source", "repository": "org/model", "revision": "rev"},))
    assignment = {"config": None, "prepare": lambda *a, **kw: None, "store": ("192.0.2.99", 29500)}
    monkeypatch.setattr(transport, "RemoteSource", FakeSource)
    monkeypatch.setattr(transport, "token", lambda path: b"k" * 32)
    monkeypatch.setattr(host_ranks, "_watch_until_closed", lambda *a, **kw: None)
    monkeypatch.setattr(host_ranks, "receive_json", lambda *a: next(commands))
    monkeypatch.setattr(host_ranks, "receive_assignment", lambda *a: assignment)
    monkeypatch.setattr(host_ranks, "send_json", lambda *a: None)
    monkeypatch.setattr(host_ranks.os, "_exit", lambda code: (_ for _ in ()).throw(SystemExit(code)))

    previous = signal.getsignal(signal.SIGINT)
    try:
        with pytest.raises(SystemExit) as exited:
            host_ranks.serve_peer(
                Control(), SimpleNamespace(close=lambda: None), 1, 2,
                hub_cache=tmp_path, export_staging=tmp_path, identity="test",
            )
        assert exited.value.code == 1
    finally:
        signal.signal(signal.SIGINT, previous)


def test_handshake_binds_topology_and_executor_session_against_mitm_tampering(tmp_path):
    """Modifying hello['topology'] on control or hello['session'] on executor fails handshake auth."""
    import socket

    token_file = _write_token(tmp_path / "shared.token", b"M" * 40)

    # Part 1: MITM modifies hello["topology"] in transit on the control channel.
    owner, owner_address = rendezvous(2, checkpoint_token_file=token_file)
    owner_host, owner_port = host_ranks.parse_address(owner_address)
    proxy_listener = socket.create_server(("127.0.0.1", 0))
    proxy_port = proxy_listener.getsockname()[1]

    def tamper_topology_proxy():
        client, _ = proxy_listener.accept()
        with client, socket.create_connection((owner_host, owner_port), timeout=5) as upstream:
            hello = host_ranks._receive_raw_json(client)
            hello["topology"]["gpu"]["free_bytes"] = 1
            host_ranks._send_raw_json(upstream, hello)
            # Relay challenge -> reply -> rejection verbatim.
            challenge = host_ranks._receive_raw_json(upstream)
            host_ranks._send_raw_json(client, challenge)
            reply = host_ranks._receive_raw_json(client)
            host_ranks._send_raw_json(upstream, reply)
            verdict = host_ranks._receive_raw_json(upstream)
            host_ranks._send_raw_json(client, verdict)

    proxy_thread = threading.Thread(target=tamper_topology_proxy)
    proxy_thread.start()
    peer_results = []
    peer_thread = threading.Thread(
        target=join,
        args=(f"127.0.0.1:{proxy_port}", 1, 2),
        kwargs={"results": peer_results, "checkpoint_token_file": token_file},
    )
    peer_thread.start()
    try:
        with pytest.raises(TimeoutError):
            owner.accept(timeout=2.0)
        peer_thread.join(timeout=5)
        proxy_thread.join(timeout=5)
        assert owner.peers == {}
        assert len(peer_results) == 1
        assert isinstance(peer_results[0], RuntimeError)
        assert "rank authentication failed" in str(peer_results[0])
    finally:
        proxy_listener.close()
        owner.listener.close()

    # Part 2: MITM rewrites hello["session"] on the executor channel to splice across concurrent sessions.
    owner_a, addr_a = rendezvous(2, checkpoint_token_file=token_file)
    owner_b, addr_b = rendezvous(2, checkpoint_token_file=token_file)
    host_a, port_a = host_ranks.parse_address(addr_a)
    host_b, port_b = host_ranks.parse_address(addr_b)

    # Admit rank 1's control channel on both owner_a and owner_b (leaving both waiting for executor).
    accept_a = threading.Thread(target=lambda: _swallow_timeout(owner_a.accept, 2.0))
    accept_b = threading.Thread(target=lambda: _swallow_timeout(owner_b.accept, 2.0))
    accept_a.start()
    accept_b.start()

    # Use a proxy in front of owner_a that relays control to owner_a, then splices executor to owner_b
    # by rewriting hello["session"] to owner_b.session.
    splice_listener = socket.create_server(("127.0.0.1", 0))
    splice_port = splice_listener.getsockname()[1]

    # Pre-admit rank 1's control connection on owner_b directly so owner_b expects rank 1's executor.
    key = token_file.read_bytes().strip()
    ctrl_b_sock = socket.create_connection((host_b, port_b), timeout=5)
    try:
        topo_b = topology("peer1")
        host_ranks._send_raw_json(ctrl_b_sock, {
            "protocol": host_ranks.PROTOCOL, "channel": "control", "rank": 1, "world": 2,
            "identity": "same", "topology": topo_b,
        })
        ch_b = host_ranks._receive_raw_json(ctrl_b_sock)
        peer_nonce_b = "b" * 64
        binding_b = dict(
            protocol=host_ranks.PROTOCOL, channel="control", rank=1, world=2,
            identity="same", server_nonce=ch_b["nonce"], peer_nonce=peer_nonce_b,
            topology_sha256=host_ranks._topology_digest(topo_b),
        )
        host_ranks._send_raw_json(ctrl_b_sock, {
            "nonce": peer_nonce_b,
            "proof": host_ranks._handshake_proof(key, b"rendezvous-peer", **binding_b),
        })
        host_ranks._receive_raw_json(ctrl_b_sock)
        auth_b = host_ranks.AuthChannel(
            ctrl_b_sock, host_ranks._handshake_session_key(key, **binding_b), server=False,
        )
        assert auth_b.receive_json()["accepted"] is True

        def splice_proxy():
            # Connection 1: control -> pass straight through to owner_a.
            c_in, _ = splice_listener.accept()
            c_out = socket.create_connection((host_a, port_a), timeout=5)

            def pipe(src, dst):
                try:
                    while True:
                        chunk = src.recv(4096)
                        if not chunk:
                            break
                        dst.sendall(chunk)
                except OSError:
                    pass

            t1 = threading.Thread(target=pipe, args=(c_in, c_out), daemon=True)
            t2 = threading.Thread(target=pipe, args=(c_out, c_in), daemon=True)
            t1.start()
            t2.start()

            # Connection 2: executor -> rewrite hello["session"] to owner_b.session and route to owner_b.
            e_in, _ = splice_listener.accept()
            with e_in, socket.create_connection((host_b, port_b), timeout=5) as e_out:
                exec_hello = host_ranks._receive_raw_json(e_in)
                assert exec_hello["channel"] == "executor"
                assert exec_hello["session"] == owner_a.session
                exec_hello["session"] = owner_b.session
                host_ranks._send_raw_json(e_out, exec_hello)
                challenge = host_ranks._receive_raw_json(e_out)
                host_ranks._send_raw_json(e_in, challenge)
                reply = host_ranks._receive_raw_json(e_in)
                host_ranks._send_raw_json(e_out, reply)
                verdict = host_ranks._receive_raw_json(e_out)
                host_ranks._send_raw_json(e_in, verdict)

            c_in.close()
            c_out.close()

        sp = threading.Thread(target=splice_proxy)
        sp.start()
        splice_results = []
        splice_peer = threading.Thread(
            target=join,
            args=(f"127.0.0.1:{splice_port}", 1, 2),
            kwargs={"results": splice_results, "checkpoint_token_file": token_file},
        )
        splice_peer.start()
        splice_peer.join(timeout=5)
        sp.join(timeout=5)
        accept_a.join(timeout=5)
        accept_b.join(timeout=5)
        assert len(splice_results) == 1
        assert isinstance(splice_results[0], RuntimeError)
        assert "rank authentication failed" in str(splice_results[0])
        assert owner_b.peers[1].executor is None
    finally:
        ctrl_b_sock.close()
        splice_listener.close()
        for owner_obj in (owner_a, owner_b):
            owner_obj.listener.close()
            for p in owner_obj.peers.values():
                for s in (p.control, p.executor):
                    if s is not None:
                        s.close()


def _swallow_timeout(fn, timeout):
    try:
        fn(timeout=timeout)
    except TimeoutError:
        pass


def test_export_options_json_codec_is_dataclass_driven_and_rejects_unknown_keys(tmp_path):
    """ExportOptions JSON encoding covers all dataclass fields and decoding fails closed on drift."""
    from dataclasses import fields
    from ignition.preparation.core_snapshot import ExportOptions

    original = ExportOptions(
        cache=tmp_path / "cache",
        no_weights=True,
        reuse_weights={"source": "prior"},
        kernel_cache=tmp_path / "kernels",
        remote_cache=True,
        lcm_atom_dir=tmp_path / "atoms",
        lcm_shards=4,
        reserve_kv_codec_sms=True,
    )
    encoded = host_ranks._encode_export_options(original)
    assert set(encoded) == {item.name for item in fields(ExportOptions)}
    decoded = host_ranks._decode_export_options(encoded)
    assert decoded == original
    assert host_ranks._encode_export_options(None) is None
    assert host_ranks._decode_export_options(None) is None

    # Unknown keys fail closed instead of silently dropping future ExportOptions fields.
    with pytest.raises(ValueError, match="unexpected export options fields: embed_gpu_kv_codec"):
        host_ranks._decode_export_options({**encoded, "embed_gpu_kv_codec": True})

    # Missing required fields and invalid field types are rejected.
    with pytest.raises(ValueError, match="missing required export option 'cache'"):
        host_ranks._decode_export_options({"no_weights": False})
    with pytest.raises(ValueError, match="must be a boolean"):
        host_ranks._decode_export_options({**encoded, "no_weights": 1})
    with pytest.raises(ValueError, match="must be an integer or None"):
        host_ranks._decode_export_options({**encoded, "lcm_shards": True})
    with pytest.raises(ValueError, match="must be a path string or None"):
        host_ranks._decode_export_options({**encoded, "cache": 123})


def test_host_rendezvous_prepare_to_serve_peer_unmocked_loopback_round_trip(tmp_path):
    """Unmocked HostRendezvous.prepare -> serve_peer round-trip over Protocol 7 AuthChannel and Gloo."""
    import json
    import struct
    import subprocess
    import sys

    token_file = _write_token(tmp_path / "loopback.token", b"L" * 40)

    # Build a minimal local checkpoint directory readable through RootSource -> RemoteSource.
    ckpt_dir = tmp_path / "checkpoint"
    ckpt_dir.mkdir()
    tensor_bytes = bytes(range(32))
    header = json.dumps({"w": {"dtype": "U8", "shape": [32], "data_offsets": [0, 32]}}).encode("utf-8")
    (ckpt_dir / "weights.safetensors").write_bytes(struct.pack("<Q", len(header)) + header + tensor_bytes)
    (ckpt_dir / "config.json").write_text(json.dumps({"model_type": "loopback_demo"}))
    (ckpt_dir / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {"total_size": 32},
        "weight_map": {"w": "weights.safetensors"},
    }))

    # Create an external bound recipe module with a private _prepare_* rank callback and dataclass config.
    recipe_root = tmp_path / "loopback_recipe"
    recipe_root.mkdir()
    (recipe_root / "__init__.py").write_text("")
    (recipe_root / "worker.py").write_text(
        "from dataclasses import dataclass\n"
        "import json\n"
        "from pathlib import Path\n"
        "import torch\n"
        "import torch.distributed as dist\n"
        "from ignition.declaration import Checkpoint\n"
        "from ignition.preparation.bootstrap import BasePreparationConfig\n"
        "from ignition.preparation.core_snapshot import _OPTIONS\n"
        "\n"
        "@dataclass(frozen=True)\n"
        "class LoopbackConfig(BasePreparationConfig):\n"
        "    checkpoint: Checkpoint | None = None\n"
        "    dtype: torch.dtype = torch.bfloat16\n"
        "\n"
        "class LoopbackModel:\n"
        "    def __init__(self, report):\n"
        "        self.memory_report = report\n"
        "        self.manifest_called = False\n"
        "        self.closed = False\n"
        "\n"
        "    def manifest(self):\n"
        "        self.manifest_called = True\n"
        "\n"
        "    def close(self):\n"
        "        self.closed = True\n"
        "\n"
        "def _prepare_loopback_rank(snapshot, config, *, rank, group, progress=None):\n"
        "    cfg_json = json.loads((Path(snapshot) / 'config.json').read_text())\n"
        "    assert cfg_json == {'model_type': 'loopback_demo'}\n"
        "    assert isinstance(config.checkpoint, Checkpoint)\n"
        "    assert config.dtype is torch.bfloat16\n"
        "    tensor = torch.tensor([rank + 1], dtype=torch.int64)\n"
        "    dist.all_reduce(tensor, group=group)\n"
        "    active = _OPTIONS.get()\n"
        "    return LoopbackModel({\n"
        "        'rank': rank,\n"
        "        'all_reduce_sum': int(tensor.item()),\n"
        "        'kernel_cache': str(config.kernel_cache),\n"
        "        'lcm_shards': None if active is None else active.lcm_shards,\n"
        "        'reserve_kv_codec_sms': None if active is None else active.reserve_kv_codec_sms,\n"
        "    })\n"
    )

    addr_file = tmp_path / "rendezvous.addr"
    report_file = tmp_path / "rank0.report.json"
    peer_kernel_cache = tmp_path / "peer-kernels"
    root_kernel_cache = tmp_path / "root-kernels"
    peer_staging = tmp_path / "peer-staging"
    peer_core_cache = tmp_path / "peer-core-cache"

    root_script = f"""
import json, sys
from pathlib import Path
sys.path.insert(0, {str(tmp_path)!r})
from ignition.declaration import Checkpoint
from ignition.preparation.core_snapshot import export_options
from ignition.preparation.host_ranks import HostRendezvous
from ignition.preparation.source_identity import source_roots
from loopback_recipe.worker import LoopbackConfig, _prepare_loopback_rank

topo = {{
    "host": "zero", "boot_id": "boot-zero", "rdma": [],
    "gpu": {{"name": "NVIDIA GB10", "uuid": "GPU-zero", "total_bytes": 1 << 37,
             "free_bytes": 1 << 36, "capability": [12, 1]}},
}}
ckpt = Checkpoint(
    alias="loopback", repository={str(ckpt_dir)!r}, revision="rev1",
    architecture="loopback", stored_bytes=32, device_bytes=32,
)
with source_roots([("loopback_recipe", Path({str(recipe_root)!r}))]):
    owner = HostRendezvous(
        "127.0.0.1:0", 2, identity="loopback-id", topology=topo,
        checkpoint_token_file={str(token_file)!r},
    )
    addr = f"127.0.0.1:{{owner.listener.getsockname()[1]}}"
    Path({str(addr_file)!r}).write_text(addr)
    topologies = owner.accept(timeout=20.0)
    assert [t["boot_id"] for t in topologies] == ["boot-zero", "boot-peer1"]
    cfg = LoopbackConfig(kernel_cache=Path({str(root_kernel_cache)!r}), checkpoint=ckpt)
    with export_options(Path({str(tmp_path / 'root-core')!r}), lcm_shards=2, reserve_kv_codec_sms=True):
        with owner.prepare(Path({str(ckpt_dir)!r}), cfg, _prepare_loopback_rank, checkpoint=ckpt) as group:
            Path({str(report_file)!r}).write_text(json.dumps(group.memory_report))
"""

    peer_script = f"""
import sys, time
from pathlib import Path
sys.path.insert(0, {str(tmp_path)!r})
from ignition.preparation.host_ranks import knock, serve_peer
from ignition.preparation.source_identity import source_roots

addr_path = Path({str(addr_file)!r})
deadline = time.monotonic() + 20.0
while not addr_path.exists() or not addr_path.read_text().strip():
    assert time.monotonic() < deadline, "rank zero did not publish rendezvous address"
    time.sleep(0.05)
addr = addr_path.read_text().strip()

topo = {{
    "host": "peer1", "boot_id": "boot-peer1", "rdma": [],
    "gpu": {{"name": "NVIDIA GB10", "uuid": "GPU-peer1", "total_bytes": 1 << 37,
             "free_bytes": 1 << 36, "capability": [12, 1]}},
}}
with source_roots([("loopback_recipe", Path({str(recipe_root)!r}))]):
    control, executor, b12x_env = knock(
        addr, 1, 2, identity="loopback-id", topology=topo,
        checkpoint_token_file={str(token_file)!r}, timeout=20.0,
    )
    assert b12x_env == {{}}
    serve_peer(
        control, executor, 1, 2,
        hub_cache=Path({str(tmp_path / 'hub')!r}),
        export_staging=Path({str(peer_staging)!r}),
        core_cache=Path({str(peer_core_cache)!r}),
        kernel_cache=Path({str(peer_kernel_cache)!r}),
        checkpoint_token_file={str(token_file)!r},
        identity="loopback-id",
    )
"""

    env = dict(os.environ)
    env["PYTHONPATH"] = f"{Path(__file__).resolve().parents[2]}:{env.get('PYTHONPATH', '')}".rstrip(":")
    root_proc = subprocess.Popen(
        [sys.executable, "-c", root_script],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env,
    )
    peer_proc = subprocess.Popen(
        [sys.executable, "-c", peer_script],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env,
    )
    try:
        root_out, root_err = root_proc.communicate(timeout=30)
        peer_out, peer_err = peer_proc.communicate(timeout=30)
    finally:
        for proc in (root_proc, peer_proc):
            if proc.poll() is None:
                proc.kill()
                proc.communicate(timeout=5)

    assert root_proc.returncode == 0, f"rank 0 failed:\nSTDOUT:\n{root_out}\nSTDERR:\n{root_err}"
    assert peer_proc.returncode == 0, f"rank 1 failed:\nSTDOUT:\n{peer_out}\nSTDERR:\n{peer_err}"
    report = json.loads(report_file.read_text())
    assert report["world_size"] == 2
    assert report["ranks"][0]["rank"] == 0
    assert report["ranks"][0]["all_reduce_sum"] == 3
    assert report["ranks"][1]["rank"] == 1
    assert report["ranks"][1]["all_reduce_sum"] == 3
    assert report["ranks"][1]["kernel_cache"] == str(peer_kernel_cache)
    assert report["ranks"][1]["lcm_shards"] == 2
    assert report["ranks"][1]["reserve_kv_codec_sms"] is True
    assert "checkpoint_source" in report["ranks"][1]


def test_cleanup_export_stage_renames_and_removes_stage_tree_atomically(tmp_path):
    """_cleanup_export_stage removes nested peer-cache blobs and is idempotent."""
    import threading
    from types import SimpleNamespace

    from ignition.preparation.host_ranks import _cleanup_export_stage

    stage_dir = tmp_path / ".flare-export-test123"
    blob_dir = stage_dir / "peer-cache" / "blobs"
    blob_dir.mkdir(parents=True)
    (blob_dir / "shard.bin").write_bytes(b"x" * 4096)

    closed = []

    class _FakeStage:
        path = str(stage_dir)

        def close(self):
            closed.append(True)

    lock = threading.Lock()
    box = [_FakeStage()]
    _cleanup_export_stage(box, lock)

    assert box == [None]
    assert closed == [True]
    assert not stage_dir.exists()
    assert list(tmp_path.iterdir()) == []

    # Second call and empty-path stages are safe no-ops.
    _cleanup_export_stage(box, lock)
    _cleanup_export_stage([SimpleNamespace(path="", close=lambda: closed.append("empty"))], lock)
    assert closed == [True, "empty"]


def test_host_export_failure_aborts_peers_immediately_and_preserves_original_error(tmp_path, monkeypatch):
    """Rank-zero export failure closes peer control sockets immediately instead of timing out."""
    import socket
    import sys
    import threading
    import time
    from types import SimpleNamespace

    from ignition.preparation import core_snapshot, host_ranks, runtime_core

    events = []
    stage_dir = tmp_path / ".flare-export-root"
    stage_dir.mkdir()

    class _FakeStage:
        def __init__(self, destination, staging, cache):
            self.path = str(stage_dir)

        def rank_path(self, rank):
            return str(stage_dir / f"rank-{rank}.json")

        def close(self):
            events.append("stage_close")

    class _FakeModel:
        memory_report = {"rank": 0}

        def close(self):
            events.append("model_close")

    root_ctrl, peer_ctrl = socket.socketpair()
    root_exec, peer_exec = socket.socketpair()
    peer_ctrl.settimeout(2.0)

    rendezvous = object.__new__(host_ranks.HostRendezvous)
    rendezvous.world = 2
    rendezvous.stopping = threading.Event()
    rendezvous.peers = {
        1: host_ranks._Peer(rank=1, topology={}, control=root_ctrl, executor=root_exec)
    }
    rendezvous.store = object()
    rendezvous._export_stage_lock = threading.Lock()
    rendezvous._active_export_stage = [None]
    rendezvous.finish = lambda: (_ for _ in ()).throw(
        AssertionError("finish() must not wait on peers after an aborted export")
    )

    monkeypatch.setitem(sys.modules, "flare_heliopause", SimpleNamespace(NativeExportStage=_FakeStage))
    monkeypatch.setattr(
        runtime_core,
        "export_model",
        lambda *_a, **_kw: (_ for _ in ()).throw(
            RuntimeError('retained device allocation "external-0" exceeds the 44-bit virtual address limit')
        ),
    )

    fabric = SimpleNamespace(close=lambda: events.append("fabric_close"))
    group = host_ranks.HostRankGroup(rendezvous, _FakeModel(), [{"rank": 1}], checkpoint_fabric=fabric)

    try:
        started = time.monotonic()
        with pytest.raises(RuntimeError, match='external-0.*44-bit virtual address limit'):
            with core_snapshot.export_options(tmp_path / "cache"):
                with group:
                    group.export(
                        None, options={}, export_id="exp", images=None,
                        storage=SimpleNamespace(host_regions=[]), publisher=object(),
                        staging=tmp_path, form="directory",
                    )
        elapsed = time.monotonic() - started
        assert elapsed < 5.0
        assert group._aborted is True
        assert group._closed is True
        assert rendezvous.stopping.is_set()
        assert "stage_close" in events
        assert "model_close" in events
        assert "fabric_close" in events

        # Peer receives the export command followed immediately by EOF (no {"cmd": "close"}).
        command = host_ranks.receive_json(peer_ctrl)
        assert command["cmd"] == "export"
        assert peer_ctrl.recv(1) == b""
    finally:
        for sock in (root_ctrl, peer_ctrl, root_exec, peer_exec):
            sock.close()


def test_serve_peer_registers_export_stage_in_watchdog_cleanup(tmp_path, monkeypatch):
    """serve_peer wires its active NativeExportStage into _watch_until_closed cleanup."""
    import contextlib
    import sys
    from types import SimpleNamespace

    import torch.distributed as dist

    from ignition.preparation import checkpoint_source, core_snapshot, host_ranks, runtime_core

    peer_staging = tmp_path / "peer_staging"
    peer_staging.mkdir()
    stage_dir = peer_staging / ".flare-export-peer"
    captured_cleanup = []
    stage_closed = []

    class _FakeStage:
        def __init__(self, destination, staging, cache):
            stage_dir.mkdir(parents=True, exist_ok=True)
            self.path = str(stage_dir)

        def rank_path(self, rank):
            return str(stage_dir / f"rank-{rank}.json")

        def close(self):
            stage_closed.append(True)

    class _FakeSource:
        channel_stats = ()
        stats = {"payload_bytes": 0}
        streams = 1

        def __init__(self, *args, on_created=None, **kwargs):
            if on_created is not None:
                on_created(self)

        def activate(self):
            return contextlib.nullcontext(tmp_path / "snapshot")

        def finish(self, *, keep_transport=False):
            pass

        def report(self):
            return {"transport": "test", "payload_seconds": 0.0, "payload_gbps": 0.0}

        def close_transport(self):
            pass

        def close(self):
            pass

    class _FakeModel:
        memory_report = {}

        def manifest(self):
            pass

        def close(self):
            pass

    def fake_watch(_sockets, _finished, _reason, *, cleanup=None):
        captured_cleanup.append(cleanup)

    def fake_export_model(*_args, **_kwargs):
        # Populate peer-cache inside .flare-export-peer, then fire the watchdog cleanup.
        blob = stage_dir / "peer-cache" / "blob.bin"
        blob.parent.mkdir(parents=True, exist_ok=True)
        blob.write_bytes(b"Z" * 1024)
        assert len(captured_cleanup) == 1 and callable(captured_cleanup[0])
        captured_cleanup[0]()
        assert not stage_dir.exists()
        assert list(peer_staging.iterdir()) == []
        return SimpleNamespace(memory_inventory={"rank": 1})

    commands = iter([
        {"cmd": "checkpoint-source", "repository": "repo", "revision": "rev"},
        {
            "cmd": "export",
            "options": {},
            "settings": host_ranks._encode_export_options(
                core_snapshot.ExportOptions(cache=tmp_path / "cache")
            ),
        },
        {"cmd": "close"},
    ])
    control = SimpleNamespace(
        getsockname=lambda: ("127.0.0.1", 0),
        getpeername=lambda: ("127.0.0.1", 12345),
        close=lambda: None,
    )
    executor = SimpleNamespace(close=lambda: None)

    monkeypatch.setattr(host_ranks, "_watch_until_closed", fake_watch)
    monkeypatch.setattr(host_ranks, "_use_interface", lambda _addr: None)
    monkeypatch.setattr(host_ranks, "receive_json", lambda _ctrl: next(commands))
    monkeypatch.setattr(host_ranks, "send_json", lambda _ctrl, _msg: None)
    monkeypatch.setattr(
        host_ranks,
        "receive_assignment",
        lambda _ctrl: {
            "store": ("127.0.0.1", 29500),
            "config": SimpleNamespace(),
            "prepare": lambda *_a, **_kw: _FakeModel(),
            "exporting": False,
        },
    )
    monkeypatch.setattr(host_ranks, "send_export_sources", lambda *_a, **_kw: None)
    monkeypatch.setattr(host_ranks, "_release_exported_rank_resources", lambda *_a, **_kw: None)
    monkeypatch.setattr(checkpoint_source, "token", lambda _path: b"t" * 32)
    monkeypatch.setattr(checkpoint_source, "RemoteSource", _FakeSource)
    monkeypatch.setattr(dist, "TCPStore", lambda *a, **kw: object())
    monkeypatch.setattr(dist, "init_process_group", lambda *a, **kw: None)
    monkeypatch.setattr(dist, "destroy_process_group", lambda: None)
    monkeypatch.setitem(sys.modules, "flare_heliopause", SimpleNamespace(NativeExportStage=_FakeStage))
    monkeypatch.setattr(runtime_core, "export_model", fake_export_model)

    host_ranks.serve_peer(
        control,
        executor,
        1,
        2,
        hub_cache=tmp_path / "hub",
        export_staging=peer_staging,
        core_cache=tmp_path / "core_cache",
        identity="id",
    )
    assert stage_closed == [True]
    assert list(peer_staging.iterdir()) == []


def test_serve_peer_export_disconnect_reclaims_peer_stage_without_orphans(tmp_path):
    """When rank zero aborts during export, peer exits quickly and removes .flare-export-*."""
    import os
    import socket
    import subprocess
    import sys
    import time

    peer_staging = tmp_path / "peer_staging"
    peer_staging.mkdir()
    ready_file = tmp_path / "peer_exporting.flag"
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    port = server.getsockname()[1]

    peer_script = f"""
import os, shutil, socket, tempfile, threading, time
from pathlib import Path
from ignition.preparation.host_ranks import _cleanup_export_stage, _watch_until_closed

stage_root = Path({str(peer_staging)!r})
stage_dir = Path(tempfile.mkdtemp(prefix=".flare-export-", dir=stage_root))
peer_cache = stage_dir / "peer-cache" / "blobs"
peer_cache.mkdir(parents=True)
(peer_cache / "blob-0.bin").write_bytes(b"A" * (1 << 20))

class FakeStage:
    path = str(stage_dir)
    def close(self):
        shutil.rmtree(stage_dir, ignore_errors=True)

lock = threading.Lock()
stage_box = [FakeStage()]
finished = threading.Event()
sock = socket.create_connection(("127.0.0.1", {port}), timeout=10.0)
_watch_until_closed(
    [sock],
    finished,
    "rank zero disconnected before shutdown",
    cleanup=lambda: _cleanup_export_stage(stage_box, lock),
)
Path({str(ready_file)!r}).write_text(str(stage_dir))
# Simulate a long-running peer export writing blobs when rank zero aborts.
time.sleep(60.0)
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{Path(__file__).resolve().parents[2]}:{env.get('PYTHONPATH', '')}".rstrip(":")
    proc = subprocess.Popen(
        [sys.executable, "-c", peer_script],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env,
    )
    conn = None
    try:
        server.settimeout(10.0)
        conn, _ = server.accept()
        deadline = time.monotonic() + 10.0
        while not ready_file.exists():
            assert time.monotonic() < deadline, "peer did not enter export staging"
            assert proc.poll() is None, f"peer exited early: {proc.communicate()}"
            time.sleep(0.02)
        stage_dir = Path(ready_file.read_text().strip())
        assert stage_dir.is_dir()

        # Simulate rank zero's HostRendezvous.abort() closing the peer control channel.
        abort_started = time.monotonic()
        conn.shutdown(socket.SHUT_RDWR)
        conn.close()
        conn = None

        stdout, stderr = proc.communicate(timeout=10.0)
        abort_elapsed = time.monotonic() - abort_started
        assert proc.returncode == 1, f"expected exit 1, got {proc.returncode}; out={stdout!r}; err={stderr!r}"
        assert abort_elapsed < 5.0
        assert not stage_dir.exists()
        assert list(peer_staging.iterdir()) == []
    finally:
        if conn is not None:
            conn.close()
        server.close()
        if proc.poll() is None:
            proc.kill()
            proc.communicate(timeout=5)


def test_host_rendezvous_prepare_failure_closes_fabric_source_and_aborts_peers(tmp_path, monkeypatch):
    """HostRendezvous.prepare() closes fabric, source, and peer channels before os._exit(1)."""
    import os
    import socket
    import threading
    from types import SimpleNamespace

    import torch.distributed as dist

    from ignition.preparation import checkpoint_fabric, checkpoint_source, host_ranks

    events = []
    snapshot = tmp_path / "model"
    snapshot.mkdir()
    root_ctrl, peer_ctrl = socket.socketpair()
    root_exec, peer_exec = socket.socketpair()
    peer_ctrl.settimeout(2.0)

    class _FakeRootSource:
        def __init__(self, *_a, **_kw):
            pass

        def close(self):
            events.append("source_close")

    class _FakeReader:
        rank = 1

        def __init__(self, *_a, **_kw):
            self.thread = SimpleNamespace(start=lambda: None, join=lambda timeout=None: None, is_alive=lambda: False)

        def wait_ready(self):
            pass

        def join(self):
            pass

    class _FakeFabric:
        streams = 1
        transport = SimpleNamespace(endpoint="127.0.0.1:0")

        def __init__(self, *_a, **_kw):
            self.thread = SimpleNamespace(join=lambda timeout=None: None, is_alive=lambda: False)
            self.readers = {}

        def configure(self, _endpoints):
            pass

        def close(self):
            events.append("fabric_close")

    class _ExitCalled(BaseException):
        def __init__(self, code):
            self.code = code

    rendezvous = object.__new__(host_ranks.HostRendezvous)
    rendezvous.world = 2
    rendezvous.address = ("127.0.0.1", 0)
    rendezvous.identity = "id"
    rendezvous.stopping = threading.Event()
    rendezvous._key = b"k" * 32
    rendezvous.checkpoint_fabric = {"streams": 1}
    rendezvous.peers = {1: host_ranks._Peer(rank=1, topology={}, control=root_ctrl, executor=root_exec)}
    rendezvous.store = None
    rendezvous._export_stage_lock = threading.Lock()
    rendezvous._active_export_stage = [None]

    replies = iter([{"endpoint": "127.0.0.1:1"}, {"fabric_ready": True}])
    monkeypatch.setattr(host_ranks, "_watch_until_closed", lambda *a, **kw: None)
    monkeypatch.setattr(host_ranks, "_use_interface", lambda _addr: None)
    monkeypatch.setattr(host_ranks, "send_json", lambda _ctrl, _msg: None)
    monkeypatch.setattr(host_ranks, "receive_json", lambda _ctrl: next(replies))
    monkeypatch.setattr(host_ranks, "send_assignment", lambda _ctrl, _msg: None)
    monkeypatch.setattr(checkpoint_source, "RootSource", _FakeRootSource)
    monkeypatch.setattr(checkpoint_source, "SourceServer", _FakeReader)
    monkeypatch.setattr(checkpoint_fabric, "FabricSource", _FakeFabric)
    monkeypatch.setattr(dist, "is_initialized", lambda: False)
    monkeypatch.setattr(dist, "TCPStore", lambda *a, **kw: SimpleNamespace(port=29500))
    monkeypatch.setattr(dist, "init_process_group", lambda *a, **kw: None)
    monkeypatch.setattr(os, "_exit", lambda code: (_ for _ in ()).throw(_ExitCalled(code)))

    def failing_prepare(*_a, **_kw):
        raise RuntimeError("boom during prepare")

    try:
        with pytest.raises(_ExitCalled) as exc_info:
            rendezvous.prepare(
                snapshot,
                SimpleNamespace(),
                failing_prepare,
                checkpoint=SimpleNamespace(repository=str(snapshot), revision="rev"),
            )
        assert exc_info.value.code == 1
        assert "fabric_close" in events
        assert "source_close" in events
        assert rendezvous.stopping.is_set()
        assert peer_ctrl.recv(1) == b""
    finally:
        for sock in (root_ctrl, peer_ctrl, root_exec, peer_exec):
            sock.close()


def test_host_rendezvous_prepare_times_out_on_silent_peer_report(tmp_path, monkeypatch):
    """HostRendezvous.prepare() bounds post-prepare peer report reception instead of hanging."""
    import os
    import socket
    import threading
    import time
    from types import SimpleNamespace

    import torch.distributed as dist

    from ignition.preparation import checkpoint_source, host_ranks

    snapshot = tmp_path / "model"
    snapshot.mkdir()
    root_ctrl, peer_ctrl = socket.socketpair()
    root_exec, peer_exec = socket.socketpair()
    peer_ctrl.settimeout(2.0)

    class _FakeRootSource:
        def __init__(self, *_a, **_kw):
            pass

        def close(self):
            pass

    class _FakeReader:
        rank = 1

        def __init__(self, *_a, **_kw):
            self.thread = SimpleNamespace(start=lambda: None, join=lambda timeout=None: None, is_alive=lambda: False)

        def wait_ready(self):
            pass

        def join(self):
            pass

    class _FakeModel:
        memory_report = {"rank": 0}

        def manifest(self):
            pass

    class _ExitCalled(BaseException):
        def __init__(self, code):
            self.code = code

    rendezvous = object.__new__(host_ranks.HostRendezvous)
    rendezvous.world = 2
    rendezvous.address = ("127.0.0.1", 0)
    rendezvous.identity = "id"
    rendezvous.stopping = threading.Event()
    rendezvous._key = b"k" * 32
    rendezvous.checkpoint_fabric = None
    rendezvous.peers = {1: host_ranks._Peer(rank=1, topology={}, control=root_ctrl, executor=root_exec)}
    rendezvous.store = None
    rendezvous._export_stage_lock = threading.Lock()
    rendezvous._active_export_stage = [None]

    monkeypatch.setattr(host_ranks, "_PREPARE_REPORT_TIMEOUT", 0.2)
    monkeypatch.setattr(host_ranks, "_watch_until_closed", lambda *a, **kw: None)
    monkeypatch.setattr(host_ranks, "_use_interface", lambda _addr: None)
    monkeypatch.setattr(host_ranks, "send_json", lambda _ctrl, _msg: None)
    monkeypatch.setattr(host_ranks, "send_assignment", lambda _ctrl, _msg: None)
    monkeypatch.setattr(checkpoint_source, "RootSource", _FakeRootSource)
    monkeypatch.setattr(checkpoint_source, "SourceServer", _FakeReader)
    monkeypatch.setattr(dist, "is_initialized", lambda: False)
    monkeypatch.setattr(dist, "TCPStore", lambda *a, **kw: SimpleNamespace(port=29500))
    monkeypatch.setattr(dist, "init_process_group", lambda *a, **kw: None)
    monkeypatch.setattr(os, "_exit", lambda code: (_ for _ in ()).throw(_ExitCalled(code)))

    try:
        started = time.monotonic()
        with pytest.raises(_ExitCalled) as exc_info:
            rendezvous.prepare(
                snapshot,
                SimpleNamespace(),
                lambda *_a, **_kw: _FakeModel(),
                checkpoint=SimpleNamespace(repository=str(snapshot), revision="rev"),
            )
        elapsed = time.monotonic() - started
        assert exc_info.value.code == 1
        assert elapsed < 3.0
        assert rendezvous.stopping.is_set()
        assert peer_ctrl.recv(1) == b""
    finally:
        for sock in (root_ctrl, peer_ctrl, root_exec, peer_exec):
            sock.close()


def test_cleanup_export_stage_sentinel_blocks_repopulation_during_rmtree(tmp_path, monkeypatch):
    """While rmtree deletes the tombstone, a regular-file sentinel blocks create_dir_all at stage_path."""
    import shutil
    import threading

    from ignition.preparation.host_ranks import _cleanup_export_stage

    stage_dir = tmp_path / ".flare-export-sentinel"
    blob_dir = stage_dir / "peer-cache" / "blobs"
    blob_dir.mkdir(parents=True)
    (blob_dir / "shard.bin").write_bytes(b"y" * 2048)

    real_rmtree = shutil.rmtree
    checked_sentinel = []
    closed = []

    def inspecting_rmtree(path, *args, **kwargs):
        target = Path(path)
        if ".aborted." in target.name:
            assert stage_dir.is_file(), "regular-file sentinel must occupy stage_path during rmtree"
            with pytest.raises((FileExistsError, NotADirectoryError)):
                (stage_dir / "peer-cache" / "repopulated").mkdir(parents=True)
            checked_sentinel.append(target.name)
        return real_rmtree(path, *args, **kwargs)

    class _FakeStage:
        path = str(stage_dir)

        def close(self):
            closed.append(True)

    monkeypatch.setattr(shutil, "rmtree", inspecting_rmtree)
    lock = threading.Lock()
    box = [_FakeStage()]
    _cleanup_export_stage(box, lock)

    assert len(checked_sentinel) == 1
    assert closed == [True]
    assert box == [None]
    assert not stage_dir.exists()
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("failure_point", ["export_model", "export_receive_ranks"])
def test_host_export_failure_aborts_peers_even_when_checkpoint_fabric_close_raises(
    tmp_path, monkeypatch, failure_point
):
    """Abort runs before fabric close, closes listener, clears fabric ref, and preserves the primary error."""
    import socket
    import sys
    import threading
    from types import SimpleNamespace

    from ignition.preparation import core_snapshot, host_ranks, runtime_core

    events = []
    stage_dir = tmp_path / ".flare-export-root-fabric-err"
    stage_dir.mkdir()

    class _FakeStage:
        def __init__(self, destination, staging, cache):
            self.path = str(stage_dir)

        def rank_path(self, rank):
            return str(stage_dir / f"rank-{rank}.json")

        def retain_sources(self, paths):
            pass

        def close(self):
            events.append("stage_close")

    class _FakeModel:
        memory_report = {"rank": 0}

        def close(self):
            events.append("model_close")

    root_ctrl, peer_ctrl = socket.socketpair()
    root_exec, peer_exec = socket.socketpair()
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    peer_ctrl.settimeout(2.0)

    rendezvous = object.__new__(host_ranks.HostRendezvous)
    rendezvous.world = 2
    rendezvous.stopping = threading.Event()
    rendezvous.listener = listener
    rendezvous.peers = {
        1: host_ranks._Peer(rank=1, topology={}, control=root_ctrl, executor=root_exec)
    }
    rendezvous.store = object()
    rendezvous._export_stage_lock = threading.Lock()
    rendezvous._active_export_stage = [None]

    real_abort = host_ranks.HostRendezvous.abort

    def tracking_abort():
        events.append("abort")
        real_abort(rendezvous)

    rendezvous.abort = tracking_abort
    rendezvous.finish = lambda: (_ for _ in ()).throw(
        AssertionError("finish() must not run after an aborted export")
    )

    def failing_receive(*_a, **_kw):
        raise RuntimeError("boom in export_receive_ranks")

    fake_heliopause = SimpleNamespace(
        NativeExportStage=_FakeStage,
        export_receive_ranks=failing_receive,
    )
    monkeypatch.setitem(sys.modules, "flare_heliopause", fake_heliopause)
    monkeypatch.setattr(host_ranks, "_release_exported_rank_resources", lambda *_a, **_kw: None)
    monkeypatch.setattr(host_ranks, "_export_channels", lambda _channels: [])

    if failure_point == "export_model":
        monkeypatch.setattr(
            runtime_core,
            "export_model",
            lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("boom in export_model")),
        )
    else:
        monkeypatch.setattr(
            runtime_core,
            "export_model",
            lambda *_a, **_kw: SimpleNamespace(memory_inventory={"rank": 0}),
        )

    def failing_fabric_close():
        events.append("fabric_close")
        raise RuntimeError("checkpoint fabric helper failed (1)")

    fabric = SimpleNamespace(
        streams=1,
        readers={(1, 0): SimpleNamespace(channel=object())},
        close=failing_fabric_close,
    )
    group = host_ranks.HostRankGroup(rendezvous, _FakeModel(), [{"rank": 1}], checkpoint_fabric=fabric)

    try:
        with pytest.raises(RuntimeError, match=f"boom in {failure_point}"):
            with core_snapshot.export_options(tmp_path / "cache"):
                with group:
                    group.export(
                        None, options={}, export_id="exp", images=None,
                        storage=SimpleNamespace(host_regions=[]), publisher=object(),
                        staging=tmp_path, form="directory",
                    )
        assert group._aborted is True
        assert group._closed is True
        assert group.checkpoint_fabric is None
        assert events.index("abort") < events.index("fabric_close")
        assert listener.fileno() == -1
        assert "stage_close" in events
        assert "model_close" in events

        command = host_ranks.receive_json(peer_ctrl)
        assert command["cmd"] == "export"
        assert peer_ctrl.recv(1) == b""
    finally:
        for sock in (root_ctrl, peer_ctrl, root_exec, peer_exec, listener):
            sock.close()


def test_serve_peer_watchdog_cleanup_survives_source_close_error(tmp_path, monkeypatch):
    """A failing RemoteSource.close() in serve_peer's watchdog must not skip stage cleanup."""
    import contextlib
    import sys
    from types import SimpleNamespace

    import torch.distributed as dist

    from ignition.preparation import checkpoint_source, core_snapshot, host_ranks, runtime_core

    peer_staging = tmp_path / "peer_staging"
    peer_staging.mkdir()
    stage_dir = peer_staging / ".flare-export-peer-err"
    captured_cleanup = []

    class _FakeStage:
        def __init__(self, destination, staging, cache):
            stage_dir.mkdir(parents=True, exist_ok=True)
            self.path = str(stage_dir)

        def rank_path(self, rank):
            return str(stage_dir / f"rank-{rank}.json")

        def close(self):
            pass

    source_close_calls = []

    class _FailingCloseSource:
        channel_stats = ()
        stats = {"payload_bytes": 0}
        streams = 1

        def __init__(self, *args, on_created=None, **kwargs):
            if on_created is not None:
                on_created(self)

        def activate(self):
            return contextlib.nullcontext(tmp_path / "snapshot")

        def finish(self, *, keep_transport=False):
            pass

        def report(self):
            return {"transport": "test", "payload_seconds": 0.0, "payload_gbps": 0.0}

        def close_transport(self):
            pass

        def close(self):
            source_close_calls.append(True)
            if len(source_close_calls) == 1:
                raise IndexError("pop from empty list")

    class _FakeModel:
        memory_report = {}

        def manifest(self):
            pass

        def close(self):
            pass

    def fake_export_model(*_args, **_kwargs):
        (stage_dir / "peer-cache").mkdir(parents=True, exist_ok=True)
        (stage_dir / "peer-cache" / "blob.bin").write_bytes(b"Q" * 512)
        captured_cleanup[0]()
        assert len(source_close_calls) == 1
        assert not stage_dir.exists()
        assert list(peer_staging.iterdir()) == []
        return SimpleNamespace(memory_inventory={"rank": 1})

    commands = iter([
        {"cmd": "checkpoint-source", "repository": "repo", "revision": "rev"},
        {
            "cmd": "export",
            "options": {},
            "settings": host_ranks._encode_export_options(
                core_snapshot.ExportOptions(cache=tmp_path / "cache")
            ),
        },
        {"cmd": "close"},
    ])
    control = SimpleNamespace(
        getsockname=lambda: ("127.0.0.1", 0),
        getpeername=lambda: ("127.0.0.1", 12345),
        close=lambda: None,
    )
    executor = SimpleNamespace(close=lambda: None)

    monkeypatch.setattr(
        host_ranks,
        "_watch_until_closed",
        lambda _s, _f, _r, *, cleanup=None: captured_cleanup.append(cleanup),
    )
    monkeypatch.setattr(host_ranks, "_use_interface", lambda _addr: None)
    monkeypatch.setattr(host_ranks, "receive_json", lambda _ctrl: next(commands))
    monkeypatch.setattr(host_ranks, "send_json", lambda _ctrl, _msg: None)
    monkeypatch.setattr(
        host_ranks,
        "receive_assignment",
        lambda _ctrl: {
            "store": ("127.0.0.1", 29500),
            "config": SimpleNamespace(),
            "prepare": lambda *_a, **_kw: _FakeModel(),
            "exporting": False,
        },
    )
    monkeypatch.setattr(host_ranks, "send_export_sources", lambda *_a, **_kw: None)
    monkeypatch.setattr(host_ranks, "_release_exported_rank_resources", lambda *_a, **_kw: None)
    monkeypatch.setattr(checkpoint_source, "token", lambda _path: b"t" * 32)
    monkeypatch.setattr(checkpoint_source, "RemoteSource", _FailingCloseSource)
    monkeypatch.setattr(dist, "TCPStore", lambda *a, **kw: object())
    monkeypatch.setattr(dist, "init_process_group", lambda *a, **kw: None)
    monkeypatch.setattr(dist, "destroy_process_group", lambda: None)
    monkeypatch.setitem(sys.modules, "flare_heliopause", SimpleNamespace(NativeExportStage=_FakeStage))
    monkeypatch.setattr(runtime_core, "export_model", fake_export_model)

    host_ranks.serve_peer(
        control, executor, 1, 2, hub_cache=tmp_path / "hub",
        export_staging=peer_staging, core_cache=tmp_path / "core_cache", identity="id",
    )
    assert len(source_close_calls) == 2
    assert list(peer_staging.iterdir()) == []


@pytest.mark.parametrize("ordering", ["main_first", "watchdog_first"])
def test_serve_peer_concurrent_teardown_and_watchdog_exit_completes_stage_removal(tmp_path, ordering):
    """Neither serve_peer's main thread nor its watchdog can os._exit(1) mid-deletion."""
    import os
    import socket
    import subprocess
    import sys
    import time

    peer_staging = tmp_path / "peer_staging"
    peer_staging.mkdir()
    trigger_file = tmp_path / "trigger.flag"
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    port = server.getsockname()[1]

    peer_script = f"""
import contextlib, os, shutil, socket, sys, tempfile, threading, time
from pathlib import Path
from types import SimpleNamespace
import torch.distributed as dist
from ignition.preparation import checkpoint_source, core_snapshot, host_ranks, runtime_core

ordering = {ordering!r}
tmp_root = Path({str(tmp_path)!r})
peer_staging = Path({str(peer_staging)!r})
trigger_file = Path({str(trigger_file)!r})
watchdog_entered_rmtree = threading.Event()
real_rmtree = shutil.rmtree

def slow_rmtree(path, *args, **kwargs):
    target = Path(path)
    if ordering == "watchdog_first" and ".aborted." in target.name:
        watchdog_entered_rmtree.set()
        time.sleep(0.35)
    return real_rmtree(path, *args, **kwargs)

shutil.rmtree = slow_rmtree

class FakeStage:
    def __init__(self, destination, staging, cache):
        self.dir = Path(tempfile.mkdtemp(prefix=".flare-export-", dir=peer_staging))
        blob = self.dir / "peer-cache" / "blobs" / "shard.bin"
        blob.parent.mkdir(parents=True, exist_ok=True)
        blob.write_bytes(b"B" * (1 << 16))
        self.path = str(self.dir)

    def rank_path(self, rank):
        return str(self.dir / f"rank-{{rank}}.json")

    def close(self):
        if ordering == "main_first":
            trigger_file.write_text("main_in_stage_close")
            time.sleep(0.35)
        real_rmtree(self.dir, ignore_errors=True)

class FakeSource:
    channel_stats = ()
    stats = {{"payload_bytes": 0}}
    streams = 1
    def __init__(self, *a, **kw): pass
    def activate(self): return contextlib.nullcontext(tmp_root / "snapshot")
    def finish(self, *, keep_transport=False): pass
    def report(self): return {{"transport": "test", "payload_seconds": 0.0, "payload_gbps": 0.0}}
    def close_transport(self): pass
    def close(self): pass

class FakeModel:
    memory_report = {{}}
    def manifest(self): pass
    def close(self): pass

def fake_export_model(*_a, **_kw):
    if ordering == "main_first":
        raise RuntimeError("simulated export failure before peer disconnect")
    trigger_file.write_text("ready_for_disconnect")
    assert watchdog_entered_rmtree.wait(timeout=10.0), "watchdog did not start rmtree"
    raise RuntimeError("simulated control EOF while watchdog is deleting tombstone")

commands = iter([
    {{"cmd": "checkpoint-source", "repository": "repo", "revision": "rev"}},
    {{
        "cmd": "export",
        "options": {{}},
        "settings": host_ranks._encode_export_options(
            core_snapshot.ExportOptions(cache=tmp_root / "cache")
        ),
    }},
])
control = socket.create_connection(("127.0.0.1", {port}), timeout=10.0)
executor = SimpleNamespace(close=lambda: None)

host_ranks._use_interface = lambda _addr: None
host_ranks.receive_json = lambda _ctrl: next(commands)
host_ranks.send_json = lambda _ctrl, _msg: None
host_ranks.receive_assignment = lambda _ctrl: {{
    "store": ("127.0.0.1", 29500),
    "config": SimpleNamespace(),
    "prepare": lambda *_a, **_kw: FakeModel(),
    "exporting": False,
}}
host_ranks.send_export_sources = lambda *_a, **_kw: None
host_ranks._release_exported_rank_resources = lambda *_a, **_kw: None
checkpoint_source.token = lambda _path: b"t" * 32
checkpoint_source.RemoteSource = FakeSource
dist.TCPStore = lambda *a, **kw: object()
dist.init_process_group = lambda *a, **kw: None
dist.destroy_process_group = lambda: None
sys.modules["flare_heliopause"] = SimpleNamespace(NativeExportStage=FakeStage)
runtime_core.export_model = fake_export_model

host_ranks.serve_peer(
    control, executor, 1, 2, hub_cache=tmp_root / "hub",
    export_staging=peer_staging, core_cache=tmp_root / "core_cache", identity="id",
)
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{Path(__file__).resolve().parents[2]}:{env.get('PYTHONPATH', '')}".rstrip(":")
    proc = subprocess.Popen(
        [sys.executable, "-c", peer_script],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env,
    )
    conn = None
    try:
        server.settimeout(10.0)
        conn, _ = server.accept()
        deadline = time.monotonic() + 10.0
        while not trigger_file.exists():
            assert time.monotonic() < deadline, "peer did not reach race trigger point"
            assert proc.poll() is None, f"peer exited early: {proc.communicate()}"
            time.sleep(0.01)

        # Close control socket to wake _watch_until_closed while the peer is mid-teardown / exporting.
        conn.shutdown(socket.SHUT_RDWR)
        conn.close()
        conn = None

        stdout, stderr = proc.communicate(timeout=10.0)
        assert proc.returncode == 1, f"expected exit 1, got {proc.returncode}; out={stdout!r}; err={stderr!r}"
        assert list(peer_staging.iterdir()) == [], f"leftover staging entries: {list(peer_staging.iterdir())}"
    finally:
        if conn is not None:
            conn.close()
        server.close()
        if proc.poll() is None:
            proc.kill()
            proc.communicate(timeout=5)
