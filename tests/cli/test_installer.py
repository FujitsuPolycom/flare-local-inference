# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""End-to-end tests for packaging/install.sh against a local HTTP release server."""

from __future__ import annotations

import hashlib
import http.server
import io
import json
import pathlib
import platform
import socketserver
import stat
import subprocess
import tarfile
import threading

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
INSTALL_SH = ROOT / "packaging/install.sh"


def _host_asset_name() -> str:
    machine = platform.machine().lower()
    if machine in ("x86_64", "amd64"):
        return "flare-linux-amd64.tgz"
    if machine in ("aarch64", "arm64"):
        return "flare-linux-arm64.tgz"
    pytest.skip(f"unsupported host architecture for Linux installer test: {machine}")


def _build_release_tgz(version: str) -> bytes:
    script = f"#!/bin/sh\nif [ \"${{1:-}}\" = \"--version\" ]; then\n  printf 'flare {version}\\n'\n  exit 0\nfi\nexit 1\n".encode()
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        entries = [
            ("flare/flare", script, 0o755),
            ("flare/LICENSE", b"Apache-2.0\n", 0o644),
            ("flare/NOTICE", b"NVIDIA\n", 0o644),
            ("flare/THIRD_PARTY_NOTICES.md", b"Notices\n", 0o644),
            ("flare/licenses/PyTorch.txt", b"BSD\n", 0o644),
            ("flare/third_party/rust/README.md", b"Rust\n", 0o644),
        ]
        for name, data, mode in entries:
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            info.mode = mode
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


class _ReleaseServer:
    def __init__(self, releases: dict[str, tuple[bytes, str | None]], latest_tag: str):
        self.releases = releases
        self.latest_tag = latest_tag
        self.asset_name = _host_asset_name()

        server_self = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass

            def do_HEAD(self):
                if self.path == "/releases/latest":
                    self.send_response(302)
                    self.send_header("Location", f"/releases/tag/{server_self.latest_tag}")
                    self.end_headers()
                elif self.path.startswith("/releases/tag/"):
                    self.send_response(200)
                    self.end_headers()
                else:
                    self.send_response(404)
                    self.end_headers()

            def do_GET(self):
                if self.path == "/releases/latest":
                    self.send_response(302)
                    self.send_header("Location", f"/releases/tag/{server_self.latest_tag}")
                    self.end_headers()
                    return
                if self.path.startswith("/releases/tag/"):
                    self.send_response(200)
                    self.end_headers()
                    return
                for tag, (archive_bytes, sums_override) in server_self.releases.items():
                    if self.path == f"/releases/download/{tag}/SHA256SUMS":
                        sums = (
                            sums_override
                            if sums_override is not None
                            else f"{hashlib.sha256(archive_bytes).hexdigest()}  {server_self.asset_name}\n"
                        ).encode()
                        self.send_response(200)
                        self.send_header("Content-Length", str(len(sums)))
                        self.end_headers()
                        self.wfile.write(sums)
                        return
                    if self.path == f"/releases/download/{tag}/{server_self.asset_name}":
                        self.send_response(200)
                        self.send_header("Content-Length", str(len(archive_bytes)))
                        self.end_headers()
                        self.wfile.write(archive_bytes)
                        return
                self.send_response(404)
                self.end_headers()

        self._httpd = socketserver.TCPServer(("127.0.0.1", 0), Handler)
        self.base_url = f"http://127.0.0.1:{self._httpd.server_address[1]}/releases"
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *_exc):
        self._httpd.shutdown()
        self._httpd.server_close()


@pytest.mark.skipif(platform.system() != "Linux", reason="install.sh targets Linux")
def test_install_sh_installs_upgrades_prunes_and_uninstalls(tmp_path: pathlib.Path):
    install_dir = tmp_path / "share/flare"
    bin_dir = tmp_path / "bin"
    releases = {
        "v0.7.10": (_build_release_tgz("0.7.10"), None),
        "v0.7.11": (_build_release_tgz("0.7.11"), None),
        "v0.8.0": (_build_release_tgz("0.8.0"), None),
    }

    with _ReleaseServer(releases, latest_tag="v0.8.0") as server:
        # Install pinned 0.7.10 first.
        subprocess.run(
            [
                "sh",
                str(INSTALL_SH),
                "--version",
                "0.7.10",
                "--install-dir",
                str(install_dir),
                "--bin-dir",
                str(bin_dir),
                "--release-base-url",
                server.base_url,
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        assert subprocess.check_output([str(bin_dir / "flare"), "--version"], text=True).strip() == "flare 0.7.10"
        meta = json.loads((install_dir / "install.json").read_text())
        assert meta["schema_version"] == 1
        assert meta["method"] == "installer"
        assert "repo" not in meta
        assert meta["auto_update"] is True
        assert meta["installed_version"] == "0.7.10"
        assert (install_dir / "current/LICENSE").is_file()
        assert (install_dir / "current/third_party/rust/README.md").is_file()
        assert stat.S_ISREG((install_dir / "current/flare").stat().st_mode)

        # Upgrade to pinned 0.7.11.
        subprocess.run(
            [
                "sh",
                str(INSTALL_SH),
                "--version",
                "v0.7.11",
                "--install-dir",
                str(install_dir),
                "--bin-dir",
                str(bin_dir),
                "--release-base-url",
                server.base_url,
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        assert subprocess.check_output([str(bin_dir / "flare"), "--version"], text=True).strip() == "flare 0.7.11"

        # Upgrade to latest (0.8.0) via 302 redirect with --no-auto-update; 0.7.10 should be pruned while 0.7.11 stays.
        subprocess.run(
            [
                "sh",
                str(INSTALL_SH),
                "--no-auto-update",
                "--install-dir",
                str(install_dir),
                "--bin-dir",
                str(bin_dir),
                "--release-base-url",
                server.base_url,
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        assert subprocess.check_output([str(bin_dir / "flare"), "--version"], text=True).strip() == "flare 0.8.0"
        meta = json.loads((install_dir / "install.json").read_text())
        assert meta["auto_update"] is False
        assert meta["installed_version"] == "0.8.0"
        assert (install_dir / "versions/0.8.0/flare").is_file()
        assert (install_dir / "versions/0.7.11/flare").is_file()
        assert not (install_dir / "versions/0.7.10").exists()

        # Uninstall cleans binary link and install root.
        subprocess.run(
            [
                "sh",
                str(INSTALL_SH),
                "--install-dir",
                str(install_dir),
                "--bin-dir",
                str(bin_dir),
                "--uninstall",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        assert not (bin_dir / "flare").exists()
        assert not install_dir.exists()


@pytest.mark.skipif(platform.system() != "Linux", reason="install.sh targets Linux")
def test_install_sh_fails_closed_on_checksum_mismatch(tmp_path: pathlib.Path):
    install_dir = tmp_path / "share/flare"
    bin_dir = tmp_path / "bin"
    asset_name = _host_asset_name()
    bad_sums = f"{'00' * 32}  {asset_name}\n"
    releases = {"v0.8.0": (_build_release_tgz("0.8.0"), bad_sums)}

    with _ReleaseServer(releases, latest_tag="v0.8.0") as server:
        result = subprocess.run(
            [
                "sh",
                str(INSTALL_SH),
                "--install-dir",
                str(install_dir),
                "--bin-dir",
                str(bin_dir),
                "--release-base-url",
                server.base_url,
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        assert result.returncode != 0
        assert "SHA-256 mismatch" in result.stderr
        assert not (bin_dir / "flare").exists()
        assert not (install_dir / "install.json").exists()


@pytest.mark.skipif(platform.system() != "Linux", reason="install.sh targets Linux")
def test_install_sh_canonicalizes_relative_dirs_and_guards_uninstall(tmp_path: pathlib.Path):
    releases = {"v0.8.0": (_build_release_tgz("0.8.0"), None)}
    unowned = tmp_path / "unowned"
    unowned.mkdir()
    sentinel = unowned / "keep.txt"
    sentinel.write_text("keep")

    # Refuse to recursively delete a directory without installer install.json.
    refused = subprocess.run(
        [
            "sh",
            str(INSTALL_SH),
            "--install-dir",
            str(unowned),
            "--uninstall",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert refused.returncode != 0
    assert "missing installer install.json" in refused.stderr
    assert sentinel.is_file()

    # Relative --install-dir and --bin-dir must produce absolute symlinks and metadata.
    with _ReleaseServer(releases, latest_tag="v0.8.0") as server:
        subprocess.run(
            [
                "sh",
                str(INSTALL_SH),
                "--install-dir",
                "./share/flare",
                "--bin-dir",
                "./bin",
                "--release-base-url",
                server.base_url,
            ],
            cwd=tmp_path,
            check=True,
            capture_output=True,
            text=True,
        )
        bin_link = tmp_path / "bin/flare"
        assert bin_link.is_symlink()
        assert bin_link.readlink().is_absolute()
        assert "/./" not in str(bin_link.readlink())
        assert subprocess.check_output([str(bin_link), "--version"], text=True).strip() == "flare 0.8.0"
        meta = json.loads((tmp_path / "share/flare/install.json").read_text())
        assert pathlib.Path(meta["install_root"]).is_absolute()
        assert pathlib.Path(meta["bin_link"]).is_absolute()
        assert "/./" not in meta["install_root"]
        assert "/./" not in meta["bin_link"]

        # Uninstall via relative paths must remove both the symlink and install root.
        subprocess.run(
            [
                "sh",
                str(INSTALL_SH),
                "--install-dir",
                "./share/flare",
                "--bin-dir",
                "./bin",
                "--uninstall",
            ],
            cwd=tmp_path,
            check=True,
            capture_output=True,
            text=True,
        )
        assert not bin_link.exists()
        assert not bin_link.is_symlink()
        assert not (tmp_path / "share/flare").exists()


@pytest.mark.skipif(platform.system() != "Linux", reason="install.sh targets Linux")
def test_install_sh_respects_update_lock(tmp_path: pathlib.Path):
    import fcntl
    import shutil

    if shutil.which("flock") is None:
        pytest.skip("flock command not available")

    install_dir = tmp_path / "share/flare"
    bin_dir = tmp_path / "bin"
    install_dir.mkdir(parents=True)
    (install_dir / "install.json").write_text(
        json.dumps({"schema_version": 1, "method": "installer", "installed_version": "0.8.0"})
    )
    lock_path = install_dir.parent / f".{install_dir.name}.flare-update.lock"
    with lock_path.open("w") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        result = subprocess.run(
            [
                "sh",
                str(INSTALL_SH),
                "--install-dir",
                str(install_dir),
                "--bin-dir",
                str(bin_dir),
                "--uninstall",
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        assert result.returncode != 0
        assert "in progress" in result.stderr
        assert (install_dir / "install.json").is_file()


@pytest.mark.skipif(platform.system() != "Linux", reason="install.sh targets Linux")
def test_install_sh_refuses_populated_destination_and_unmanaged_bin_link(tmp_path: pathlib.Path):
    releases = {"v0.8.0": (_build_release_tgz("0.8.0"), None)}
    populated = tmp_path / "shared-tools"
    populated.mkdir()
    sentinel = populated / "keep.txt"
    sentinel.write_text("keep")
    bin_dir = tmp_path / "bin"

    with _ReleaseServer(releases, latest_tag="v0.8.0") as server:
        refused_dir = subprocess.run(
            [
                "sh",
                str(INSTALL_SH),
                "--install-dir",
                str(populated),
                "--bin-dir",
                str(bin_dir),
                "--release-base-url",
                server.base_url,
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        assert refused_dir.returncode != 0
        assert "not empty" in refused_dir.stderr
        assert sentinel.is_file()
        assert not (populated / "install.json").exists()

        fresh_dir = tmp_path / "share/flare"
        bin_dir.mkdir(parents=True)
        existing_bin = bin_dir / "flare"
        existing_bin.write_text("#!/bin/sh\necho unmanaged\n")
        existing_bin.chmod(0o755)

        refused_bin = subprocess.run(
            [
                "sh",
                str(INSTALL_SH),
                "--install-dir",
                str(fresh_dir),
                "--bin-dir",
                str(bin_dir),
                "--release-base-url",
                server.base_url,
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        assert refused_bin.returncode != 0
        assert "not a symlink into" in refused_bin.stderr
        assert existing_bin.read_text() == "#!/bin/sh\necho unmanaged\n"
        assert not (fresh_dir / "install.json").exists()


@pytest.mark.skipif(platform.system() != "Linux", reason="install.sh targets Linux")
def test_install_sh_failed_first_install_does_not_lock_out_retry_and_clears_pending_commit(
    tmp_path: pathlib.Path,
):
    install_dir = tmp_path / "share/flare"
    bin_dir = tmp_path / "bin"
    releases = {
        "v0.7.9": (_build_release_tgz("0.0.0"), None),
        "v0.8.0": (_build_release_tgz("0.8.0"), None),
    }

    with _ReleaseServer(releases, latest_tag="v0.8.0") as server:
        # Probe failure on first install must not leave versions/ or lock out retries.
        failed = subprocess.run(
            [
                "sh",
                str(INSTALL_SH),
                "--version",
                "0.7.9",
                "--install-dir",
                str(install_dir),
                "--bin-dir",
                str(bin_dir),
                "--release-base-url",
                server.base_url,
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        assert failed.returncode != 0
        assert not install_dir.exists()

        # Subsequent valid install succeeds cleanly.
        subprocess.run(
            [
                "sh",
                str(INSTALL_SH),
                "--version",
                "0.8.0",
                "--install-dir",
                str(install_dir),
                "--bin-dir",
                str(bin_dir),
                "--release-base-url",
                server.base_url,
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        # Seed stale update-state.json and pending-commit.json, then reinstall.
        (install_dir / "update-state.json").write_text('{"pending_swap_notice":{"from":"0.7.9","to":"0.8.0"}}\n')
        (install_dir / "pending-commit.json").write_text(
            '{"from":"0.7.9","to":"0.8.0","background":true,"checked_unix":1}\n'
        )
        subprocess.run(
            [
                "sh",
                str(INSTALL_SH),
                "--version",
                "0.8.0",
                "--install-dir",
                str(install_dir),
                "--bin-dir",
                str(bin_dir),
                "--release-base-url",
                server.base_url,
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        assert not (install_dir / "update-state.json").exists()
        assert not (install_dir / "pending-commit.json").exists()


@pytest.mark.skipif(platform.system() != "Linux", reason="install.sh targets Linux")
def test_install_sh_requires_schema_version_1_for_ownership(tmp_path: pathlib.Path):
    bad_owner = tmp_path / "wrong-schema"
    bad_owner.mkdir()
    (bad_owner / "install.json").write_text(
        json.dumps({"schema_version": 2, "method": "installer"})
    )
    result = subprocess.run(
        [
            "sh",
            str(INSTALL_SH),
            "--install-dir",
            str(bad_owner),
            "--uninstall",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "missing installer install.json" in result.stderr
    assert (bad_owner / "install.json").is_file()
