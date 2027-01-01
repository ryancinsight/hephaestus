"""Use the immutable Atlas process-tree supervisor for dedicated qualification."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
from pathlib import Path
import subprocess
import sys
import types
from typing import Sequence

ATLAS_PIN = "8ca6434e3627879b75ddefe9ea76d02091716078"
RUST = "1.95.0"


def digest(path: Path) -> str:
    require_path(path, "file")
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def require_path(path: Path, kind: str) -> Path:
    if not path.is_absolute() or path.resolve(strict=True) != path:
        raise ValueError(f"noncanonical or linked path: {path}")
    if (kind == "dir" and not path.is_dir()) or (kind == "file" and not path.is_file()):
        raise ValueError(f"wrong path kind: {path}")
    if kind == "file" and path.stat().st_nlink != 1:
        raise ValueError(f"multiply linked file: {path}")
    return path


def fresh(path: Path) -> Path:
    require_path(path.parent, "dir")
    path.mkdir(mode=0o700)
    return require_path(path, "dir")


def strict_json(data: bytes):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("duplicate JSON key")
            result[key] = value
        return result

    def constant(value):
        raise ValueError(f"invalid JSON constant: {value}")

    def finite_float(value):
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("JSON float outside finite range")
        return number

    return json.loads(data, object_pairs_hook=pairs, parse_constant=constant,
                      parse_float=finite_float)


def git(root: Path, *args: str) -> bytes:
    env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull, GIT_NO_LAZY_FETCH="1")
    return subprocess.check_output(["git", "--no-replace-objects", "--no-optional-locks",
                                    "-c", "core.fsmonitor=false", "-C", str(root), *args],
                                   timeout=20, env=env)


def source(root: Path, revision: str, strict) -> dict:
    require_path(root, "dir")
    if (any(key.startswith("GIT_") and key not in {"GIT_PAGER", "GIT_TERMINAL_PROMPT"}
            for key in os.environ) or os.path.lexists(root / ".git/info/grafts")):
        raise ValueError("ambient Git selection or redirected history")
    # The shared provider checks all committed file bytes, index flags, hidden
    # and ignored inputs, independent Git paths, and no-follow reads.
    strict.strict_checkout(root, revision, required=("Cargo.toml", "Cargo.lock"))
    head = git(root, "rev-parse", "HEAD").decode().strip()
    if head != revision:
        raise ValueError(f"wrong source {root}: {head}")
    remote = git(root, "remote", "get-url", "origin").decode().strip().casefold()
    if remote not in {"https://github.com/ryancinsight/hephaestus",
                      "https://github.com/ryancinsight/hephaestus.git"}:
        raise ValueError("wrong qualification repository origin")
    lock = root / "Cargo.lock"
    if lock.read_bytes() != git(root, "show", "HEAD:Cargo.lock"):
        raise ValueError("locked source differs")
    return {"head": head, "tree": git(root, "rev-parse", "HEAD^{tree}").decode().strip(),
            "lock_sha256": digest(lock)}


def load_provider(root: Path):
    require_path(root, "dir")
    if git(root, "rev-parse", "HEAD").decode().strip() != ATLAS_PIN:
        raise ValueError("wrong Atlas process/checkout provider")
    paths = {
        "darwin_process": "scripts/darwin_process.py",
        "windows_process": "scripts/windows_process.py",
        "process_tree": "scripts/process_tree.py",
        "atlas_q_tile_strict_checkout": ".github/actions/crate-release-identity/strict_checkout.py",
    }
    payloads = {}
    for name, relative in paths.items():
        file = require_path(root / relative, "file")
        data = git(root, "show", f"{ATLAS_PIN}:{relative}")
        if file.read_bytes() != data or name in sys.modules:
            raise ValueError(f"Atlas provider bytes differ or stale import: {name}")
        payloads[name] = (file, data)
    # Compile the exact verified committed bytes directly; do not import the
    # working tree again or trust a preloaded module/bytecode cache. The
    # provider's fixed sibling imports resolve to these exact modules.
    modules = {}
    for name, (file, data) in payloads.items():
        module = types.ModuleType(name)
        module.__file__ = str(file)
        sys.modules[name] = module
        exec(compile(data, str(file), "exec"), module.__dict__)
        modules[name] = module
    return modules["process_tree"], modules["atlas_q_tile_strict_checkout"]


class Runner:
    def __init__(self, provider, source_dir: Path, artifact_dir: Path, build_dir: Path):
        self.provider, self.source_dir, self.artifact_dir = provider, source_dir, artifact_dir
        self.target = fresh(build_dir / "target")
        self.build = fresh(build_dir / "build")
        self.env = dict(os.environ)
        # The exact role owns both build paths. Never inherit a foreign
        # target/build directory or an alternate target/Cargo compiler.
        for key in ("CARGO_TARGET_DIR", "CARGO_BUILD_BUILD_DIR", "CARGO_BUILD_TARGET",
                    "RUSTC", "RUSTC_WRAPPER", "RUSTC_WORKSPACE_WRAPPER", "CARGO_ENCODED_RUSTFLAGS"):
            self.env.pop(key, None)
        flags = self.env.get("RUSTFLAGS", "")
        expected_flags = "-C link-arg=-fuse-ld=mold" if self.env["WGPU_BACKEND"] == "vulkan" else ""
        if flags != expected_flags:
            raise ValueError("unexpected native compiler flags")
        self.env.update(CARGO_TARGET_DIR=str(self.target), CARGO_BUILD_BUILD_DIR=str(self.build),
                        CARGO_TERM_COLOR="never", CARGO_INCREMENTAL="0",
                        CARGO_PROFILE_TEST_DEBUG="0")
        rustc = self.command("rustc", ["rustc", f"+{RUST}", "-Vv"], timeout=30).decode()
        cargo = self.command("cargo", ["cargo", f"+{RUST}", "-V"], timeout=30).decode()
        nextest = self.command("nextest-version", ["cargo", f"+{RUST}", "nextest", "--version"], timeout=30).decode()
        if not nextest.startswith("cargo-nextest 0.9.140"):
            raise ValueError("wrong actual nextest version")
        if not rustc.startswith(f"rustc {RUST} ") or not cargo.startswith(f"cargo {RUST} "):
            raise ValueError("wrong actual Rust toolchain")
        host = [line.removeprefix("host: ") for line in rustc.splitlines() if line.startswith("host: ")]
        if len(host) != 1 or not host[0]:
            raise ValueError("missing rustc native target")
        self.host = host[0]
        expected_host = {"vulkan": "x86_64-unknown-linux-gnu", "metal": "aarch64-apple-darwin"}
        if self.host != expected_host[self.env["WGPU_BACKEND"]]:
            raise ValueError("wrong hosted native Rust target")
        metadata = strict_json(self.cargo("metadata", ["metadata", "--no-deps", "--format-version", "1",
                                                     "--locked"], timeout=60))
        if Path(metadata["target_directory"]) != self.target:
            raise ValueError("foreign Cargo target root")
        if Path(metadata["build_directory"]) != self.build:
            raise ValueError("foreign Cargo build root")
        packages = [pkg for pkg in metadata["packages"] if pkg["name"] == "hephaestus-wgpu"
                    and pkg["id"] in metadata["workspace_members"]]
        if len(packages) != 1:
            raise ValueError("missing exact WGPU workspace package")
        package = packages[0]
        manifest = self.source_dir / "crates/hephaestus-wgpu/Cargo.toml"
        lib = self.source_dir / "crates/hephaestus-wgpu/src/lib.rs"
        if package["source"] is not None or Path(package["manifest_path"]) != manifest:
            raise ValueError("wrong workspace package source")
        targets = [target for target in package["targets"] if target["kind"] == ["lib"]]
        if len(targets) != 1 or Path(targets[0]["src_path"]) != lib:
            raise ValueError("wrong workspace lib target source")
        self.package_id, self.lib_source = package["id"], lib

    def command(self, label: str, argv: Sequence[str], *, timeout: int,
                extra_env: dict[str, str] | None = None) -> bytes:
        env = dict(self.env)
        env.update(extra_env or {})
        stdout = self.artifact_dir / f"{label}.stdout"
        stderr = self.artifact_dir / f"{label}.stderr"
        with (self.artifact_dir / f"{label}.command.json").open("x", encoding="utf-8") as file:
            json.dump({"argv": list(argv), "cwd": str(self.source_dir),
                       "target": str(self.target), "build": str(self.build),
                       "rustflags": env.get("RUSTFLAGS", ""), "timeout_seconds": timeout}, file)
        # No stale evidence or overwrite; capture full provider logs and keep
        # timeout diagnostics. Atlas owns supervised process-tree cleanup.
        failure = None
        try:
            result = self.provider.run(list(argv), cwd=self.source_dir, env=env, timeout=timeout,
                                       stdout_limit=64 * 1024 * 1024, stderr_limit=16 * 1024 * 1024)
            out, err, code = result.stdout, result.stderr, result.returncode
        except self.provider.ProcessTreeTimeout as error:
            out, err, code = error.stdout or b"", error.stderr or b"", 124
            failure = str(error)
        except self.provider.ProcessTreeOutputLimit as error:
            out, err, code = error.stdout or b"", error.stderr or b"", 125
            failure = str(error)
        for path, data in ((stdout, out), (stderr, err)):
            with path.open("xb") as file:
                file.write(data)
        with (self.artifact_dir / f"{label}.outcome.json").open("x", encoding="utf-8") as file:
            json.dump({"returncode": code, "supervisor_failure": failure}, file)
        print(f"{label}: exit={code} stdout_sha256={digest(stdout)} stderr_sha256={digest(stderr)}", flush=True)
        if code != 0:
            raise RuntimeError(f"{label} failed exit={code}; raw logs retained")
        return out

    def cargo(self, label: str, args: Sequence[str], *, timeout: int) -> bytes:
        return self.command(label, ["cargo", f"+{RUST}", *args], timeout=timeout)

    def artifact(self, path: Path, profile: str, binary: str) -> dict:
        return native_artifact(path, self.target, self.build, self.host, profile, binary)


def native_artifact_location(path: Path, target: Path, build: Path, host: str,
                             profile: str, binary: str) -> None:
    # Pinned Cargo 1.95's separate build-directory places test binaries
    # under build/<target>/<profile>/deps, not the final-artifact target
    # directory. Both are verified distinct owned roots; never accept an
    # arbitrary descendant or a different role, target, profile, or binary.
    if not (path.is_absolute() and target.is_absolute() and build.is_absolute()):
        raise ValueError("nonabsolute native role paths")
    if target == build or target.is_relative_to(build) or build.is_relative_to(target):
        raise ValueError("overlapping role build and target roots")
    if host not in {"x86_64-unknown-linux-gnu", "aarch64-apple-darwin"}:
        raise ValueError("unexpected native target")
    if profile not in {"debug", "release"} or binary not in {"contracts", "hephaestus_wgpu"}:
        raise ValueError("unexpected executable profile or identity")
    expected = build / host / profile / "deps"
    if path.parent != expected or not re.fullmatch(rf"{re.escape(binary)}-[0-9a-f]{{16}}", path.name):
        raise ValueError("executable outside exact private native role build/profile/deps identity")


def native_artifact(path: Path, target: Path, build: Path, host: str,
                    profile: str, binary: str) -> dict:
    native_artifact_location(path, target, build, host, profile, binary)
    require_path(target, "dir")
    require_path(build, "dir")
    require_path(path, "file")
    if not os.access(path, os.X_OK):
        raise ValueError("native role file is not executable")
    return {"path": str(path), "sha256": digest(path), "device": path.stat().st_dev,
            "inode": path.stat().st_ino}
