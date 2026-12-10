#!/usr/bin/env python3
"""Check isolated Rust 1.95 workspace and published-provider consumers."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tarfile
import tempfile
import tomllib

ROOT = Path(__file__).resolve().parents[1]
PROVIDERS = {
    "wgpu": "WgpuDevice",
    "cuda": "CudaDevice",
    "rocm": "RocmDevice",
    "metal": "MetalDevice",
}
CRATES_IO = "registry+https://github.com/rust-lang/crates.io-index"
OLD_HOST = "0.30.0"
NEW_HOST = "0.31.0"
OLD_CORE = "0.30.0"
NEW_CORE = "0.32.0"


def run(cargo, cwd, env, *arguments):
    subprocess.run([*cargo, *arguments], cwd=cwd, env=env, check=True)


def workspace(cargo, env):
    members = tomllib.loads((ROOT / "Cargo.toml").read_text())["workspace"]["members"]
    for path in members:
        manifest = tomllib.loads((ROOT / path / "Cargo.toml").read_text())
        package = manifest["package"]["name"]
        for flags in [(), ("--no-default-features",)]:
            print(f"workspace {package} {' '.join(flags) or 'default features'}", flush=True)
            run(cargo, ROOT, env, "check", "--lib", "--locked", "-p", package, *flags)


def write_manifest(path, backend, version, defaults, host_version, host_path=None):
    features = str(defaults).lower()
    if host_path is None:
        host = f'"={host_version}"'
    else:
        host = f'{{ version = "={host_version}", path = "../{host_path.name}" }}'
    manifest = f"""[package]
name = "hephaestus-baseline-consumer"
version = "0.0.0"
edition = "2024"
rust-version = "1.95"
publish = false

[dependencies]
# The published Core 0.30/0.32 and Leto 0.52 cohort was qualified with
# Eunomia 0.12.1. Eunomia 0.12.2 changed its derive and scalar contracts.
eunomia = {{ version = "=0.12.1", default-features = false }}
hephaestus-host = {host}
hephaestus-core = "={version}"
hephaestus-{backend} = {{ version = "={version}", default-features = {features} }}

[workspace]
"""
    (path / "Cargo.toml").write_text(manifest)


def write_probe(path, backend):
    (path / "src").mkdir(parents=True)
    device_type = PROVIDERS[backend]
    (path / "src" / "main.rs").write_text(f"""use hephaestus_core::ComputeDevice;

fn prove_shared_contract<D: ComputeDevice>() {{}}

fn transfer<D: ComputeDevice>(device: &D) -> hephaestus_core::Result<()> {{
    let expected = [1_u32, 3, 7, 15];
    let source = device.upload(&expected)?;
    let destination = device.alloc_zeroed::<u32>(expected.len())?;
    device.copy_buffer(&source, &destination)?;
    assert_eq!(device.download_owned(&destination)?, expected);
    Ok(())
}}

fn main() -> hephaestus_core::Result<()> {{
    prove_shared_contract::<hephaestus_{backend}::{device_type}>();
    transfer(&hephaestus_host::HostDevice::new())
}}
""")


def provider_records(path):
    records = tomllib.loads((path / "Cargo.lock").read_text())["package"]
    return [p for p in records if p["name"].startswith("hephaestus-")
            and p["name"] != "hephaestus-baseline-consumer"]


def verify_cohort(path, backend, version, host_version, host_path=None):
    selected = provider_records(path)
    versions = {"hephaestus-host": host_version, "hephaestus-core": version,
                f"hephaestus-{backend}": version}
    if backend == "metal":
        versions["hephaestus-wgpu"] = version
    actual = {p["name"]: p["version"] for p in selected}
    if len(selected) != len(versions) or actual != versions:
        raise RuntimeError(f"{path.name}: wrong provider versions: {selected}")
    for record in selected:
        if host_path is not None and record["name"] == "hephaestus-host":
            if record.get("source") is not None:
                raise RuntimeError(f"{path.name}: expected Host from the staged archive")
        elif record.get("source") != CRATES_IO or not record.get("checksum"):
            raise RuntimeError(f"{path.name}: missing crates.io identity or checksum: {record}")
    return selected


def consumer(cargo, env, root, backend, version, defaults, host_version, host_path=None):
    mode = "default" if defaults else "minimal"
    path = root / f"{version}-{backend}-{mode}"
    write_probe(path, backend)
    write_manifest(path, backend, version, defaults, host_version, host_path)
    host_source = "staged" if host_path else "registry"
    print(f"consumer {host_source} Host {host_version} and registry {backend} {version}, {mode}",
          flush=True)
    run(cargo, path, env, "generate-lockfile")
    verify_cohort(path, backend, version, host_version, host_path)
    run(cargo, path, env, "run", "--locked")


def expect_mixed_core_type_error(cargo, path, env):
    cores = [p for p in provider_records(path) if p["name"] == "hephaestus-core"]
    if (sorted(p["version"] for p in cores) != [OLD_CORE, NEW_CORE]
            or any(p.get("source") != CRATES_IO or not p.get("checksum") for p in cores)):
        raise RuntimeError(f"{path.name}: expected the mixed Core graph, got {cores}")
    result = subprocess.run(
        [*cargo, "check", "--locked", "--message-format=json"],
        cwd=path, env=env, capture_output=True, text=True, check=False,
    )
    diagnostics = [json.loads(line) for line in result.stdout.splitlines()]
    errors = [record["message"] for record in diagnostics
              if record["reason"] == "compiler-message"
              and record["message"]["level"] == "error"
              and record["message"]["code"] is not None]
    if result.returncode == 0 or len(errors) != 1 or not (
        errors[0]["code"]["code"] == "E0277"
        and "HostDevice" in errors[0]["message"]
        and "ComputeDevice" in errors[0]["message"]
    ):
        detail = "".join(message.get("rendered") or "" for message in errors)
        raise RuntimeError(f"{path.name}: expected HostDevice trait identity error\n"
                           f"{result.stderr}{detail}")
    print(f"{path.name}: two Core versions and expected E0277: {errors[0]['message']}", flush=True)


def rehearse_upgrade(cargo, env, root, defaults, host_path):
    backend = "wgpu"
    path = root / ("upgrade-default" if defaults else "upgrade-minimal")
    write_probe(path, backend)
    write_manifest(path, backend, OLD_CORE, defaults, OLD_HOST)
    run(cargo, path, env, "generate-lockfile")
    verify_cohort(path, backend, OLD_CORE, OLD_HOST)
    run(cargo, path, env, "run", "--locked")

    # Keep the consumer and its lockfile throughout both targeted updates.
    write_manifest(path, backend, NEW_CORE, defaults, OLD_HOST)
    run(cargo, path, env, "update", "-p", "hephaestus-wgpu", "--precise", NEW_CORE)
    expect_mixed_core_type_error(cargo, path, env)

    write_manifest(path, backend, NEW_CORE, defaults, NEW_HOST, host_path)
    run(cargo, path, env, "update", "-p", "hephaestus-host", "--precise", NEW_HOST)
    recovered = verify_cohort(path, backend, NEW_CORE, NEW_HOST, host_path)
    run(cargo, path, env, "run", "--locked")
    print(f"{path.name}: recovered one Core identity and reran the same transfer", flush=True)
    for record in recovered:
        print(f"  {record['name']} {record['version']} "
              f"{record.get('checksum', 'staged archive')}", flush=True)


def staged_host(archive_path, scratch):
    with tarfile.open(archive_path) as archive:
        archive.extractall(scratch, filter="data")
    host_path = scratch / f"hephaestus-host-{NEW_HOST}"
    if not (host_path / "Cargo.toml").is_file():
        raise ValueError(f"expected a normalized hephaestus-host-{NEW_HOST} archive")
    with archive_path.open("rb") as archive:
        digest = hashlib.file_digest(archive, "sha256").hexdigest()
    print(f"staged Host archive SHA-256 {digest}", flush=True)
    return host_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument(
        "--scope", choices=("all", "workspace", "registry", "recovery"), default="all",
        help="recovery rehearses the WGPU upgrade using released Host unless an archive is supplied",
    )
    parser.add_argument(
        "--host-archive", type=Path,
        help="use a staged hephaestus-host-0.31.0.crate in place of the released archive",
    )
    args = parser.parse_args()
    cargo = ["cargo", "+1.95.0"]
    if args.offline:
        cargo.append("--offline")
    with tempfile.TemporaryDirectory(prefix="hephaestus-package-baseline-") as directory:
        root = Path(directory)
        env = dict(os.environ)
        env.setdefault("CARGO_TARGET_DIR", str(root / "target"))
        env["CARGO_TARGET_DIR"] = str(Path(env["CARGO_TARGET_DIR"]).resolve())
        if args.scope in ("all", "workspace"):
            workspace(cargo, env)
        host_path = (staged_host(args.host_archive, root)
                     if args.host_archive and args.scope != "workspace" else None)
        if args.scope in ("all", "registry"):
            for version, host_version, archive in (
                (OLD_CORE, OLD_HOST, None),
                (NEW_CORE, NEW_HOST, host_path),
            ):
                for backend in PROVIDERS:
                    for defaults in (False, True):
                        consumer(cargo, env, root, backend, version, defaults, host_version, archive)
        if args.scope in ("all", "recovery"):
            for defaults in (False, True):
                rehearse_upgrade(cargo, env, root, defaults, host_path)


if __name__ == "__main__":
    main()
