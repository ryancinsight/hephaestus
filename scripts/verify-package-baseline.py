#!/usr/bin/env python3
"""Check isolated Rust 1.95 workspace and published-provider consumers."""

import argparse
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


def consumer(cargo, env, root, backend, version, device_type, defaults, host_path):
    mode = "default" if defaults else "minimal"
    path = root / f"{version}-{backend}-{mode}"
    (path / "src").mkdir(parents=True)
    features = str(defaults).lower()
    if host_path is None:
        host_version = "0.30.0"
        host = f'"={host_version}"'
    else:
        host_version = "0.31.0"
        host = f'{{ version = "={host_version}", path = "../{host_path.name}" }}'
    manifest = f"""[package]
name = "hephaestus-baseline-consumer"
version = "0.0.0"
edition = "2024"
rust-version = "1.95"
publish = false

[dependencies]
hephaestus-host = {host}
hephaestus-core = "={version}"
hephaestus-{backend} = {{ version = "={version}", default-features = {features} }}

[workspace]
"""
    (path / "Cargo.toml").write_text(manifest)
    (path / "src" / "main.rs").write_text(f"""use hephaestus_core::ComputeDevice;

fn prove_shared_contract<D: ComputeDevice>() {{}}

fn main() -> hephaestus_core::Result<()> {{
    prove_shared_contract::<hephaestus_{backend}::{device_type}>();
    let host = hephaestus_host::HostDevice::new();
    let expected = [1_u32, 3, 7, 15];
    let allocation = host.upload(&expected)?;
    assert_eq!(host.download_owned(&allocation)?, expected);
    Ok(())
}}
""")
    print(f"consumer Host {host_version} and registry {backend} {version}, {mode}", flush=True)
    run(cargo, path, env, "generate-lockfile")
    records = tomllib.loads((path / "Cargo.lock").read_text())["package"]
    selected = [p for p in records if p["name"].startswith("hephaestus-")
                and p["name"] != "hephaestus-baseline-consumer"]
    versions = {"hephaestus-host": host_version, "hephaestus-core": version,
                f"hephaestus-{backend}": version}
    if backend == "metal":
        versions["hephaestus-wgpu"] = version
    registry = [p for p in selected if host_path is None or p["name"] != "hephaestus-host"]
    if (len(selected) != len(versions)
            or {p["name"]: p["version"] for p in selected} != versions
            or any(p.get("source") != CRATES_IO or not p.get("checksum") for p in registry)):
        raise RuntimeError(f"{backend}/{mode}: wrong published provider graph: {selected}")
    run(cargo, path, env, "run", "--locked")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--scope", choices=("all", "workspace", "registry"), default="all")
    parser.add_argument(
        "--host-archive", type=Path,
        help="also test the staged hephaestus-host-0.31.0.crate with published 0.32 providers",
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
        if args.scope != "registry":
            workspace(cargo, env)
        if args.scope != "workspace":
            cohorts = [("0.30.0", None)]
            if args.host_archive:
                with tarfile.open(args.host_archive) as archive:
                    archive.extractall(root, filter="data")
                host_path = root / "hephaestus-host-0.31.0"
                if not (host_path / "Cargo.toml").is_file():
                    raise ValueError("expected a normalized hephaestus-host-0.31.0 archive")
                cohorts.append(("0.32.0", host_path))
            for version, host_path in cohorts:
                for backend, device_type in PROVIDERS.items():
                    for defaults in (False, True):
                        consumer(cargo, env, root, backend, version, device_type, defaults, host_path)


if __name__ == "__main__":
    main()
