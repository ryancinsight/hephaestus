"""Check the locked QR provider before the mandatory WGPU and Metal runs."""
import hashlib
import json
from pathlib import Path
import subprocess

REGISTRY = "registry+https://github.com/rust-lang/crates.io-index"
KERNEL = "2321acadce52c76dce06a5cd6e8696d047e795b4e1fbea98a391598142e48e4d"


def verify(metadata):
    def unique(name):
        (package,) = [p for p in metadata["packages"] if p["name"] == name]
        return package

    nodes = {node["id"]: node for node in metadata["resolve"]["nodes"]}
    providers = {}
    for name, version in [("leto", "0.58.0"), ("leto-ops", "0.63.2"), ("hermes-simd", "0.13.1")]:
        package = unique(name)
        if package["source"] != REGISTRY or package["version"] != version:
            raise RuntimeError(f"unexpected registry provider: {package['id']}")
        providers[name] = package
        print(package["id"], nodes[package["id"]]["features"])

    ops = providers["leto-ops"]
    for backend in ("hephaestus-wgpu", "hephaestus-metal"):
        deps = nodes[unique(backend)["id"]]["dependencies"]
        for name in ("leto", "leto-ops"):
            if providers[name]["id"] not in deps:
                raise RuntimeError(f"{backend} is missing {name}")
    node = nodes[ops["id"]]
    if not {"std", "mnemosyne-memory", "topology"}.issubset(node["features"]):
        raise RuntimeError("missing Leto Ops features")
    for name in ("leto", "hermes-simd"):
        if providers[name]["id"] not in node["dependencies"]:
            raise RuntimeError(f"Leto Ops is missing {name}")

    root = Path(ops["manifest_path"]).parent
    source = root / "src/application/linalg/qr/decomposition.rs"
    if hashlib.sha256(source.read_bytes()).hexdigest() != KERNEL:
        raise RuntimeError("locked registry source differs from qualified Q kernel")
    print("verified QR source", KERNEL)


if __name__ == "__main__":
    verify(json.loads(subprocess.check_output([
        "cargo", "+1.95.0", "metadata", "--locked", "--format-version", "1",
    ])))
