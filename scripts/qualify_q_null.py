"""Observe same-source timing variation; never replace failed A/B qualification."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

from qualify_q_tile import (BASELINE, LOCK, PORTABLE, QR, logs, require_backend_environment,
                            role, save, OLD_SHA, TILE_SHA)
from q_tile_qualification import evidence as e
from q_tile_qualification.null_control import SHAPES, observations
from q_tile_qualification.process import digest, fresh, git, load_provider, source

BASE = "7b4be42b73af9edfb6a60bcd855d3286ca3babf5"
BASE_TREE = "92ca043ca077734868b02f2847b1c946edc4fa40"
FAILED_AB = {
    "run": "53098531254", "attempt": 1, "head": BASE, "tree": BASE_TREE,
    "owner": BASELINE, "production": PORTABLE, "lock_sha256": LOCK,
    "artifacts": {
        "metal": {"id": 18387514466, "sha256": "1cb335a917cf0ecfcfce62fcc9004683e93cca6071a15a735c262612e7749da2"},
        "vulkan": {"id": 18387840291, "sha256": "cb0a2c1d6af47960aa6d7b7286db8bd32eb881da12a5901ea26de89c6b49d330"},
    },
    "metal_failures": [
        {"profile": "test", "shape": "256x9", "criterion": "wait", "ratio": 1.086305},
        {"profile": "release", "shape": "70x35", "criterion": "total", "ratio": 1.052246},
        {"profile": "release", "shape": "255x9", "criterion": "total", "ratio": 1.079115},
    ],
}
MODIFIED = {str(QR / "tests/q_tile.rs"), "scripts/q_tile_qualification/evidence.py"}
ADDED = {
    str(QR / "tests/q_tile/null_control.rs"),
    ".github/workflows/qr-null-control.yml",
    "scripts/qualify_q_null.py",
    "scripts/q_tile_qualification/null_control.py",
    "scripts/q_tile_qualification/test_null_control.py",
    "docs/verification/wgpu-q-null-control.md",
}
# Exact reviewed critical additions and changed test-only source. This
# orchestrator's own source is bound by the externally reviewed commit;
# a self-hash cannot establish independent authority.
CRITICAL = {
    "crates/hephaestus-wgpu/src/application/decomposition/qr/tests/q_tile.rs": "69d242adb32f546ea9988f640ed63dbe5f84a543d0aeedec940334f7ece1f565",
    "crates/hephaestus-wgpu/src/application/decomposition/qr/tests/q_tile/null_control.rs": "ea3e8c9f2e160b20fc7b102b26358c19e57f707b2781506a3529489e22e50d71",
    "scripts/q_tile_qualification/evidence.py": "58ef62ab9e0acf4da2be2cfc3147d0d284388c7804fcb5bb9d734a7f28dc1769",
    "scripts/q_tile_qualification/null_control.py": "13f4cdd16097e7ff31dc4ec5dc9d3ca60f2854317385ef3a088e2d944b8fc339",
    ".github/workflows/qr-null-control.yml": "44dcaa29de31bc9996759874976fd07e762bf2163fcb81cbec30ff21a941c214",
}


def verify_scope(root: Path, revision: str) -> None:
    if git(root, "rev-parse", f"{BASE}^{{tree}}").decode().strip() != BASE_TREE:
        raise ValueError("wrong immutable failed diagnostic base")
    if git(root, "rev-parse", f"{revision}^@").decode().split() != [BASE]:
        raise ValueError("wrong single diagnostic parent")
    raw = git(root, "diff", "--name-status", "--no-renames", "-z", BASE, revision)
    entries = raw.decode("utf-8").rstrip("\0").split("\0")
    expected = {("M", path) for path in MODIFIED} | {("A", path) for path in ADDED}
    if len(entries) != 2 * len(expected) or set(zip(entries[::2], entries[1::2])) != expected:
        raise ValueError("unexpected null control scope")
    for path in MODIFIED | ADDED:
        mode = git(root, "ls-tree", revision, "--", path).split(b" ", 1)[0]
        if mode != b"100644":
            raise ValueError(f"non-regular diagnostic source: {path}")
    for path, sha in CRITICAL.items():
        if digest(root / path) != sha:
            raise ValueError(f"wrong reviewed null source: {path}")
    if digest(root / QR / "q_accumulate_single.wgsl") != OLD_SHA:
        raise ValueError("historical and selected single-column asset differs")
    import hashlib
    tiled = (root / QR / "accumulate.rs").read_bytes().split(b'r#"')[1].split(b'"#')[0]
    if hashlib.sha256(tiled).hexdigest() != TILE_SHA:
        raise ValueError("tiled production asset changed")


def control(runner, release: bool) -> dict:
    flags = ["--release"] if release else []
    artifact = runner.cargo("build-libtest", ["test", "-p", "hephaestus-wgpu", "--locked",
        "--lib", "--no-run", "--message-format=json", "--target", runner.host, *flags], timeout=1200)
    binary = e.libtest_binary(artifact, release, runner.package_id, runner.lib_source)
    profile = "release" if release else "debug"
    identity = runner.artifact(binary, profile, "hephaestus_wgpu")
    factors = fresh(runner.artifact_dir / "factors")
    runner.command("null-controls", [str(binary), e.TEST_PREFIX + "q_tile_same_adapter_null_controls",
                   "--exact", "--ignored", "--nocapture"], timeout=600,
                   extra_env={"HEPHAESTUS_Q_TILE_FACTOR_ARTIFACT_DIR": str(factors)})
    if runner.artifact(binary, profile, "hephaestus_wgpu") != identity:
        raise ValueError("exact null control executable changed")
    stdout, stderr = logs(runner, "null-controls")
    e.exact_libtest(stdout, "null_controls")
    adapters = [e.parse_adapter(line.removeprefix("qr-tile adapter="),
                runner.env["WGPU_BACKEND"].capitalize()) for line in e.strict_lines(stderr)
                if line.startswith("qr-tile adapter=")]
    if len(adapters) != len(SHAPES) or any(adapter != adapters[0] for adapter in adapters):
        raise ValueError("null shapes did not each use one identical actual adapter identity")
    return {"binary": identity, "profile": "release" if release else "test",
            "adapter": adapters[0], "factors": e.factor_receipts_for_shapes(factors, stderr, {(m, n) for m, n, _ in SHAPES}),
            "raw_sha256": {name: digest(runner.artifact_dir / name) for name in
                            ("null-controls.stdout", "null-controls.stderr", "null-controls.command.json",
                             "null-controls.outcome.json")},
            "control": observations(stderr)}


def main() -> int:
    parser = argparse.ArgumentParser()
    for key in ("candidate", "atlas", "artifact-root", "build-parent"):
        parser.add_argument(f"--{key}", required=True, type=Path)
    parser.add_argument("--candidate-sha", required=True)
    parser.add_argument("--lane", required=True, choices=("vulkan", "metal"))
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 11):
        raise ValueError("pinned Python 3.11 required")
    require_backend_environment(args.lane, os.environ)
    artifact = fresh(args.artifact_root)
    build = fresh(args.build_parent)
    provider, strict = load_provider(args.atlas)
    identity = source(args.candidate, args.candidate_sha, strict)
    if identity["lock_sha256"] != LOCK:
        raise ValueError("null control provider lock drifted")
    verify_scope(args.candidate, args.candidate_sha)
    if os.environ.get("GITHUB_REPOSITORY") != "ryancinsight/hephaestus" or os.environ.get("GITHUB_EVENT_NAME") != "pull_request":
        raise ValueError("wrong diagnostic event identity")
    run_identity = {
        "exact_source": identity, "lane": args.lane,
        "failed_ab": FAILED_AB,
        "repository": os.environ["GITHUB_REPOSITORY"], "event": os.environ["GITHUB_EVENT_NAME"],
        "source_inventory": {path: digest(args.candidate / path) for path in sorted(MODIFIED | ADDED)},
        "run": os.environ["GITHUB_RUN_ID"], "attempt": os.environ["GITHUB_RUN_ATTEMPT"],
        "job": os.environ["GITHUB_JOB"], "workflow_sha": os.environ["GITHUB_WORKFLOW_SHA"],
        "release_eligible": False, "independent_ab_qualification": False,
    }
    save(artifact / "run.json", run_identity)
    run_sha256 = digest(artifact / "run.json")
    failures, profiles = [], []
    for release in (False, True):
        label = "null-release" if release else "null-test"
        try:
            runner = role(provider, args.candidate, artifact, build, label, identity, strict)
            result = control(runner, release)
            result["run_sha256"] = run_sha256
            save(runner.artifact_dir / "observation.json", result)
            profiles.append(result)
        except Exception as error:
            failures.append(f"{label}: {error}")
        finally:
            try:
                if source(args.candidate, args.candidate_sha, strict) != identity:
                    raise ValueError("null control source drifted")
            except Exception as error:
                failures.append(f"{label} final source: {error}")
    if len(profiles) != 2:
        failures.append("null test/release observations incomplete")
    elif profiles[0]["adapter"] != profiles[1]["adapter"] or (
        profiles[0]["binary"]["device"], profiles[0]["binary"]["inode"]) == (
        profiles[1]["binary"]["device"], profiles[1]["binary"]["inode"]):
        failures.append("wrong cross-profile adapter or reused executable")
    save(artifact / "result.json", {"failures": failures, "profiles": profiles,
        "diagnostic_only": True, "release_eligible": False, "independent_ab_qualification": False,
        "run_sha256": run_sha256, "failed_ab": FAILED_AB})
    for failure in failures:
        print(failure, file=sys.stderr)
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
