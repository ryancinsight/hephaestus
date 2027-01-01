"""Run an isolated, non-release qualification draft on actual hosted adapters."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

from q_tile_qualification import evidence as e
from q_tile_qualification.process import Runner, digest, fresh, git, load_provider, source

BASELINE = "f4f49c847de08d46895ac9887a332dce8be64c0c"
BASE_TREE = "c380fe8a03e770842faa578a379aea8b1c80fa7f"
PORTABLE = "269978ee24f0c9cb6f387ef2a7f1ca79b53aced2"
PORTABLE_TREE = "357dac36ad5c7dd5c9437931a121e10273220ee0"
LOCK = "e2e3ff16a8df399c45508baf178331ba40a08e0a97707061bdb419785b9f71a7"
QR = Path("crates/hephaestus-wgpu/src/application/decomposition/qr")
TILE_SHA = "927e8d29206d79e861564a3c2d6ded05776ceb7e76ddcb867d5fc4d223b2f622"
OLD_SHA = "5e716957710c28572fd0287e76e3cef3cf8bee9b06e5b978f817bb452f8e6893"


def save(path: Path, obj: dict) -> None:
    with path.open("x", encoding="utf-8") as file:
        json.dump(obj, file, indent=2, sort_keys=True)
        file.write("\n")


def logs(runner: Runner, label: str) -> tuple[bytes, bytes]:
    return ((runner.artifact_dir / f"{label}.stdout").read_bytes(),
            (runner.artifact_dir / f"{label}.stderr").read_bytes())


def role(provider, root: Path, artifact_root: Path, build_root: Path,
         name: str, expected: dict, strict) -> Runner:
    if source(root, expected["head"], strict) != expected:
        raise ValueError("role sources differ before workload")
    artifacts = fresh(artifact_root / name)
    build = fresh(build_root / name)
    save(artifacts / "source.json", expected)
    return Runner(provider, root, artifacts, build)


def shader_evidence(base: Path, candidate: Path) -> dict:
    import hashlib
    def shader(root):
        return (root / QR / "accumulate.rs").read_bytes().split(b'r#"')[1].split(b'"#')[0]
    old, new = shader(base), shader(candidate)
    old_sha, new_sha = (hashlib.sha256(x).hexdigest() for x in (old, new))
    fixture = candidate / QR / "q_accumulate_single.wgsl"
    if old_sha != OLD_SHA or new_sha != TILE_SHA or fixture.read_bytes() != old:
        raise ValueError("wrong historical or reviewed candidate shader bytes")
    return {"old_sha256": old_sha, "new_sha256": new_sha, "fixture_sha256": digest(fixture)}


# The only permitted diagnostic changes are the already-reviewed R9 tests,
# test-only allocation hooks, and diagnostic orchestration. Exact portable
# checkout is used for the untouched aggregate, not this overlay.
OVERLAY_MODIFIED = {
    str(QR / "tests.rs"): "400b78a3138fd532669c1aed2033b224e7f4b7b87f2d62b816d23d64d051e3ee",
    "crates/hephaestus-wgpu/src/infrastructure/device/allocation.rs":
        "58ac094581f50b6880de8e0ca074928b3fcf515c1707fda1f7bd55f2042a8714",
    "crates/hephaestus-wgpu/src/infrastructure/device/mod.rs":
        "b8d3b885b48b5ca16a389ca68881380fbc9e184269b81fc48d4b035faa4f2292",
}
OVERLAY_ADDED = {
    ".github/workflows/qr-portable-current-lock-diagnostic.yml",
    "scripts/qualify_q_tile.py",
    "scripts/q_tile_qualification/adapter.py",
    "scripts/q_tile_qualification/evidence.py",
    "scripts/q_tile_qualification/process.py",
    "scripts/q_tile_qualification/test_evidence.py",
    "scripts/q_tile_qualification/test_pair_mapping.py",
    "scripts/q_tile_qualification/test_provider.py",
    "scripts/q_tile_qualification/test_portable_overlay.py",
    str(QR / "tests/q_tile.rs"),
    str(QR / "tests/q_tile/factor_receipt.rs"),
    str(QR / "tests/q_tile/frozen_factor.rs"),
    str(QR / "tests/q_tile/paired.rs"),
    "crates/hephaestus-wgpu/src/infrastructure/device/qualification_allocations.rs",
    "docs/verification/wgpu-q-portable-current-lock.md",
}


# Critical added test/harness/measurement bytes must match the reviewed
# source, independently of the allowed names. The orchestrator itself cannot
# self-hash; strict checkout binds it to the externally reviewed exact commit.
OVERLAY_CRITICAL = {
    ".github/workflows/qr-portable-current-lock-diagnostic.yml":
        "f2c225ffcffbcbd293cc1ce280364ff8af2cb7fd83afaff8cd1699d7fd5156b9",
    "scripts/q_tile_qualification/adapter.py":
        "23fb774a74bcc448e84f44ec4cd3f808a054d8443f7c31d12279693abed3aefb",
    "scripts/q_tile_qualification/evidence.py":
        "924dfdecd3acea7ba7a071a3b5d9fbfb83ea91e86db6b712e13405aeb1dd303e",
    "scripts/q_tile_qualification/process.py":
        "127b85d3f57691498460bd41d7e05ae15c3ada5a4ab958678f23737f0cd7ccc2",
    "crates/hephaestus-wgpu/src/application/decomposition/qr/tests/q_tile.rs":
        "f0525b28f5493796807d5d5b485e5fada97006ef4138ba3226711d0562700a88",
    "crates/hephaestus-wgpu/src/application/decomposition/qr/tests/q_tile/factor_receipt.rs":
        "b6c59c4e41510badde77ea2988b488378268bf6994c5b9658cb8403fcb3966af",
    "crates/hephaestus-wgpu/src/application/decomposition/qr/tests/q_tile/frozen_factor.rs":
        "91c86ef9c1d27d0b4932fa97b9b2380d048308a66d3be4c11731dbceb10ced61",
    "crates/hephaestus-wgpu/src/infrastructure/device/qualification_allocations.rs":
        "b0b296b66192c2e104321be77df6523c693b7b27c6fcb0f69bd36467c0457fee",
    "crates/hephaestus-wgpu/src/application/decomposition/qr/tests/q_tile/paired.rs":
        "2a11b42ae24abf897a01ba152847bf4accb0911b34894fb523538c6bdd969632",
}


def verify_overlay(candidate: Path, revision: str, portable: Path) -> None:
    raw = git(candidate, "diff", "--name-status", "--no-renames", "-z", PORTABLE, revision)
    entries = raw.decode("utf-8").rstrip("\0").split("\0")
    expected = {("M", key) for key in OVERLAY_MODIFIED} | {("A", key) for key in OVERLAY_ADDED}
    if len(entries) != 2 * len(expected) or set(zip(entries[::2], entries[1::2])) != expected:
        raise ValueError("diagnostic overlay contains unexpected edits")
    for relative, expected_sha in (OVERLAY_MODIFIED | OVERLAY_CRITICAL).items():
        if digest(candidate / relative) != expected_sha:
            raise ValueError(f"wrong test-only overlay source: {relative}")
    for file in ("accumulate.rs", "panel.rs", "q_accumulate_single.wgsl"):
        if digest(candidate / QR / file) != digest(portable / QR / file):
            raise ValueError("timed shader path differs from exact portable source")


def aggregate(runner: Runner, mode: str, flags: list[str], count: int) -> dict:
    common = [*flags, "--locked", "--target", runner.host]
    # List the same pinned nextest binary inventory before and after the actual
    # default-profile gate; don't replace the gate by selecting a shorter case.
    listing = ["nextest", "list", *common, "--list-type", "binaries-only", "--message-format", "json"]
    path = e.nextest_binary(runner.cargo("nextest-list-before", listing, timeout=1200), runner.package_id, runner.target)
    original = runner.artifact(path, "debug", "contracts")
    runner.cargo("nextest-run", ["nextest", "run", *common], timeout=900)
    again = e.nextest_binary(runner.cargo("nextest-list-after", listing, timeout=120), runner.package_id, runner.target)
    if again != path or runner.artifact(again, "debug", "contracts") != original:
        raise ValueError("original contract binary changed during qualification")
    stdout, stderr = logs(runner, "nextest-run")
    result = e.aggregate(stdout, stderr, count, mode, runner.env["WGPU_BACKEND"].capitalize())
    result["binary"] = original
    save(runner.artifact_dir / "aggregate.json", result)
    return result


def explicit(runner: Runner, release: bool) -> dict:
    flags = ["--release"] if release else []
    artifact = runner.cargo("build-libtest", ["test", "-p", "hephaestus-wgpu",
        "--locked", "--lib", "--no-run", "--message-format=json", "--target", runner.host,
        *flags], timeout=1200)
    path = e.libtest_binary(artifact, release, runner.package_id, runner.lib_source)
    profile = "release" if release else "debug"
    identity = runner.artifact(path, profile, "hephaestus_wgpu")
    output = {"binary": identity, "profile": "release" if release else "test"}
    def check_binary():
        if runner.artifact(path, profile, "hephaestus_wgpu") != identity:
            raise ValueError("exact libtest executable changed")
    output.update(collect_cases(lambda name: explicit_case(runner, path, name), check_binary))
    save(runner.artifact_dir / "explicit.json", output)
    return output


def collect_cases(run_case, check_binary) -> dict:
    # A failed independent test cannot prevent later measurements, nor can
    # it qualify the profile. Stop immediately if the actual binary changed.
    tests, failures = {}, []
    for name in e.TESTS:
        check_binary()
        try:
            tests[name] = run_case(name)
        except Exception as error:
            failures.append(f"{name}: {error}")
        check_binary()
    return {"tests": tests, "failures": failures}


def explicit_case(runner: Runner, path: Path, name: str) -> dict:
    factors = fresh(runner.artifact_dir / f"factors-{name}")
    label = f"test-{name}"
    runner.command(label, [str(path), e.TEST_PREFIX + "q_tile_same_adapter_" + name,
                           "--exact", "--ignored", "--nocapture"], timeout=600,
                   extra_env={"HEPHAESTUS_Q_TILE_FACTOR_ARTIFACT_DIR": str(factors)})
    stdout, stderr = logs(runner, label)
    e.exact_libtest(stdout, name)
    result = {"factors": e.factor_receipts(factors, stderr, name)}
    adapters = [e.parse_adapter(line.removeprefix("qr-tile adapter="),
                runner.env["WGPU_BACKEND"].capitalize()) for line in e.strict_lines(stderr)
                if line.startswith("qr-tile adapter=")]
    if not adapters or any(adapter != adapters[0] for adapter in adapters):
        raise ValueError("explicit tests did not use one verified adapter")
    result["adapter"] = adapters[0]
    if name in {"paired_phases", "boundary_paired_phases"}:
        result["paired"] = e.samples(stderr, name)
    elif name == "buffer_requests":
        result["memory"] = e.buffer_requests(stderr)
    return result


def require_backend_environment(lane: str, env) -> None:
    if env.get("HEPHAESTUS_WGPU_REQUIRE_DEVICE") != "1":
        raise ValueError("mandatory WGPU adapter required")
    if lane not in {"vulkan", "metal"} or lane != env.get("WGPU_BACKEND"):
        raise ValueError("wrong backend route")
    if lane == "metal":
        if env.get("HEPHAESTUS_METAL_REQUIRE_DEVICE") != "1":
            raise ValueError("mandatory Metal adapter required")
    elif "HEPHAESTUS_METAL_REQUIRE_DEVICE" in env:
        # Canary acquisition treats even empty or "0" as present/required.
        raise ValueError("Vulkan lane cannot require Metal adapter acquisition")


def main() -> int:
    parser = argparse.ArgumentParser()
    for name in ("baseline", "portable", "candidate", "atlas", "artifact-root", "build-parent"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--candidate-sha", required=True)
    parser.add_argument("--lane", required=True, choices=("vulkan", "metal"))
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 11):
        raise ValueError("dedicated qualification requires the pinned Python 3.11")
    require_backend_environment(args.lane, os.environ)
    artifact_root, build = fresh(args.artifact_root), fresh(args.build_parent)
    provider, strict = load_provider(args.atlas)
    baseline = source(args.baseline, BASELINE, strict)
    portable = source(args.portable, PORTABLE, strict)
    candidate = source(args.candidate, args.candidate_sha, strict)
    if (baseline["tree"] != BASE_TREE or portable["tree"] != PORTABLE_TREE
            or any(item["lock_sha256"] != LOCK for item in (baseline, portable, candidate))):
        raise ValueError("baseline source or provider lock differs")
    git(args.candidate, "merge-base", "--is-ancestor", PORTABLE, args.candidate_sha)
    verify_overlay(args.candidate, args.candidate_sha, args.portable)
    save(artifact_root / "run.json", {
        "lane": args.lane, "baseline": baseline, "portable": portable, "diagnostic_overlay": candidate,
        "shader": shader_evidence(args.baseline, args.candidate),
        "run": os.environ["GITHUB_RUN_ID"], "attempt": os.environ["GITHUB_RUN_ATTEMPT"],
        "job": os.environ["GITHUB_JOB"], "workflow_sha": os.environ["GITHUB_WORKFLOW_SHA"],
    })
    modes = [("default", ["-p", "hephaestus-wgpu"], 241)]
    if args.lane == "metal":
        modes = [("no-default", ["-p", "hephaestus-wgpu", "--no-default-features"], 192),
                 ("default", ["-p", "hephaestus-wgpu", "-p", "hephaestus-metal"], 241)]
    failures, aggregates, explicits = [], {}, []
    # Keep original baseline and candidate separate; do not discard a native
    # baseline timeout or skip candidate evidence when it happens.
    for name, root, identity in (("baseline", args.baseline, baseline),
                                 ("candidate", args.portable, portable)):
        for mode, flags, count in modes:
            label = f"{name}-{mode}"
            try:
                runner = role(provider, root, artifact_root, build, label, identity, strict)
                aggregates[(name, mode)] = aggregate(runner, mode, flags, count)
            except Exception as error:
                failures.append(f"{label}: {error}")
            finally:
                try:
                    if source(root, identity["head"], strict) != identity:
                        raise ValueError("checkout changed during aggregate")
                except Exception as error:
                    failures.append(f"{label} final checkout: {error}")
    for release in (False, True):
        label = "candidate-lib-release" if release else "candidate-lib-test"
        try:
            runner = role(provider, args.candidate, artifact_root, build, label, candidate, strict)
            result = explicit(runner, release)
            explicits.append(result)
            failures.extend(f"{label}: {error}" for error in result["failures"])
            if set(result["tests"]) != set(e.TESTS):
                failures.append(f"{label}: explicit test inventory incomplete")
        except Exception as error:
            failures.append(f"{label}: {error}")
        finally:
            try:
                if source(args.candidate, args.candidate_sha, strict) != candidate:
                    raise ValueError("candidate checkout changed")
            except Exception as error:
                failures.append(f"{label} final checkout: {error}")
    for mode, _, _ in modes:
        if ("baseline", mode) not in aggregates or ("candidate", mode) not in aggregates:
            continue
        old, new = aggregates[("baseline", mode)], aggregates[("candidate", mode)]
        if old["names"] != new["names"] or old["adapter"] != new["adapter"]:
            failures.append(f"{mode}: original inventory or adapter differs")
        if (old["binary"]["device"], old["binary"]["inode"]) == (new["binary"]["device"], new["binary"]["inode"]):
            failures.append(f"{mode}: reused role binary inode")
    if len(explicits) == 2 and ("candidate", "default") in aggregates:
        adapter = aggregates[("candidate", "default")]["adapter"]
        for explicit_run in explicits:
            if any(test["adapter"] != adapter for test in explicit_run["tests"].values()):
                failures.append("explicit and original aggregate adapter differs")
        a, b = (item["binary"] for item in explicits)
        if (a["device"], a["inode"]) == (b["device"], b["inode"]):
            failures.append("test/release reused executable inode")
    elif len(explicits) != 2:
        failures.append("explicit test/release qualification incomplete")
    save(artifact_root / "result.json", {
        "failures": failures, "aggregate": {f"{key[0]}-{key[1]}": val for key,val in aggregates.items()},
        "explicit": explicits, "host_allocator_qualified": False,
        "release_eligible": False,
        "qualification_only": True,
    })
    for error in failures:
        print(error, file=sys.stderr)
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
