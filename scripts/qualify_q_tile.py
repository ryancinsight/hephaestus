"""Run an isolated, non-release qualification draft on actual hosted adapters."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

from q_tile_qualification import evidence as e
from q_tile_qualification.process import Runner, digest, fresh, git, load_provider, source

BASELINE = "4699218c4671be6bd30d17131bdba392a120f01c"
BASE_TREE = "76ea5666eadb8f47bdec6c42835369ad5f08a903"
QR = Path("crates/hephaestus-wgpu/src/application/decomposition/qr")
TILE_SHA = "1d59cc025abbf816e25a70bb202867d51d2ba7b28565a1b6bea92dead513d00b"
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
    fixture = candidate / QR / "tests/q_accumulate_baseline.wgsl"
    if old_sha != OLD_SHA or new_sha != TILE_SHA or fixture.read_bytes() != old:
        raise ValueError("wrong historical or reviewed candidate shader bytes")
    return {"old_sha256": old_sha, "new_sha256": new_sha, "fixture_sha256": digest(fixture)}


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
    output = {"binary": identity, "profile": "release" if release else "test", "tests": {}}
    for name in e.TESTS:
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
        if name == "paired_phases":
            result["paired"] = e.samples(stderr)
        elif name == "buffer_requests":
            result["memory"] = e.buffer_requests(stderr)
        if runner.artifact(path, profile, "hephaestus_wgpu") != identity:
            raise ValueError("exact libtest executable changed")
        output["tests"][name] = result
    save(runner.artifact_dir / "explicit.json", output)
    return output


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
    for name in ("baseline", "candidate", "atlas", "artifact-root", "build-parent"):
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
    candidate = source(args.candidate, args.candidate_sha, strict)
    if baseline["tree"] != BASE_TREE or baseline["lock_sha256"] != candidate["lock_sha256"]:
        raise ValueError("baseline source or provider lock differs")
    git(args.candidate, "merge-base", "--is-ancestor", BASELINE, args.candidate_sha)
    save(artifact_root / "run.json", {
        "lane": args.lane, "baseline": baseline, "candidate": candidate,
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
                                 ("candidate", args.candidate, candidate)):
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
            explicits.append(explicit(runner, release))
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
        "qualification_only": True,
    })
    for error in failures:
        print(error, file=sys.stderr)
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
