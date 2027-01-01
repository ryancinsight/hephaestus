"""Exercise the actual WGPU contract trace via nextest's pinned CI profile."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import tempfile
import tomllib


ROOT = Path(__file__).resolve().parents[1]
TEST = "integration_contract_cases_share_process_devices"
# Match every package leaf in the real nextest configuration, including
# packages excluded by the exact control selector. Nextest validates package
# selectors against the workspace graph, not just the selected tests.
OTHER_PACKAGES = ("hephaestus-cuda", "hephaestus-metal", "hephaestus-python")
PACKAGES = {"hephaestus-wgpu", *OTHER_PACKAGES}
SENTINEL = "non-WGPU synthetic fixture was executed"
# No Atlas member or replacement test is added to the GPU contract inventory.
MANIFEST = """[package]
name = "hephaestus-wgpu"
version = "0.0.0"
edition = "2024"
publish = false

[workspace]
members = ["hephaestus-cuda", "hephaestus-metal", "hephaestus-python"]

[[test]]
name = "contracts"
path = "contracts.rs"
"""
SELECTOR = f"package(hephaestus-wgpu) & binary(contracts) & test(={TEST})"
ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")


def require(output: str, *markers: str) -> None:
    previous = 0
    for marker in markers:
        at = output.find(marker, previous)
        if at < 0:
            raise AssertionError(f"missing or out-of-order marker: {marker!r}\n{output}")
        previous = at + len(marker)


def require_owner_summary(output: str) -> None:
    """Recognize nextest's indented stderr frame, not unrelated stdout."""
    lines = output.splitlines()
    starts = [i for i, line in enumerate(lines) if re.fullmatch(r"[ \t]*stderr ─+[ \t]*", line)]
    if len(starts) != 1:
        raise AssertionError(f"missing or ambiguous nextest stderr frame\n{output}")
    rest = lines[starts[0] + 1:]
    stop = next((i for i, line in enumerate(rest) if re.fullmatch(r"[ \t]*─+[ \t]*", line)), None)
    if stop is None:
        raise AssertionError(f"unterminated nextest stderr frame\n{output}")
    stderr = rest[:stop]
    summaries = [i for i, line in enumerate(stderr) if line.lstrip().startswith("[contract summary]")]
    if len(summaries) != 1:
        raise AssertionError(f"missing or duplicate owner timing summary\n{output}")
    i = summaries[0]
    if (
        not re.fullmatch(r"[ \t]*\[contract summary\] 1 cases in [0-9]+\.[0-9]{2} s; top 10 slowest:[ \t]*", stderr[i])
        or i + 1 >= len(stderr)
        or not re.fullmatch(r"[ \t]+[0-9]+\.[0-9] ms  completed[ \t]*", stderr[i + 1])
        or any(line.strip() for line in stderr[i + 2:])
    ):
        raise AssertionError(f"owner timing summary missing exact completed case\n{output}")
    begin = [j for j, line in enumerate(stderr) if line.strip() == "wgpu-contract 1/1 begin completed"]
    end = [j for j, line in enumerate(stderr)
           if re.fullmatch(r"[ \t]*wgpu-contract 1/1 end completed elapsed_ms=[0-9]+ failed=false[ \t]*", line)]
    if len(begin) != 1 or len(end) != 1 or not begin[0] < end[0] < i:
        raise AssertionError(f"owner timing summary is detached from completed case\n{output}")


def verify_summary_parser_controls() -> None:
    # Pinned nextest renders process stderr four spaces in from its frame.
    captured = (
        "  stderr ───\n"
        "    wgpu-contract 1/1 begin completed\n"
        "    wgpu-contract 1/1 end completed elapsed_ms=0 failed=false\n"
        "    [contract summary] 1 cases in 0.00 s; top 10 slowest:\n"
        "           0.0 ms  completed\n\n"
        "────────────\n"
    )
    require_owner_summary(captured)
    for invalid in (
        captured.replace("stderr ───", "stdout ───"),
        captured.replace("────────────\n", ""),
        captured.replace("0.0 ms  completed", "0.0 ms  other"),
        captured.replace("1 cases", "2 cases"),
        captured.replace("failed=false", "failed=true"),
        captured.replace("    [contract summary]", "    [contract summary] duplicate\n    [contract summary]"),
        captured.replace("           0.0 ms  completed\n", "           0.0 ms  completed\n           0.1 ms  other\n"),
        captured.replace("    wgpu-contract 1/1 begin completed", "    wgpu-contract 1/1 begin other"),
    ):
        try:
            require_owner_summary(invalid)
        except AssertionError:
            continue
        raise AssertionError("owner summary parser admitted a malformed negative control")


def fixture_environment(workspace: Path) -> dict[str, str]:
    env = dict(os.environ)
    env["HEPHAESTUS_WGPU_REQUIRE_DEVICE"] = "1"
    env["CARGO_TARGET_DIR"] = str(workspace / "target")
    env["CARGO_TERM_COLOR"] = "never"
    env["NO_COLOR"] = "1"
    return env


def run_bounded_control(
    command: list[str], workspace: Path, env: dict[str, str], timeout: float,
) -> subprocess.CompletedProcess[str]:
    # The hosted controls run on Linux. Give each command its
    # own signal group, and use regular-file capture so escaped descendants
    # cannot hold an output pipe open after the outer deadline.
    with tempfile.TemporaryFile(mode="w+b") as log:
        process = subprocess.Popen(
            command, cwd=workspace, env=env, stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            process.wait(timeout=timeout)
        except subprocess.TimeoutExpired as error:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass  # The group exited while its deadline was expiring.
            process.wait(timeout=5)
            log.seek(0)
            raise AssertionError(
                f"outer fixture deadline expired after {timeout}s\n"
                + log.read().decode(errors="replace")
            ) from error
        log.seek(0)
        return subprocess.CompletedProcess(
            command, process.returncode, log.read().decode(errors="replace"),
        )


def run_control(workspace: Path, mode: str) -> None:
    env = fixture_environment(workspace)
    env["WGPU_CONTRACT_PROGRESS_CONTROL"] = mode
    env["HEPHAESTUS_CONTRACT_TIMING"] = "1" if mode == "success" else "0"
    result = run_bounded_control(
        [
            "cargo", "+1.95.0", "nextest", "run", "--workspace", "--locked", "--offline",
            "--profile", "default", "--config-file", str(ROOT / ".config/nextest.toml"),
            "-E", SELECTOR,
        ],
        workspace,
        env,
        # Process guard only; nextest's existing 30/60-second test timeout is
        # the behavior under test, not changed by this outer deadline.
        timeout=110,
    )
    output = ANSI.sub("", result.stdout)
    if SENTINEL in output:
        raise AssertionError(f"selector admitted another synthetic package\n{output}")
    expected = 0 if mode == "success" else 100
    if result.returncode != expected:
        raise AssertionError(f"{mode}: exit {result.returncode}, expected {expected}\n{output}")
    if mode == "success":
        require(output, "wgpu-contract 1/1 begin completed", "wgpu-contract 1/1 end completed")
        if "failed=false" not in output:
            raise AssertionError(f"success trace missing status\n{output}")
        require_owner_summary(output)
    elif mode == "timeout":
        if not re.search(rf"(?m)^.*\bTIMEOUT\b.*{TEST}\s*$", output):
            raise AssertionError(f"missing nextest timeout result for the exact test\n{output}")
        require(
            output,
            "wgpu-contract 1/2 begin completed", "wgpu-contract 1/2 end completed",
            "wgpu-contract 2/2 begin timed_out",
        )
        if "wgpu-contract 2/2 end timed_out" in output:
            raise AssertionError(f"timed-out case incorrectly completed\n{output}")
    elif mode == "panic":
        require(
            output, "wgpu-contract 1/2 begin caught_panic",
            "wgpu-contract 1/2 end caught_panic", "failed=true",
            "wgpu-contract 2/2 begin continued",
            "wgpu-contract 2/2 end continued", "failed=false",
        )
        # libtest's failure report and direct process stderr may be rendered
        # as separate captured streams; order only the direct trace markers.
        if "integration contract cases failed: caught_panic" not in output:
            raise AssertionError(f"aggregate failure did not preserve the caught case\n{output}")
    elif mode == "adapter":
        require(output, "wgpu-contract device begin")
        if "WGPU adapter required, but acquisition failed: synthetic unsupported adapter" not in output:
            raise AssertionError(f"required-adapter policy did not reject acquisition\n{output}")
        if "wgpu-contract device end" in output:
            raise AssertionError(f"required-adapter failure incorrectly continued\n{output}")
    print(f"{mode} control: PASS (expected exit {expected})")
    print(output)


def write_workspace_members(workspace: Path) -> None:
    (workspace / "Cargo.toml").write_text(MANIFEST, encoding="utf-8")
    for name in OTHER_PACKAGES:
        package = workspace / name
        (package / "src").mkdir(parents=True)
        (package / "tests").mkdir()
        (package / "Cargo.toml").write_text(
            f'[package]\nname = "{name}"\nversion = "0.0.0"\nedition = "2024"\npublish = false\n',
            encoding="utf-8",
        )
        (package / "src/lib.rs").write_text("", encoding="utf-8")
        (package / "tests/selection.rs").write_text(
            '#[test]\nfn non_wgpu_must_not_run() {\n'
            f'    panic!("{SENTINEL}");\n'
            '}\n',
            encoding="utf-8",
        )


def verify_fixture_inventory(workspace: Path) -> None:
    # Generate the actual fixture lock using the pinned toolchain and offline
    # resolver. It is entirely local; no production lock is substituted.
    env = fixture_environment(workspace)
    subprocess.run(
        ["cargo", "+1.95.0", "generate-lockfile", "--offline"],
        cwd=workspace, env=env, timeout=30, check=True,
    )
    lock = tomllib.loads((workspace / "Cargo.lock").read_text(encoding="utf-8"))
    entries = lock["package"]
    if (
        len(entries) != len(PACKAGES)
        or {p["name"] for p in entries} != PACKAGES
        or any(p["version"] != "0.0.0" or "source" in p or p.get("dependencies") for p in entries)
    ):
        raise AssertionError(f"unexpected synthetic lock graph: {entries}")

    metadata = json.loads(subprocess.check_output(
        ["cargo", "+1.95.0", "metadata", "--locked", "--offline", "--no-deps", "--format-version", "1"],
        cwd=workspace, env=env, text=True, timeout=30,
    ))
    packages = metadata["packages"]
    if (
        len(packages) != len(PACKAGES)
        or {p["name"] for p in packages} != PACKAGES
        or {p["id"] for p in packages} != set(metadata["workspace_members"])
        or any(p["version"] != "0.0.0" or p["publish"] != [] or p["dependencies"] for p in packages)
    ):
        raise AssertionError("synthetic fixture does not have the exact four local workspace members")
    print("Verified four dependency-free, private fixture members and the generated offline lock")


def main() -> None:
    verify_summary_parser_controls()
    with tempfile.TemporaryDirectory(prefix="hephaestus-wgpu-progress-") as folder:
        workspace = Path(folder)
        write_workspace_members(workspace)
        shutil.copyfile(ROOT / "scripts/fixtures/wgpu-contract-progress.rs", workspace / "contracts.rs")
        shutil.copyfile(
            ROOT / "crates/hephaestus-wgpu/tests/contract_trace.rs",
            workspace / "contract_trace.rs",
        )
        verify_fixture_inventory(workspace)
        for mode in ("success", "panic", "adapter", "timeout"):
            run_control(workspace, mode)


if __name__ == "__main__":
    main()
