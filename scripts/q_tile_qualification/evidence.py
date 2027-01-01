"""Strict qualification evidence checks; not an Atlas publication receipt."""
from __future__ import annotations

from pathlib import Path
import re
import statistics
import struct

from .process import digest, require_path, strict_json
from .adapter import parse_adapter

ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
TEST_PREFIX = "application::decomposition::qr::tests::q_tile::"
TESTS = {
    "bytes_and_reconstruction": {(0, 0), (3, 0), (1, 1), (3, 2), (4, 3), (5, 4),
        (63, 7), (64, 7), (65, 7), (255, 9), (256, 9), (257, 9), (70, 35),
        (2048, 129), (5, 7)},
    "paired_phases": {(70, 35), (2048, 129)},
    "boundary_paired_phases": {(m, n) for n in (9, 35) for m in (255, 256, 257)},
    "buffer_requests": {(70, 35), (2048, 129)} |
    {(m, n) for n in (9, 35) for m in (255, 256, 257)},
}
PHASES = ("factor", "submit-q", "wait-and-download-q", "host-q", "compare-q")
BEGIN = re.compile(r"wgpu-contract (\d+)/(\d+) begin (.+)")
END = re.compile(r"wgpu-contract (\d+)/(\d+) end (.+) elapsed_ms=(\d+) failed=(true|false)")
FACTOR = re.compile(r"qr-tile shape=(\d+)x(\d+) factor_sha256=([0-9a-f]{64}) factor_bytes=(\d+)")
SAMPLE = re.compile(r"qr-tile shape=(\d+)x(\d+) pair=(\d+) role=(\d+) sample=(\d+) submit_ns=(\d+) wait_ns=(\d+) requests=(\d+)")
COUNTS = re.compile(r"qr-tile shape=(\d+)x(\d+) warm-buffer-requests order=\[(true|false), (true|false)\] A=BufferRequests \{ count: (\d+), bytes: (\d+) \} B=BufferRequests \{ count: (\d+), bytes: (\d+) \}")


def strict_lines(data: bytes) -> list[str]:
    return [ANSI.sub("", line).strip() for line in data.decode("utf-8").splitlines()]


def measurement_rows(data: bytes, pattern: re.Pattern, fields: str) -> list[re.Match]:
    """Reject malformed instances of this marker namespace, not phase notices."""
    namespace = re.compile(r"^qr-tile(?:\s|$)")
    marker = re.compile(fields)
    result = []
    for line in strict_lines(data):
        if match := pattern.fullmatch(line):
            result.append(match)
        elif namespace.match(line) and marker.search(line):
            raise ValueError("malformed qualification measurement marker")
    return result


def exact_libtest(stdout: bytes, name: str) -> None:
    lines = strict_lines(stdout)
    test = TEST_PREFIX + "q_tile_same_adapter_" + name
    selected = [line for line in lines if line.startswith("test ") and " ... " in line]
    summaries = [line for line in lines if line.startswith("test result:")]
    if lines.count("running 1 test") != 1 or selected != [f"test {test} ... ok"]:
        raise ValueError(f"wrong exact libtest selection {test}")
    if len(summaries) != 1 or not re.fullmatch(
        r"test result: ok\. 1 passed; 0 failed; 0 ignored; 0 measured; \d+ filtered out; finished in \d+\.\d+s",
        summaries[0],
    ):
        raise ValueError("missing or invalid exact libtest summary")


def factor_receipts(directory: Path, stderr: bytes, name: str) -> dict:
    return factor_receipts_for_shapes(directory, stderr, TESTS[name])


def factor_receipts_for_shapes(directory: Path, stderr: bytes, expected: set[tuple[int, int]]) -> dict:
    require_path(directory, "dir")
    matches = measurement_rows(stderr, FACTOR, r"\b(?:factor_sha256|factor_bytes)\s*[:=]")
    if len(matches) != len(expected):
        raise ValueError("missing/duplicate factor marker")
    records = {}
    for m, n, sha, size in (match.groups() for match in matches):
        shape = (int(m), int(n))
        if shape not in expected or f"{m}x{n}" in records:
            raise ValueError("unexpected factor shape")
        path = require_path(directory / f"factor-{m}x{n}.bin", "file")
        data = path.read_bytes()
        rows, cols, packed, heads, betas = struct.unpack("<5Q", data[8:48])
        if (data[:8] != b"HEPHQF01" or (rows, cols) != shape
                or packed != rows * cols or heads != min(shape) or betas != min(shape)
                or len(data) != 48 + 4 * (packed + heads + betas)
                or len(data) != int(size) or digest(path) != sha):
            raise ValueError("factor receipt identity mismatch")
        records[f"{m}x{n}"] = {"path": str(path), "sha256": sha, "bytes": int(size)}
    if {p.name for p in directory.iterdir()} != {f"factor-{m}x{n}.bin" for m, n in expected}:
        raise ValueError("unexpected extra factor artifact")
    return records


def samples(stderr: bytes, name: str = "paired_phases") -> dict:
    rows = [tuple(map(int, match.groups())) for match in measurement_rows(
        stderr, SAMPLE, r"\b(?:pair|role|sample|submit_ns|wait_ns|requests)\s*[:=]")]
    if name == "paired_phases":
        shapes = ((70, 35, 64), (2048, 129, 1))
    elif name == "boundary_paired_phases":
        shapes = tuple((m, n, 16) for n in (9, 35) for m in (255, 256, 257))
    else:
        raise ValueError("unknown paired benchmark scope")
    expected = [(m, n, pair, role, i) for m, n, reps in shapes
                for pair, order in enumerate(((0, 1), (1, 0), (1, 0), (0, 1)))
                for role in order for i in range(reps)]
    if [row[:5] for row in rows] != expected:
        raise ValueError("wrong global paired benchmark inventory or order")
    result = {}
    for m, n, _ in shapes:
        actual = [row for row in rows if row[:2] == (m, n)]
        requests = actual[0][7]
        if any(row[7] != requests for row in actual):
            raise ValueError("paired storage-pool request count differs within shape")
        ratios, totals = [], []
        for pair in range(4):
            submit, wait = [0, 0], [0, 0]
            for _, _, pn, role, _, s, w, _ in actual:
                if pn == pair:
                    submit[role] += s
                    wait[role] += w
            if min(wait) < 5_000_000:
                raise ValueError("insufficient paired interval")
            ratios.append(wait[1] / wait[0])
            totals.append((wait[1] + submit[1]) / (wait[0] + submit[0]))
        if statistics.median(ratios) > (0.90 if m >= 2048 else 1.05) or statistics.median(totals) > 1.05:
            raise ValueError("paired performance criterion failed")
        result[f"{m}x{n}"] = {"wait_ratios": ratios, "total_ratios": totals, "storage_pool_requests": requests, "samples": actual}
    return result


def buffer_requests(stderr: bytes) -> dict:
    matches = [match.groups() for match in measurement_rows(stderr, COUNTS, r"\bwarm-buffer-requests\b")]
    expected = [(str(m), str(n), a, b) for m, n in
                ((70, 35), (2048, 129), (255, 9), (256, 9), (257, 9),
                 (255, 35), (256, 35), (257, 35))
                for a, b in (("true", "false"), ("false", "true"))]
    if [m[:4] for m in matches] != expected:
        raise ValueError("buffer request evidence incomplete")
    for m, n, _, _, a_count, a_bytes, b_count, b_bytes in matches:
        lower = 4 * int(m)**2 + 4 * int(m)*int(n) + 8 * int(n)
        if (int(a_count) < 3 or int(a_bytes) < lower or (a_count, a_bytes) != (b_count, b_bytes)):
            raise ValueError("native request count/bytes mismatch")
    return {"warm_buffer_requests": matches}


def aggregate(stdout: bytes, stderr: bytes, count: int, mode: str, backend: str) -> dict:
    lines = strict_lines(stdout + b"\n" + stderr)
    marks = []
    phases = []
    adapter = []
    passed = []
    for line in lines:
        if match := BEGIN.fullmatch(line):
            marks.append(("begin", int(match[1]), int(match[2]), match[3]))
        elif match := END.fullmatch(line):
            if match[5] != "false":
                raise ValueError("failed original contract case")
            marks.append(("end", int(match[1]), int(match[2]), match[3]))
        elif match := re.fullmatch(r"wgpu-contract device end elapsed_ms=\d+ adapter=Some\((AdapterInfo \{.*\})\)", line):
            adapter.append(match[1])
        elif match := re.fullmatch(r"wgpu-contract qr-q (70x35|2048x129) end (\S+) elapsed_ms=(\d+)", line):
            phases.append((match[1], match[2], int(match[3])))
        elif match := re.fullmatch(r"PASS\s+\[\s*(\d+\.\d+)s\].*hephaestus-wgpu::contracts integration_contract_cases_share_process_devices", line):
            passed.append(float(match[1]))
    if len(adapter) != 1 or len(passed) != 1 or not 0 < passed[0] < 60:
        raise ValueError("missing mandatory aggregate adapter or bounded success")
    names = []
    if len(marks) != 2 * count:
        raise ValueError("wrong original contract count")
    for i in range(count):
        begin, end = marks[2*i:2*i+2]
        if begin[:3] != ("begin", i+1, count) or end[:3] != ("end", i+1, count) or begin[3] != end[3]:
            raise ValueError("wrong original contract ordering")
        names.append(begin[3])
    if len(set(names)) != count:
        raise ValueError("duplicate original contract")
    want_phases = [] if mode == "no-default" else [(shape, phase) for shape in ("70x35", "2048x129") for phase in PHASES]
    if [(shape, phase) for shape, phase, _ in phases] != want_phases:
        raise ValueError("original QR phase evidence incomplete")
    return {"names": names, "adapter": parse_adapter(adapter[0], backend),
            "aggregate_seconds": passed[0], "phases": phases}


def nextest_binary(data: bytes, package_id: str, target: Path) -> Path:
    obj = strict_json(data)
    if Path(obj["rust-build-meta"]["target-directory"]) != target:
        raise ValueError("nextest target directory identity differs")
    binaries = obj["rust-binaries"]
    matches = [item for key, item in binaries.items() if key == "hephaestus-wgpu::contracts"]
    if (len(matches) != 1 or matches[0]["binary-name"] != "contracts"
            or matches[0]["binary-id"] != "hephaestus-wgpu::contracts"
            or matches[0]["kind"] != "test" or matches[0]["build-platform"] != "target"
            or matches[0]["package-id"] != package_id):
        raise ValueError("missing exact nextest contract binary")
    return Path(matches[0]["binary-path"])


def libtest_binary(data: bytes, release: bool, package_id: str, lib_source: Path) -> Path:
    matches = []
    for line in data.splitlines():
        obj = strict_json(line)
        if (obj.get("reason") == "compiler-artifact" and obj["package_id"] == package_id
                and obj["target"]["name"] == "hephaestus_wgpu"
                and obj["target"]["kind"] == ["lib"] and obj["profile"]["test"] is True):
            if Path(obj["target"]["src_path"]) != lib_source:
                raise ValueError("wrong native libtest source")
            expected = ["decomposition", "default", "mnemosyne-memory", "parallel", "sparse"]
            if not isinstance(obj["features"], list) or sorted(obj["features"]) != expected:
                raise ValueError("wrong native libtest feature set")
            if obj["fresh"] is not False or not obj["executable"]:
                raise ValueError("unexpected cached/missing role executable")
            profile = obj["profile"]
            debug_info = profile["debuginfo"]
            if (profile["opt_level"] != ("3" if release else "0")
                    or profile["debug_assertions"] is not (not release)
                    or profile["overflow_checks"] is not (not release)
                    or not (debug_info is None or type(debug_info) is int and debug_info == 0)):
                raise ValueError("wrong test compiler profile")
            matches.append(Path(obj["executable"]))
    if len(matches) != 1:
        raise ValueError("one exact WGPU libtest executable required")
    return matches[0]
