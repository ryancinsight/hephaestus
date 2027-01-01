"""Prospective #709 native mode parser; no authority to publish or grant trust."""
from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from .adapter import check, verify_adapter

NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:::[A-Za-z_][A-Za-z0-9_]*)+")
ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
BEGIN = re.compile(r"wgpu-contract (\d+)/(\d+) begin (.+)")
END = re.compile(r"wgpu-contract (\d+)/(\d+) end (.+) elapsed_ms=(\d+) failed=(true|false)")
ADAPTER = re.compile(r"wgpu-contract device end elapsed_ms=(\d+) adapter=Some\(AdapterInfo \{ (.+) \}\)")
CFG = {
    '#[cfg(feature = "decomposition")]',
    '#[cfg(feature = "sparse")]',
    '#[cfg(any(feature = "decomposition", feature = "sparse"))]',
}
MAX_TRACE_BYTES = 16 * 1024 * 1024

def parse_inventory(source: str, *, default_features: bool) -> tuple[str, ...]:
    """Read this exact Rust registration macro, failing on new unsupported syntax."""
    lines = source.splitlines()
    markers = [i for i, line in enumerate(lines) if line == "contract_cases!("]
    check(len(markers) == 1, "missing or ambiguous inventory macro")
    names, seen = [], set()
    cfg = None
    closed = False
    for line in lines[markers[0] + 1:]:
        line = line.strip()
        if line == ");":
            closed = True
            break
        if line.startswith("#["):
            check(cfg is None and line in CFG, "unsupported inventory condition")
            cfg = line
            continue
        check(line.endswith(",") and NAME.fullmatch(line[:-1]) is not None,
              "unsupported inventory item")
        name = line[:-1]
        check(name not in seen, "duplicate registered case")
        seen.add(name)
        if default_features or cfg is None:
            names.append(name)
        cfg = None
    check(closed and cfg is None and bool(names), "incomplete inventory")
    return tuple(names)


def verify_trace(raw: bytes, expected: Sequence[str], backend: str) -> dict:
    """One separately captured nextest invocation; all exact cases must finish."""
    check(backend in {"Vulkan", "Metal"}, "unsupported required backend")
    check(0 < len(raw) <= MAX_TRACE_BYTES, "invalid trace size")
    check(len(expected) == len(set(expected)) and bool(expected), "invalid inventory")
    text = ANSI.sub("", raw.decode("utf-8", errors="strict"))
    lines = [line.strip() for line in text.splitlines()]
    markers = [line for line in lines if line.startswith("wgpu-contract ")]
    # QR timing and optional summary are not authority for case completion.
    qr_timing = re.compile(r"wgpu-contract qr-q [0-9]+x[0-9]+ (?:begin [a-z-]+|end [a-z-]+ elapsed_ms=[0-9]+)")
    markers = [line for line in markers if qr_timing.fullmatch(line) is None]
    check(len(markers) == 2 + 2 * len(expected), "missing, duplicate, or extra case trace")
    check(markers[0] == "wgpu-contract device begin", "missing device acquisition")
    adapter = ADAPTER.fullmatch(markers[1])
    check(adapter is not None, "required device acquisition not proven")
    adapter_fields = verify_adapter(adapter[2], backend)
    for index, name in enumerate(expected, 1):
        begin = BEGIN.fullmatch(markers[2 * index])
        end = END.fullmatch(markers[2 * index + 1])
        check(begin is not None and end is not None, "unpaired case progress")
        identity = (str(index), str(len(expected)), name)
        check(begin.groups() == identity and end.groups()[:3] == identity,
              "out-of-order or substituted case")
        check(end[5] == "false", "failed contract case")
    return {
        "backend": backend, "adapter": adapter_fields, "case_count": len(expected),
        "trace_sha256": hashlib.sha256(raw).hexdigest(),
        "inventory_sha256": hashlib.sha256("\n".join(expected).encode()).hexdigest(),
    }



# These are exact current master mode identities, not generic package counts.
# An independently reviewed new policy is required when inventories change.
MODES = {
    "wgpu-default": ("Vulkan", True, 241, 203, 5),
    "metal-no-default": ("Metal", False, 192, 192, 4),
    "metal-default": ("Metal", True, 241, 310, 5),
}
PASS = re.compile(r"PASS\s+\[\s*(\d+\.\d+)s\]\s+\(\s*(\d+)/(\d+)\)\s+(\S+)\s+(\S+)")
SUMMARY = re.compile(r"Summary\s+\[\s*(\d+\.\d+)s\]\s+(\d+) tests? run: (\d+) passed(?: \(\d+ slow\))?, (\d+) skipped")
NEXT_START = re.compile(r"Starting (\d+) tests? across (\d+) binar(?:y|ies)(?: \(.* skipped\))?")
AGGREGATE = ("hephaestus-wgpu::contracts", "integration_contract_cases_share_process_devices")
ISOLATED = ("hephaestus-wgpu::contracts", "contract::qr::isolated_qr_accumulated_q")
PHASES = ("factor", "submit-q", "wait-and-download-q", "host-q", "compare-q")


def require_phase_order(lines, default: bool) -> dict:
    expected = [(shape, phase) for shape in ("70x35", "2048x129") for phase in PHASES] if default else []
    trace = [line for line in lines if line.startswith("wgpu-contract qr-q ")]
    check(len(trace) == 2 * len(expected), "wrong QR phase inventory")
    values = {}
    for (shape, phase), begin, end in zip(expected, trace[::2], trace[1::2], strict=True):
        check(begin == f"wgpu-contract qr-q {shape} begin {phase}", "wrong QR phase start")
        hit = re.fullmatch(rf"wgpu-contract qr-q {shape} end {phase} elapsed_ms=([0-9]+)", end)
        check(hit is not None, "wrong QR phase end")
        values[f"{shape}:{phase}"] = int(hit[1])
    return values


def invocation(raw: bytes, *, total: int, skipped: int, test, expected_passed=None):
    """Validate exactly one nextest invocation; outer total is not inner case count.

    expected_passed is an independently reviewed, exact binary/name set. Historic
    logs cannot establish expected skips; this function alone cannot admit a
    production receipt. A missing independently reviewed inventory is rejected.
    """
    check(isinstance(raw, bytes) and 0 < len(raw) <= MAX_TRACE_BYTES, "invalid mode trace size")
    lines = [line.strip() for line in ANSI.sub("", raw.decode("utf-8", errors="strict")).splitlines()]
    starts = [hit for line in lines if (hit := NEXT_START.fullmatch(line))]
    summaries = [hit for line in lines if (hit := SUMMARY.fullmatch(line))]
    check(len(starts) == len(summaries) == 1
          and sum(line.startswith("Starting ") for line in lines) == 1
          and sum(line.startswith("Summary ") for line in lines) == 1
          and int(starts[0][1]) == total,
          "missing or ambiguous invocation identity")
    summary = summaries[0]
    check(tuple(map(int, summary.groups()[1:])) == (total, total, skipped), "outer nextest result/count mismatch")
    check(not any(re.match(r"(FAIL|TIMEOUT|TERMINATING|ABORT|CANCEL)\b", line) for line in lines),
          "failed or interrupted native invocation")
    passed = [hit for line in lines if (hit := PASS.fullmatch(line))]
    check(len(passed) == total and sum(line.startswith("PASS ") for line in lines) == total
          and all(int(hit[2]) == i and int(hit[3]) == total
                                      for i, hit in enumerate(passed, 1)), "inexact outer pass sequence")
    actually_passed = {(hit[4], hit[5]) for hit in passed}
    check(len(actually_passed) == total and expected_passed is not None
          and actually_passed == set(expected_passed), "outer case inventory missing or substituted")
    selected = [hit for hit in passed if (hit[4], hit[5]) == test]
    check(len(selected) == 1 and 0 < float(selected[0][1]) < 60,
          "mandatory exact test did not complete within unchanged 60s deadline")
    # Locate the exact result frame by the matching PASS row; successful output
    # may expose further test stdout, but trace markers must be in this frame.
    at = next(i for i,line in enumerate(lines) if PASS.fullmatch(line) and
              (PASS.fullmatch(line)[4], PASS.fullmatch(line)[5]) == test)
    next_pass = next((i for i in range(at+1, len(lines)) if PASS.fullmatch(lines[i])), len(lines))
    frame = lines[at+1:next_pass]
    stderr = [i for i,line in enumerate(frame) if re.fullmatch(r"stderr ─+", line)]
    check(len(stderr) == 1, "missing or ambiguous test stderr frame")
    stop = next((i for i in range(stderr[0]+1,len(frame)) if re.fullmatch(r"─+", frame[i])), None)
    # Successful pinned nextest frames may end at the next PASS row with
    # one blank line, without a separator. The final frame has the separator.
    if stop is None:
        check(next_pass < len(lines) and bool(frame) and frame[-1] == "",
              "unterminated native stderr frame")
        stop = len(frame)
    contents = frame[stderr[0]+1:stop]
    stdout = frame[:stderr[0]]
    check(stdout.count("running 1 test") == 1
          and [line for line in stdout if line.startswith("test ") and " ... " in line] == [f"test {test[1]} ... ok"],
          "exact selected libtest output not proven")
    check(sum(line.startswith("test result:") for line in stdout) == 1
          and len([line for line in stdout if re.fullmatch(
        r"test result: ok\. 1 passed; 0 failed; 0 ignored; 0 measured; \d+ filtered out; finished in \d+\.\d+s", line)]) == 1,
        "missing exact selected libtest result")
    # Refuse any duplicate markers outside the selected stderr frame.
    check([line for line in lines if line.startswith(("wgpu-contract ", "accumulated Q adapter="))] ==
          [line for line in contents if line.startswith(("wgpu-contract ", "accumulated Q adapter="))],
          "native markers outside exact selected test")
    return contents, float(selected[0][1]), float(summary[1])


def mode_trace(raw: bytes, mode: str, registration: str, expected_passed):
    check(mode in MODES, "unknown native mode")
    backend, default, cases, total, skipped = MODES[mode]
    expected = parse_inventory(registration, default_features=default)
    check(len(expected) == cases, "wrong reviewed inner inventory size")
    contents, seconds, suite_seconds = invocation(raw, total=total, skipped=skipped,
                                                  test=AGGREGATE, expected_passed=expected_passed)
    result = verify_trace("\n".join(contents).encode(), expected, backend)
    result["raw_trace_sha256"] = hashlib.sha256(raw).hexdigest()
    result["aggregate_seconds"] = seconds
    result["outer_suite_seconds"] = suite_seconds
    result["qr_phases_ms"] = require_phase_order(contents, default)
    qr_adapter = [line for line in contents if line.startswith("accumulated Q adapter=")]
    check(len(qr_adapter) == int(default), "missing/extra aggregate QR adapter")
    if default:
        hit = re.fullmatch(r"accumulated Q adapter=Some\(AdapterInfo \{ (.+) \}\)", qr_adapter[0])
        check(hit is not None and verify_adapter(hit[1], backend) == result["adapter"],
              "aggregate QR adapter differs from acquired adapter")
    summaries = [i for i,line in enumerate(contents) if line.startswith("[contract summary]")]
    check(len(summaries) == 1, "missing or duplicate aggregate owner timing summary")
    summary = re.fullmatch(rf"\[contract summary\] {cases} cases in (\d+\.\d+) s; top 10 slowest:",
                           contents[summaries[0]])
    check(summary is not None and 0 < float(summary[1]) <= seconds, "invalid inner case-total timing")
    entries = [line for line in contents[summaries[0]+1:] if line]
    hits = [re.fullmatch(r"(\d+\.\d+) ms\s+(\S+)", line) for line in entries]
    check(len(hits) == 10 and all(h is not None and h[2] in expected for h in hits)
          and len({h[2] for h in hits}) == 10, "invalid exact owner top-10 diagnostic")
    return result


def isolated_trace(raw: bytes, backend: str):
    # The exact one-test ignored selection has no relation to the full aggregate.
    # Nextest's ignored-only summary presents skipped count for the unselected
    # test inventory, so that count must be checked by independently reviewed
    # nextest list metadata before production use.
    contents, seconds, _ = invocation(raw, total=1, skipped=33, test=ISOLATED, expected_passed=(ISOLATED,))
    adapter = [line for line in contents if line.startswith("accumulated Q adapter=")]
    check(len(adapter) == 1, "missing or duplicate isolated QR adapter")
    hit = re.fullmatch(r"accumulated Q adapter=Some\(AdapterInfo \{ (.+) \}\)", adapter[0])
    check(hit is not None, "invalid isolated QR adapter")
    return {"adapter": verify_adapter(hit[1], backend), "seconds": seconds,
            "qr_phases_ms": require_phase_order(contents, True),
            "raw_trace_sha256": hashlib.sha256(raw).hexdigest()}


def pilot_mode(raw, listing, mode, registration, reviewed, package_ids):
    """Prospective parser only; never sufficient to issue a trusted receipt."""
    from .inventory import parse_listing
    check(mode in MODES, "unknown native mode")
    expected_owners = {"hephaestus-wgpu", "hephaestus-metal"} if mode == "metal-default" else {"hephaestus-wgpu"}
    check(set(package_ids) == expected_owners, "wrong mode package selection")
    passed, skipped, sha = parse_listing(listing, reviewed, package_ids)
    _, _, _, total, expected_skips = MODES[mode]
    check(len(passed) == total and len(skipped) == expected_skips
          and all((not ignored and reason == "") or (ignored and reason == "ignored")
                  for _, _, ignored, reason in reviewed.cases)
          and all(status == "listed" for _, _, _, status in reviewed.binaries),
          "wrong exact unfiltered native selection")
    result = mode_trace(raw, mode, registration, passed)
    result["full_nextest_listing_sha256"] = sha
    return result


def pilot_isolated(raw, listing, backend, reviewed, package_ids):
    from .inventory import parse_listing
    check(set(package_ids) == {"hephaestus-wgpu"}, "wrong isolated QR package selection")
    passed, skipped, sha = parse_listing(listing, reviewed, package_ids)
    check(passed == (ISOLATED,) and len(skipped) == 33
          and any((binary, name, ignored, reason) == (*ISOLATED, True, "")
                  for binary, name, ignored, reason in reviewed.cases)
          and all(binary == ISOLATED[0] for binary, _ in skipped),
          "wrong exact ignored QR test selection")
    result = isolated_trace(raw, backend)
    result["full_nextest_listing_sha256"] = sha
    return result
