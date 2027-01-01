"""Prospective #709 native mode parser; no authority to publish or grant trust."""
from __future__ import annotations

import hashlib
import re
from decimal import Decimal
from bisect import bisect_right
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
F64_CAPABILITY = {
    "dense_vector_contracts::wgpu_satisfies_the_dense_vector_contract_f64": "skipping WGPU f64 dense-vector conformance: ShaderF64 unavailable",
    "dot_contracts::wgpu_satisfies_the_dot_contract_f64": "skipping WGPU f64 dot conformance: ShaderF64 unavailable",
    "retained_reduction_contracts::wgpu_satisfies_the_retained_reduction_contract_f64": "skipping WGPU f64 retained-reduction conformance: ShaderF64 unavailable",
}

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


def reserved(line: str) -> bool:
    return line.startswith(("wgpu-contract", "accumulated Q adapter", "[contract summary"))


def verify_trace(raw: bytes, expected: Sequence[str], backend: str, default: bool,
                 libtest_seconds: Decimal) -> dict:
    """Strict serial inner trace; QR evidence belongs to its named numerical case."""
    check(backend in {"Vulkan", "Metal"}, "unsupported required backend")
    check(0 < len(raw) <= MAX_TRACE_BYTES, "invalid trace size")
    check(len(expected) == len(set(expected)) and bool(expected), "invalid inventory")
    lines = [line.strip() for line in ANSI.sub("", raw.decode("utf-8")).splitlines()]
    # Before the final top-10 diagnostic, the only reviewed non-protocol
    # output is a source-owned optional-F64 capability notice within its own
    # case. Unknown stderr events (including retry/failure lines) fail closed.
    owner_positions = [i for i,line in enumerate(lines) if line.startswith("[contract summary")]
    check(len(owner_positions) == 1, "missing or ambiguous owner summary")
    active = None
    notices = set()
    for line in lines[:owner_positions[0]]:
        if not line:
            continue
        if begin := BEGIN.fullmatch(line):
            active = begin[3]
        elif END.fullmatch(line):
            active = None
        elif not reserved(line):
            check(active in F64_CAPABILITY and F64_CAPABILITY[active] == line
                  and active not in notices, "unknown inner stderr event")
            notices.add(active)
    markers = [line for line in lines if reserved(line)]
    check(len(markers) > 2 and markers[0] == "wgpu-contract device begin", "missing device acquisition")
    adapter = ADAPTER.fullmatch(markers[1])
    check(adapter is not None, "required device acquisition not proven")
    adapter_fields = verify_adapter(adapter[2], backend)
    acquired_ms = int(adapter[1])
    durations, phases = [], {}
    pos = 2
    for index, name in enumerate(expected, 1):
        check(pos < len(markers), "missing case start")
        begin = BEGIN.fullmatch(markers[pos])
        identity = (str(index), str(len(expected)), name)
        check(begin is not None and begin.groups() == identity, "out-of-order or substituted case")
        pos += 1
        phase_ms = 0
        if name == "contract::qr_accumulated_q_matches_host_reference":
            check(default and not phases and pos + 21 < len(markers), "incomplete QR case")
            phases, actual_adapter = qr_trace(markers[pos:pos + 21], backend)
            check(actual_adapter == adapter_fields, "aggregate QR adapter differs from acquired adapter")
            phase_ms = sum(phases.values())
            pos += 21
        check(pos < len(markers), "missing case end")
        end = END.fullmatch(markers[pos])
        check(end is not None and end.groups()[:3] == identity and end[5] == "false",
              "unpaired, substituted or failed case")
        elapsed_ms = int(end[4])
        check(phase_ms <= elapsed_ms, "QR partial durations exceed enclosing case")
        durations.append(elapsed_ms)
        pos += 1
    check(len(markers) == pos + 1 and bool(phases) == default,
          "missing or extra case/QR/summary trace")
    summary = re.fullmatch(rf"\[contract summary\] {len(expected)} cases in (\d+\.\d{{2}}) s; top 10 slowest:",
                           markers[pos])
    check(summary is not None, "invalid exact owner timing summary")
    owner = Decimal(summary[1])
    # As-millis truncates each individual interval. Owner and libtest durations
    # are rounded to 2 decimals; each printed boundary carries 5 ms uncertainty.
    check(owner > 0 and Decimal(sum(durations)) <= (owner + CENTI_HALF) * 1000
          and Decimal(acquired_ms) / 1000 + owner - CENTI_HALF <= libtest_seconds + CENTI_HALF
          and Decimal(acquired_ms + sum(durations)) / 1000 <= libtest_seconds + CENTI_HALF,
          "serial device/case durations exceed enclosing libtest")
    entries = [line for line in lines[lines.index(markers[pos])+1:] if line]
    top = [re.fullmatch(r"(\d+\.\d) ms\s+(\S+)", line) for line in entries]
    check(len(top) == 10 and all(h is not None and h[2] in expected for h in top)
          and len({h[2] for h in top}) == 10, "invalid exact owner top-10 diagnostic")
    # Top-10 values are display-only; they do not establish measured duration.
    # These three optional tests can return silently on a failed acquisition
    # (.ok()?) so absence of a notice does NOT prove numerical F64 execution.
    # Keep the actual observed negative capability path separate from the
    # completed registered-case count. No capability admission policy here.
    unavailable = [name for name in expected if name in notices]
    no_notice = [name for name in expected if name in F64_CAPABILITY and name not in notices]
    return {
        "backend": backend, "adapter": adapter_fields, "case_count": len(expected),
        "trace_sha256": hashlib.sha256(raw).hexdigest(),
        "inventory_sha256": hashlib.sha256("\n".join(expected).encode()).hexdigest(),
        "qr_phases_ms": phases,
        "optional_f64_capability": {
            "reported_unavailable_cases": unavailable,
            "reported_unavailable_count": len(unavailable),
            "no_unavailable_notice_cases": no_notice,
            "numeric_execution_verified_by_trace": False,
        },
    }


# These are exact current master mode identities, not generic package counts.
# An independently reviewed new policy is required when inventories change.
MODES = {
    "wgpu-default": ("Vulkan", True, 241, 203, 5),
    "metal-no-default": ("Metal", False, 192, 192, 4),
    "metal-default": ("Metal", True, 241, 310, 5),
}
PASS = re.compile(r"PASS\s+\[\s*(\d+\.\d{3})s\]\s+\(\s*(\d+)/(\d+)\)\s+(\S+)\s+(\S+)")
SUMMARY = re.compile(r"Summary\s+\[\s*(\d+\.\d{3})s\]\s+(\d+) tests? run: (\d+) passed(?: \(([1-9][0-9]*) slow\))?, (\d+) skipped")
HEADER = re.compile(r"Nextest run ID [0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12} with nextest profile: default")
SLOW = re.compile(r"SLOW\s+\[> 30\.000s\] \(─+\) (\S+) (\S+)")
MILLI_HALF = Decimal("0.0005")
CENTI_HALF = Decimal("0.005")


def start_line(total, listed, skipped, skipped_binaries):
    def plural(n, single, many):
        return f"{n} {single if n == 1 else many}"
    start = f"Starting {plural(total, 'test', 'tests')} across {plural(listed, 'binary', 'binaries')}"
    skips = []
    if skipped:
        skips.append(plural(skipped, "test", "tests"))
    if skipped_binaries:
        skips.append(plural(skipped_binaries, "binary", "binaries"))
    return start + (" (" + " and ".join(skips) + " skipped)" if skips else "")

AGGREGATE = ("hephaestus-wgpu::contracts", "integration_contract_cases_share_process_devices")
ISOLATED = ("hephaestus-wgpu::contracts", "contract::qr::isolated_qr_accumulated_q")
PHASES = ("factor", "submit-q", "wait-and-download-q", "host-q", "compare-q")


def qr_trace(lines, backend):
    """Exact QR adapter+20 ordered phase markers; no other reserved markers."""
    lines = [line for line in lines if line]
    check(len(lines) == 21, "wrong QR phase/adapter inventory")
    adapter = re.fullmatch(r"accumulated Q adapter=Some\(AdapterInfo \{ (.+) \}\)", lines[0])
    check(adapter is not None, "invalid QR adapter")
    result = {}
    expected = [(shape, phase) for shape in ("70x35", "2048x129") for phase in PHASES]
    trace = lines[1:]
    for (shape, phase), begin, end in zip(expected, trace[::2], trace[1::2], strict=True):
        check(begin == f"wgpu-contract qr-q {shape} begin {phase}", "wrong QR phase start")
        hit = re.fullmatch(rf"wgpu-contract qr-q {shape} end {phase} elapsed_ms=([0-9]+)", end)
        check(hit is not None, "wrong QR phase end")
        result[f"{shape}:{phase}"] = int(hit[1])
    return result, verify_adapter(adapter[1], backend)


def invocation(raw: bytes, *, total: int, skipped: int, listed: int, skipped_binaries: int,
               test, filtered_out: int, expected_passed=None):
    """Validate exactly one nextest invocation; outer total is not inner case count.

    expected_passed is an independently reviewed, exact binary/name set. Historic
    logs cannot establish expected skips; this function alone cannot admit a
    production receipt. A missing independently reviewed inventory is rejected.
    """
    check(isinstance(raw, bytes) and 0 < len(raw) <= MAX_TRACE_BYTES, "invalid mode trace size")
    lines = [line.strip() for line in ANSI.sub("", raw.decode("utf-8", errors="strict")).splitlines()]
    populated = [i for i,line in enumerate(lines) if line]
    headers = [i for i,line in enumerate(lines) if line.startswith("Nextest run ID")]
    check(len(populated) >= 3 and headers == populated[:1]
          and HEADER.fullmatch(lines[headers[0]]) is not None,
          "missing, duplicate or noncanonical nextest default-profile run header")
    starts = [i for i,line in enumerate(lines) if re.match(r"Starting\b", line)]
    summary_at = [i for i,line in enumerate(lines) if re.match(r"Summary\b", line)]
    check(starts == populated[1:2] and summary_at == populated[-1:]
          and lines[starts[0]] == start_line(total, listed, skipped, skipped_binaries),
          "missing or ambiguous invocation identity/counts")
    summary = SUMMARY.fullmatch(lines[summary_at[0]])
    check(summary is not None and (int(summary[2]), int(summary[3]), int(summary[5])) == (total, total, skipped),
          "outer nextest result/count mismatch")
    check(not any(re.match(r"(FAIL|TIMEOUT|TERMINATING|ABORT|CANCEL)\b", line) for line in lines),
          "failed or interrupted native invocation")
    passed = [hit for line in lines if (hit := PASS.fullmatch(line))]
    check(len(passed) == total and sum(re.match(r"PASS\b", line) is not None for line in lines) == total
          and all(int(hit[2]) == i and int(hit[3]) == total
                                      for i, hit in enumerate(passed, 1)), "inexact outer pass sequence")
    pass_indices = [i for i,line in enumerate(lines) if PASS.fullmatch(line)]
    check(starts[0] < pass_indices[0] <= pass_indices[-1] < summary_at[0],
          "misordered native invocation boundaries")
    suite_seconds = Decimal(summary[1])
    wrapper_durations = [Decimal(hit[1]) for hit in passed]
    # The unchanged gpu-serial group includes both selected WGPU/Metal crates.
    # Each rounded millisecond report has at most 0.5ms error; the total does too.
    check(all(0 <= seconds < 60 and seconds <= suite_seconds for seconds in wrapper_durations)
          and sum(max(Decimal(0), seconds - MILLI_HALF) for seconds in wrapper_durations)
              <= suite_seconds + MILLI_HALF,
          "outer serial suite duration below constituent tests")
    actually_passed = {(hit[4], hit[5]) for hit in passed}
    check(len(actually_passed) == total and expected_passed is not None
          and actually_passed == set(expected_passed), "outer case inventory missing or substituted")
    selected = [hit for hit in passed if (hit[4], hit[5]) == test]
    check(len(selected) == 1 and 0 < Decimal(selected[0][1]) < 60,
          "mandatory exact test did not complete within unchanged 60s deadline")
    # Locate the exact result frame by the matching PASS row; successful output
    # may expose further test stdout, but trace markers must be in this frame.
    at = next(i for i,line in enumerate(lines) if PASS.fullmatch(line) and
              (PASS.fullmatch(line)[4], PASS.fullmatch(line)[5]) == test)
    # The next selected test may itself be slow. Its SLOW row belongs to
    # that test, not to the preceding successful output frame.
    next_event = next((i for i in range(at+1, len(lines)) if PASS.fullmatch(lines[i])
                       or SLOW.fullmatch(lines[i]) or i == summary_at[0]), len(lines))
    frame = lines[at+1:next_event]
    stderr = [i for i,line in enumerate(frame) if re.fullmatch(r"stderr ─+", line)]
    check(len(stderr) == 1, "missing or ambiguous test stderr frame")
    stop = next((i for i in range(stderr[0]+1,len(frame)) if re.fullmatch(r"─+", frame[i])), None)
    # Successful pinned nextest frames may end at the next PASS row with
    # one blank line, without a separator. The final frame has the separator.
    if stop is None:
        check(next_event < summary_at[0] and bool(frame) and frame[-1] == "",
              "unterminated native stderr frame")
        stop = len(frame)
    check(at + 1 + stop <= summary_at[0], "selected output frame crosses outer summary")
    # Outside the one selected result frame, only exact ordered nextest
    # protocol events are authorized. Retries/failures/unknown/trailing prose
    # are never silently ignored, and terminal Summary was checked above.
    end_frame = at + 1 + stop
    warned = {}
    for i,line in enumerate(lines):
        if at < i < end_frame or i in (headers[0], starts[0], summary_at[0]):
            continue
        if not line or re.fullmatch(r"─+", line) or PASS.fullmatch(line):
            continue
        slow = SLOW.fullmatch(line)
        check(slow is not None and starts[0] < i < summary_at[0], "unexpected outer nextest event")
        identity = (slow[1], slow[2])
        check(identity not in warned, "duplicate slow warning")
        # All selected tests share the serial device group. The next
        # completed PASS must be this slow test, not an unrelated identity.
        next_index = bisect_right(pass_indices, i)
        check(next_index < len(passed) and identity == (passed[next_index][4], passed[next_index][5]),
              "slow warning is not paired with the next serial test result")
        warned[identity] = i
    check(len(warned) == int(summary[4] or 0), "slow warning count does not match summary")
    for i,hit in zip(pass_indices, passed, strict=True):
        identity = (hit[4], hit[5])
        duration = Decimal(hit[1])
        if identity in warned:
            check(warned.pop(identity) < i and duration >= 30,
                  "slow warning inconsistent with exact test pass order/duration")
        else:
            # 30.000 is ambiguous within 0.5ms of the reporting boundary.
            check(duration <= 30, "missing slow warning for test exceeding 30 seconds")
    check(not warned, "slow warning without exact passing test")
    contents = frame[stderr[0]+1:stop]
    stdout = frame[:stderr[0]]
    stdout = [line for line in stdout if line]
    check(len(stdout) == 4 and re.fullmatch(r"stdout ─+", stdout[0]) is not None
          and stdout[1:3] == ["running 1 test", f"test {test[1]} ... ok"],
          "exact ordered selected libtest output not proven")
    selected_result = re.fullmatch(
        r"test result: ok\. 1 passed; 0 failed; 0 ignored; 0 measured; (\d+) filtered out; finished in (\d+\.\d{2})s",
        stdout[3])
    check(selected_result is not None and int(selected_result[1]) == filtered_out,
          "missing exact selected libtest result or wrong binary filter count")
    seconds = Decimal(selected[0][1])
    libtest = Decimal(selected_result[2])
    check(0 <= libtest < 60 and libtest - CENTI_HALF <= seconds + MILLI_HALF,
          "selected libtest duration exceeds wrapper/deadline")
    # All reserved markers, including malformed prefix whitespace, must reside
    # only inside that exact stderr frame. No forged second run can be hidden.
    check([line for line in lines if reserved(line)] == [line for line in contents if reserved(line)],
          "native markers outside exact selected test")
    return contents, seconds, suite_seconds, libtest


def mode_trace(raw: bytes, mode: str, registration: str, expected_passed, listed: int, filtered_out: int):
    check(mode in MODES, "unknown native mode")
    backend, default, cases, total, skipped = MODES[mode]
    expected = parse_inventory(registration, default_features=default)
    check(len(expected) == cases, "wrong reviewed inner inventory size")
    contents, seconds, suite_seconds, libtest = invocation(
        raw, total=total, skipped=skipped, listed=listed, skipped_binaries=0,
        test=AGGREGATE, filtered_out=filtered_out, expected_passed=expected_passed)
    result = verify_trace("\n".join(contents).encode(), expected, backend, default, libtest)
    result["raw_trace_sha256"] = hashlib.sha256(raw).hexdigest()
    result["aggregate_seconds"] = float(seconds)
    result["outer_suite_seconds"] = float(suite_seconds)
    return result


def isolated_trace(raw: bytes, backend: str, listed: int, skipped_binaries: int):
    contents, seconds, _, libtest = invocation(
        raw, total=1, skipped=33, listed=listed, skipped_binaries=skipped_binaries,
        test=ISOLATED, filtered_out=33, expected_passed=(ISOLATED,))
    phases, adapter = qr_trace(contents, backend)
    check(Decimal(sum(phases.values())) / 1000 <= libtest + CENTI_HALF,
          "isolated QR partial durations exceed enclosing libtest")
    return {"adapter": adapter, "seconds": float(seconds), "qr_phases_ms": phases,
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
    filtered_out = sum(binary == AGGREGATE[0] for binary, _, _, _ in reviewed.cases) - 1
    result = mode_trace(raw, mode, registration, passed, len(reviewed.binaries), filtered_out)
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
    check(all(status in {"listed", "skipped"} for _,_,_,status in reviewed.binaries)
          and all(reason in {"", "ignored", "expression"} for _,_,_,reason in reviewed.cases),
          "unsupported ignored-only suite status")
    listed = sum(status == "listed" for _,_,_,status in reviewed.binaries)
    check(listed == 1 and any(binary == ISOLATED[0] and status == "listed"
                             for binary,_,_,status in reviewed.binaries),
          "wrong ignored-only binary selection")
    result = isolated_trace(raw, backend, listed, len(reviewed.binaries) - listed)
    result["full_nextest_listing_sha256"] = sha
    return result
