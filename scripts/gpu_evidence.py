"""Check the successful nextest output before a backend job can attest its revision."""
from pathlib import Path
import re
import sys

AGGREGATE = "integration_contract_cases_share_process_devices"
ISOLATED = "contract::qr::isolated_qr_accumulated_q"
PHASES = ["factor", "submit-q", "host-q", "wait-and-download-q", "compare-q"]


def require(value, reason):
    if not value:
        raise ValueError(reason)


def verify(text, backend):
    require(backend in {"Vulkan", "Metal"}, "unexpected backend")
    text = re.sub(r"\x1b\[[0-9;]*m", "", text)
    minimal = backend == "Metal"
    sizes = ([192] if minimal else []) + [241, 241]
    # Mandatory suite, isolated QR, then one fresh-process repeat of the
    # aggregate. Each command must succeed on its first invocation.
    passes = re.findall(
        r"\bPASS\s+\[[^\n]+?\][^\n]*?hephaestus-wgpu::contracts (\S+)", text
    )
    require([p for p in passes if p in (AGGREGATE, ISOLATED)] ==
            [AGGREGATE] * (len(sizes) - 1) + [ISOLATED, AGGREGATE], "test sequence")
    require("RETRY" not in text and "FLAKY" not in text, "retry detected")
    adapters = re.findall(
        r"(?:wgpu-contract device end elapsed_ms=\d+|accumulated Q) adapter=(.+)", text
    )
    require(len(adapters) == len(sizes) + 3 and len(set(adapters)) == 1, "adapter mismatch")
    require("backend: " + backend + "," in adapters[0], "backend mismatch")
    if not minimal:
        require("llvmpipe" in adapters[0] and "device_type: Cpu" in adapters[0],
                "Linux requires the software Vulkan adapter")
    trace = re.findall(r"wgpu-contract (\d+)/(\d+) (begin|end) (\S+)([^\n]*)", text)
    require(len(trace) == 2 * sum(sizes), "incomplete case trace")
    names = []
    cursor = 0
    for size in sizes:
        order = []
        for ordinal in range(1, size + 1):
            start, end = trace[cursor:cursor + 2]
            cursor += 2
            require(start[:3] == (str(ordinal), str(size), "begin") and not start[4].strip(),
                    "out-of-order case start")
            require(end[:4] == (start[0], start[1], "end", start[3]) and
                    re.fullmatch(r"elapsed_ms=\d+ failed=false", end[4].strip()),
                    "failed or unmatched case")
            order.append(start[3])
        require(len(set(order)) == size, "duplicate case")
        names.append(order)
    require(names[-1] == names[-2] and "contract::qr_accumulated_q_matches_host_reference"
            in names[-1], "aggregate inventory drift")
    require(not minimal or set(names[0]).issubset(names[-1]), "minimal inventory drift")
    summaries = re.findall(r"\[contract summary\] (\d+) cases in ([\d.]+) s", text)
    require([int(n) for n, _ in summaries] == sizes, "missing contract summary")
    phases = re.findall(r"wgpu-contract qr-q (\S+) (begin|end) (\S+)([^\n]*)", text)
    expected = [(shape, state, phase) for shape in ("70x35", "2048x129")
                for phase in PHASES for state in ("begin", "end")] * 3
    require([p[:3] for p in phases] == expected, "incomplete QR phases")
    for _, state, _, suffix in phases:
        require(re.fullmatch(r"elapsed_ms=\d+" if state == "end" else "", suffix.strip()),
                "invalid QR phase timing")
    return summaries


if __name__ == "__main__":
    log = Path(sys.argv[2])
    require(log.stat().st_size <= 16 * 1024 * 1024, "excessive contract log")
    print("Verified mandatory GPU evidence", sys.argv[1], verify(log.read_text(), sys.argv[1]))
