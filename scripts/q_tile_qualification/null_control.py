"""Fail-closed parsing of null timing observations, never an A/B gate."""
import re
import statistics

MODES = ("old-same", "selected-same", "old-distinct", "selected-distinct")
ORDER = ((0, 1), (1, 0), (1, 0), (0, 1))
MODE_ORDER = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))
ROUTES = {
    "old-same": ("historical", "historical"),
    "selected-same": ("selected", "selected"),
    "old-distinct": ("historical", "alias"),
    "selected-distinct": ("selected", "alias"),
}
SHAPES = ((70, 35, 64), (255, 9, 16), (256, 9, 16))
INTEGER = r"(0|[1-9][0-9]*)"
SAMPLE = re.compile(
    r"qr-null shape=(70x35|255x9|256x9) control=(old-same|selected-same|old-distinct|selected-distinct)"
    + f" pair={INTEGER} role={INTEGER} route=(historical|selected|alias)"
    + "".join(f" {field}={INTEGER}" for field in
              ("sample", "submit_ns", "wait_ns", "requests"))
)
COLD = re.compile(r"qr-null shape=(70x35|255x9|256x9) cold=(historical|selected|alias)"
                  + "".join(f" {field}={INTEGER}" for field in
                            ("submit_ns", "wait_ns", "requests")))


def begin(shape: str) -> str:
    return f"qr-null shape={shape} cache=three-distinct-initialized-cells"


def end(shape: str) -> str:
    return f"qr-null shape={shape} cache=three-original-cells-retained"


def observations(stderr: bytes) -> dict:
    # The exact direct libtest stderr has no output envelope on eprintln.
    # Preserve every raw character (including CR and ANSI); any namespace
    # mention that is not an exact marker fails closed. Each shape's entire
    # independent block must occur in the original order.
    markers = [line for line in stderr.decode("utf-8").split("\n") if "qr-null" in line]
    position = 0
    shapes = {}
    for m, n, reps in SHAPES:
        shape = f"{m}x{n}"
        row_count = len(MODES) * len(ORDER) * 2 * reps
        block = markers[position:position + row_count + 5]
        if len(block) != row_count + 5 or block[0] != begin(shape) or block[-1] != end(shape):
            raise ValueError("missing or misordered exact null cache-cell framing")
        cold = {}
        for route, line in zip(("historical", "selected", "alias"), block[1:4]):
            record = COLD.fullmatch(line)
            if record is None or record.group(1, 2) != (shape, route):
                raise ValueError("missing or misordered cold route")
            submit, wait, requests = map(int, record.groups()[2:])
            if submit == 0 or wait == 0:
                raise ValueError("missing cold timing")
            cold[route] = {"submit_ns": submit, "wait_ns": wait, "requests": requests}
        result = shape_observations(shape, reps, block[4:-1])
        if any(v["requests"] != result["storage_pool_requests"] for v in cold.values()):
            raise ValueError("cold storage-pool request differs from warmed observations")
        shapes[shape] = {**result, "cold": cold}
        position += row_count + 5
    if position != len(markers):
        raise ValueError("extra null measurement markers")
    return shapes


def shape_observations(shape: str, reps: int, markers: list[str]) -> dict:
    rows = []
    for line in markers:
        match = SAMPLE.fullmatch(line)
        if match is None or match[1] != shape:
            raise ValueError("malformed or foreign-shape null measurement")
        _, mode, pair, role, route, *numbers = match.groups()
        pair, role = int(pair), int(role)
        if role not in (0, 1) or route != ROUTES[mode][role]:
            raise ValueError("wrong source route for null sample")
        rows.append((mode, pair, role, *map(int, numbers)))
    expected = [(MODES[mode_index], pair, role, sample)
                for pair, order in enumerate(ORDER) for mode_index in MODE_ORDER[pair]
                for role in order for sample in range(reps)]
    if [row[:4] for row in rows] != expected:
        raise ValueError("wrong global balanced null sample inventory")
    requests = rows[0][6]
    if any(row[6] != requests for row in rows):
        raise ValueError("null storage-pool request count differs within shape")
    results = {}
    for mode in MODES:
        actual = [row for row in rows if row[0] == mode]
        pairs = []
        for pair in range(4):
            a, b = ([row for row in actual if row[1:3] == (pair, role)] for role in (0, 1))
            submit = [sum(row[4] for row in side) for side in (a, b)]
            wait = [sum(row[5] for row in side) for side in (a, b)]
            if min(wait) < 5_000_000:
                raise ValueError("insufficient null pair measurement window")
            pairs.append({"submit_totals_ns": submit, "wait_totals_ns": wait,
                          "wait_ratio": wait[1] / wait[0],
                          "total_ratio": (submit[1] + wait[1]) / (submit[0] + wait[0])})
        results[mode] = {
            "routes": ROUTES[mode],
            "pairs": pairs,
            "median_wait_ratio": statistics.median(pair["wait_ratio"] for pair in pairs),
            "median_total_ratio": statistics.median(pair["total_ratio"] for pair in pairs),
            "samples": actual,
        }
    return {"storage_pool_requests": requests, "null_observations": results}
