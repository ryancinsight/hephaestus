"""Direct balanced ordering, malformed marker, and nonqualifying controls."""
import unittest
import re
from pathlib import Path
from .null_control import SHAPES, MODES, ORDER, MODE_ORDER, ROUTES, begin, end, observations


class NullControls(unittest.TestCase):
    def fixture(self):
        blocks = []
        for m, n, reps in SHAPES:
            shape = f"{m}x{n}"
            rows = [f"qr-null shape={shape} control={MODES[mode_index]} pair={pair} role={role} route={ROUTES[MODES[mode_index]][role]} sample={sample} submit_ns=100000 wait_ns={1000000 if role == 0 else 1200000} requests=0"
                    for pair, order in enumerate(ORDER) for mode_index in MODE_ORDER[pair]
                    for role in order for sample in range(reps)]
            cold = [f"qr-null shape={shape} cold={route} submit_ns=100000 wait_ns=1000000 requests=0"
                    for route in ("historical", "selected", "alias")]
            blocks.append([begin(shape), *cold, *rows, end(shape)])
        return blocks

    def evaluate(self, markers):
        return observations("\n".join(markers).encode())

    def test_null_ratio_does_not_qualify_ab(self):
        result = self.evaluate(sum(self.fixture(), []))
        self.assertEqual(list(result), ["70x35", "255x9", "256x9"])
        for (m, n, reps) in SHAPES:
            shape = result[f"{m}x{n}"]
            self.assertEqual(list(shape["null_observations"]), list(MODES))
            self.assertEqual(shape["storage_pool_requests"], 0)
            self.assertTrue(all(len(v["samples"]) == 8 * reps for v in shape["null_observations"].values()))
            self.assertTrue(all(v["median_wait_ratio"] == 1.2 for v in shape["null_observations"].values()))
        self.assertNotIn("release_eligible", result)

    def test_williams_balance_and_routes(self):
        self.assertEqual(set(MODE_ORDER[0]), set(range(4)))
        self.assertEqual(len({(a, b) for row in MODE_ORDER for a, b in zip(row, row[1:])}), 12)
        self.assertTrue(all(set(column) == set(range(4)) for column in zip(*MODE_ORDER)))
        self.assertTrue(all(order.count(0) == order.count(1) == 1 for order in ORDER))
        rows = sum(self.fixture(), [])
        with self.assertRaises(ValueError):
            self.evaluate([*rows[:4], rows[4].replace("route=historical", "route=alias"), *rows[5:]])
        with self.assertRaises(ValueError):
            self.evaluate([rows[0], rows[1].replace("cold=historical", "cold=alias"), *rows[2:]])
        with self.assertRaises(ValueError):
            self.evaluate([rows[0], rows[1].replace("requests=0", "requests=1"), *rows[2:]])

    def test_exact_native_shape_scope(self):
        root = Path(__file__).resolve().parents[2]
        rust = (root / "crates/hephaestus-wgpu/src/application/decomposition/qr/tests/q_tile/null_control.rs").read_text()
        scope = re.search(r"for \(m, n, repetitions\) in \[(.*?)\] \{", rust, re.S).group(1)
        self.assertEqual(tuple(tuple(map(int, match)) for match in re.findall(r"\((\d+), (\d+), (\d+)\)", scope)), SHAPES)

    def test_draft_only_exact_route(self):
        root = Path(__file__).resolve().parents[2]
        workflow = (root / ".github/workflows/qr-null-control.yml").read_text()
        triggers = workflow.split("\non:\n", 1)[1].split("\npermissions:", 1)[0]
        self.assertEqual(re.findall(r"^  ([a-z_]+):", triggers, re.M), ["pull_request"])
        base = re.search(r'^    branches: \["([^"]+)"\]$', triggers, re.M).group(1)
        self.assertEqual(base, "codex/qr-portable-current-lock-diagnostic-owner728-709")
        guard = re.search(r"^    if: (.+)$", workflow, re.M).group(1).split(" && ")
        self.assertEqual(guard, [
            "github.event.pull_request.base.sha == '7b4be42b73af9edfb6a60bcd855d3286ca3babf5'",
            "github.repository == 'ryancinsight/hephaestus'",
            "github.event.pull_request.draft",
            "github.event.pull_request.base.ref == 'codex/qr-portable-current-lock-diagnostic-owner728-709'",
            "github.event.pull_request.head.repo.full_name == github.repository",
            "github.event.pull_request.head.ref == 'codex/qr-null-timing-owner728-709'",
        ])
        self.assertNotIn("id-token:", workflow)
        self.assertNotIn("contents: write", workflow)
        self.assertNotIn("crates-publish", workflow)
        self.assertNotIn("scripts/qualify_q_tile.py", workflow)
        self.assertIn('python3 -B "$GITHUB_WORKSPACE/candidate/scripts/qualify_q_null.py"', workflow)

    def test_exact_order_and_measurement(self):
        blocks = self.fixture()
        rows = sum(blocks, [])
        example = rows[4]
        for bad in (rows[:-1], [*rows[:3], rows[4], rows[3], *rows[5:]],
                    [*rows, example], [*rows, example.replace("requests=0", "requests=invalid")],
                    [*rows[:4], example.replace("requests=0", "requests=1"), *rows[5:]],
                    [row.replace("wait_ns=1000000", "wait_ns=1") for row in rows],
                    sum(reversed(blocks), []), sum([blocks[0], blocks[2], blocks[1]], []),
                    sum([blocks[0], blocks[1], blocks[1]], []),
                    [*rows[:4], example.replace("shape=70x35", "shape=255x9"), *rows[5:]]):
            with self.subTest(size=len(bad)), self.assertRaises(ValueError):
                self.evaluate(bad)
        for altered in (
            " " + example, example + " ", "\x1b[32m" + example,
            example + "\r", example.replace("pair=0", "pair=00"),
            example.replace("requests=0", "requests=00"),
            example.replace("pair=0", "pair=٠"),
            example.replace("qr-null ", "qr-null: "),
            example.replace("qr-null ", "qr-null="),
            example.replace("qr-null ", "qr-null\t"),
        ):
            with self.subTest(altered=altered), self.assertRaises(ValueError):
                self.evaluate([*rows[:4], altered, *rows[5:]])
            # An otherwise complete stream must not hide malformed extras.
            with self.assertRaises(ValueError):
                self.evaluate([*rows, altered])
        self.evaluate(["unrelated qr-tile phase=0", *rows])
        for bad in ([rows[0], *rows], [*rows, rows[-1]], rows[1:],
                    [" " + rows[0], *rows[1:]], [*rows[:-1], rows[-1] + " "],
                    [rows[0].replace("qr-null ", "qr-null: "), *rows[1:]]):
            with self.assertRaises(ValueError):
                self.evaluate(bad)


if __name__ == "__main__":
    unittest.main()
