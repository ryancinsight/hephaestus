"""Offline negative controls and structural checks for the real publisher routes."""
import copy
import json
from pathlib import Path
import unittest

import yaml

import gpu_evidence as trace
import gpu_release as gate

SHA = "a" * 40
ROOT = Path(__file__).resolve().parents[1]


def workflow(name):
    return yaml.safe_load((ROOT / f".github/workflows/{name}.yml").read_text())


def replies():
    runs, pages = [], {}
    passed = {"status": "completed", "conclusion": "success"}
    for i, (path, (workflow_name, job, required)) in enumerate(gate.WORKFLOWS.items(), 1):
        repo = {"full_name": gate.REPO}
        ident = dict(passed, head_sha=SHA, run_attempt=1)
        runs.append(dict(ident, id=i, name=workflow_name, path=path, repository=repo,
                         head_repository=repo, event="push", head_branch="master"))
        steps = ["Check out Hephaestus", *required, gate.RECEIPT]
        item = dict(ident, name=job, id=i + 100, run_id=i, workflow_name=workflow_name,
                    steps=[dict(passed, name=n) for n in steps])
        pages[i] = {"total_count": 1, "jobs": [item]}
    return {"total_count": 2, "workflow_runs": runs}, pages


def client(listing, pages):
    def get(path):
        if path == f"runs?event=push&branch=master&head_sha={SHA}&per_page=100":
            return listing
        for i in pages:
            if path == f"runs/{i}/attempts/1/jobs?per_page=100":
                return pages[i]
        raise AssertionError(path)
    return get


class Release(unittest.TestCase):
    def test_exact_original_only(self):
        self.assertEqual(len(gate.inspect(SHA, client(*replies()))), 2)
        for layer, mutations in [
            ("run", dict(head_sha="b"*40, event="pull_request", head_branch="review",
                         name="other", run_attempt=2, conclusion="failure",
                         head_repository={"full_name": "other/fork"})),
            ("job", dict(head_sha="b"*40, run_id=8, run_attempt=2, name="similar",
                         workflow_name="wrong", conclusion="skipped")),
            ("step", dict(name="missing", conclusion="cancelled", status="in_progress")),
        ]:
            for key, value in mutations.items():
                with self.subTest(layer=layer, key=key), self.assertRaises(ValueError):
                    listing, pages = replies()
                    job = pages[1]["jobs"][0]
                    target = {"run": listing["workflow_runs"][0], "job": job,
                              "step": job["steps"][-1]}[layer]
                    target[key] = value
                    gate.inspect(SHA, client(listing, pages))

    def test_missing_duplicate_partial_and_failed(self):
        for count in (1, 3):
            listing, pages = replies()
            listing["total_count"] = count
            get = client(listing, pages)
            with self.assertRaises(ValueError):
                gate.inspect(SHA, get)
            if count == 1:
                listing["workflow_runs"].pop()
                with self.assertRaises(TimeoutError):
                    gate.wait_for_both(SHA, get, tries=1)
            else:
                listing["workflow_runs"].append(copy.deepcopy(listing["workflow_runs"][0]))
                with self.assertRaises(ValueError):
                    gate.inspect(SHA, get)
        for outcome in ("skipped", "cancelled", "failure", "timed_out", "neutral", None):
            listing, pages = replies()
            listing["workflow_runs"][1]["conclusion"] = outcome
            with self.assertRaises(ValueError):
                gate.wait_for_both(SHA, client(listing, pages), sleep=self.fail)

    def test_wait_only_for_unfinished_work(self):
        listing, pages = replies()
        run = listing["workflow_runs"][1]
        run.update(status="in_progress", conclusion=None)

        def finish(_):
            run.update(status="completed", conclusion="success")

        self.assertEqual(len(gate.wait_for_both(SHA, client(listing, pages), 2, finish)), 2)

    def test_scope(self):
        for event in ("push", "schedule"):
            self.assertTrue(gate.selected(event, {}, "refs/heads/master"))
            with self.assertRaises(ValueError):
                gate.selected(event, {}, "refs/heads/other")
        self.assertFalse(gate.selected("workflow_dispatch", {}, "refs/heads/master"))
        for package in ("core", "host", "cuda", "rocm", "ir", "wgpu", "metal"):
            tag = f"crate-hephaestus-{package}-v0.52.0"
            payload = {"action": "published", "release": {"tag_name": tag, "immutable": True}}
            scoped = package in {"wgpu", "metal"}
            self.assertEqual(gate.selected("release", payload, "refs/tags/" + tag), scoped)
            payload["release"]["immutable"] = False
            if scoped:
                with self.assertRaises(ValueError):
                    gate.selected("release", payload, "refs/tags/" + tag)
            else:
                self.assertFalse(gate.selected("release", payload, "refs/tags/" + tag))

    def test_actual_release_graph(self):
        jobs = workflow("rust-release")["jobs"]
        self.assertEqual(jobs["gpu-evidence"]["permissions"],
                         {"contents": "read", "actions": "read"})
        self.assertEqual(jobs["publish"]["needs"], ["semver", "gpu-evidence"])
        expected = {
            "publish-core": ({"core"}, []),
            "publish-backends": ({"host", "cuda", "rocm", "ir"}, ["publish-core"]),
            "publish-wgpu": ({"wgpu"}, ["publish-backends", "gpu-evidence"]),
            "publish-metal": ({"metal"}, ["publish-wgpu", "gpu-evidence"]),
        }
        self.assertEqual({key for key, job in jobs.items()
                          if job.get("permissions", {}).get("id-token") == "write"},
                         set(expected) | {"publish"})
        for key, (names, needs) in expected.items():
            job = jobs[key]
            self.assertIn("/crates-publish-pending.yml@", job["uses"])
            self.assertEqual(set(json.loads(job["with"]["cohort-json"])),
                             {"hephaestus-" + name for name in names})
            self.assertEqual(job.get("needs", []), needs)
            self.assertEqual(job["with"]["semver-baseline-source"], "locked-registry")
            condition = "(github.event_name == 'push' || github.event_name == 'schedule')"
            if "gpu-evidence" in needs:
                condition += " && needs.gpu-evidence.outputs.qualified == github.sha"
            self.assertEqual(job["if"], condition)

    def test_actual_backend_steps(self):
        for path, (name, title, required) in gate.WORKFLOWS.items():
            data = workflow(Path(path).stem)
            self.assertEqual(data["name"], name)
            self.assertEqual(data[True]["push"], {"branches": ["master"]})
            job, = data["jobs"].values()
            self.assertEqual(job["name"], title)
            steps = {s.get("name"): s for s in job["steps"]}
            for step in ["Check out Hephaestus", *required, gate.RECEIPT]:
                self.assertNotIn("if", steps[step])
                self.assertNotIn("continue-on-error", steps[step])
            commands = steps[required[-1]]["run"]
            self.assertIn("set -euo pipefail", commands)
            self.assertIn("scripts/check_qr_provider.py", commands)
            self.assertIn("git rev-parse HEAD", commands)
            self.assertIn("scripts/gpu_evidence.py", steps[gate.RECEIPT]["run"])
            self.assertEqual(commands.count("tee -a"), 4 if name == "Metal Backend" else 3)
            self.assertEqual(steps[required[-1]]["env"]["HEPHAESTUS_WGPU_REQUIRE_DEVICE"], "1")
            if name == "Metal Backend":
                self.assertEqual(steps[required[-1]]["env"]["HEPHAESTUS_METAL_REQUIRE_DEVICE"], "1")


def synthetic():
    adapter = 'Some(AdapterInfo { name: "llvmpipe", device_type: Cpu, backend: Vulkan, x })'
    qr = ["accumulated Q adapter=" + adapter]
    for shape in ["70x35", "2048x129"]:
        for phase in trace.PHASES:
            qr.extend([f"wgpu-contract qr-q {shape} begin {phase}",
                       f"wgpu-contract qr-q {shape} end {phase} elapsed_ms=3"])
    passed = "PASS [ 1.0s] (1/1) hephaestus-wgpu::contracts "
    full = [passed + trace.AGGREGATE, "wgpu-contract device end elapsed_ms=0 adapter=" + adapter]
    for i in range(1, 242):
        name = "contract::qr_accumulated_q_matches_host_reference" if i == 74 else f"case{i}"
        full.append(f"wgpu-contract {i}/241 begin {name}")
        if i == 74:
            full.extend(qr)
        full.append(f"wgpu-contract {i}/241 end {name} elapsed_ms=1 failed=false")
    full.append("[contract summary] 241 cases in 1.00 s")
    return "\n".join(full + [passed + trace.ISOLATED] + qr + full)


class Evidence(unittest.TestCase):
    def test_trace_controls(self):
        text = synthetic()
        trace.verify(text, "Vulkan")
        for source, replacement in [
            ("failed=false", "failed=true"), ("case2", "case9"), ("llvmpipe", "other"),
            ("end host-q", "end factor"), ("1/241 begin", "1/240 begin"),
            (trace.ISOLATED, "unrelated"), ("PASS", "FLAKY"), ("241 cases", "240 cases"),
        ]:
            with self.subTest(source=source), self.assertRaises(ValueError):
                trace.verify(text.replace(source, replacement, 1), "Vulkan")


if __name__ == "__main__":
    unittest.main()
