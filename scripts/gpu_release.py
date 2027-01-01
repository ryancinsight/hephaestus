"""Read-only exact-revision gate. No stored token, inferred success or cross-SHA reuse."""
import json
import os
from pathlib import Path
import re
import subprocess
import time
from urllib.request import Request, urlopen

REPO = "ryancinsight/hephaestus"
WORKFLOWS = {
    ".github/workflows/wgpu.yml": (
        "WGPU Backend", "WGPU feature and software-adapter contracts",
        ["Check WGPU feature surfaces", "Verify bounded WGPU progress controls",
         "Run WGPU warning-denied contracts and docs"],
    ),
    ".github/workflows/metal.yml": (
        "Metal Backend", "macOS Metal contracts",
        ["Check Metal feature surfaces", "Run Metal warning-denied contracts and docs"],
    ),
}
RECEIPT = "Verify complete mandatory GPU evidence"


def require(value, message):
    if not value:
        raise ValueError(message)


def selected(event, payload, ref):
    if event in ("push", "schedule"):
        require(ref == "refs/heads/master" and not payload.get("deleted"), "wrong branch")
        return True
    if event == "workflow_dispatch":
        return False  # shared workflow validates only
    require(event == "release" and payload["action"] == "published", "unexpected event")
    release = payload["release"]
    tag = release["tag_name"]
    require(ref == "refs/tags/" + tag, "wrong release ref")
    if not tag.startswith(("crate-hephaestus-wgpu-v", "crate-hephaestus-metal-v")):
        return False
    # The pinned legacy Atlas publisher checks out the tag again. A mutable
    # tag cannot bind those later checkouts to the qualified object.
    require(release.get("immutable") is True, "GPU release tags must be immutable")
    return True


def fetch(path):
    request = Request("https://api.github.com/repos/" + REPO + "/actions/" + path,
                      headers={"Accept": "application/vnd.github+json",
                               "Authorization": "Bearer " + os.environ["GH_TOKEN"]})
    with urlopen(request, timeout=20) as response:
        limit = 2 * 1024 * 1024
        data = response.read(limit + 1)
        require(len(data) <= limit, "oversized workflow response")
        return json.loads(data)


def inspect(sha, get):
    require(re.fullmatch("[0-9a-f]{40}", sha), "invalid SHA")
    listing = get(f"runs?event=push&branch=master&head_sha={sha}&per_page=100")
    runs = listing["workflow_runs"]
    require(len(runs) == listing["total_count"] <= 100, "incomplete workflow page")
    receipts = []
    for path, (workflow, name, steps) in WORKFLOWS.items():
        matches = [r for r in runs if r["path"] == path]
        if not matches:
            continue
        require(len(matches) == 1, f"ambiguous {workflow} runs")
        run = matches[0]
        require(run["head_sha"] == sha and run["event"] == "push" and
                run["head_branch"] == "master" and run["name"] == workflow and
                run["repository"]["full_name"] == run["head_repository"]["full_name"] == REPO
                and run["run_attempt"] == 1, f"wrong {workflow} identity or retry")
        if run["status"] in ("queued", "in_progress", "pending", "waiting", "requested"):
            require(run["conclusion"] is None, "inconsistent run")
            continue
        require(run["status"] == "completed" and run["conclusion"] == "success",
                f"{workflow} did not pass")
        run_id = run["id"]
        require(type(run_id) is int and run_id > 0, "invalid run ID")
        jobs = get(f"runs/{run_id}/attempts/1/jobs?per_page=100")
        require(len(jobs["jobs"]) == jobs["total_count"] == 1, "unexpected job inventory")
        job = jobs["jobs"][0]
        require(job["head_sha"] == sha and job["run_id"] == run_id and job["run_attempt"] == 1
                and job["workflow_name"] == workflow and job["name"] == name
                and job["status"] == "completed" and job["conclusion"] == "success",
                f"invalid {name} job")
        required = ["Check out Hephaestus", *steps, RECEIPT]
        require([s["name"] for s in job["steps"] if s["name"] in required] == required,
                f"missing or duplicate {workflow} step")
        require(all(s["status"] == "completed" and s["conclusion"] == "success"
                    for s in job["steps"] if s["name"] in required), "step did not pass")
        receipts.append((workflow, run_id, job["id"]))
    return receipts


def wait_for_both(sha, get=fetch, tries=160, sleep=time.sleep):
    for attempt in range(tries):
        receipts = inspect(sha, get)
        if len(receipts) == len(WORKFLOWS):
            require(len({r[1] for r in receipts}) == len({r[2] for r in receipts}) == 2,
                    "duplicate receipt")
            return receipts
        if attempt + 1 < tries:
            sleep(30)
    raise TimeoutError("missing exact-revision GPU evidence")


if __name__ == "__main__":
    require(os.environ["GITHUB_REPOSITORY"] == REPO, "wrong repository")
    sha = os.environ["GITHUB_SHA"]
    actual = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    require(actual == sha, "checkout does not match triggering revision")
    payload = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
    if selected(os.environ["GITHUB_EVENT_NAME"], payload, os.environ["GITHUB_REF"]):
        for backend, run, job in wait_for_both(sha):
            print(f"{sha} {backend} https://github.com/{REPO}/actions/runs/{run}/job/{job}")
        with open(os.environ["GITHUB_OUTPUT"], "a") as out:
            print("qualified=" + sha, file=out)
    else:
        print("Outside GPU publish scope")
