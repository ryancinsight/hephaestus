"""Shared-provider boundary and exact private artifact identity for draft capture."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import types

from .adapter import check
from .inventory import unique, reject_number

ATLAS_PIN = "8ca6434e3627879b75ddefe9ea76d02091716078"
BASE = "f4f49c847de08d46895ac9887a332dce8be64c0c"
LOCK_SHA = "e2e3ff16a8df399c45508baf178331ba40a08e0a97707061bdb419785b9f71a7"
REGISTRATION_SHA = "5f6f4c4f3b93c29163a968c4ff81616bcc9f9bc40fd5c89eb18407c5015daa30"
NEXTEST_CONFIG_SHA = "eb340809ea7ae91d97c83bdb8d71ef6b40cb4252a1b59723e0070b11f1a306ba"
WORKFLOW = ".github/workflows/native-receipt-draft.yml"
REGISTER = "crates/hephaestus-wgpu/tests/contract_case_registry.rs"
RUST = "1.95.0"
REGISTRY = "registry+https://github.com/rust-lang/crates.io-index"


def canonical(path: Path, kind: str):
    check(path.is_absolute() and path.resolve(strict=True) == path, f"noncanonical/linked {path}")
    check((kind == "dir" and path.is_dir()) or (kind == "file" and path.is_file() and path.stat().st_nlink == 1),
          f"unexpected path kind: {path}")
    return path


def fresh(path: Path):
    canonical(path.parent,"dir")
    path.mkdir(mode=0o700)
    return canonical(path,"dir")


def digest(path: Path):
    with canonical(path,"file").open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def git(root: Path,*args: str,input: bytes | None = None):
    env={k:v for k,v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_CONFIG_NOSYSTEM="1",GIT_CONFIG_GLOBAL=os.devnull,GIT_NO_LAZY_FETCH="1")
    return subprocess.check_output(["git","--no-replace-objects","--no-optional-locks",
        "-c","core.fsmonitor=false","-C",str(root),*args],timeout=20,env=env,input=input)


def load_provider(root: Path):
    """Use exact already-reviewed Atlas bytes, not a second supervisor."""
    canonical(root,"dir")
    check(git(root,"rev-parse","HEAD").decode().strip()==ATLAS_PIN,"wrong Atlas helper revision")
    paths={"darwin_process":"scripts/darwin_process.py",
           "windows_process":"scripts/windows_process.py",
           "process_tree":"scripts/process_tree.py",
           "atlas_native_strict_checkout":".github/actions/crate-release-identity/strict_checkout.py"}
    modules={}
    for name,relative in paths.items():
        file=canonical(root/relative,"file")
        payload=git(root,"show",f"{ATLAS_PIN}:{relative}")
        check(file.read_bytes()==payload and name not in sys.modules,"wrong or preloaded Atlas helper")
        module=types.ModuleType(name)
        module.__file__=str(file)
        sys.modules[name]=module
        exec(compile(payload,str(file),"exec"),module.__dict__)
        modules[name]=module
    return modules["process_tree"],modules["atlas_native_strict_checkout"]


def source(root: Path,revision: str,strict):
    canonical(root,"dir")
    check(re.fullmatch(r"[0-9a-f]{40}",revision) is not None and
          not any(k.startswith("GIT_") and k not in {"GIT_PAGER","GIT_TERMINAL_PROMPT"} for k in os.environ),
          "ambient Git selection or invalid source revision")
    strict.strict_checkout(root,revision,required=("Cargo.toml","Cargo.lock",".config/nextest.toml",REGISTER,WORKFLOW))
    check(git(root,"rev-parse","HEAD").decode().strip()==revision and
          git(root,"remote","get-url","origin").decode().strip().casefold() in {
              "https://github.com/ryancinsight/hephaestus","https://github.com/ryancinsight/hephaestus.git"},
          "wrong draft source identity")
    # Exact base manifest/lock identity before any Cargo execution. The locked
    # graph was source-reviewed: all registry sources official, no Apollo.
    check(git(root,"merge-base",BASE,revision).decode().strip()==BASE,"draft is not based on exact reviewed master")
    changed=git(root,"diff","--name-only","-z",BASE,revision).decode().split("\0")
    allowed_tests = {
        "crates/hephaestus-wgpu/tests/contracts.rs",
        "crates/hephaestus-wgpu/tests/f64_capability.rs",
        "crates/hephaestus-wgpu/tests/dense_vector_contracts.rs",
        "crates/hephaestus-wgpu/tests/dot_contracts.rs",
        "crates/hephaestus-wgpu/tests/retained_reduction_contracts.rs",
    }
    check(all(not path or path in allowed_tests or path in {WORKFLOW,"docs/native-evidence-pilot-709.md"}
              or path.startswith("scripts/native_receipt/") for path in changed),
          "changed source scope requires separately reviewed draft")
    check(digest(root/"Cargo.lock")==LOCK_SHA and digest(root/".config/nextest.toml")==NEXTEST_CONFIG_SHA
          and digest(root/REGISTER)==REGISTRATION_SHA,"locked or registered case identity changed")
    return {"source":revision,"tree":git(root,"rev-parse","HEAD^{tree}").decode().strip(),
            "lock_sha256":LOCK_SHA,"config_sha256":NEXTEST_CONFIG_SHA,"registration_sha256":REGISTRATION_SHA,
            "workflow_sha256":digest(root/WORKFLOW),"atlas_provider":ATLAS_PIN}


def strict_json(data):
    return json.loads(data,object_pairs_hook=unique,parse_constant=reject_number,parse_float=reject_number)


def binary_receipts(raw: bytes,target: Path,build: Path,host: str,package_ids: dict[str,str],root: Path):
    doc=strict_json(raw)
    meta=doc["rust-build-meta"]
    check(Path(meta["target-directory"])==target and Path(meta["build-directory"])==build
          and meta["target-platform"]==host,"wrong private nextest native build identity")
    canonical(target,"dir")
    canonical(build,"dir")
    check(target!=build and not target.is_relative_to(build) and not build.is_relative_to(target),
          "overlapping nextest build roots")
    result={}
    seen=set()
    for identity,suite in doc["rust-suites"].items():
        name=suite["binary-name"]
        owner=suite["package-name"]
        path=Path(suite["binary-path"])
        check(type(name) is str and re.fullmatch(r"[A-Za-z0-9_-]+",name) is not None
              and suite["binary-id"]==identity and suite["package-id"]==package_ids[owner]
              and Path(suite["cwd"])==root/"crates"/owner
              and identity==(owner if suite["kind"]=="lib" else f"{owner}::{name}")
              and suite["build-platform"]=="target" and suite["kind"] in {"lib","test"}
              and path.parent==build/host/"debug"/"deps"
              and re.fullmatch(re.escape(name.replace("-","_"))+r"-[0-9a-f]{16}",path.name) is not None,
              "binary outside exact owned native role/profile or wrong identity")
        canonical(path,"file")
        stat=path.stat()
        inode=(stat.st_dev,stat.st_ino)
        check(inode not in seen and os.access(path,os.X_OK),"shared or nonexecutable test artifact")
        seen.add(inode)
        result[identity]={"path":str(path),"sha256":digest(path),"device":stat.st_dev,"inode":stat.st_ino,
                          "package_id":suite["package-id"],"target":name}
    check(bool(result),"empty native binary inventory")
    return result


def compiler_receipts(raw: bytes,mode: str,package_ids: dict[str,str],targets: dict):
    """Bind actual Cargo compiler profile/features/source to the native executables."""
    selected_ids=set(package_ids.values())
    wanted={
        "hephaestus-wgpu": [] if mode=="metal-no-default" else
            ["decomposition","default","mnemosyne-memory","parallel","sparse"],
        "hephaestus-metal":["decomposition","default","mnemosyne-memory","parallel"],
    }
    inverse={value:key for key,value in package_ids.items()}
    result={}
    for line in raw.splitlines():
        item=strict_json(line)
        if (item.get("reason")!="compiler-artifact" or item.get("package_id") not in selected_ids
                or item["profile"].get("test") is not True):
            continue
        name=item["target"]["name"]
        kind=item["target"]["kind"]
        owner=inverse[item["package_id"]]
        check(kind in (["lib"],["test"]),"unexpected selected compiler test target")
        identity=owner if kind==["lib"] else f"{owner}::{name}"
        check(identity not in result and targets.get(identity)==item["target"]["src_path"]
              and type(item["features"]) is list and sorted(item["features"])==wanted[owner]
              and item["fresh"] is False and isinstance(item["executable"],str),
              "wrong compiler source, features, target or freshness")
        profile=item["profile"]
        check("debuginfo" in profile and (profile["debuginfo"] is None or
              type(profile["debuginfo"]) is int and profile["debuginfo"]==0)
              and profile["opt_level"]=="0" and profile["debug_assertions"] is True
              and profile["overflow_checks"] is True,"wrong native test compiler profile")
        path=canonical(Path(item["executable"]),"file")
        stat=path.stat()
        result[identity]={"path":str(path),"sha256":digest(path),"device":stat.st_dev,"inode":stat.st_ino,"features":item["features"],
                          "profile":profile,"source":item["target"]["src_path"]}
    check(bool(result),"missing actual selected native compiler artifacts")
    return result


def bind_compiler_artifacts(compiled: dict,listed: dict):
    check(set(compiled)==set(listed),"compiled and nextest binary inventories differ")
    for identity in listed:
        check(all(compiled[identity][key]==listed[identity][key] for key in ("path","sha256","device","inode")),
              "compiled and nextest native binary identity differs")


def verify_local_merge_context(root: Path,context: dict):
    """Inspect the event's exact merge object if already local; never fetch it.

    Checkout intentionally holds only the PR head. A merge object can be out
    of that ancestry. The diagnostic still explicitly records unverified
    observed values, and only a later independent official observer can
    authenticate the completed run.
    """
    merge=context["reported_merge_sha"]
    check(re.fullmatch(r"[0-9a-f]{40}",merge) is not None
          and context["reported_workflow_sha"]==merge
          and context["head"]!=merge and context["base"]==BASE,
          "inconsistent local merge context")
    result=dict(context,official_run_identity_verified=False,official_job_id_verified=False)
    # GIT_NO_LAZY_FETCH and no alternate object checkout are enforced by git().
    # Batch-check distinguishes a missing object from an unexpected Git error;
    # only a genuine missing object permits an explicitly unverified record.
    object_kind=git(root,"cat-file","--batch-check=%(objectname) %(objecttype)",
                    input=(merge+"\n").encode("ascii")).decode().strip()
    if object_kind==f"{merge} missing":
        result["local_merge_object_status"]="not_available_no_fetch"
        result["merge_parent_workflow_locally_verified"]=False
        return result
    check(object_kind==f"{merge} commit","reported merge object is not a commit")
    parents=git(root,"rev-list","--parents","-n","1",merge).decode().split()
    check(parents==[merge,BASE,context["head"]],"reported merge object has wrong exact parents")
    tree=git(root,"rev-parse",f"{merge}^{{tree}}").decode().strip()
    check(tree==git(root,"rev-parse",f"{context['head']}^{{tree}}").decode().strip(),
          "reported merge tree is not the exact candidate tree")
    payload=git(root,"show",f"{merge}:{WORKFLOW}")
    check(payload==git(root,"show",f"{context['head']}:{WORKFLOW}")
          and hashlib.sha256(payload).hexdigest()==digest(root/WORKFLOW),
          "reported workflow blob is not the exact candidate workflow")
    result["merge_parent_workflow_locally_verified"]=True
    result["local_merge_object_status"]="validated_parents_tree_workflow"
    result["local_merge_tree"]=tree
    result["local_merge_workflow_sha256"]=hashlib.sha256(payload).hexdigest()
    return result
