"""Read-only draft inventory discovery. This module cannot grant receipt trust."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import re
import tomllib

from .adapter import check
from .inventory import full_selection, isolated_selection, observe_listing
from .provenance import (BASE, REGISTER, REGISTRY, RUST, WORKFLOW, binary_receipts, bind_compiler_artifacts, compiler_receipts, canonical,
                         digest, fresh, load_provider, source, strict_json, verify_local_merge_context)
from .trace import AGGREGATE, ISOLATED, MODES, isolated_trace, mode_trace

HOST = {"vulkan":"x86_64-unknown-linux-gnu","metal":"aarch64-apple-darwin"}
ROUTES = {"vulkan":("wgpu-default","qr-isolated"),
          "metal":("metal-no-default","metal-default","qr-isolated")}
WGPU = ("--package","hephaestus-wgpu")
METAL = ("--package","hephaestus-metal")
IGNORED = ("--run-ignored","only","-E","binary(=contracts) & test(=contract::qr::isolated_qr_accumulated_q)")
RUN_ONLY = ("--no-tests","fail","--success-output","immediate")
MAX_CAPTURE = 16 * 1024 * 1024


def write(path: Path, data: bytes):
    with path.open("xb") as f:
        f.write(data)
    return digest(path)


def record(path: Path, data):
    return write(path,json.dumps(data,sort_keys=True,allow_nan=False).encode())


def selection(mode: str, host: str, listing: bool):
    check(mode in set(MODES)|{"qr-isolated"} and host in HOST.values(),"wrong pilot route")
    arguments=["nextest","list" if listing else "run",*WGPU,"--locked","--target",host]
    if mode=="metal-no-default":
        arguments.append("--no-default-features")
    elif mode=="metal-default":
        arguments.extend(METAL)
    elif mode=="qr-isolated":
        arguments.extend(IGNORED)
        if not listing:
            arguments.extend(RUN_ONLY)
    if listing:
        arguments.extend(("--message-format","json"))
    return arguments


def selected_trace(stdout: bytes,stderr: bytes):
    # Pinned nextest actual historical output: native protocol on stderr,
    # empty stdout, one existing Cargo Finished line and separator.
    check(not stdout.strip(),"unreviewed nextest stdout contents")
    lines=stderr.decode("utf-8").splitlines(keepends=True)
    starts=[i for i,line in enumerate(lines) if line.strip().startswith("Nextest run ID ")]
    check(len(starts)==1,"missing or ambiguous native start")
    preamble=[line.strip() for line in lines[:starts[0]] if line.strip()]
    check(len(preamble)==2 and re.fullmatch(r"Finished `test` profile \[unoptimized\] target\(s\) in [0-9]+\.[0-9]+s",preamble[0]) is not None
          and re.fullmatch(r"─+",preamble[1]) is not None,"unexpected native preamble")
    return "".join(lines[starts[0]:]).encode()


class Capturer:
    """One job-private checkout, role build and supervised process stream."""
    def __init__(self,root,revision,provider,strict,artifact,build,cargo_home,lane):
        self.root,self.revision,self.provider,self.strict=root,revision,provider,strict
        self.artifact,self.build_root,self.lane=artifact,build,lane
        self.host=HOST[lane]
        self.target=fresh(build/"target")
        self.build=fresh(build/"build")
        self.initial=source(root,revision,strict)
        # Minimal hosted environment, never copy the Actions runtime, GitHub
        # token, registry token, alternate Cargo/Rust flags or account secrets.
        self.env={k:os.environ[k] for k in ("PATH","HOME","USER","TMPDIR","TEMP","LANG","LC_ALL","RUSTUP_HOME")
                  if k in os.environ}
        self.env.update(CARGO_HOME=str(cargo_home),CARGO_TARGET_DIR=str(self.target),
                        CARGO_BUILD_BUILD_DIR=str(self.build),CARGO_INCREMENTAL="0",CARGO_PROFILE_TEST_DEBUG="0",
                        CARGO_TERM_COLOR="never",CARGO_REGISTRIES_CRATES_IO_PROTOCOL="sparse",
                        WGPU_BACKEND=lane,HEPHAESTUS_WGPU_REQUIRE_DEVICE="1",HEPHAESTUS_CONTRACT_TIMING="1",
                        PYTHONDONTWRITEBYTECODE="1")
        if lane=="metal":
            self.env["HEPHAESTUS_METAL_REQUIRE_DEVICE"]="1"
        else:
            self.env["RUSTFLAGS"]="-C link-arg=-fuse-ld=mold"
        record(artifact/"source.json",self.initial)

    def command(self,label,argv,*,timeout):
        record(self.artifact/f"{label}.command.json",
               {"argv":argv,"cwd":str(self.root),"env":self.env,"timeout_seconds":timeout})
        timeout_failure=None
        try:
            result=self.provider.run(argv,cwd=self.root,env=self.env,timeout=timeout,
                                     stdout_limit=MAX_CAPTURE,stderr_limit=MAX_CAPTURE)
            out,err,code=result.stdout,result.stderr,result.returncode
        except (self.provider.ProcessTreeTimeout,self.provider.ProcessTreeOutputLimit) as error:
            out,err,code=error.stdout or b"",error.stderr or b"",None
            timeout_failure=type(error).__name__
        check(isinstance(out,bytes) and isinstance(err,bytes),"uncaptured native process output")
        record(self.artifact/f"{label}.outcome.json",{"exit":code,"supervisor_failure":timeout_failure,
             "stdout_sha256":write(self.artifact/f"{label}.stdout",out),
             "stderr_sha256":write(self.artifact/f"{label}.stderr",err)})
        check(code==0 and timeout_failure is None,f"diagnostic command failed: {label}")
        return out,err

    def cargo(self,label,args,timeout=1200):
        return self.command(label,["cargo",f"+{RUST}",*args],timeout=timeout)

    def fingerprint(self):
        rust,_=self.command("rustc",["rustc",f"+{RUST}","-Vv"],timeout=30)
        cargo,_=self.cargo("cargo",["-V"],30)
        nextest,_=self.cargo("nextest-version",["nextest","--version"],30)
        check(rust.decode().startswith(f"rustc {RUST} ") and cargo.decode().startswith(f"cargo {RUST} ")
              and re.match(rb"cargo-nextest 0\.9\.140(?:\s|$)",nextest) is not None
              and [l for l in rust.decode().splitlines() if l.startswith("host: ")]==[f"host: {self.host}"],
              "wrong actual compiler or nextest toolchain")
        return {"rustc_sha256":hashlib.sha256(rust).hexdigest(),"cargo_sha256":hashlib.sha256(cargo).hexdigest(),
                "nextest_sha256":hashlib.sha256(nextest).hexdigest(),"native_host":self.host}

    def metadata(self,mode):
        raw,_=self.cargo("metadata",["metadata","--format-version","1","--locked"],300)
        obj=strict_json(raw)
        check(Path(obj["target_directory"])==self.target and Path(obj["build_directory"])==self.build
              and Path(obj["workspace_root"])==self.root,"foreign Cargo workspace/build root")
        lock=tomllib.loads((self.root/"Cargo.lock").read_text())
        known={(p["name"],p["version"],p.get("source")) for p in lock["package"]}
        check(all((p["name"],p["version"],p["source"]) in known and p["source"] in {None,REGISTRY}
                  for p in obj["packages"]),"unexpected resolved provider identity")
        # Existing current-master QR registry source check; do not recreate it.
        from scripts.check_qr_provider import verify
        verify(obj)
        names=["hephaestus-wgpu"]+(["hephaestus-metal"] if mode=="metal-default" else [])
        ids={}
        targets={}
        for name in names:
            members=[p for p in obj["packages"] if p["name"]==name and p["id"] in obj["workspace_members"]]
            check(len(members)==1 and members[0]["source"] is None and
                  Path(members[0]["manifest_path"])==self.root/"crates"/name/"Cargo.toml",
                  "wrong selected workspace package identity")
            ids[name]=members[0]["id"]
            for target in members[0]["targets"]:
                if target["kind"] not in (["lib"],["test"]):
                    continue
                identity=name if target["kind"]==["lib"] else f"{name}::{target['name']}"
                check(identity not in targets and Path(target["src_path"]).is_relative_to(self.root/"crates"/name),
                      "wrong exact selected Cargo test source")
                targets[identity]=target["src_path"]
        return ids,targets,hashlib.sha256(raw).hexdigest()

    def role(self,mode):
        check(mode in ROUTES[self.lane],"mode not in selected hosted lane")
        fingerprint=self.fingerprint()
        ids,targets,metadata_sha=self.metadata(mode)
        # Build the same test artifacts once with actual Cargo JSON; do not
        # rely on inferred features/profile or a path that merely looks native.
        compile_args=["test","--no-run","--message-format","json",*WGPU,"--locked","--target",self.host]
        if mode=="metal-no-default":
            compile_args.append("--no-default-features")
        elif mode=="metal-default":
            compile_args.extend(METAL)
        compiled_raw,_=self.cargo("compile-tests",compile_args)
        compiled=compiler_receipts(compiled_raw,mode,ids,targets)
        record(self.artifact/"compiler-receipts.json",compiled)
        listing,_=self.cargo("nextest-list-before",selection(mode,self.host,True))
        observed=observe_listing(listing,ids)
        record(self.artifact/"candidate-inventory.json",{
            "independently_reviewed":False,"projection":asdict(observed)})
        before=binary_receipts(listing,self.target,self.build,self.host,ids,self.root)
        bind_compiler_artifacts(compiled,before)
        record(self.artifact/"binaries-before.json",before)
        out,err=self.cargo("nextest-run",selection(mode,self.host,False))
        trace=selected_trace(out,err)
        write(self.artifact/"native-trace.log",trace)
        listing_after,_=self.cargo("nextest-list-after",selection(mode,self.host,True))
        after=binary_receipts(listing_after,self.target,self.build,self.host,ids,self.root)
        record(self.artifact/"binaries-after.json",after)
        check(listing==listing_after and before==after,"native test artifact/list changed during invocation")
        actual=diagnostic_observations(trace,mode,self.lane,observed,
                                      (self.root/REGISTER).read_text())
        # This records actual diagnostic observations and raw digests only.
        # An observed inventory compared with itself is NOT reviewed policy.
        record(self.artifact/"diagnostic-result.json",{"classification":"draft-native-inventory-observation",
             "independently_reviewed_inventory":False,"release_eligible":False,"mode":mode,
             "toolchain":fingerprint,"source":self.initial,"cargo_metadata_sha256":metadata_sha,
             "listing_sha256":hashlib.sha256(listing).hexdigest(),"observations":actual})


def diagnostic_observations(trace,mode,lane,observed,registration):
    check(lane in ROUTES and mode in ROUTES[lane],"wrong observed diagnostic lane")
    if mode=="qr-isolated":
        listed, skipped_binaries = isolated_selection(observed,ISOLATED)
        return isolated_trace(trace,"Vulkan" if lane=="vulkan" else "Metal",listed,skipped_binaries)
    _,_,_,total,expected_skips=MODES[mode]
    passed, listed, filtered = full_selection(observed,total,expected_skips,AGGREGATE[0])
    return mode_trace(trace,mode,registration,passed,listed,filtered,typed_f64=True)


def draft_context(event: dict, env: dict, revision: str, lane: str):
    """Record only the relevant draft event identities; not official receipt authority."""
    check(env.get("GITHUB_REPOSITORY")=="ryancinsight/hephaestus"
          and env.get("GITHUB_REPOSITORY_ID")=="1265425270"
          and env.get("GITHUB_EVENT_NAME")=="pull_request" and env.get("GITHUB_JOB")=="observe"
          and env.get("PILOT_BASE")==BASE and env.get("PILOT_HEAD")==revision and env.get("PILOT_LANE")==lane,
          "not the exact prospective draft context")
    repo=event["repository"]
    pr=event["pull_request"]
    head,base=pr["head"],pr["base"]
    check(type(repo["id"]) is int and repo["id"]==1265425270 and repo["full_name"]=="ryancinsight/hephaestus"
          and type(head["repo"]["id"]) is int and type(base["repo"]["id"]) is int
          and re.fullmatch(r"[0-9a-f]{40}",revision) is not None
          and pr["draft"] is True and head["repo"]["id"]==repo["id"] and base["repo"]["id"]==repo["id"]
          and head["repo"]["full_name"]==repo["full_name"] and base["repo"]["full_name"]==repo["full_name"]
          and head["ref"]=="codex/native-receipt-pilot-709" and base["ref"]=="master"
          and head["sha"]==revision and base["sha"]==BASE
          and event["action"] in {"opened","reopened","synchronize","converted_to_draft"}
          and type(pr["number"]) is int and pr["number"]>0,"wrong exact same-repo draft event")
    expected_ref=f"refs/pull/{pr['number']}/merge"
    check(env.get("GITHUB_REF")==expected_ref
          and env.get("GITHUB_WORKFLOW_REF")==f"ryancinsight/hephaestus/{WORKFLOW}@{expected_ref}"
          and all(re.fullmatch(r"[0-9a-f]{40}",env.get(key,"")) for key in
                  ("GITHUB_SHA","GITHUB_WORKFLOW_SHA"))
          and all(re.fullmatch(r"[1-9][0-9]*",env.get(key,"")) for key in
                  ("GITHUB_RUN_ID","GITHUB_RUN_ATTEMPT")),
          "wrong draft workflow/run identity")
    # For this single local PR workflow, the reported workflow commit and
    # merge commit must agree. An event may omit its test merge SHA while
    # GitHub computes mergeability; never invent an independently verified ID.
    reported=env["GITHUB_SHA"]
    event_merge=pr.get("merge_commit_sha")
    check(env["GITHUB_WORKFLOW_SHA"]==reported and reported not in {BASE,revision}
          and (event_merge is None or (isinstance(event_merge,str) and event_merge==reported)),
          "inconsistent reported draft merge/workflow commit identity")
    return {"repository_id":repo["id"],"repository":repo["full_name"],"pull_request":pr["number"],
            "head":revision,"base":BASE,"workflow":WORKFLOW,"workflow_ref":env["GITHUB_WORKFLOW_REF"],
            "reported_workflow_sha":env["GITHUB_WORKFLOW_SHA"],"reported_merge_sha":reported,
            "event_test_merge_sha":event_merge,"event_test_merge_sha_agrees":event_merge is not None,
            "merge_parent_workflow_locally_verified":False,"official_run_identity_verified":False,
            "run_id":int(env["GITHUB_RUN_ID"]),"attempt":int(env["GITHUB_RUN_ATTEMPT"]),
            "job_key":env["GITHUB_JOB"],"lane":lane,"official_job_id_verified":False,
            "classification":"draft-event-context-not-a-release-receipt"}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--atlas",type=Path,required=True)
    parser.add_argument("--revision",required=True)
    parser.add_argument("--lane",choices=ROUTES,required=True)
    parser.add_argument("--artifacts",type=Path,required=True)
    parser.add_argument("--build-root",type=Path,required=True)
    args=parser.parse_args()
    # No GH API calls/token or self-issued Atlas evidence.json. Exact workflow
    # context and official-job authentication belong to a later reviewed pilot.
    event_file=canonical(Path(os.environ["GITHUB_EVENT_PATH"]),"file")
    context=draft_context(strict_json(event_file.read_bytes()),dict(os.environ),args.revision,args.lane)
    provider,strict=load_provider(args.atlas)
    source(args.source,args.revision,strict)
    context=verify_local_merge_context(args.source,context)
    root=fresh(args.artifacts)
    record(root/"draft-event-context.json",context)
    build=fresh(args.build_root)
    cargo_home=fresh(build/"cargo-home")
    for mode in ROUTES[args.lane]:
        role=Capturer(args.source,args.revision,provider,strict,fresh(root/mode),fresh(build/mode),cargo_home,args.lane)
        try:
            role.role(mode)
        finally:
            check(source(args.source,args.revision,strict)==role.initial,"draft source changed during role")


if __name__=="__main__":
    main()
