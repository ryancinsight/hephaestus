"""Nextest 0.9.140 full-list projection for the prospective native pilot.

Only comparing a candidate listing to a separately reviewed contract counts as
list validation. The historic run logs cannot produce that contract. Exact
binary artifact hashes, source and run identity must be verified separately
with the shared strict-checkout/process and Atlas receipt providers.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import re
from .adapter import check

MAX_LIST = 16 * 1024 * 1024
PACKAGE = {"hephaestus-wgpu", "hephaestus-metal"}
BINARY = re.compile(r"[A-Za-z0-9_-]+(?:::[A-Za-z0-9_-]+)*")
TEST = re.compile(r"[A-Za-z0-9_]+(?:::[A-Za-z0-9_]+)*")
FILTER_REASONS = {"ignored", "expression", "default-filter"}


def unique(pairs):
    values = {}
    for key, value in pairs:
        check(key not in values, "duplicate nextest JSON key")
        values[key] = value
    return values


def reject_number(value):
    raise ValueError(f"unexpected noninteger nextest JSON number {value}")


@dataclass(frozen=True)
class ReviewedListing:
    # Exact independently reviewed binary inventory (id, owning package,
    # target kind, suite listing status), and (binary, test, ignored, reason).
    # reason = "" only for a matching selected test. Not a caller assertion of
    # authority; the future trusted policy must supply these immutable data.
    binaries: tuple[tuple[str, str, str, str], ...]
    cases: tuple[tuple[str, str, bool, str], ...]


def observe_listing(raw: bytes, package_ids: dict[str, str]) -> ReviewedListing:
    """Diagnostic candidate projection only, never independently reviewed policy."""
    check(isinstance(raw, bytes) and 0 < len(raw) <= MAX_LIST, "invalid nextest listing bytes")
    doc = json.loads(raw, object_pairs_hook=unique, parse_constant=reject_number, parse_float=reject_number)
    check(type(doc) is dict and set(doc) == {"rust-build-meta", "test-count", "rust-suites"},
          "invalid full nextest listing schema")
    bundles = doc["rust-suites"]
    check(type(bundles) is dict and bundles, "empty full nextest suite inventory")
    check(type(package_ids) is dict and package_ids and set(package_ids) <= PACKAGE,
          "unexpected selected Cargo packages")
    binaries, cases, seen_packages = [], [], set()
    for binary, suite in bundles.items():
        owner = suite["package-name"]
        kind, status = suite["kind"], suite["status"]
        check(BINARY.fullmatch(binary) is not None and binary == suite["binary-id"]
              and owner in package_ids and suite["package-id"] == package_ids[owner]
              and suite["build-platform"] == "target" and kind in {"lib", "test"}
              and status in {"listed", "skipped", "skipped-default-filter"},
              "unexpected nextest binary identity")
        seen_packages.add(owner)
        binaries.append((binary, owner, kind, status))
        testcases = suite["testcases"]
        check(type(testcases) is dict and (status == "listed" or not testcases),
              "inconsistent nextest suite listing status")
        for name, case in testcases.items():
            check(TEST.fullmatch(name) is not None and type(case) is dict
                  and set(case) == {"kind", "ignored", "filter-match"}
                  and case["kind"] == "test" and type(case["ignored"]) is bool,
                  "invalid nextest named test")
            match = case["filter-match"]
            if match == {"status": "matches"}:
                reason = ""
            else:
                check(type(match) is dict and set(match) == {"status", "reason"}
                      and match["status"] == "mismatch" and match["reason"] in FILTER_REASONS,
                      "unexpected nextest filter result")
                reason = match["reason"]
            cases.append((binary, name, case["ignored"], reason))
    check(seen_packages == set(package_ids), "missing selected package in nextest list")
    check(type(doc["test-count"]) is int and doc["test-count"] == len(cases),
          "inexact nextest listed case count")
    return ReviewedListing(tuple(sorted(binaries)),tuple(sorted(cases)))


def parse_listing(raw: bytes, policy: ReviewedListing, package_ids: dict[str, str]):
    check(type(policy) is ReviewedListing, "independent listing contract required")
    observed = observe_listing(raw,package_ids)
    check(observed == policy,
          "missing, substituted, skipped or unreviewed nextest inventory")
    passed, skipped = selected_names(observed)
    return passed, skipped, hashlib.sha256(raw).hexdigest()


def selected_names(observed: ReviewedListing):
    passed = tuple((b,n) for b,n,_,reason in observed.cases if not reason)
    skipped = tuple((b,n) for b,n,_,reason in observed.cases if reason)
    return passed, skipped


def full_selection(observed: ReviewedListing, total: int, expected_skips: int, aggregate_binary: str):
    """Identical exact default selection grammar for observation and review."""
    passed, skipped = selected_names(observed)
    check(len(passed)==total and len(skipped)==expected_skips
          and all((not ignored and not reason) or (ignored and reason=="ignored")
                  for _,_,ignored,reason in observed.cases)
          and all(status=="listed" for _,_,_,status in observed.binaries),
          "wrong exact unfiltered native selection")
    return passed, len(observed.binaries), sum(b==aggregate_binary for b,_,_,_ in observed.cases)-1


def isolated_selection(observed: ReviewedListing, selected: tuple[str,str]):
    """The pinned ignored-only expression has no profile default filter."""
    passed, skipped = selected_names(observed)
    check(passed==(selected,) and len(skipped)==33 and (*selected,True,"") in observed.cases
          and all(binary==selected[0] for binary,_ in skipped),
          "wrong exact ignored QR test selection")
    check(all(status in {"listed","skipped"} for _,_,_,status in observed.binaries)
          # Pinned nextest 0.9.140 filter_match_base first rejects nonignored
          # tests in only mode, before evaluating the exact test expression.
          and all(reason==("" if (binary,name)==selected else "expression" if ignored else "ignored")
                  for binary,name,ignored,reason in observed.cases),
          "unsupported ignored-only suite status or reason")
    listed=sum(status=="listed" for _,_,_,status in observed.binaries)
    check(listed==1 and any(binary==selected[0] and status=="listed"
                            for binary,_,_,status in observed.binaries),
          "wrong ignored-only binary selection")
    return listed,len(observed.binaries)-listed
