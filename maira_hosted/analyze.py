"""End-to-end analysis pipeline producing a JSON-serializable report."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from .ai import AIProvider, run_ai
from .checks import find_gaps, next_steps, run_checks
from .classify import classify
from .config import Deadline, LimitExceeded, Limits
from .extract import CODE_EXTENSIONS, extract_evidence
from .fetcher import HttpClient, RepoSnapshot, fetch_snapshot
from .url_validation import parse_repo_url, validate_ref

SCHEMA_VERSION = "1"
SCOPE_NOTICE = (
    "Static analysis only. No repository code was executed, no dependencies were installed, "
    "no notebooks were run, and no model files were deserialized. Statements under "
    "'Observed' come from the cited files; 'not found' means MAIRA searched and found no "
    "evidence, not that the item does not exist."
)

Progress = Callable[[str], None]


def build_report_core(snapshot: RepoSnapshot, limits: Limits, deadline: Deadline,
                      progress: Progress) -> tuple[dict[str, Any], Any]:
    progress("extracting evidence")
    ev = extract_evidence(snapshot, limits, deadline)
    progress("classifying project")
    cls = classify(ev)
    deadline.check("analysis")
    progress("running reproducibility checks")
    checks = run_checks(ev)
    gaps = find_gaps(ev, checks, cls)
    steps = next_steps(gaps, cls)

    skipped = Counter(reason for _, reason in snapshot.skipped)
    files = sorted(snapshot.files)
    core: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "repository": {
            "url": f"https://github.com/{snapshot.owner}/{snapshot.name}",
            "owner": snapshot.owner, "name": snapshot.name,
            "ref_requested": snapshot.ref_requested, "ref_resolved": snapshot.resolved_ref,
            "commit_sha": snapshot.commit_sha,
            "analyzed_at": datetime.now(UTC).isoformat(timespec="seconds"),
        },
        "scope_notice": SCOPE_NOTICE,
        "inventory": {
            "file_count": len(files),
            "code_files": [p for p in files if any(p.lower().endswith(e) for e in CODE_EXTENSIONS)][:200],
            "result_files": [r.path for r in ev.result_files][:200],
            "model_artifacts_metadata_only": [{"path": p, "bytes": s} for p, s in ev.model_artifacts][:100],
        },
        "skipped": {
            "counts": dict(skipped),
            "symlinks_not_followed": [p for p, r in snapshot.skipped if r == "symlink_not_followed"][:50],
            "git_lfs_pointers_not_fetched": snapshot.lfs_pointers[:50],
            "submodules_not_followed": snapshot.submodules[:50],
            "metadata_only_large_files": [p for p, r in snapshot.skipped
                                          if r == "file_too_large_metadata_only"][:50],
        },
        "project_type": cls.as_dict(),
        "observed": {
            "result_files": [r.as_dict() for r in ev.result_files[:60]],
            "facts": ev.facts[:60],
        },
        "reproducibility": [c.as_dict() for c in checks],
        "gaps": [g.as_dict() for g in gaps],
        "next_steps": steps,
    }
    return core, ev


def enforce_report_size(report: dict[str, Any], max_bytes: int) -> dict[str, Any]:
    """Trim the largest lists until the serialized report fits."""
    def size() -> int:
        return len(json.dumps(report, ensure_ascii=False).encode())

    if size() <= max_bytes:
        return report
    report["truncated"] = True
    trims = [
        ("observed", "result_files", 10), ("inventory", "code_files", 50),
        ("inventory", "model_artifacts_metadata_only", 20), ("observed", "facts", 20),
        ("project_type", "signals", 15), ("inventory", "result_files", 50),
    ]
    for section, key, keep in trims:
        lst = report.get(section, {}).get(key)
        if isinstance(lst, list) and len(lst) > keep:
            report[section][key] = lst[:keep]
        if size() <= max_bytes:
            return report
    for r in report["observed"]["result_files"]:
        r["fields"] = r["fields"][:10]
        r["observations"] = r["observations"][:5]
    if size() > max_bytes:
        raise LimitExceeded("Report exceeded the output size limit.")
    return report


def analyze_repository(
    url: str,
    ref: str | None,
    *,
    http: HttpClient,
    limits: Limits,
    provider: AIProvider | None,
    ai_consent: bool,
    ai_quota_granted: bool = True,
    progress: Progress = lambda _s: None,
    work_dir: str | None = None,
) -> dict[str, Any]:
    repo = parse_repo_url(url)
    safe_ref = validate_ref(ref)
    deadline = Deadline(limits.max_scan_seconds)
    progress("fetching repository")
    snapshot = fetch_snapshot(repo, safe_ref, http=http, limits=limits, deadline=deadline,
                              work_dir=work_dir)
    try:
        core, ev = build_report_core(snapshot, limits, deadline, progress)
        known_paths = set(snapshot.files)
        known_fields = ev.all_fields()
        known_numbers = ev.known_numbers()
    finally:
        # Drop raw repository bytes as soon as evidence is extracted.
        snapshot.contents.clear()
    if provider is not None and ai_consent and not core["project_type"]["limited_mode"]:
        progress("requesting AI hypotheses")
    ai = run_ai(provider, consent=ai_consent, quota_granted=ai_quota_granted,
                report_core=core, known_paths=known_paths, known_fields=known_fields,
                known_numbers=known_numbers, timeout=limits.ai_timeout_seconds)
    core["ai"] = ai.as_dict()
    progress("finalizing report")
    return enforce_report_size(core, limits.max_report_bytes)
