"""Deterministic reproducibility checks, evidence-based gaps, and next steps.

Every item cites repository-relative paths that exist in the snapshot, or
states what was searched for and that it was not found.
"""

from __future__ import annotations

import posixpath
import re
from dataclasses import dataclass, field
from typing import Any

from .classify import Classification
from .extract import Evidence, split_of, tokens_of

FOUND, PARTIAL, NOT_FOUND = "found", "partial", "not_found"

LOCKFILES = {"poetry.lock", "uv.lock", "pipfile.lock", "pdm.lock", "conda-lock.yml",
             "requirements.lock"}
DEP_FILES = {"requirements.txt", "pyproject.toml", "setup.py", "setup.cfg", "environment.yml",
             "environment.yaml", "pipfile"}


@dataclass
class Check:
    id: str
    title: str
    status: str
    evidence: list[dict[str, str]] = field(default_factory=list)
    searched: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {"id": self.id, "title": self.title, "status": self.status,
                "evidence": self.evidence[:12], "searched": self.searched}


def _base(p: str) -> str:
    return posixpath.basename(p).lower()


def _ev(path: str, detail: str) -> dict[str, str]:
    return {"path": path, "detail": detail}


def run_checks(ev: Evidence) -> list[Check]:
    paths = sorted(ev.paths)
    checks: list[Check] = []

    dep = [p for p in paths if _base(p) in DEP_FILES or re.match(r"requirements.*\.(txt|in)$", _base(p))]
    checks.append(Check(
        "dependency_spec", "Dependencies declared",
        FOUND if dep else NOT_FOUND,
        [_ev(p, "dependency file") for p in dep],
        "requirements*.txt, pyproject.toml, setup.py/cfg, environment.yml, Pipfile",
    ))

    locks = [p for p in paths if _base(p) in LOCKFILES]
    pinned_info = []
    total = pinned = 0
    for p, deps in ev.dependencies.items():
        n_pin = sum(1 for _, pin in deps if pin)
        total += len(deps)
        pinned += n_pin
        if deps:
            pinned_info.append(_ev(p, f"{n_pin}/{len(deps)} dependencies pinned with =="))
    if locks or (total and pinned == total):
        status = FOUND
    elif pinned:
        status = PARTIAL
    else:
        status = NOT_FOUND
    checks.append(Check(
        "pinned_versions", "Dependency versions pinned or locked", status,
        [_ev(p, "lockfile") for p in locks] + pinned_info,
        "lockfiles (poetry.lock, uv.lock, Pipfile.lock, ...) and == pins in dependency files",
    ))

    seed_ev = [_ev(cf.path, f"seed set at line(s) {', '.join(map(str, cf.seed_lines[:5]))}")
               for cf in ev.code if cf.seed_lines]
    seed_ev += [_ev(f["path"], f"field {f['field']} = {f['value']}") for f in ev.facts
                if f["field"].split(".")[-1].lower() in {"seed", "random_state", "random_seed"}]
    checks.append(Check(
        "random_seed", "Random seed fixed", FOUND if seed_ev else NOT_FOUND, seed_ev,
        "seed()/manual_seed()/set_seed() calls, random_state=/seed= arguments, seed fields in JSON",
    ))

    readmes = [p for p in paths if _base(p).startswith("readme")]
    repro_docs = [p for p in paths if re.match(r"(reproduc|replicat)", _base(p))]
    run_docs = []
    for p in readmes:
        txt = ev.snapshot.contents.get(p, b"").decode("utf-8", "replace").lower()
        if re.search(r"(?m)^#+.*(reproduc|usage|quick ?start|getting started|how to run|training|run)", txt):
            run_docs.append(p)
    if repro_docs or run_docs:
        status = FOUND
    elif readmes:
        status = PARTIAL
    else:
        status = NOT_FOUND
    checks.append(Check(
        "run_instructions", "Instructions to reproduce results", status,
        [_ev(p, "reproduction document") for p in repro_docs]
        + [_ev(p, "README has a usage/reproduction heading") for p in run_docs]
        + [_ev(p, "README without a run/reproduce heading") for p in readmes if p not in run_docs],
        "REPRODUCE*/REPLICATE* files; README headings mentioning reproduce/usage/run",
    ))

    tests = [p for p in paths if re.match(r"(test_.*|.*_test)\.py$", _base(p))
             or p.split("/")[0] in {"tests", "test"} and p.endswith(".py")]
    checks.append(Check(
        "tests", "Automated tests present", FOUND if tests else NOT_FOUND,
        [_ev(p, "test file") for p in tests],
        "tests/ directory, test_*.py, *_test.py",
    ))

    ci = [p for p in paths if p.startswith(".github/workflows/") or _base(p) in
          {".gitlab-ci.yml", ".travis.yml", "azure-pipelines.yml", "jenkinsfile"}
          or p.startswith(".circleci/")]
    checks.append(Check(
        "ci", "Continuous integration configured", FOUND if ci else NOT_FOUND,
        [_ev(p, "CI config") for p in ci], ".github/workflows/*, .gitlab-ci.yml, .circleci/, ...",
    ))

    data_docs = [p for p in paths if re.search(r"(dataset|data)[_-]?(card|sheet)|datasheet", _base(p))
                 or (p.lower().startswith("data/") and _base(p).startswith("readme"))]
    dataset_facts = [f for f in ev.facts if "dataset" in f["field"].lower()]
    checks.append(Check(
        "data_documentation", "Dataset documented",
        FOUND if data_docs else PARTIAL if dataset_facts else NOT_FOUND,
        [_ev(p, "dataset documentation") for p in data_docs]
        + [_ev(f["path"], f"field {f['field']} = {f['value']}") for f in dataset_facts],
        "dataset cards/datasheets, data/README, dataset fields in result JSON",
    ))

    env = [p for p in paths if _base(p) in {"dockerfile", ".python-version", "environment.yml",
                                            "environment.yaml", "runtime.txt"}
           or _base(p).startswith("dockerfile")]
    py_req = [p for p in paths if _base(p) in {"pyproject.toml", "setup.py", "setup.cfg"}
              and re.search(rb"requires-python|python_requires",
                            ev.snapshot.contents.get(p, b""))]
    checks.append(Check(
        "environment_spec", "Runtime environment specified",
        FOUND if env else PARTIAL if py_req else NOT_FOUND,
        [_ev(p, "environment file") for p in env]
        + [_ev(p, "declares a Python version constraint only") for p in py_req],
        "Dockerfile, environment.yml, .python-version, runtime.txt, requires-python",
    ))

    with_metrics = [r for r in ev.result_files if r.observations]
    checks.append(Check(
        "results_recorded", "Experiment results committed",
        FOUND if with_metrics else NOT_FOUND,
        [_ev(r.path, f"metric fields: {', '.join(r.metric_fields[:5])}") for r in with_metrics],
        "CSV/TSV/JSON/NPZ files containing metric-named fields",
    ))

    split_fields: dict[str, list[tuple[str, str]]] = {"train": [], "validation": [], "test": []}
    for r in ev.result_files:
        for f in r.metric_fields:
            s = split_of(f)
            if s:
                split_fields[s].append((r.path, f))
    if split_fields["test"]:
        status = FOUND
        evid = [_ev(p, f"test metric field {f}") for p, f in split_fields["test"]]
    elif split_fields["validation"]:
        status = PARTIAL
        evid = [_ev(p, f"validation-only metric field {f}") for p, f in split_fields["validation"]]
    else:
        status = NOT_FOUND
        evid = []
    checks.append(Check(
        "held_out_evaluation", "Held-out test metrics reported", status, evid,
        "metric fields whose names mention test/holdout (vs. train/validation)",
    ))

    lic = [p for p in paths if _base(p).startswith(("license", "licence", "copying"))]
    checks.append(Check(
        "license", "License file", FOUND if lic else NOT_FOUND,
        [_ev(p, "license file") for p in lic], "LICENSE*, LICENCE*, COPYING*",
    ))
    return checks


@dataclass
class Gap:
    id: str
    statement: str
    evidence: list[dict[str, str]] = field(default_factory=list)
    basis: str = "observed"

    def as_dict(self) -> dict[str, Any]:
        return {"id": self.id, "statement": self.statement, "evidence": self.evidence[:10],
                "basis": self.basis}


_GAP_TEXT = {
    "dependency_spec": "No dependency specification was found.",
    "pinned_versions": "Dependency versions are not fully pinned and no lockfile was found.",
    "random_seed": "No fixed random seed was found in code or result/config files.",
    "run_instructions": "No reproduction or run instructions were found.",
    "tests": "No automated tests were found.",
    "data_documentation": "No dataset documentation was found.",
    "environment_spec": "No runtime environment specification (Dockerfile, environment.yml, "
                        ".python-version) was found.",
    "results_recorded": "No committed result files with metric fields were found.",
    "held_out_evaluation": "Held-out test metrics were not found in result files.",
}

_PARTIAL_TEXT = {
    "pinned_versions": "Some dependencies are pinned, but not all, and no lockfile was found.",
    "run_instructions": "A README exists, but no run/reproduce section or document was found.",
    "environment_spec": "Only a Python version constraint was found; no full runtime "
                        "environment (Dockerfile, environment.yml, .python-version).",
    "data_documentation": "A dataset is named in result files, but no dataset documentation "
                          "file was found.",
    "held_out_evaluation": "Only train/validation metric fields were found; no test/holdout "
                           "metric fields.",
}


def find_gaps(ev: Evidence, checks: list[Check], cls: Classification) -> list[Gap]:
    gaps: list[Gap] = []
    for c in checks:
        if c.id in _GAP_TEXT and c.status != FOUND:
            stmt = _GAP_TEXT[c.id] if c.status == NOT_FOUND else _PARTIAL_TEXT.get(
                c.id, f"{c.title}: only partially found.")
            searched = [{"path": "not found", "detail": f"searched {c.searched}"}]
            gaps.append(Gap(c.id, stmt, c.evidence or searched))

    # Run tables without variance information across seeds.
    for r in ev.result_files:
        if r.format not in {"csv", "tsv"} or not r.rows or r.rows < 2 or not r.metric_fields:
            continue
        lower = {f.lower() for f in r.fields}
        has_label = any(c in lower for c in ("model", "run_id", "run", "name", "experiment"))
        if not has_label:
            continue
        variance = any(tokens_of(f) & {"seed", "std", "stderr", "ci", "sem", "var"} for f in r.fields)
        if not variance:
            gaps.append(Gap(
                f"no_variance:{r.path}",
                f"{r.path} compares {r.rows} runs but has no seed, std, or confidence-interval "
                "field, so run-to-run variance is not observable.",
                [_ev(r.path, f"fields: {', '.join(r.fields[:12])}")],
            ))
    if ev.snapshot.lfs_pointers:
        gaps.append(Gap("lfs_not_fetched",
                        "Some files are Git LFS pointers; their contents were not fetched or analyzed.",
                        [_ev(p, "Git LFS pointer") for p in ev.snapshot.lfs_pointers]))
    if cls.limited_mode:
        gaps.append(Gap("type_uncertain",
                        "Project type could not be determined with sufficient confidence; "
                        "paradigm-specific analysis is withheld.",
                        [{"path": "not found", "detail": cls.explanation}]))
    return gaps


_STEP_TEXT = {
    "dependency_spec": "Add a dependency file (e.g. requirements.txt or pyproject.toml).",
    "pinned_versions": "Pin dependency versions or commit a lockfile.",
    "random_seed": "Fix and record random seeds for data splitting and model initialization.",
    "run_instructions": "Document the exact commands that produce the committed results.",
    "tests": "Add tests covering data loading and metric computation.",
    "data_documentation": "Document the dataset source, version, preprocessing, and license.",
    "environment_spec": "Specify the runtime environment (Python version, OS/CUDA if relevant).",
    "results_recorded": "Commit result files (metrics per run) so findings can be verified.",
    "held_out_evaluation": "Report final metrics on a held-out test split, separate from model selection.",
    "lfs_not_fetched": "Note that LFS-tracked artifacts need separate verification.",
}


def next_steps(gaps: list[Gap], cls: Classification) -> list[dict[str, Any]]:
    steps: list[dict[str, Any]] = []
    for g in gaps:
        if g.id in _STEP_TEXT:
            steps.append({"text": _STEP_TEXT[g.id], "based_on": [g.id],
                          "evidence": g.evidence[:3]})
        elif g.id.startswith("no_variance:"):
            path = g.id.split(":", 1)[1]
            steps.append({"text": f"Repeat the runs in {path} over several seeds and record "
                                  "mean and standard deviation per configuration.",
                          "based_on": [g.id], "evidence": g.evidence[:3]})
    return steps[:15]
