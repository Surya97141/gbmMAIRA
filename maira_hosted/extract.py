"""Static evidence extraction from a repository snapshot.

Nothing here executes repository code. Python is *parsed* with ``ast``; NPZ
files are read with ``allow_pickle=False`` after header inspection; serialized
model files are recorded as metadata (path, size) only.
"""

from __future__ import annotations

import ast
import csv
import io
import json
import math
import posixpath
import re
import tomllib
import zipfile
from dataclasses import dataclass, field
from typing import Any

from .config import Deadline, Limits
from .fetcher import RepoSnapshot
from .redact import safe_text

MODEL_EXTENSIONS = {
    ".pt", ".pth", ".ckpt", ".h5", ".hdf5", ".keras", ".pkl", ".pickle", ".joblib",
    ".onnx", ".safetensors", ".pb", ".tflite", ".msgpack", ".sav",
}
CODE_EXTENSIONS = {".py", ".ipynb", ".r"}
RESULT_EXTENSIONS = {".csv", ".tsv", ".json", ".npz"}

METRIC_TOKENS = {
    "accuracy", "acc", "f1", "precision", "recall", "auc", "roc", "auroc", "auprc",
    "loss", "rmse", "mse", "mae", "mape", "r2", "logloss", "error", "err",
    "reward", "rewards", "return", "returns", "bleu", "rouge", "perplexity", "ppl",
    "iou", "miou", "map", "dice", "top1", "top5", "kappa", "mcc", "balanced",
}
MINIMIZE_TOKENS = {"loss", "rmse", "mse", "mae", "mape", "error", "err", "logloss",
                   "perplexity", "ppl"}
SPLIT_TOKENS = {
    "train": {"train", "training"},
    "validation": {"val", "valid", "validation", "dev", "eval"},
    "test": {"test", "testing", "holdout"},
}
LABEL_COLUMNS = ("model", "run_name", "name", "experiment", "config", "run_id", "run", "id")
STEP_COLUMNS = ("epoch", "step", "steps", "iteration", "iter", "timestep", "timesteps",
                "global_step")
FACT_KEYS = {"dataset", "dataset_name", "task", "selection_metric", "objective",
             "seed", "random_state", "random_seed", "model", "model_name", "target"}

SEED_CALLS = {"seed", "manual_seed", "manual_seed_all", "set_seed", "seed_everything",
              "set_random_seed"}
SPLIT_CALLS = {"train_test_split", "KFold", "StratifiedKFold", "GroupKFold",
               "TimeSeriesSplit", "cross_val_score", "cross_validate", "ShuffleSplit",
               "StratifiedShuffleSplit"}
CLASSIFICATION_CALLS = {"accuracy_score", "f1_score", "precision_score", "recall_score",
                        "roc_auc_score", "classification_report", "confusion_matrix",
                        "CrossEntropyLoss", "BCELoss", "BCEWithLogitsLoss",
                        "log_loss", "balanced_accuracy_score"}
REGRESSION_CALLS = {"mean_squared_error", "mean_absolute_error", "r2_score", "MSELoss",
                    "L1Loss", "root_mean_squared_error", "HuberLoss"}
RL_CALLS = {"make", "make_vec_env", "learn", "EvalCallback"}


def tokens_of(name: str) -> set[str]:
    return {t for t in re.split(r"[^a-z0-9]+", name.lower()) if t}


def is_metric_name(name: str) -> bool:
    return bool(tokens_of(name) & METRIC_TOKENS)


def metric_direction(name: str) -> str:
    return "min" if tokens_of(name) & MINIMIZE_TOKENS else "max"


def split_of(name: str) -> str | None:
    toks = tokens_of(name)
    for split, words in SPLIT_TOKENS.items():
        if toks & words:
            return split
    return None


def _ext(path: str) -> str:
    return posixpath.splitext(path)[1].lower()


@dataclass
class MetricObservation:
    path: str
    field: str
    value: float
    kind: str  # best | last | value | min | max
    context: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {"path": self.path, "field": self.field, "value": _round(self.value),
                "kind": self.kind, "context": self.context}


@dataclass
class ResultFile:
    path: str
    format: str
    fields: list[str] = field(default_factory=list)
    rows: int | None = None
    metric_fields: list[str] = field(default_factory=list)
    observations: list[MetricObservation] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    error: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "path": self.path, "format": self.format, "fields": self.fields[:60],
            "rows": self.rows, "metric_fields": self.metric_fields[:40],
            "observations": [o.as_dict() for o in self.observations[:40]],
            "notes": self.notes[:10], "error": self.error,
        }


@dataclass
class CodeFacts:
    path: str
    imports: set[str] = field(default_factory=set)
    calls: dict[str, int] = field(default_factory=dict)  # notable call name -> first line
    seed_lines: list[int] = field(default_factory=list)
    parsed: bool = True


@dataclass
class Evidence:
    snapshot: RepoSnapshot
    result_files: list[ResultFile] = field(default_factory=list)
    code: list[CodeFacts] = field(default_factory=list)
    model_artifacts: list[tuple[str, int]] = field(default_factory=list)
    dependencies: dict[str, list[tuple[str, bool]]] = field(default_factory=dict)  # path -> (pkg, pinned)
    facts: list[dict[str, Any]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def paths(self) -> set[str]:
        return set(self.snapshot.files)

    def all_metric_fields(self) -> set[str]:
        return {f for r in self.result_files for f in r.metric_fields}

    def all_fields(self) -> set[str]:
        out: set[str] = set()
        for r in self.result_files:
            out.update(r.fields)
            out.update(r.metric_fields)
        for f in self.facts:
            out.add(f["field"])
        return out

    def known_numbers(self) -> list[float]:
        nums = [o.value for r in self.result_files for o in r.observations]
        nums += [f["value"] for f in self.facts if isinstance(f["value"], (int, float))]
        nums += [float(r.rows) for r in self.result_files if r.rows]
        return nums


def _round(v: float) -> float:
    if v == 0 or not math.isfinite(v):
        return v
    return float(f"{v:.6g}")


def _finite(x: Any) -> float | None:
    """Convert a JSON scalar to a finite float, or None (bools, huge ints, NaN...)."""
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return None
    try:
        v = float(x)
    except (OverflowError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _to_float(s: str) -> float | None:
    s = s.strip()
    if not s or len(s) > 40:
        return None
    try:
        v = float(s)
    except ValueError:
        return None
    return v if math.isfinite(v) else None


# ── CSV ────────────────────────────────────────────────────────────────

def parse_csv(path: str, data: bytes, limits: Limits) -> ResultFile:
    rf = ResultFile(path=path, format="tsv" if _ext(path) == ".tsv" else "csv")
    text = data.decode("utf-8", errors="replace")
    delim = "\t" if rf.format == "tsv" else ","
    try:
        reader = csv.reader(io.StringIO(text), delimiter=delim)
        header = next(reader, None)
        if not header:
            rf.error = "empty file"
            return rf
        header = [safe_text(h, 80) for h in header[:200]]
        rows: list[list[str]] = []
        for i, row in enumerate(reader):
            if i >= limits.max_csv_rows:
                rf.notes.append(f"only the first {limits.max_csv_rows} rows were read")
                break
            rows.append(row[: len(header)])
    except csv.Error as exc:
        rf.error = f"CSV parse error: {safe_text(exc, 80)}"
        return rf

    rf.fields = header
    rf.rows = len(rows)
    numeric: dict[int, list[float | None]] = {}
    for ci in range(len(header)):
        vals = [_to_float(r[ci]) if ci < len(r) else None for r in rows]
        non_empty = [r[ci] for r in rows if ci < len(r) and r[ci].strip()]
        good = [v for v in vals if v is not None]
        if non_empty and len(good) >= 0.8 * len(non_empty):
            numeric[ci] = vals

    lower = [h.lower() for h in header]
    label_ci = next((lower.index(c) for c in LABEL_COLUMNS
                     if c in lower and lower.index(c) not in numeric), None)
    if label_ci is None:
        label_ci = next((i for i in range(len(header)) if i not in numeric), None)
    step_ci = next((lower.index(c) for c in STEP_COLUMNS if c in lower), None)

    for ci, vals in numeric.items():
        name = header[ci]
        if not is_metric_name(name):
            continue
        rf.metric_fields.append(name)
        indexed = [(i, v) for i, v in enumerate(vals) if v is not None]
        if not indexed:
            continue
        pick = min if metric_direction(name) == "min" else max
        bi, bv = pick(indexed, key=lambda t: t[1])
        ctx = None
        if label_ci is not None and label_ci < len(rows[bi]):
            ctx = f"{header[label_ci]}={safe_text(rows[bi][label_ci], 60)}"
        elif step_ci is not None and step_ci < len(rows[bi]):
            ctx = f"{header[step_ci]}={safe_text(rows[bi][step_ci], 20)}"
        rf.observations.append(MetricObservation(path, name, bv, "best", ctx))
        if step_ci is not None and len(indexed) > 1:
            li, lv = indexed[-1]
            sctx = f"{header[step_ci]}={safe_text(rows[li][step_ci], 20)}" \
                if step_ci < len(rows[li]) else None
            rf.observations.append(MetricObservation(path, name, lv, "last", sctx))
    return rf


# ── JSON ───────────────────────────────────────────────────────────────

def parse_json_result(path: str, data: bytes, limits: Limits,
                      facts: list[dict[str, Any]]) -> ResultFile:
    rf = ResultFile(path=path, format="json")
    if len(data) > limits.max_json_bytes:
        rf.error = f"larger than {limits.max_json_bytes} bytes; not parsed"
        return rf
    try:
        obj = json.loads(data.decode("utf-8", errors="replace"))
    except (ValueError, RecursionError) as exc:
        rf.error = f"JSON parse error: {type(exc).__name__}"
        return rf

    leaves = 0
    stack: list[tuple[str, Any, int]] = [("", obj, 0)]
    seen_fields: list[str] = []
    while stack:
        prefix, node, depth = stack.pop()
        if depth > limits.max_json_depth:
            rf.notes.append("nesting deeper than limit was not read")
            continue
        if isinstance(node, dict):
            for k, v in list(node.items())[:500]:
                key = safe_text(k, 60)
                stack.append((f"{prefix}.{key}" if prefix else key, v, depth + 1))
        elif isinstance(node, list):
            head = node[:1000]
            if head and all(_finite(x) is not None for x in head):
                converted = (_finite(x) for x in node[:100_000])
                vals = [v for v in converted if v is not None]
                leaves += 1
                seen_fields.append(prefix or "<root>")
                if vals and is_metric_name(prefix):
                    rf.metric_fields.append(prefix)
                    pick = min if metric_direction(prefix) == "min" else max
                    rf.observations.append(MetricObservation(path, prefix, pick(vals), "best"))
                    rf.observations.append(MetricObservation(path, prefix, vals[-1], "last"))
                continue
            for i, v in enumerate(node[:50]):
                stack.append((f"{prefix}[{i}]", v, depth + 1))
        else:
            leaves += 1
            if leaves > limits.max_json_leaves:
                rf.notes.append("too many values; remainder not read")
                break
            seen_fields.append(prefix or "<root>")
            last_key = re.split(r"[.\[]", prefix)[-1].lower() if prefix else ""
            v = _finite(node)
            if v is not None:
                if is_metric_name(last_key):
                    rf.metric_fields.append(prefix)
                    rf.observations.append(MetricObservation(path, prefix, v, "value"))
                elif last_key in FACT_KEYS:
                    facts.append({"path": path, "field": prefix, "value": _round(v)})
            elif isinstance(node, str) and last_key in FACT_KEYS:
                facts.append({"path": path, "field": prefix, "value": safe_text(node, 100)})
    # Preserve document order roughly (stack is LIFO).
    rf.fields = list(dict.fromkeys(reversed(seen_fields)))[:200]
    rf.metric_fields = list(dict.fromkeys(reversed(rf.metric_fields)))
    rf.observations.reverse()
    return rf


# ── NPZ (no pickle, ever) ──────────────────────────────────────────────

def parse_npz(path: str, data: bytes, limits: Limits) -> ResultFile:
    import numpy as np
    from numpy.lib import format as npformat

    rf = ResultFile(path=path, format="npz")
    try:
        zf = zipfile.ZipFile(io.BytesIO(data))
    except (zipfile.BadZipFile, ValueError) as exc:
        rf.error = f"not a valid NPZ archive ({type(exc).__name__})"
        return rf
    with zf:
        infos = zf.infolist()
        if len(infos) > limits.max_npz_members:
            rf.error = "too many arrays in NPZ; not parsed"
            return rf
        for info in infos:
            name = info.filename
            if not name.endswith(".npy") or "/" in name or ".." in name:
                rf.notes.append(f"skipped non-array member {safe_text(name, 60)}")
                continue
            arr_name = safe_text(name[:-4], 60)
            if info.file_size > limits.max_npz_array_bytes + 4096:
                rf.fields.append(arr_name)
                rf.notes.append(f"{arr_name}: too large; header not read")
                continue
            try:
                with zf.open(info) as fh:
                    version = npformat.read_magic(fh)
                    if version == (1, 0):
                        shape, _fortran, dtype = npformat.read_array_header_1_0(fh)
                    elif version == (2, 0):
                        shape, _fortran, dtype = npformat.read_array_header_2_0(fh)
                    else:
                        rf.notes.append(f"{arr_name}: unsupported .npy version")
                        continue
            except (ValueError, OSError, zipfile.BadZipFile, EOFError, SyntaxError,
                    MemoryError) as exc:
                rf.notes.append(f"{arr_name}: unreadable header ({type(exc).__name__})")
                continue
            rf.fields.append(arr_name)
            if dtype.hasobject:
                rf.notes.append(
                    f"{arr_name}: object dtype requires pickle; not loaded (pickle disabled)"
                )
                continue
            rf.notes.append(f"{arr_name}: shape={list(shape)[:8]} dtype={dtype.str}")
            if not is_metric_name(arr_name):
                continue
            rf.metric_fields.append(arr_name)
            # The header's shape is attacker-controlled: check the bytes it implies
            # against both the cap and the member's real size before reading.
            declared = math.prod(int(d) for d in shape) * dtype.itemsize
            if declared > limits.max_npz_array_bytes or declared > info.file_size:
                rf.notes.append(f"{arr_name}: declared size {declared} bytes exceeds the "
                                "limit or the stored data; values not read")
                continue
            try:
                with zf.open(info) as fh:
                    arr = npformat.read_array(fh, allow_pickle=False)
                flat = np.asarray(arr, dtype=float).ravel()
                flat = flat[np.isfinite(flat)]
                if flat.size:
                    rf.observations.append(MetricObservation(path, arr_name, float(flat.max()), "max"))
                    rf.observations.append(MetricObservation(path, arr_name, float(flat.min()), "min"))
                    rf.observations.append(MetricObservation(path, arr_name, float(flat[-1]), "last"))
            except (ValueError, TypeError, OSError, MemoryError, zipfile.BadZipFile,
                    EOFError) as exc:
                rf.notes.append(f"{arr_name}: values not read ({type(exc).__name__})")
    return rf


# ── Code (parsed, never executed) ──────────────────────────────────────

def _call_name(node: ast.Call) -> str | None:
    f = node.func
    if isinstance(f, ast.Name):
        return f.id
    if isinstance(f, ast.Attribute):
        return f.attr
    return None


_IMPORT_RE = re.compile(
    r"(?m)^[ \t]*(?:from[ \t]+([A-Za-z_][\w.]{0,200})[ \t]+import|import[ \t]+([A-Za-z_][\w.]{0,200}))")


def _regex_imports(facts: CodeFacts, source: str) -> CodeFacts:
    facts.parsed = False
    for m in _IMPORT_RE.finditer(source):
        facts.imports.add(m.group(1) or m.group(2))
        if len(facts.imports) >= 500:
            break
    return facts


def analyze_python(path: str, source: str, max_parse_bytes: int = 256 * 1024) -> CodeFacts:
    facts = CodeFacts(path=path)
    # ast.parse needs roughly 250x the source size in memory, so large sources
    # are never parsed; their imports are found with a linear-time regex.
    if len(source.encode("utf-8", "replace")) > max_parse_bytes:
        return _regex_imports(facts, source)
    try:
        tree = ast.parse(source, filename=path)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return _regex_imports(facts, source)
    notable = SEED_CALLS | SPLIT_CALLS | CLASSIFICATION_CALLS | REGRESSION_CALLS | RL_CALLS
    try:
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    facts.imports.add(a.name)
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                facts.imports.add(node.module)
            elif isinstance(node, ast.Call):
                name = _call_name(node)
                if name in notable:
                    prev = facts.calls.get(name)
                    facts.calls[name] = node.lineno if prev is None else min(prev, node.lineno)
                if name in SEED_CALLS:
                    facts.seed_lines.append(node.lineno)
                for kw in node.keywords:
                    if kw.arg in {"random_state", "seed"} and not (
                        isinstance(kw.value, ast.Constant) and kw.value.value is None
                    ):
                        facts.seed_lines.append(node.lineno)
    except RecursionError:
        facts.parsed = False
    facts.seed_lines = sorted(set(facts.seed_lines))[:20]
    return facts


def _notebook_source(data: bytes) -> str | None:
    try:
        nb = json.loads(data.decode("utf-8", errors="replace"))
    except (ValueError, RecursionError):
        return None
    if not isinstance(nb, dict) or not isinstance(nb.get("cells"), list):
        return None
    chunks: list[str] = []
    for cell in nb["cells"][:2000]:
        if not isinstance(cell, dict) or cell.get("cell_type") != "code":
            continue
        src = cell.get("source", "")
        src = "".join(src) if isinstance(src, list) else str(src)
        # Drop IPython magics / shell escapes so ast can parse the rest.
        lines = [ln for ln in src.splitlines() if not ln.lstrip().startswith(("%", "!", "?"))]
        chunks.append("\n".join(lines))
    return "\n\n".join(chunks)


# ── Dependencies ───────────────────────────────────────────────────────

_REQ_NAME = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)")


def _parse_requirement(line: str) -> tuple[str, bool] | None:
    line = line.split("#", 1)[0].strip()
    if not line or line.startswith(("-", "git+", "http")):
        return None
    m = _REQ_NAME.match(line)
    if not m:
        return None
    return m.group(1).lower().replace("_", "-"), ("==" in line or "===" in line)


def parse_dependencies(path: str, data: bytes) -> list[tuple[str, bool]] | None:
    base = posixpath.basename(path).lower()
    text = data.decode("utf-8", errors="replace")
    deps: list[tuple[str, bool]] = []
    if base.startswith("requirements") and base.endswith((".txt", ".in")):
        for line in text.splitlines()[:2000]:
            r = _parse_requirement(line)
            if r:
                deps.append(r)
        return deps
    if base == "pyproject.toml":
        try:
            doc = tomllib.loads(text)
        except tomllib.TOMLDecodeError:
            return []
        proj = doc.get("project", {}) if isinstance(doc.get("project"), dict) else {}
        items = list(proj.get("dependencies", []) or [])
        poetry = doc.get("tool", {}).get("poetry", {}) if isinstance(doc.get("tool"), dict) else {}
        if isinstance(poetry, dict) and isinstance(poetry.get("dependencies"), dict):
            for k, v in poetry["dependencies"].items():
                if k.lower() != "python":
                    items.append(f"{k}=={v}" if isinstance(v, str) and v[:1].isdigit() else k)
        for it in items[:2000]:
            if isinstance(it, str):
                r = _parse_requirement(it)
                if r:
                    deps.append(r)
        return deps
    if base in {"environment.yml", "environment.yaml"}:
        for line in text.splitlines()[:2000]:
            s = line.strip()
            if s.startswith("- ") and not s.endswith(":"):
                r = _parse_requirement(s[2:].replace("=", "==", 1) if "==" not in s else s[2:])
                if r:
                    deps.append(r)
        return deps
    return None


# ── Orchestration ──────────────────────────────────────────────────────

def extract_evidence(snapshot: RepoSnapshot, limits: Limits, deadline: Deadline) -> Evidence:
    ev = Evidence(snapshot=snapshot)
    for path in sorted(snapshot.files):
        deadline.check("evidence extraction")
        ext = _ext(path)
        entry = snapshot.files[path]
        if ext in MODEL_EXTENSIONS:
            # Metadata only. Never opened, never deserialized.
            ev.model_artifacts.append((path, entry.size))
            continue
        data = snapshot.contents.get(path)
        if data is None:
            continue
        try:
            _extract_one(ev, path, ext, data, limits)
        except (MemoryError, RecursionError, ValueError, TypeError, OverflowError,
                UnicodeError, KeyError, IndexError) as exc:
            # A malformed file must never fail the whole scan.
            ev.notes.append(f"{safe_text(path, 200)}: not parsed ({type(exc).__name__})")
            if ext in RESULT_EXTENSIONS:
                ev.result_files.append(ResultFile(
                    path=path, format=ext.lstrip("."),
                    error=f"could not be parsed ({type(exc).__name__})"))
    ev.facts = ev.facts[:100]
    return ev


def _extract_one(ev: Evidence, path: str, ext: str, data: bytes, limits: Limits) -> None:
    if ext == ".py":
        ev.code.append(analyze_python(path, data.decode("utf-8", errors="replace"),
                                      limits.max_python_parse_bytes))
    elif ext == ".ipynb":
        src = _notebook_source(data)
        if src is not None:
            ev.code.append(analyze_python(path, src, limits.max_python_parse_bytes))
    elif ext in {".csv", ".tsv"}:
        ev.result_files.append(parse_csv(path, data, limits))
    elif ext == ".npz":
        ev.result_files.append(parse_npz(path, data, limits))
    elif ext == ".json":
        rf = parse_json_result(path, data, limits, ev.facts)
        if rf.metric_fields or rf.error is None and _looks_like_results(path):
            ev.result_files.append(rf)
    deps = parse_dependencies(path, data)
    if deps is not None:
        ev.dependencies[path] = deps


def _looks_like_results(path: str) -> bool:
    toks = tokens_of(path)
    return bool(toks & {"results", "result", "metrics", "metric", "eval", "evaluation",
                        "scores", "selection", "summary", "report", "reports", "runs"})
