"""Optional AI hypotheses, strictly grounded in extracted evidence.

* Provider keys are read only from environment variables, never from users.
* Only extracted evidence (paths, field names, metric values, check results) is
  sent — never raw source files.
* Model output must be JSON; every hypothesis must cite known paths, may only
  cite known fields, must not mention unknown file names, and must not contain
  numbers absent from the evidence (no invented results or targets). Anything
  failing validation is dropped and counted.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import os
import re
import threading
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Protocol

from .redact import redact, safe_text

log = logging.getLogger("maira_hosted.ai")

MAX_HYPOTHESES = 5
MAX_PAYLOAD_CHARS = 24_000
MAX_OUTPUT_TOKENS = 8000

# Exactly what build_payload() sends, shown to users before they opt in.
# tests/hosted/test_ai_grounding.py checks this stays in sync with the payload keys.
PAYLOAD_DISCLOSURE: dict[str, str] = {
    "project_type": "the detected project type, task, domains and confidence",
    "type_signals": "the classification signals: repository file paths with the import, "
                    "call or metric field that triggered each",
    "observed_results": "for result files (CSV/TSV/JSON/NPZ): their paths, column/field "
                        "names, and extracted metric values with their row label (for "
                        "example a model name or run id from the file)",
    "facts": "values of keys such as dataset, model, task, target and seed found in JSON "
             "files (strings are included, truncated to 100 characters)",
    "reproducibility": "the status of each reproducibility check and the file paths it cites",
    "gaps": "the gap statements in the report, which quote file paths and field names",
    "known_paths": "up to 400 repository file paths",
    "known_fields": "up to 400 extracted field and column names",
}
PAYLOAD_NOT_SENT = ("raw file contents, source code, notebook cells, README text, "
                    "dependency lists and model files are never sent")

SYSTEM_PROMPT = """You review static evidence extracted from an ML repository.
You will receive JSON evidence. Rules:
- Use ONLY the evidence. Do not assume files, code, metrics, or results that are not listed.
- Every hypothesis must cite at least one path from known_paths in "cited_paths".
- "cited_fields" may only contain names from known_fields.
- Never mention a file that is not in known_paths. Never name source files you have not been given.
- Do not state numeric targets or predicted improvements. Only quote numbers that appear in the evidence.
- Respect project_type. If project_type.label is UNKNOWN or limited_mode is true, give no
  paradigm-specific advice (e.g. no reinforcement-learning or reward advice for a supervised project).
- These are hypotheses for a human to verify, not facts.
Respond with JSON only:
{"hypotheses": [{"text": "...", "cited_paths": ["..."], "cited_fields": ["..."]}]}
At most 5 hypotheses. If the evidence supports none, return {"hypotheses": []}."""


@dataclass
class Completion:
    text: str
    truncated: bool = False  # output hit the token limit
    refused: bool = False


class AIProvider(Protocol):
    name: str
    model: str

    def complete(self, system: str, user: str, max_tokens: int, timeout: float) -> Completion: ...


class AnthropicProvider:
    name = "anthropic"

    def __init__(self, api_key: str, model: str) -> None:
        self._key = api_key
        self.model = model

    def complete(self, system: str, user: str, max_tokens: int, timeout: float) -> Completion:
        import anthropic

        # No retries: the job's hard wall-clock limit must cover the whole call.
        client = anthropic.Anthropic(api_key=self._key, timeout=timeout, max_retries=0)
        msg = client.beta.messages.create(
            model=self.model, max_tokens=max_tokens, system=system,
            messages=[{"role": "user", "content": user}],
            output_config={"effort": "low"},
            # Server-side refusal fallback (re-runs on a fallback model if declined).
            betas=["server-side-fallback-2026-07-01"], fallbacks="default",
        )
        text = "".join(str(getattr(b, "text", "")) for b in msg.content
                       if getattr(b, "type", "") == "text")
        return Completion(text, truncated=msg.stop_reason == "max_tokens",
                          refused=msg.stop_reason == "refusal")


class GroqProvider:
    name = "groq"

    def __init__(self, api_key: str, model: str) -> None:
        self._key = api_key
        self.model = model

    def complete(self, system: str, user: str, max_tokens: int, timeout: float) -> Completion:
        from groq import Groq

        client = Groq(api_key=self._key, timeout=timeout, max_retries=0)
        resp = client.chat.completions.create(
            model=self.model, max_tokens=max_tokens,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        )
        choice = resp.choices[0]
        return Completion(choice.message.content or "",
                          truncated=choice.finish_reason == "length")


# name -> (class, key env var, default model, SDK import name)
_PROVIDERS: dict[str, tuple[type[AnthropicProvider] | type[GroqProvider], str, str, str]] = {
    "anthropic": (AnthropicProvider, "ANTHROPIC_API_KEY", "claude-opus-5-5", "anthropic"),
    "groq": (GroqProvider, "GROQ_API_KEY", "llama-3.3-70b-versatile", "groq"),
}


def _sdk_installed(module: str) -> bool:
    return importlib.util.find_spec(module) is not None


def ai_status(environ: Mapping[str, str] | None = None) -> tuple[bool, str]:
    """(available, reason). The reason is safe to log; it never contains the key."""
    env = os.environ if environ is None else environ
    name = (env.get("MAIRA_AI_PROVIDER") or "").strip().lower()
    if not name:
        return False, "MAIRA_AI_PROVIDER is not set"
    if name not in _PROVIDERS:
        return False, f"unknown MAIRA_AI_PROVIDER {name[:20]!r}"
    _cls, key_var, _model, sdk = _PROVIDERS[name]
    if not env.get(key_var):
        return False, f"{key_var} is not set"
    if not _sdk_installed(sdk):
        return False, (f"the {sdk!r} package is not installed (build the image with "
                       f"--build-arg MAIRA_AI_SDK={sdk})")
    return True, ""


def provider_from_env(environ: Mapping[str, str] | None = None) -> AIProvider | None:
    """Return the configured provider, or None (AI unavailable).

    AI is reported unavailable unless the provider, its key, *and* its SDK are all
    present, so the UI never offers an AI step that would fail on import.
    """
    env = os.environ if environ is None else environ
    ok, _reason = ai_status(env)
    if not ok:
        return None
    name = (env.get("MAIRA_AI_PROVIDER") or "").strip().lower()
    cls, key_var, default_model, _sdk = _PROVIDERS[name]
    return cls(env[key_var], env.get("MAIRA_AI_MODEL") or default_model)


class DailyQuota:
    """Process-wide daily cap on AI calls (UTC day). Single-instance only."""

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self._day = ""
        self._used = 0
        self._lock = threading.Lock()

    def try_acquire(self) -> bool:
        today = datetime.now(UTC).strftime("%Y-%m-%d")
        with self._lock:
            if today != self._day:
                self._day, self._used = today, 0
            if self._used >= self.limit:
                return False
            self._used += 1
            return True


@dataclass
class AIResult:
    status: str  # ok | unavailable | not_requested | quota_exceeded | error
    provider: str | None = None
    model: str | None = None
    hypotheses: list[dict[str, Any]] = field(default_factory=list)
    rejected: int = 0
    message: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {"status": self.status, "provider": self.provider, "model": self.model,
                "hypotheses": self.hypotheses, "rejected_unverifiable": self.rejected,
                "message": self.message,
                "notice": "AI hypotheses are unverified suggestions generated from the "
                          "extracted evidence above. They are not observed facts."}


_PATHLIKE = re.compile(
    r"(?<![\w/.-])([\w./-]*[\w-]\.(?:py|ipynb|r|csv|tsv|json|npz|ya?ml|toml|txt|md|cfg|ini|"
    r"pt|pth|pkl|joblib|h5|ckpt|onnx|safetensors|sh|lock))\b",
    re.I,
)
# Any number: integers, decimals, percentages, scientific notation.
_NUMBER = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?(?:[eE][-+]?\d+)?\s?%?)(?![\w.]*\w)")
_IDENTIFIER = re.compile(r"[\w./\[\]-]+")

# Advice that only makes sense for one paradigm. A hypothesis for a project of a
# different (or unknown) type that uses these terms is rejected, unless the term
# is literally part of an extracted field name.
PARADIGM_TERMS: dict[str, tuple[str, ...]] = {
    "REINFORCEMENT_LEARNING": (
        r"rewards?", r"reinforcement", r"\bRL\b", r"ppo", r"dqn", r"a2c", r"a3c", r"sac",
        r"td3", r"ddpg", r"trpo", r"q[- ]learning", r"q[- ]values?", r"policy gradients?",
        r"actor[- ]critic", r"replay buffers?", r"episodes?", r"episodic", r"gym",
        r"gymnasium", r"stable[- ]baselines3?", r"observation space", r"action space",
        r"exploration", r"discount factor", r"rollouts?", r"environment steps",
    ),
    "SUPERVISED_LEARNING": (
        r"cross[- ]validation", r"k[- ]fold", r"train[/ -]test split", r"confusion matrix",
        r"class (?:imbalance|weights?)", r"logistic regression", r"random forest",
        r"xgboost", r"lightgbm", r"catboost", r"labelled data", r"labeled data",
        r"stratif\w+",
    ),
}
_PARADIGM_RE = {k: [re.compile(rf"(?<![\w-]){t}(?![\w-])", re.I) for t in v]
                for k, v in PARADIGM_TERMS.items()}
_ALLOWED_ITEM_KEYS = {"text", "cited_paths", "cited_fields"}


def _number_known(token: str, known: list[float]) -> bool:
    t = token.strip()
    pct = t.endswith("%")
    try:
        v = float(t.rstrip("%").strip())
    except ValueError:
        return False
    candidates = [v / 100.0, v] if pct else [v]
    for c in candidates:
        for k in known:
            tol = max(abs(k) * 0.005, 0.0005)
            if abs(c - k) <= tol:
                return True
    return False


def _strip_known_identifiers(text: str, known_paths: set[str], known_fields: set[str],
                             basenames: set[str]) -> str:
    """Remove path and field tokens so digits inside names (e.g. 'top5', 'v2.csv')
    are not mistaken for claimed numbers."""
    def repl(m: re.Match[str]) -> str:
        tok = m.group(0).strip(".,;:()[]")
        return " " if tok in known_paths or tok in known_fields or tok in basenames else m.group(0)
    return _IDENTIFIER.sub(repl, text)


def paradigm_violation(text: str, label: str, known_fields: set[str]) -> str | None:
    """Return the offending paradigm if ``text`` gives advice for a different one."""
    field_text = " ".join(known_fields)
    for paradigm, patterns in _PARADIGM_RE.items():
        if paradigm == label:
            continue
        for pat in patterns:
            if pat.search(text) and not pat.search(field_text):
                return paradigm
    return None


def _extract_json_object(raw: str) -> Any:
    """Parse output that must be exactly one JSON object (optionally fenced)."""
    text = (raw or "").strip()
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.S)
    if fence:
        text = fence.group(1)
    if not text.startswith("{") or not text.endswith("}"):
        return None
    try:
        return json.loads(text)
    except (ValueError, RecursionError):
        return None


def ground_hypotheses(raw: str, known_paths: set[str], known_fields: set[str],
                      known_numbers: list[float], label: str = "UNKNOWN"
                      ) -> tuple[list[dict[str, Any]], int, bool]:
    """Validate model output server-side. Returns (accepted, rejected_count, parsed_ok).

    The whole response must be one JSON object ``{"hypotheses": [...]}``; anything
    else (prose, truncated JSON, extra keys) is treated as malformed. Each item
    must cite at least one known path, only known fields, mention no unknown
    file, contain no number absent from the evidence, and give no advice
    specific to a paradigm other than ``label``.
    """
    obj = _extract_json_object(raw)
    if not isinstance(obj, dict) or set(obj) != {"hypotheses"}:
        return [], 0, False
    items = obj["hypotheses"]
    if not isinstance(items, list):
        return [], 0, False
    basenames = {p.rsplit("/", 1)[-1] for p in known_paths}
    accepted: list[dict[str, Any]] = []
    rejected = 0
    for it in items[:20]:
        ok = (isinstance(it, dict) and set(it) <= _ALLOWED_ITEM_KEYS
              and isinstance(it.get("text"), str))
        if ok:
            text = it["text"].strip()
            paths = it.get("cited_paths") or []
            fields_ = it.get("cited_fields") or []
            ok = (
                0 < len(text) <= 800
                and isinstance(paths, list) and isinstance(fields_, list)
                and 0 < len(paths) <= 10 and len(fields_) <= 10
                and all(isinstance(p, str) and p in known_paths for p in paths)
                and all(isinstance(f, str) and f in known_fields for f in fields_)
                and all(t in known_paths or t in basenames for t in _PATHLIKE.findall(text))
            )
            if ok:
                stripped = _strip_known_identifiers(text, known_paths, known_fields, basenames)
                ok = (all(_number_known(t, known_numbers) for t in _NUMBER.findall(stripped))
                      and paradigm_violation(text, label, known_fields) is None)
        if ok and len(accepted) < MAX_HYPOTHESES:
            accepted.append({"text": safe_text(text, 800), "cited_paths": paths,
                             "cited_fields": fields_, "label": "AI hypothesis (unverified)"})
        else:
            rejected += 1
    return accepted, rejected, True


def build_payload(report_core: dict[str, Any], known_paths: set[str],
                  known_fields: set[str]) -> str:
    """Serialize the evidence sent to the provider, always as complete JSON.

    Lists are shrunk structurally until the payload fits; the string is never cut.
    """
    pt = report_core["project_type"]
    full = {
        "project_type": {k: pt[k] for k in ("label", "task", "domains", "confidence",
                                            "limited_mode")},
        "type_signals": pt["signals"][:15],
        "observed_results": [
            {"path": r["path"], "fields": r["fields"][:30], "metric_fields": r["metric_fields"][:20],
             "observations": r["observations"][:20]}
            for r in report_core["observed"]["result_files"][:20]
        ],
        "facts": report_core["observed"]["facts"][:30],
        "reproducibility": [{"id": c["id"], "status": c["status"],
                             "paths": [e["path"] for e in c["evidence"][:5]]}
                            for c in report_core["reproducibility"]],
        "gaps": [{"id": g["id"], "statement": g["statement"]} for g in report_core["gaps"]],
        "known_paths": sorted(known_paths)[:400],
        "known_fields": sorted(known_fields)[:400],
    }
    assert set(full) == set(PAYLOAD_DISCLOSURE)

    def encode(payload: dict[str, Any]) -> str:
        return redact(json.dumps(payload, ensure_ascii=False))

    text = encode(full)
    shrink_order = ["known_paths", "known_fields", "observed_results", "facts",
                    "type_signals", "gaps", "reproducibility"]
    while len(text) > MAX_PAYLOAD_CHARS:
        for key in shrink_order:
            lst = full[key]
            if len(lst) > 1:
                full[key] = lst[: max(1, len(lst) * 2 // 3)]
                break
        else:
            for r in full["observed_results"]:
                r["fields"], r["observations"] = r["fields"][:5], r["observations"][:5]
            full["gaps"] = [{"id": g["id"], "statement": safe_text(g["statement"], 200)}
                            for g in full["gaps"]]
            text = encode(full)
            if len(text) > MAX_PAYLOAD_CHARS:
                raise ValueError("AI payload could not be reduced to the size limit")
            break
        text = encode(full)
    return text


def run_ai(provider: AIProvider | None, *, consent: bool, quota_granted: bool,
           report_core: dict[str, Any], known_paths: set[str], known_fields: set[str],
           known_numbers: list[float], timeout: float = 30.0) -> AIResult:
    if provider is None:
        return AIResult("unavailable", message="AI hypotheses are unavailable: no AI provider "
                                               "is configured on this server.")

    def result(status: str, message: str, **kw: Any) -> AIResult:
        return AIResult(status, provider=provider.name, model=provider.model,
                        message=message, **kw)

    if not consent:
        return result("not_requested",
                      "AI step skipped: the data-sharing notice was not accepted.")
    pt = report_core["project_type"]
    if pt.get("limited_mode"):
        # Uncertain project type: no paradigm-specific advice, so no AI call at all.
        return result("skipped_limited_mode",
                      "AI step skipped: the project type is uncertain, so no data was sent.")
    if not quota_granted:
        return result("quota_exceeded",
                      "AI step skipped: the daily AI quota for this service is used up.")
    try:
        payload = build_payload(report_core, known_paths, known_fields)
    except ValueError:
        return result("error", "The evidence was too large to send to the AI provider.")
    try:
        out = provider.complete(SYSTEM_PROMPT, payload, max_tokens=MAX_OUTPUT_TOKENS,
                                timeout=timeout)
    except Exception as exc:  # noqa: BLE001 - provider SDK errors vary; never leak details
        log.warning("AI provider call failed exc=%s", type(exc).__name__)
        return result("error", "The AI provider request failed. "
                               "Deterministic findings above are unaffected.")
    if out.refused:
        return result("error", "The AI provider declined the request; nothing was kept.")
    if out.truncated:
        return result("error", "The AI response was cut off at its length limit and was "
                               "discarded.")
    accepted, rejected, parsed = ground_hypotheses(out.text, known_paths, known_fields,
                                                   known_numbers, pt.get("label", "UNKNOWN"))
    if not parsed:
        return result("error", "The AI response was not valid structured output and was discarded.")
    msg = (f"{rejected} AI suggestion(s) were discarded because they cited unknown paths, "
           "fields, or numbers, or gave advice for a different project type.") if rejected else ""
    return result("ok", msg, hypotheses=accepted, rejected=rejected)
