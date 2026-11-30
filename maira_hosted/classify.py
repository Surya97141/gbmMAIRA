"""Evidence-weighted project type classification.

Every signal carries the repository path that produced it. Generic words such
as "env", "action", "agent", or "latency" are deliberately *not* RL evidence:
only RL libraries, RL-specific calls, or RL-specific metric fields count.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .extract import Evidence, tokens_of

# Top-level packages only. ``trl`` is deliberately absent: it is an LLM
# fine-tuning library (SFT/DPO/RLHF), and importing it says nothing about the
# project being a reinforcement-learning experiment.
RL_LIBS = {"gym", "gymnasium", "stable_baselines3", "sb3_contrib", "tianshou",
           "pettingzoo", "dm_control", "rl_games", "cleanrl"}
RL_DEPS = {"gym", "gymnasium", "stable-baselines3", "sb3-contrib", "tianshou",
           "pettingzoo", "dm-control"}
SUPERVISED_LIBS = {"sklearn": 2, "xgboost": 3, "lightgbm": 3, "catboost": 3,
                   "ucimlrepo": 2, "imblearn": 2, "optuna": 0}
SUPERVISED_DEPS = {"scikit-learn": 2, "xgboost": 3, "lightgbm": 3, "catboost": 3}
CV_LIBS = {"torchvision", "cv2", "PIL", "timm", "ultralytics", "albumentations",
           "skimage", "kornia", "detectron2", "mmdet"}
NLP_LIBS = {"transformers", "tokenizers", "nltk", "spacy", "sentencepiece", "gensim",
            "datasets"}

# "return"/"returns" alone are not RL evidence (finance returns, function
# returns); only explicitly episodic names count.
RL_METRIC_TOKENS = {"reward", "rewards"}
RL_METRIC_EXACT = {"ep_rew_mean", "episode_reward", "mean_reward", "ep_len_mean",
                   "episode_return", "mean_episode_return", "ep_ret_mean", "eval_return"}
CLASSIFICATION_METRIC_TOKENS = {"accuracy", "acc", "f1", "precision", "recall", "auc",
                                "auroc", "auprc", "roc", "kappa", "mcc"}
REGRESSION_METRIC_TOKENS = {"rmse", "mse", "mae", "mape", "r2"}

PARADIGMS = ("SUPERVISED_LEARNING", "REINFORCEMENT_LEARNING")


@dataclass
class Signal:
    paradigm: str  # SUPERVISED_LEARNING | REINFORCEMENT_LEARNING | TASK:* | DOMAIN:*
    path: str
    detail: str
    weight: int

    def as_dict(self) -> dict[str, Any]:
        return {"supports": self.paradigm, "path": self.path, "detail": self.detail,
                "weight": self.weight}


@dataclass
class Classification:
    label: str  # SUPERVISED_LEARNING | REINFORCEMENT_LEARNING | UNKNOWN
    task: str | None  # CLASSIFICATION | REGRESSION | None
    domains: list[str]
    confidence: str  # HIGH | MEDIUM | LOW
    score: float
    scores: dict[str, int]
    signals: list[Signal] = field(default_factory=list)
    explanation: str = ""

    @property
    def limited_mode(self) -> bool:
        return self.label == "UNKNOWN" or self.confidence == "LOW"

    def as_dict(self) -> dict[str, Any]:
        return {
            "label": self.label, "task": self.task, "domains": self.domains,
            "confidence": self.confidence, "confidence_score": self.score,
            "scores": self.scores, "limited_mode": self.limited_mode,
            "explanation": self.explanation,
            "signals": [s.as_dict() for s in self.signals[:40]],
        }


def _root(mod: str) -> str:
    return mod.split(".")[0]


def classify(ev: Evidence) -> Classification:
    sig: list[Signal] = []

    # Imports and calls (strongest evidence).
    for cf in ev.code:
        roots = {_root(m) for m in cf.imports}
        for lib in sorted(roots & RL_LIBS):
            sig.append(Signal("REINFORCEMENT_LEARNING", cf.path, f"imports {lib}", 4))
        if any(m.startswith("ray.rllib") for m in cf.imports):
            sig.append(Signal("REINFORCEMENT_LEARNING", cf.path, "imports ray.rllib", 4))
        for lib, w in SUPERVISED_LIBS.items():
            if w and lib in roots:
                sig.append(Signal("SUPERVISED_LEARNING", cf.path, f"imports {lib}", w))
        for call in ("train_test_split", "StratifiedKFold", "KFold", "cross_val_score",
                     "cross_validate", "GroupKFold", "StratifiedShuffleSplit"):
            if call in cf.calls:
                sig.append(Signal("SUPERVISED_LEARNING", cf.path,
                                  f"calls {call} (line {cf.calls[call]})", 3))
        for call in sorted(set(cf.calls) & {"accuracy_score", "f1_score", "precision_score",
                                            "recall_score", "roc_auc_score",
                                            "classification_report", "confusion_matrix",
                                            "CrossEntropyLoss", "balanced_accuracy_score",
                                            "BCEWithLogitsLoss", "log_loss"}):
            sig.append(Signal("TASK:CLASSIFICATION", cf.path,
                              f"uses {call} (line {cf.calls[call]})", 2))
        for call in sorted(set(cf.calls) & {"mean_squared_error", "mean_absolute_error",
                                            "r2_score", "MSELoss", "root_mean_squared_error"}):
            sig.append(Signal("TASK:REGRESSION", cf.path,
                              f"uses {call} (line {cf.calls[call]})", 2))
        if roots & RL_LIBS and ("make" in cf.calls or "learn" in cf.calls):
            name = "make" if "make" in cf.calls else "learn"
            sig.append(Signal("REINFORCEMENT_LEARNING", cf.path,
                              f"calls {name}() alongside an RL library (line {cf.calls[name]})", 2))
        for lib in sorted(roots & CV_LIBS):
            sig.append(Signal("DOMAIN:COMPUTER_VISION", cf.path, f"imports {lib}", 1))
        for lib in sorted(roots & NLP_LIBS):
            sig.append(Signal("DOMAIN:NLP", cf.path, f"imports {lib}", 1))

    # Declared dependencies (weaker: declared, not necessarily used).
    for path, deps in ev.dependencies.items():
        names = {d for d, _ in deps}
        for d in sorted(names & RL_DEPS):
            sig.append(Signal("REINFORCEMENT_LEARNING", path, f"declares dependency {d}", 1))
        for d in SUPERVISED_DEPS:
            if d in names:
                sig.append(Signal("SUPERVISED_LEARNING", path, f"declares dependency {d}", 1))

    # Metric fields in result files.
    for rf in ev.result_files:
        cls_fields, reg_fields, rl_fields = [], [], []
        for f in rf.metric_fields:
            toks = tokens_of(f)
            leaf = f.split(".")[-1].lower()
            if toks & RL_METRIC_TOKENS or leaf in RL_METRIC_EXACT:
                rl_fields.append(f)
            elif toks & CLASSIFICATION_METRIC_TOKENS:
                cls_fields.append(f)
            elif toks & REGRESSION_METRIC_TOKENS:
                reg_fields.append(f)
        if cls_fields:
            sig.append(Signal("SUPERVISED_LEARNING", rf.path,
                              f"classification metric fields: {', '.join(cls_fields[:4])}", 2))
            sig.append(Signal("TASK:CLASSIFICATION", rf.path,
                              f"metric fields: {', '.join(cls_fields[:4])}", 2))
        if reg_fields:
            sig.append(Signal("SUPERVISED_LEARNING", rf.path,
                              f"regression metric fields: {', '.join(reg_fields[:4])}", 2))
            sig.append(Signal("TASK:REGRESSION", rf.path,
                              f"metric fields: {', '.join(reg_fields[:4])}", 2))
        if rl_fields:
            sig.append(Signal("REINFORCEMENT_LEARNING", rf.path,
                              f"RL metric fields: {', '.join(rl_fields[:4])}", 3))
        if rf.format == "npz" and {"results", "timesteps", "ep_lengths"} <= set(rf.fields):
            sig.append(Signal("REINFORCEMENT_LEARNING", rf.path,
                              "Stable-Baselines3 EvalCallback layout (results, timesteps, ep_lengths)",
                              4))

    # Score paradigms. Cap per-path contribution so one file can't dominate.
    scores = {p: 0 for p in PARADIGMS}
    per_path: dict[tuple[str, str], int] = {}
    for s in sig:
        if s.paradigm in scores:
            key = (s.paradigm, s.path)
            add = min(s.weight, max(0, 6 - per_path.get(key, 0)))
            per_path[key] = per_path.get(key, 0) + add
            scores[s.paradigm] += add

    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    (top, top_score), (second, second_score) = ranked[0], ranked[1]
    score = round(top_score / (top_score + second_score + 4), 2) if top_score else 0.0

    if top_score >= 8 and top_score >= 2 * max(second_score, 1):
        confidence = "HIGH"
    elif top_score >= 4 and top_score >= 1.5 * max(second_score, 1):
        confidence = "MEDIUM"
    elif top_score >= 3 and top_score > second_score:
        confidence = "LOW"
    else:
        confidence = "LOW"
        top = "UNKNOWN"

    task = None
    if top == "SUPERVISED_LEARNING":
        c = sum(s.weight for s in sig if s.paradigm == "TASK:CLASSIFICATION")
        r = sum(s.weight for s in sig if s.paradigm == "TASK:REGRESSION")
        if c > r:
            task = "CLASSIFICATION"
        elif r > c:
            task = "REGRESSION"
    domains = sorted({s.paradigm.split(":", 1)[1] for s in sig if s.paradigm.startswith("DOMAIN:")})

    if top == "UNKNOWN":
        if top_score == 0 and second_score == 0:
            expl = ("No library imports, calls, or metric fields specific to supervised or "
                    "reinforcement learning were found. Showing a limited artifact summary.")
        else:
            expl = (f"Evidence is insufficient or conflicting (supervised={scores['SUPERVISED_LEARNING']}, "
                    f"reinforcement={scores['REINFORCEMENT_LEARNING']}). "
                    "Showing a limited artifact summary; no paradigm-specific advice is given.")
    else:
        expl = (f"{top} chosen with score {top_score} vs {second} {second_score}, "
                "from the cited imports, calls, and metric fields.")
    sig.sort(key=lambda s: (-s.weight, s.path))
    return Classification(label=top, task=task, domains=domains, confidence=confidence,
                          score=score, scores=scores, signals=sig, explanation=expl)
