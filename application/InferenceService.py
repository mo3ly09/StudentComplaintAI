"""Offline, lazy inference adapters. No database, research data or HTTP access."""
from dataclasses import dataclass
from importlib.metadata import version
import math
import threading
import time

from application import ModelRegistry as registry


@dataclass(frozen=True)
class Suggestion:
    rank: int
    label: str
    score: float


@dataclass(frozen=True)
class InferenceResult:
    task: str
    outcome: str
    threshold: float | None
    maximumScore: float | None
    reviewFlag: bool
    truncated: bool | None
    latencyMs: float
    suggestions: tuple
    staffConfirmationRequired: bool = True


def validateDescription(text):
    if not isinstance(text, str) or not 1 <= len(text.strip()) <= 4000 or len(text) > 4000:
        raise ValueError("Complaint description must contain 1–4000 characters")
    return text


def requireSoftware(*packages):
    for package in packages:
        if version(package) != registry.SOFTWARE[package]:
            raise registry.ModelUnavailable("Model software version mismatch")


def checkedScores(scores, expected):
    values = tuple(float(x) for x in scores)
    if (len(values) != expected or any(not math.isfinite(x) or not 0 <= x <= 1 for x in values)
            or not math.isclose(sum(values), 1.0, abs_tol=1e-6)):
        raise ValueError("Invalid class score vector")
    return values


def rankScores(task, scores, truncated, latency):
    spec = registry.SPECS[task]
    scores = checkedScores(scores, len(spec.labels))
    if (spec.maximumTokens is None and truncated is not None) or (
            spec.maximumTokens is not None and type(truncated) is not bool):
        raise ValueError("Invalid truncation indicator")
    order = sorted(range(len(scores)), key=lambda index: (-scores[index], index))
    suggestions = tuple(Suggestion(rank + 1, spec.labels[index], scores[index])
                        for rank, index in enumerate(order[:spec.ranks]))
    maximum = suggestions[0].score
    return InferenceResult(task, "Success", spec.threshold, maximum,
                           spec.threshold is not None and maximum < spec.threshold,
                           truncated, latency, suggestions)


def failure(task, outcome, latency):
    return InferenceResult(task, outcome, registry.SPECS[task].threshold, None,
                           True, None, latency, ())


def loadCategory(folder):
    requireSoftware("torch", "transformers")
    import torch
    from torch import nn
    from torch.ao.quantization import quantize_dynamic
    from transformers import AutoTokenizer, AutoModelForSequenceClassification

    if "onednn" not in torch.backends.quantized.supported_engines:
        raise registry.ModelUnavailable("Required INT8 backend unavailable")
    torch.backends.quantized.engine = "onednn"
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
    model = AutoModelForSequenceClassification.from_pretrained(
        folder, local_files_only=True, trust_remote_code=False, use_safetensors=True).cpu().float().eval()
    if model.config.label2id != dict(zip(registry.CATEGORIES, range(5))) or model.config.num_labels != 5:
        raise registry.ModelUnavailable("Category label mismatch")
    model = quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8, inplace=False).eval()
    layers = sum(isinstance(layer, torch.ao.nn.quantized.dynamic.Linear) for layer in model.modules())
    if layers != 38:
        raise registry.ModelUnavailable("Category quantised layer count mismatch")

    def predict(text):
        length = len(tokenizer(text, padding=False, truncation=False, add_special_tokens=True)["input_ids"])
        inputs = tokenizer(text, padding=False, truncation=True, max_length=128, return_tensors="pt")
        with torch.inference_mode():
            logits = model(**inputs).logits
            if logits.shape != (1, 5) or not torch.isfinite(logits).all():
                raise ValueError("Invalid category logits")
            scores = torch.softmax(logits.float(), dim=-1)[0].tolist()
        return scores, length > 128
    return predict


def loadSeverity(path):
    requireSoftware("scikit-learn", "joblib")
    import joblib
    import numpy as np
    # Only load locally prepared, fingerprint-verified files; never accept uploads.
    model = joblib.load(path)
    if not np.array_equal(model.classes_, np.arange(4)):
        raise registry.ModelUnavailable("Severity label mismatch")

    def predict(text):
        scores = model.predict_proba([text])
        if scores.shape != (1, 4):
            raise ValueError("Invalid severity scores")
        return scores[0], None  # No fixed token limit; not applicable.
    return predict


def loadRouting(folder):
    requireSoftware("torch", "transformers", "accelerate")
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification

    if not torch.cuda.is_available():
        raise registry.ModelUnavailable("Frozen routing runtime requires CUDA")
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
    model = AutoModelForSequenceClassification.from_pretrained(
        folder, local_files_only=True, trust_remote_code=False, use_safetensors=True).float().to("cuda").eval()
    if model.config.label2id != dict(zip(registry.DEPARTMENTS, range(10))) or model.config.num_labels != 10:
        raise registry.ModelUnavailable("Routing label mismatch")
    with torch.no_grad():
        if any(not torch.isfinite(p).all().item() for p in model.parameters()):
            raise registry.ModelUnavailable("Non-finite routing weights")

    def predict(text):
        length = len(tokenizer(text, padding=False, truncation=False)["input_ids"])
        inputs = tokenizer(text, padding="max_length", truncation=True, max_length=128,
                           return_tensors="pt")
        inputs = {key: value.to("cuda") for key, value in inputs.items()}
        with torch.inference_mode():
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                logits = model(**inputs).logits
            logits = logits.float().cpu()
            if logits.shape != (1, 10) or not torch.isfinite(logits).all():
                raise ValueError("Invalid routing logits")
            scores = torch.softmax(logits, dim=1)[0].tolist()
        return scores, length > 128
    return predict


LOADERS = {"Category": loadCategory, "Severity": loadSeverity, "Routing": loadRouting}


class InferenceService:
    """Per-process model cache. Serialise loading and inference across requests."""
    def __init__(self, modelRegistry=None, loaders=None):
        self.registry = modelRegistry
        self.loaders = LOADERS if loaders is None else loaders
        self.models = {}
        self.lock = threading.RLock()

    def run(self, task, text):
        validateDescription(text)
        if task not in registry.SPECS:
            raise ValueError("Unknown inference task")
        start = time.perf_counter()
        def elapsed():
            return (time.perf_counter() - start) * 1000
        with self.lock:
            if task not in self.models:
                try:
                    if self.registry is None:
                        self.registry = registry.Registry()
                    path = self.registry.verify(task)
                    self.models[task] = self.loaders[task](path)
                except Exception:
                    # No private exception or complaint text is exposed.
                    return failure(task, "Unavailable", elapsed())
            try:
                scores, truncated = self.models[task](text)
                return rankScores(task, scores, truncated, elapsed())
            except Exception:
                # Other tasks continue, preserving independent successes.
                return failure(task, "Failed", elapsed())

    def runAll(self, text):
        validateDescription(text)
        return tuple(self.run(task, text) for task in registry.TASKS)
