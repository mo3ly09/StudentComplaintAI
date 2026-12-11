"""Evaluate the fixed five-category classifier and its predefined comparators.

StudentComplaintAI | Mohammed Aly | 6500CSQR
The held-out split is scored only after the development reference is reproduced.
All exported evidence is aggregate; complaint descriptions stay local.
"""

from pathlib import Path
import hashlib
import json
import platform
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import classification_report, confusion_matrix
import torch
from torch import nn
from torch.ao.quantization import quantize_dynamic
import transformers
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "docs/IndependentEvaluationProtocol.md"
SCRIPT = Path(__file__).resolve()
OUTPUT = ROOT / "results/independentTest"
BENCHMARK = ROOT / "results/benchmarkFinal/FinalBenchmarkSummary.json"
CATEGORIES = ["Academic", "Administrative", "Finance", "Infrastructure", "Technical"]
LABELS = dict(zip(CATEGORIES, range(5)))
IDS = list(LABELS.values())
PRIMARY = "WeightedDistilBERT-cpu-INT8-Dynamic"

# These hashes are the actual saved weights and split hashes from Steps 18 and 26.
SOURCES = {
    "BERT": ("models/bert/baselineSeed42/final", "fda1d86074d12af7ce8938e9cdaa83e3bee07ed4f2ff96bb83a7eb91863d0253"),
    "DistilBERT": ("models/distilbert/baselineSeed42/final", "cead492ab5efc4242534d52598e355c0942847a5bf6c0b3dee964a55a5056246"),
    "ALBERT": ("models/albert/baselineSeed42/final", "a63545c69131c1dbdf43da2ba5d8e85d657e88dc8c9ef37ade0be30adefc469d"),
    "WeightedDistilBERT": ("models/distilbert/classWeightedSeed42/final", "15bcd69accdf0f74f69d6124eb8f53d2f5913b66b3174f6138e34610d8071d7f"),
}
SPLITS = {
    "Training": ("data/processed/train.csv", "00ecdc09e1e0eda155b857023eb748e2995928ef7933aeeaa8d32439a62f47d2", 214),
    "Validation": ("data/processed/validation.csv", "d6ef4031d278e3f38bb2c7d5e121169851bf39fa6bf55e5f313a431a91c52589", 54),
    "Testing": ("data/processed/test.csv", "6ab53a1b7798684c2662007cad63587514cac2384796831499b345ccc5b27dd0", 59),
}
CONDITIONS = [
    ("BERT", "FP32"), ("ALBERT", "FP32"), ("DistilBERT", "FP32"),
    ("DistilBERT", "INT8"), ("WeightedDistilBERT", "FP32"), ("WeightedDistilBERT", "INT8"),
]


def checksum(path):
    """Read large files in blocks rather than copying them into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def requireHash(path, expected):
    if checksum(path) != expected:
        raise RuntimeError(f"Integrity check failed: {path.relative_to(ROOT)}")


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def verifyProtocol():
    """Require the plan and evaluation code to be committed before scoring."""
    if OUTPUT.exists():
        raise RuntimeError("Independent results directory already exists. Preserve it; do not rerun automatically.")
    paths = [p.relative_to(ROOT).as_posix() for p in (PROTOCOL, SCRIPT, BENCHMARK)]
    for path in paths:
        git("ls-files", "--error-unmatch", path)
    if git("status", "--porcelain", "--", *paths):
        raise RuntimeError("Commit the protocol, evaluation script and reference benchmark first.")
    return git("rev-parse", "HEAD")


def loadSplit(name):
    path, expected, count = SPLITS[name]
    requireHash(ROOT / path, expected)
    frame = pd.read_csv(ROOT / path, dtype=str, keep_default_na=False)
    needed = {"Complaint_Description", "Category"}
    if not needed.issubset(frame.columns) or len(frame) != count:
        raise RuntimeError(f"Unexpected {name} schema or row count.")
    if set(frame["Category"]) != set(CATEGORIES):
        raise RuntimeError(f"Unexpected {name} category coverage.")
    if frame["Complaint_Description"].str.strip().eq("").any():
        raise RuntimeError(f"Empty complaint in {name}.")
    return frame["Complaint_Description"].tolist(), frame["Category"].map(LABELS).to_numpy()


def conditionKey(name, precision):
    return f"{name}-cpu-{precision}-Dynamic"


def loadModels():
    """Load verified local weights and construct the two INT8 variants in memory."""
    loaded = {}
    for name, (location, expected) in SOURCES.items():
        folder = ROOT / location
        requireHash(folder / "model.safetensors", expected)
        tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
        model = AutoModelForSequenceClassification.from_pretrained(
            folder, local_files_only=True, trust_remote_code=False
        ).cpu().float().eval()
        if model.config.label2id != LABELS or model.config.num_labels != 5:
            raise RuntimeError(f"Unexpected label mapping: {name}")
        loaded[conditionKey(name, "FP32")] = (model, tokenizer, 0)
        if name in ("DistilBERT", "WeightedDistilBERT"):
            compressed = quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8, inplace=False).eval()
            layers = sum(isinstance(layer, torch.ao.nn.quantized.dynamic.Linear) for layer in compressed.modules())
            if layers != 38:
                raise RuntimeError(f"Unexpected quantised layer count: {name}")
            loaded[conditionKey(name, "INT8")] = (compressed, tokenizer, layers)
    return loaded


def evaluate(model, tokenizer, texts, actual):
    """Perform individual inference with the exact Step 26 input protocol."""
    predicted = []
    lengths = tokenizer(texts, padding=False, truncation=False, add_special_tokens=True)["input_ids"]
    truncated = sum(len(ids) > 128 for ids in lengths)
    with torch.inference_mode():
        for text in texts:
            inputs = tokenizer(text, padding=False, truncation=True, max_length=128, return_tensors="pt")
            logits = model(**inputs).logits
            if logits.shape != (1, 5) or not torch.isfinite(logits).all():
                raise RuntimeError("Invalid classifier output.")
            predicted.append(int(torch.softmax(logits.float(), dim=-1).argmax(dim=-1).item()))
    predicted = np.asarray(predicted)
    report = classification_report(actual, predicted, labels=IDS, target_names=CATEGORIES,
                                   output_dict=True, zero_division=0)
    matrix = confusion_matrix(actual, predicted, labels=IDS)
    correct = int((actual == predicted).sum())
    metrics = {
        "Records": len(texts), "CorrectPredictions": correct, "Accuracy": correct / len(texts),
        "MacroPrecision": float(report["macro avg"]["precision"]),
        "MacroRecall": float(report["macro avg"]["recall"]),
        "MacroF1": float(report["macro avg"]["f1-score"]),
        "WeightedF1": float(report["weighted avg"]["f1-score"]),
        "AdministrativeRecall": float(report["Administrative"]["recall"]),
        "TruncatedRecords": int(truncated),
    }
    return metrics, report, matrix


def makeFigures(rows, matrix):
    """Produce report-ready figures without exporting individual records."""
    names = [row["Condition"].replace("-cpu-", " ").replace("-Dynamic", "") for row in rows]
    fig, ax = plt.subplots(figsize=(10, 5))
    colors = ["#237d72" if row["Condition"] == PRIMARY else "#496b91" for row in rows]
    bars = ax.barh(names, [100 * row["MacroF1"] for row in rows], color=colors)
    ax.bar_label(bars, fmt="%.2f%%", padding=4)
    ax.set_xlim(0, 110)
    ax.invert_yaxis()
    ax.set_xlabel("Macro F1 (%)")
    ax.set_title("Held-out classification performance (59 complaints)")
    fig.tight_layout()
    fig.savefig(OUTPUT / "HeldOutMacroF1.png", dpi=250)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 6))
    image = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(5), CATEGORIES, rotation=30, ha="right")
    ax.set_yticks(range(5), CATEGORIES)
    for i in range(5):
        for j in range(5):
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center",
                    color="white" if matrix[i, j] > matrix.max() / 2 else "black")
    ax.set_xlabel("Predicted category")
    ax.set_ylabel("Actual category")
    ax.set_title("Primary candidate: weighted DistilBERT INT8")
    fig.colorbar(image, ax=ax, label="Complaints")
    fig.tight_layout()
    fig.savefig(OUTPUT / "PrimaryConfusionMatrix.png", dpi=250)
    plt.close(fig)


def main():
    commit = verifyProtocol()
    # Retain the successful experimental environment and backend.
    if (platform.python_version(), torch.__version__, transformers.__version__, sklearn.__version__) != (
            "3.11.9", "2.11.0+cu128", "4.57.0", "1.9.1"):
        raise RuntimeError("Environment differs from Step 26. Investigate before scoring.")
    if "onednn" not in torch.backends.quantized.supported_engines:
        raise RuntimeError("The verified oneDNN quantisation backend is unavailable.")
    torch.backends.quantized.engine = "onednn"
    torch.set_num_threads(4)
    torch.manual_seed(42)

    # Verify development provenance, including the exact benchmark source hashes.
    trainingPath, trainingHash, _ = SPLITS["Training"]
    requireHash(ROOT / trainingPath, trainingHash)
    benchmark = json.loads(BENCHMARK.read_text(encoding="utf-8"))
    if benchmark["SourceModelChecksums"] != {name: value[1] for name, value in SOURCES.items()}:
        raise RuntimeError("Benchmark model hashes differ from the fixed protocol.")
    if benchmark["IndependentTestUsed"] or benchmark["ValidationChecksum"] != SPLITS["Validation"][1]:
        raise RuntimeError("Benchmark reference is not the expected development-only experiment.")
    reference = {row["Condition"]: row for row in benchmark["ClassificationResults"]}
    models = loadModels()
    validationTexts, validationActual = loadSplit("Validation")
    validation = {}
    for name, precision in CONDITIONS:
        key = conditionKey(name, precision)
        model, tokenizer, _ = models[key]
        metrics, _, _ = evaluate(model, tokenizer, validationTexts, validationActual)
        expected = reference[key]
        if (metrics["CorrectPredictions"] != expected["CorrectPredictions"] or
                not np.isclose(metrics["MacroF1"], expected["MacroF1"], rtol=0, atol=1e-9)):
            raise RuntimeError(f"Validation reproduction failed: {key}. Test scoring has not started.")
        validation[key] = metrics
        print(f"Validation reference reproduced: {key}", flush=True)

    # The directory is an explicit marker preventing accidental repeated scoring.
    # Only now is the test file opened by this evaluation script.
    OUTPUT.mkdir(parents=True, exist_ok=False)
    marker = OUTPUT / "EvaluationStarted.txt"
    marker.write_text(f"Protocol commit: {commit}\nTest scoring initiated.\n", encoding="utf-8")
    testTexts, testActual = loadSplit("Testing")
    rows, reports, matrices = [], [], []
    primaryMatrix = None
    for name, precision in CONDITIONS:
        key = conditionKey(name, precision)
        model, tokenizer, layers = models[key]
        metrics, report, matrix = evaluate(model, tokenizer, testTexts, testActual)
        row = {"Condition": key, "PrimaryCandidate": key == PRIMARY, **metrics,
               "QuantisedLinearLayers": layers,
               "ValidationAccuracy": validation[key]["Accuracy"], "ValidationMacroF1": validation[key]["MacroF1"],
               "AccuracyChangePP": 100 * (metrics["Accuracy"] - validation[key]["Accuracy"]),
               "MacroF1ChangePP": 100 * (metrics["MacroF1"] - validation[key]["MacroF1"])}
        rows.append(row)
        for i, category in enumerate(CATEGORIES):
            reports.append({"Condition": key, "Category": category, **report[category]})
            matrices.append({"Condition": key, "ActualCategory": category,
                             **{label: int(matrix[i, j]) for j, label in enumerate(CATEGORIES)}})
        if key == PRIMARY:
            primaryMatrix = matrix
        print(f"Held-out evaluation completed: {key}", flush=True)

    # Confirm the original files were not changed before publishing evidence.
    for path, expected, _ in SPLITS.values():
        requireHash(ROOT / path, expected)
    for location, expected in SOURCES.values():
        requireHash(ROOT / location / "model.safetensors", expected)
    pd.DataFrame(rows).to_csv(OUTPUT / "TestComparison.csv", index=False)
    pd.DataFrame(reports).to_csv(OUTPUT / "CategoryReport.csv", index=False)
    pd.DataFrame(matrices).to_csv(OUTPUT / "ConfusionMatrices.csv", index=False)
    makeFigures(rows, primaryMatrix)
    summary = {
        "Experiment": "HeldOutFiveCategoryEvaluation", "ProtocolCommit": commit,
        "ProtocolSHA256": checksum(PROTOCOL), "ScriptSHA256": checksum(SCRIPT),
        "PrimaryCandidate": PRIMARY, "PrimarySelectionBasis": "Development evidence only (Steps 25 and 26)",
        "TestRecords": len(testTexts), "ValidationRecords": len(validationTexts),
        "LabelMapping": LABELS, "SourceModelChecksums": {name: value[1] for name, value in SOURCES.items()},
        "DatasetChecksums": {name: value[1] for name, value in SPLITS.items()},
        "CPUThreads": torch.get_num_threads(), "CPUInteropThreads": torch.get_num_interop_threads(),
        "Backend": torch.backends.quantized.engine, "CPU": platform.processor(),
        "PythonVersion": platform.python_version(), "PyTorchVersion": torch.__version__,
        "TransformersVersion": transformers.__version__, "ScikitLearnVersion": sklearn.__version__,
        "MaximumTokens": 128, "Padding": False, "BatchSize": 1,
        "ValidationReferenceReproduced": True, "SourceFilesUnchanged": True,
        "TrainingPerformed": False, "IndependentTestUsed": True,
        "TestPreviouslyPrivacyScreenedAndAudited": True,
        "TestUsedForSelectionInThisScript": False, "ExternalValidation": False,
        "ClassificationResults": rows,
    }
    (OUTPUT / "IndependentTestSummary.json").write_text(json.dumps(summary, indent=4, allow_nan=False), encoding="utf-8")
    marker.write_text(f"Protocol commit: {commit}\nTest scoring completed.\n", encoding="utf-8")
    print(pd.DataFrame(rows)[["Condition", "CorrectPredictions", "Accuracy", "MacroF1", "AdministrativeRecall"]].to_string(index=False))
    print("Held-out evaluation completed. Aggregate evidence saved; no complaint text exported.")


if __name__ == "__main__":
    main()
