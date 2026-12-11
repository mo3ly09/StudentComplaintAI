"""StudentComplaintAI - Matched inference benchmark for deployment candidates.

Author: Mohammed Aly
Module: 6500CSQR - Final Year Project
Supervisor: Dr. Hafeez Ur Rehman

Compare saved classifiers using the same development validation records,
input protocol and timing definitions. A separate fixed-padding control
investigates the difference between earlier benchmarking protocols.
No training, model replacement or independent test access is performed.
"""

from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter_ns
import gc
import hashlib
import json
import platform
import random
import tempfile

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
OUTPUT = ROOT / "results/benchmarkFinal"
DATA = ROOT / "data/processed/validation.csv"
EXPECTED_VALIDATION = "d6ef4031d278e3f38bb2c7d5e121169851bf39fa6bf55e5f313a431a91c52589"
EXPECTED_DISTILBERT = "cead492ab5efc4242534d52598e355c0942847a5bf6c0b3dee964a55a5056246"
CATEGORIES = ["Academic", "Administrative", "Finance", "Infrastructure", "Technical"]
LABELS = dict(zip(CATEGORIES, range(len(CATEGORIES))))
SEED, LIMIT, WARMUP, ROUNDS, THREADS = 42, 128, 15, 3, 4

# Use the actual saved single-split classifiers. Fold models from Step 25
# were not saved and are deliberately excluded from this comparison.
SOURCES = {
    "BERT": "models/bert/baselineSeed42/final",
    "DistilBERT": "models/distilbert/baselineSeed42/final",
    "ALBERT": "models/albert/baselineSeed42/final",
    "WeightedDistilBERT": "models/distilbert/classWeightedSeed42/final",
}


@dataclass
class Condition:
    """One combination of model, numerical precision and input padding."""
    name: str
    model: object
    tokenizer: object
    device: str
    precision: str
    padding: str
    size: float
    layers: int

    @property
    def key(self):
        return f"{self.name}-{self.device}-{self.precision}-{self.padding}"


def checksum(path):
    """Hash large model files without loading their entire contents into RAM."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def saveJson(path, content):
    path.write_text(json.dumps(content, indent=4, allow_nan=False), encoding="utf-8")


def loadInputs():
    """Read only the verified validation split and check all model sources."""
    if checksum(DATA) != EXPECTED_VALIDATION:
        raise ValueError("Validation checksum mismatch.")
    frame = pd.read_csv(DATA, dtype=str, keep_default_na=False)
    if len(frame) != 54 or not frame["Category"].isin(LABELS).all():
        raise ValueError("Unexpected validation records or category labels.")
    if frame["Complaint_Description"].str.strip().eq("").any():
        raise ValueError("Empty validation complaint found.")
    if set(frame["Category"]) != set(CATEGORIES):
        raise ValueError("Validation category coverage has changed.")
    sources = {}
    for name, location in SOURCES.items():
        weights = ROOT / location / "model.safetensors"
        if not weights.is_file():
            raise FileNotFoundError(f"Missing model weights: {location}")
        sources[name] = checksum(weights)
    if sources["DistilBERT"] != EXPECTED_DISTILBERT:
        raise ValueError("Baseline DistilBERT weights have changed.")
    return frame["Complaint_Description"].tolist(), frame["Category"].map(LABELS).to_numpy(), sources


def archiveSize(model):
    """Measure equivalent state-dictionary archives, not mixed file formats."""
    with tempfile.TemporaryDirectory(prefix="ComplaintBenchmark") as directory:
        file = Path(directory) / "State.pt"
        torch.save(model.state_dict(), file)
        return file.stat().st_size / 1_000_000


def loadConditions(device):
    """Load local model files without changing or exporting any weights."""
    conditions = []
    for name, location in SOURCES.items():
        folder = ROOT / location
        tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
        model = AutoModelForSequenceClassification.from_pretrained(
            folder, local_files_only=True, trust_remote_code=False
        ).float().eval()
        if model.config.label2id != LABELS:
            raise ValueError(f"Unexpected label mapping for {name}.")
        size = archiveSize(model)
        model = model.to(device)
        conditions.append(Condition(name, model, tokenizer, device, "FP32", "Dynamic", size, 0))
        if device == "cuda":
            # Autocast changes execution precision, not stored FP32 weights.
            conditions.append(Condition(name, model, tokenizer, device, "FP16Autocast", "Dynamic", size, 0))
        elif name in ("DistilBERT", "WeightedDistilBERT"):
            compressed = quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8, inplace=False).eval()
            layers = sum(isinstance(layer, torch.ao.nn.quantized.dynamic.Linear) for layer in compressed.modules())
            if layers != 38:
                raise ValueError(f"Expected 38 quantised layers for {name}; got {layers}.")
            compressedSize = archiveSize(compressed)
            conditions.append(Condition(name, compressed, tokenizer, device, "INT8", "Dynamic", compressedSize, layers))
            if name == "DistilBERT":
                # Recreate fixed padding as a control, with all other settings
                # held constant. This is not the selected deployment protocol.
                conditions.extend([
                    Condition(name, model, tokenizer, device, "FP32", "Fixed128", size, 0),
                    Condition(name, compressed, tokenizer, device, "INT8", "Fixed128", compressedSize, layers),
                ])
    return conditions


def encode(condition, text):
    return condition.tokenizer(
        text, padding="max_length" if condition.padding == "Fixed128" else False,
        truncation=True, max_length=LIMIT, return_tensors="pt"
    ).to(condition.device)


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


def forward(condition, inputs):
    context = torch.autocast(device_type="cuda", dtype=torch.float16) if condition.precision == "FP16Autocast" else nullcontext()
    with context:
        return condition.model(**inputs).logits


def pipeline(condition, text):
    """Local inference through tokenisation, prediction and confidence extraction."""
    logits = forward(condition, encode(condition, text))
    probability = torch.softmax(logits.float(), dim=-1)
    confidence, predicted = probability.max(dim=-1)
    return int(predicted.item()), float(confidence.item())


def statistics(values):
    values = np.asarray(values, dtype=float)
    return {
        "Samples": len(values), "MeanMilliseconds": float(values.mean()),
        "MedianMilliseconds": float(np.median(values)), "P95Milliseconds": float(np.percentile(values, 95)),
        "StandardDeviationMilliseconds": float(values.std(ddof=1)),
        "MinimumMilliseconds": float(values.min()), "MaximumMilliseconds": float(values.max()),
    }


def evaluate(conditions, texts, actual):
    """Keep predictions in memory and export category-level evidence only."""
    rows, reports, matrices = [], [], []
    for condition in conditions:
        predictions = np.asarray([pipeline(condition, text)[0] for text in texts])
        report = classification_report(actual, predictions, labels=list(LABELS.values()),
            target_names=CATEGORIES, zero_division=0, output_dict=True)
        matrix = confusion_matrix(actual, predictions, labels=list(LABELS.values()))
        rows.append({"Condition": condition.key, "Model": condition.name, "Device": condition.device,
            "Precision": condition.precision, "Padding": condition.padding,
            "Accuracy": float(report["accuracy"]), "MacroPrecision": float(report["macro avg"]["precision"]),
            "MacroRecall": float(report["macro avg"]["recall"]), "MacroF1": float(report["macro avg"]["f1-score"]),
            "AdministrativeRecall": float(report["Administrative"]["recall"]),
            "CorrectPredictions": int((actual == predictions).sum()),
            "StateDictSizeMB": condition.size, "QuantisedLinearLayers": condition.layers})
        for index, category in enumerate(CATEGORIES):
            reports.append({"Condition": condition.key, "Category": category, **report[category]})
            matrices.append({"Condition": condition.key, "ActualCategory": category,
                **{label: int(matrix[index, column]) for column, label in enumerate(CATEGORIES)}})
    return rows, reports, matrices


def benchmark(conditions, texts):
    """Interleave conditions for each sample to reduce systematic timing bias."""
    rng = random.Random(SEED)
    prepared = {condition.key: [encode(condition, text) for text in texts] for condition in conditions}
    rows = []
    for mode in ("ModelOnly", "Pipeline"):
        times = {condition.key: [] for condition in conditions}

        def operation(condition, index):
            if mode == "ModelOnly":
                return forward(condition, prepared[condition.key][index])
            return pipeline(condition, texts[index])

        for condition in conditions:
            for index in range(WARMUP):
                operation(condition, index % len(texts))
            sync(condition.device)

        for roundNumber in range(1, ROUNDS + 1):
            indices = list(range(len(texts)))
            rng.shuffle(indices)
            for index in indices:
                order = list(conditions)
                rng.shuffle(order)
                for condition in order:
                    sync(condition.device)
                    start = perf_counter_ns()
                    operation(condition, index)
                    sync(condition.device)
                    times[condition.key].append((perf_counter_ns() - start) / 1_000_000)
            print(f"{conditions[0].device.upper()} {mode}: round {roundNumber}/{ROUNDS}", flush=True)
        for condition in conditions:
            if len(times[condition.key]) != len(texts) * ROUNDS:
                raise ValueError("Incomplete inference measurements.")
            rows.append({"Condition": condition.key, "Model": condition.name, "Device": condition.device,
                "Precision": condition.precision, "Padding": condition.padding, "Mode": mode,
                **statistics(times[condition.key])})
    return rows


def charts(metrics, latency):
    """Produce readable research figures with separate CPU and GPU comparisons."""
    for device in ("cpu", "cuda"):
        subset = latency[(latency.Device == device) & (latency.Padding == "Dynamic") & (latency.Mode == "Pipeline")]
        fig, axis = plt.subplots(figsize=(10, 5.5))
        names = subset.Model + " / " + subset.Precision
        axis.barh(names, subset.MedianMilliseconds, color="#2d7180")
        axis.invert_yaxis()
        axis.set_xlabel("Median local pipeline latency (ms)")
        axis.set_title(f"{device.upper()} inference: variable-length inputs")
        axis.grid(axis="x", alpha=0.2)
        fig.tight_layout()
        fig.savefig(OUTPUT / f"{device.upper()}PipelineLatency.png", dpi=200)
        plt.close(fig)
    subset = metrics[(metrics.Device == "cpu") & (metrics.Padding == "Dynamic")]
    fig, axis = plt.subplots(figsize=(10, 5.5))
    axis.barh(subset.Model + " / " + subset.Precision, subset.MacroF1 * 100, color="#31587c")
    axis.invert_yaxis()
    axis.set_xlim(0, 100)
    axis.set_xlabel("Validation macro F1 (%)")
    axis.set_title("Classification performance under matched CPU inference")
    fig.tight_layout()
    fig.savefig(OUTPUT / "ClassificationComparison.png", dpi=200)
    plt.close(fig)


def main():
    if OUTPUT.exists():
        raise FileExistsError("Final benchmark output already exists. Preserve it before repeating.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the planned GPU comparison.")
    if "onednn" not in torch.backends.quantized.supported_engines:
        raise RuntimeError("The previously verified oneDNN backend is unavailable.")
    torch.backends.quantized.engine = "onednn"
    torch.set_num_threads(THREADS)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    texts, actual, sources = loadInputs()
    allMetrics, allReports, allMatrices, allLatency = [], [], [], []
    with torch.inference_mode():
        # Run CPU and GPU phases separately; avoid overlapping device workloads.
        for device in ("cpu", "cuda"):
            conditions = loadConditions(device)
            metrics, reports, matrices = evaluate(conditions, texts, actual)
            allMetrics.extend(metrics)
            allReports.extend(reports)
            allMatrices.extend(matrices)
            allLatency.extend(benchmark(conditions, texts))
            del conditions
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()
    metrics = pd.DataFrame(allMetrics)
    latency = pd.DataFrame(allLatency)
    if len(metrics) != 16 or len(latency) != 32:
        raise ValueError("Unexpected number of benchmark conditions.")
    if checksum(DATA) != EXPECTED_VALIDATION or any(checksum(ROOT / SOURCES[name] / "model.safetensors") != value for name, value in sources.items()):
        raise ValueError("A source file changed during the experiment.")
    OUTPUT.mkdir(parents=True)
    metrics.to_csv(OUTPUT / "ClassificationComparison.csv", index=False)
    latency.to_csv(OUTPUT / "LatencyComparison.csv", index=False)
    pd.DataFrame(allReports).to_csv(OUTPUT / "CategoryReport.csv", index=False)
    pd.DataFrame(allMatrices).to_csv(OUTPUT / "ConfusionMatrices.csv", index=False)
    charts(metrics, latency)
    summary = {
        "Experiment": "MatchedDeploymentBenchmark", "ValidationRecords": len(texts),
        "ValidationChecksum": EXPECTED_VALIDATION, "SourceModelChecksums": sources,
        "PythonVersion": platform.python_version(), "PyTorchVersion": str(torch.__version__),
        "TransformersVersion": transformers.__version__, "ScikitLearnVersion": sklearn.__version__,
        "GPU": torch.cuda.get_device_name(0), "CPU": platform.processor(), "CPUThreads": torch.get_num_threads(),
        "CPUInteropThreads": torch.get_num_interop_threads(), "Backend": torch.backends.quantized.engine,
        "GPUFP32TF32Enabled": False, "Seed": SEED, "BatchSize": 1, "MaximumTokens": LIMIT,
        "WarmupPerConditionAndMode": WARMUP, "Rounds": ROUNDS,
        "ConditionCount": len(metrics), "TimedOperations": int(latency.Samples.sum()),
        "PrimaryPadding": "Dynamic, no fixed padding", "ControlPadding": "Fixed 128 for CPU standard DistilBERT FP32 and INT8",
        "ModelOnlyDefinition": "Forward pass, pretokenised inputs already on device; precision context included",
        "PipelineDefinition": "Tokenisation, transfer, forward pass, softmax, argmax, confidence extraction",
        "StorageDefinition": "Equivalent state_dict archives; excludes tokenizer and config; autocast retains FP32 stored weights",
        "ModelLoadingIncluded": False, "NetworkLatencyIncluded": False,
        "TrainingPerformed": False, "IndependentTestUsed": False, "SourceFilesUnchanged": True,
        "ClassificationResults": metrics.to_dict(orient="records"), "LatencyResults": latency.to_dict(orient="records"),
    }
    saveJson(OUTPUT / "FinalBenchmarkSummary.json", summary)
    print(metrics[["Condition", "Accuracy", "MacroF1", "AdministrativeRecall", "StateDictSizeMB"]].round(4).to_string(index=False))
    print("\nPIPELINE LATENCY")
    print(latency.loc[latency.Mode == "Pipeline", ["Condition", "MedianMilliseconds", "P95Milliseconds"]].round(4).to_string(index=False))
    print("\nFinal benchmarking completed. No training or independent test access.")
    print(f"Results: {OUTPUT}")


if __name__ == "__main__":
    main()
