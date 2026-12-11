"""StudentComplaintAI | Sequence length optimisation.

Author: Mohammed Aly
Module: 6500CSQR - Final Year Project
Supervisor: Dr. Hafeez Ur Rehman

Compare maximum input lengths using the existing FP32 classifier and its
CPU dynamic INT8 counterpart. Only development data and aggregate results
are used; the independent test set is not opened or modified.
"""

from pathlib import Path
from time import perf_counter_ns
import hashlib
import json
import platform
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import torch
import transformers
from sklearn.metrics import classification_report, confusion_matrix
from torch import nn
from torch.ao.quantization import quantize_dynamic
from torch.ao.nn.quantized.dynamic import Linear
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models/distilbert/baselineSeed42/final"
OUTPUT = ROOT / "results/optimisation/sequenceLength/distilbertSeed42"
LIMITS = (32, 64, 96, 128)
CATEGORIES = ["Academic", "Administrative", "Finance", "Infrastructure", "Technical"]
LABELS = dict(zip(CATEGORIES, range(len(CATEGORIES))))
SEED, ROUNDS, WARMUP = 42, 3, 15
SOURCES = {
    "Training": (ROOT / "data/processed/train.csv", 214,
                 "00ecdc09e1e0eda155b857023eb748e2995928ef7933aeeaa8d32439a62f47d2"),
    "Validation": (ROOT / "data/processed/validation.csv", 54,
                   "d6ef4031d278e3f38bb2c7d5e121169851bf39fa6bf55e5f313a431a91c52589"),
    "Weights": (MODEL / "model.safetensors", None,
                "cead492ab5efc4242534d52598e355c0942847a5bf6c0b3dee964a55a5056246"),
}


def checksum(path):
    """Read large model archives incrementally rather than into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verifySources():
    for name, (path, _, expected) in SOURCES.items():
        if checksum(path) != expected:
            raise ValueError(f"{name} checksum mismatch: {path}")


def loadSplit(name):
    path, count, _ = SOURCES[name]
    data = pd.read_csv(path)
    if len(data) != count or not {"Complaint_Description", "Category"}.issubset(data):
        raise ValueError(f"Unexpected {name} dataset structure.")
    if data["Complaint_Description"].isna().any() or not data["Category"].isin(CATEGORIES).all():
        raise ValueError(f"Missing text or unknown category in {name}.")
    texts = data["Complaint_Description"].astype(str).tolist()
    if any(not text.strip() for text in texts):
        raise ValueError(f"Empty complaint in {name}.")
    return texts, data["Category"].map(LABELS).to_numpy(dtype=int)


def auditLengths(tokenizer, texts, actual, split):
    """Count full token lengths, including special tokens, before truncation."""
    encoded = tokenizer(texts, truncation=False, padding=False, add_special_tokens=True)
    lengths = np.array([len(ids) for ids in encoded["input_ids"]])
    summary = {"Split": split, "Records": len(texts), "MinimumTokens": int(lengths.min()),
               "MaximumTokens": int(lengths.max()), "MeanTokens": float(lengths.mean()),
               "MedianTokens": float(np.median(lengths)), "P95Tokens": float(np.percentile(lengths, 95))}
    rows, categoryRows = [], []
    for limit in LIMITS:
        removed = np.maximum(lengths - limit, 0)
        rows.append({"Split": split, "MaximumTokens": limit,
                     "Records": len(texts), "TruncatedRecords": int((removed > 0).sum()),
                     "TruncationPercent": float((removed > 0).mean() * 100),
                     "RemovedTokens": int(removed.sum()),
                     "MeanProcessedTokens": float(np.minimum(lengths, limit).mean())})
        for category, label in LABELS.items():
            mask = actual == label
            categoryRows.append({"Split": split, "Category": category, "MaximumTokens": limit,
                                 "Records": int(mask.sum()),
                                 "TruncatedRecords": int((removed[mask] > 0).sum())})
    return summary, rows, categoryRows, lengths


def encode(tokenizer, text, limit):
    # Batch size one and no fixed-length padding mirror interactive use.
    return tokenizer(text, max_length=limit, truncation=True, padding=False,
                     return_tensors="pt")


def inputsEqual(left, right):
    return set(left.keys()) == set(right.keys()) and all(
        torch.equal(left[key], right[key]) for key in left.keys())


def logitsFor(model, inputs):
    logits = model(**inputs).logits
    if logits.shape != (1, len(CATEGORIES)) or not torch.isfinite(logits).all():
        raise ValueError("Invalid classifier output.")
    return logits[0].detach().numpy().copy()


def evaluate(models, encoded, actual, lengths):
    rows, reports, matrices = [], [], {}
    for name, model in models.items():
        # Establish a separate 128-token reference for each numerical precision.
        outputs = {limit: np.stack([logitsFor(model, item) for item in encoded[limit]])
                   for limit in LIMITS}
        reference = outputs[128].argmax(axis=1)
        for limit in LIMITS:
            predicted = outputs[limit].argmax(axis=1)
            report = classification_report(actual, predicted, labels=list(range(5)),
                                           target_names=CATEGORIES, output_dict=True, zero_division=0)
            matrix = confusion_matrix(actual, predicted, labels=list(range(5)))
            matrices[(name, limit)] = matrix
            sameInputs = sum(inputsEqual(a, b) for a, b in zip(encoded[limit], encoded[128]))
            unaffected = lengths <= limit
            rows.append({"Model": name, "MaximumTokens": limit,
                         "Accuracy": float((actual == predicted).mean()),
                         "CorrectPredictions": int((actual == predicted).sum()),
                         "MacroPrecision": float(report["macro avg"]["precision"]),
                         "MacroRecall": float(report["macro avg"]["recall"]),
                         "MacroF1": float(report["macro avg"]["f1-score"]),
                         "AdministrativeRecall": float(report["Administrative"]["recall"]),
                         "IdenticalInputsTo128": sameInputs,
                         "PredictionAgreementCount": int((reference == predicted).sum()),
                         "PredictionAgreementPercent": float((reference == predicted).mean() * 100),
                         "ChangedPredictionsOnUntruncatedInputs": int(((reference != predicted) & unaffected).sum()),
                         "MaxAbsoluteLogitDifferenceFrom128": float(np.abs(outputs[limit] - outputs[128]).max()),
                         "TruncatedRecords": int((lengths > limit).sum())})
            for category in CATEGORIES:
                reports.append({"Model": name, "MaximumTokens": limit, "Category": category,
                                **report[category]})
    return rows, reports, matrices


def benchmark(models, tokenizer, texts, encoded):
    """Interleave conditions in seeded random order to reduce timing-order bias."""
    conditions = [(name, limit, mode) for name in models for limit in LIMITS
                  for mode in ("ModelOnly", "Pipeline")]
    timings = {condition: [] for condition in conditions}
    rng = random.Random(SEED)

    def run(condition, index):
        name, limit, mode = condition
        inputs = encoded[limit][index] if mode == "ModelOnly" else encode(tokenizer, texts[index], limit)
        logits = models[name](**inputs).logits
        if mode == "Pipeline":
            probabilities = logits.softmax(dim=-1)
            confidence, prediction = probabilities.max(dim=-1)
            confidence.item(), prediction.item()

    # Warm every condition before collecting any measurements.
    for condition in conditions:
        for index in range(WARMUP):
            run(condition, index % len(texts))
    for roundNumber in range(ROUNDS):
        indices = list(range(len(texts)))
        rng.shuffle(indices)
        for index in indices:
            order = conditions.copy()
            rng.shuffle(order)
            for condition in order:
                start = perf_counter_ns()
                run(condition, index)
                timings[condition].append((perf_counter_ns() - start) / 1_000_000)
        print(f"Benchmark round {roundNumber + 1}/{ROUNDS} completed.", flush=True)
    rows = []
    for (name, limit, mode), values in timings.items():
        rows.append({"Model": name, "MaximumTokens": limit, "Mode": mode,
                     "Samples": len(values), "MeanMilliseconds": float(np.mean(values)),
                     "MedianMilliseconds": float(np.median(values)),
                     "P95Milliseconds": float(np.percentile(values, 95)),
                     "StandardDeviationMilliseconds": float(np.std(values, ddof=1))})
    references = {(row["Model"], row["Mode"]): row["MedianMilliseconds"]
                  for row in rows if row["MaximumTokens"] == 128}
    for row in rows:
        reference = references[row["Model"], row["Mode"]]
        row["MedianLatencyReductionPercentVs128"] = (1 - row["MedianMilliseconds"] / reference) * 100
    return rows


def saveFigures(folder, auditRows, results, timings):
    audit = pd.DataFrame(auditRows)
    performance = pd.DataFrame(results)
    latency = pd.DataFrame(timings)
    for filename, frame, column, grouping, ylabel, title in [
        ("TruncationComparison.png", audit, "TruncationPercent", "Split", "Truncated complaints (%)", "Token truncation by dataset split"),
        ("ClassificationComparison.png", performance.assign(MacroF1Percent=performance.MacroF1 * 100), "MacroF1Percent", "Model", "Macro F1 (%)", "Validation classification performance"),
        ("PipelineLatencyComparison.png", latency[latency.Mode == "Pipeline"], "MedianMilliseconds", "Model", "Median latency (ms)", "CPU pipeline latency by token limit"),
    ]:
        fig, ax = plt.subplots(figsize=(8, 4.8))
        for group, values in frame.groupby(grouping):
            values = values.sort_values("MaximumTokens")
            ax.plot(values.MaximumTokens, values[column], marker="o", linewidth=2, label=group)
        ax.set(title=title, xlabel="Maximum input tokens", ylabel=ylabel, xticks=list(LIMITS))
        ax.set_ylim(bottom=0)
        if column in ("TruncationPercent", "MacroF1Percent"):
            ax.set_ylim(0, 100)
        ax.grid(axis="y", alpha=.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(folder / filename, dpi=200)
        plt.close(fig)


def main():
    print("STUDENT COMPLAINT AI - SEQUENCE LENGTH OPTIMISATION", flush=True)
    if OUTPUT.exists():
        raise FileExistsError(f"Preserve existing experiment results before repeating: {OUTPUT}")
    verifySources()
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    if "onednn" not in torch.backends.quantized.supported_engines:
        raise RuntimeError("The Step 23 oneDNN backend is unavailable.")
    torch.backends.quantized.engine = "onednn"
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    fp32 = AutoModelForSequenceClassification.from_pretrained(MODEL, local_files_only=True,
                                                              trust_remote_code=False).cpu().float().eval()
    if fp32.config.label2id != LABELS or sum(p.numel() for p in fp32.parameters()) != 66957317:
        raise ValueError("Source classifier does not match the established DistilBERT baseline.")
    int8 = quantize_dynamic(fp32, {nn.Linear}, dtype=torch.qint8, inplace=False).eval()
    layers = [layer for layer in int8.modules() if isinstance(layer, Linear)]
    if len(layers) != 38 or any(layer.weight().dtype != torch.qint8 for layer in layers):
        raise ValueError("Unexpected quantised layer count or weight type.")
    models = {"FP32": fp32, "INT8": int8}
    summaries, auditRows, categoryRows = [], [], []
    for split in ("Training", "Validation"):
        texts, actual = loadSplit(split)
        summary, rows, categories, lengths = auditLengths(tokenizer, texts, actual, split)
        summaries.append(summary)
        auditRows.extend(rows)
        categoryRows.extend(categories)
        print(summary, flush=True)
    # The loop ends on Validation; only that split is used for inference.
    encoded = {limit: [encode(tokenizer, text, limit) for text in texts] for limit in LIMITS}
    for limit in LIMITS:
        if any(item["input_ids"].shape[-1] != min(int(length), limit)
               for item, length in zip(encoded[limit], lengths)):
            raise ValueError("Actual encoded lengths differ from the token audit.")
    with torch.inference_mode():
        results, reports, matrices = evaluate(models, encoded, actual, lengths)
        timings = benchmark(models, tokenizer, texts, encoded)
    verifySources()
    # Do not create output files until all evaluations and integrity checks pass.
    OUTPUT.mkdir(parents=True)
    pd.DataFrame(auditRows).to_csv(OUTPUT / "TokenLengthAudit.csv", index=False)
    pd.DataFrame(categoryRows).to_csv(OUTPUT / "CategoryTruncation.csv", index=False)
    pd.DataFrame(results).to_csv(OUTPUT / "SequenceLengthComparison.csv", index=False)
    pd.DataFrame(reports).to_csv(OUTPUT / "CategoryReport.csv", index=False)
    pd.DataFrame(timings).to_csv(OUTPUT / "LatencyComparison.csv", index=False)
    for (name, limit), matrix in matrices.items():
        pd.DataFrame(matrix, index=CATEGORIES, columns=CATEGORIES).to_csv(
            OUTPUT / f"{name}Limit{limit}ConfusionMatrix.csv", index_label="Actual Category")
    saveFigures(OUTPUT, auditRows, results, timings)
    baselineCounts = {row["Model"]: row["CorrectPredictions"] for row in results if row["MaximumTokens"] == 128}
    summary = {"Experiment": "SequenceLengthOptimisation", "Limits": list(LIMITS),
               "SourceModel": str(MODEL.relative_to(ROOT)), "SourceChecksums": {k: v[2] for k, v in SOURCES.items()},
               "Environment": {"Python": platform.python_version(), "PyTorch": str(torch.__version__),
                               "Transformers": transformers.__version__, "ScikitLearn": sklearn.__version__,
                               "CPU": platform.processor(), "CPUThreads": torch.get_num_threads(),
                               "CPUInteropThreads": torch.get_num_interop_threads(), "Backend": "onednn"},
               "Seed": SEED, "BatchSize": 1, "Padding": False, "WarmupPerCondition": WARMUP,
               "MeasurementRounds": ROUNDS, "MeasurementsPerCondition": len(texts) * ROUNDS,
               "BenchmarkOrder": "Seeded record permutations and interleaved conditions",
               "ModelOnlyDefinition": "Forward pass with pretokenised inputs",
               "PipelineDefinition": "Tokenisation, forward pass, softmax, argmax and confidence extraction",
               "ModelLoadingIncluded": False, "NetworkLatencyIncluded": False,
               "QuantisedLinearLayers": len(layers), "INT8RecreatedFromVerifiedFP32": True,
               "ReferenceCorrectCountsAt128": baselineCounts,
               "MatchesStep23CorrectCounts": baselineCounts == {"FP32": 46, "INT8": 48},
               "TokenStatistics": summaries, "TokenAudit": auditRows, "ClassificationResults": results,
               "LatencyResults": timings, "IndependentTestUsed": False, "TrainingPerformed": False,
               "SourceFilesUnchanged": True}
    (OUTPUT / "SequenceLengthSummary.json").write_text(json.dumps(summary, indent=4, allow_nan=False), encoding="utf-8")
    print(pd.DataFrame(auditRows).round(4).to_string(index=False))
    print(pd.DataFrame(results).round(4).to_string(index=False))
    print("Matches Step 23 reference correct counts:", summary["MatchesStep23CorrectCounts"])
    print("Sequence length experiment completed. No retraining or independent test access.")
    print("Aggregate results:", OUTPUT)


if __name__ == "__main__":
    main()
