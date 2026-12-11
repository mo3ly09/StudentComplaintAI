"""StudentComplaintAI - Dynamic INT8 quantisation experiment.

Module: 6500CSQR - Final Year Project
Student: Mohammed Aly
Supervisor: Dr. Hafeez Ur Rehman

Compare the existing fine-tuned DistilBERT classifier with its dynamically
quantised counterpart on CPU. Only the original validation split is used.
Model weights and aggregate research evidence are stored separately.
"""

from pathlib import Path
from time import perf_counter_ns
import gc
import hashlib
import json
import platform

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
from torch.ao.nn.quantized.dynamic import Linear as QuantisedLinear
from torch.ao.quantization import quantize_dynamic
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer


projectRoot = Path(__file__).resolve().parents[1]
sourceFolder = projectRoot / "models/distilbert/baselineSeed42/final"
modelFolder = projectRoot / "models/quantisation/distilbertSeed42"
outputFolder = projectRoot / "results/optimisation/quantisation/distilbertSeed42"
validationPath = projectRoot / "data/processed/validation.csv"
configurationPath = projectRoot / "results/SplitConfiguration.json"
baselinePath = projectRoot / "results/baseline/distilbert/TrainingSummary.json"

randomSeed = 42
cpuThreads = 4
warmupIterations = 15
measurementRounds = 3
maximumLength = 128
variants = ("FP32", "INT8")
modes = ("ModelOnly", "Pipeline")


def readJson(path):
    """Read a previously recorded experimental configuration."""
    return json.loads(path.read_text(encoding="utf-8"))


def fileChecksum(path):
    """Hash large files without reading them entirely into memory."""
    checksum = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def selectEngine():
    """Use the same backend selection order as the compatibility test."""
    supported = list(torch.backends.quantized.supported_engines)
    for engine in ("x86", "fbgemm", "onednn", "qnnpack"):
        if engine in supported:
            torch.backends.quantized.engine = engine
            return engine, supported
    raise RuntimeError("No compatible CPU quantisation backend is available.")


def loadValidation(configuration, original):
    """Verify the reserved validation split without accessing the test file."""
    expected = configuration["Checksums"]["Validation"]
    if expected != original["DatasetChecksums"]["Validation"]:
        raise ValueError("Recorded validation checksums differ.")
    if fileChecksum(validationPath) != expected:
        raise ValueError("Validation data differs from the original experiment.")
    data = pd.read_csv(validationPath)
    columns = ["Complaint_Description", "Category"]
    if not set(columns).issubset(data.columns):
        raise ValueError("Missing validation columns.")
    if len(data) != 54 or len(data) != configuration["ValidationRecords"]:
        raise ValueError("Unexpected validation record count.")
    if data[columns].isna().any().any():
        raise ValueError("Missing validation text or labels.")
    texts = data["Complaint_Description"].astype(str).tolist()
    if any(not text.strip() for text in texts):
        raise ValueError("Empty complaint description.")
    mapping = configuration["LabelMapping"]
    if set(data["Category"]) != set(mapping):
        raise ValueError("Validation category coverage differs.")
    actual = data["Category"].map(mapping).to_numpy(dtype=int)
    return texts, actual, mapping, expected


def encode(tokenizer, text):
    """Tokenise one complaint using the same settings for both models."""
    return tokenizer(text, return_tensors="pt", truncation=True,
                     max_length=maximumLength, padding=False)


def convertModel(model):
    """Quantise only supported linear layers; leave other layers unchanged."""
    result = quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8, inplace=False)
    result.eval()
    return result


def quantisedLayerCount(model):
    """Check the converted layers and their actual weight data types."""
    layers = [layer for layer in model.modules() if isinstance(layer, QuantisedLinear)]
    if any(layer.weight().dtype != torch.qint8 for layer in layers):
        raise RuntimeError("Unexpected quantised weight type.")
    return len(layers)


def collectLogits(model, encoded):
    """Evaluate sequentially at batch size one, outside timing measurements."""
    with torch.inference_mode():
        logits = torch.cat([model(**item).logits for item in encoded], dim=0)
    if logits.shape != (len(encoded), 5) or not torch.isfinite(logits).all():
        raise RuntimeError("Invalid model output.")
    return logits


def restoreModel(variant, weights):
    """Reconstruct the model from local config and saved weights only."""
    config = AutoConfig.from_pretrained(modelFolder, local_files_only=True)
    restored = AutoModelForSequenceClassification.from_config(config).cpu().float().eval()
    if variant == "INT8":
        restored = convertModel(restored)
    state = torch.load(weights, map_location="cpu", weights_only=True)
    restored.load_state_dict(state, strict=True)
    restored.eval()
    return restored


def evaluateVariant(variant, logits, actual, categories):
    """Export category-level performance and an aggregate confusion matrix."""
    predicted = logits.argmax(dim=1).numpy()
    labels = list(range(len(categories)))
    report = classification_report(actual, predicted, labels=labels,
                                   target_names=categories, output_dict=True,
                                   zero_division=0)
    pd.DataFrame(report).transpose().loc[categories].to_csv(
        outputFolder / f"{variant}CategoryReport.csv", index_label="Category")
    matrix = confusion_matrix(actual, predicted, labels=labels)
    pd.DataFrame(matrix, index=categories, columns=categories).to_csv(
        outputFolder / f"{variant}ConfusionMatrix.csv", index_label="Actual Category")
    figure, axis = plt.subplots(figsize=(7.5, 6))
    display = axis.imshow(matrix, cmap="Blues", vmin=0)
    axis.set_xticks(labels, categories, rotation=35, ha="right")
    axis.set_yticks(labels, categories)
    axis.set(xlabel="Predicted category", ylabel="Actual category",
             title=f"{variant} validation confusion matrix")
    for row in labels:
        for column in labels:
            axis.text(column, row, str(matrix[row, column]), ha="center", va="center",
                      color="white" if matrix[row, column] > matrix.max() / 2 else "black")
    figure.colorbar(display, ax=axis, shrink=0.8)
    figure.tight_layout()
    figure.savefig(outputFolder / f"{variant}ConfusionMatrix.png", dpi=220)
    plt.close(figure)
    return {
        "Model": variant,
        "Accuracy": float(report["accuracy"]),
        "MacroPrecision": float(report["macro avg"]["precision"]),
        "MacroRecall": float(report["macro avg"]["recall"]),
        "MacroF1": float(report["macro avg"]["f1-score"]),
        "AdministrativeRecall": float(report["Administrative"]["recall"]),
        "AdministrativeF1": float(report["Administrative"]["f1-score"]),
        "CorrectPredictions": int(np.sum(actual == predicted))
    }, predicted


def infer(model, tokenizer, mode, text, encoded):
    """Run either the model alone or the local classification pipeline."""
    if mode == "ModelOnly":
        return model(**encoded).logits
    inputs = encode(tokenizer, text)
    probabilities = model(**inputs).logits.softmax(dim=-1)
    return probabilities.argmax(dim=-1).item(), probabilities.max().item()


def benchmark(models, tokenizer, texts, encoded):
    """Interleave paired measurements to reduce systematic order bias."""
    timings = {(variant, mode): [] for variant in variants for mode in modes}
    rng = np.random.default_rng(randomSeed)
    with torch.inference_mode():
        for mode in modes:
            for index in range(warmupIterations):
                position = index % len(texts)
                for variant in variants:
                    infer(models[variant], tokenizer, mode, texts[position], encoded[position])
            for roundNumber in range(measurementRounds):
                for index, position in enumerate(rng.permutation(len(texts))):
                    order = variants if (index + roundNumber) % 2 == 0 else variants[::-1]
                    for variant in order:
                        start = perf_counter_ns()
                        infer(models[variant], tokenizer, mode, texts[position], encoded[position])
                        elapsed = (perf_counter_ns() - start) / 1_000_000
                        timings[(variant, mode)].append(elapsed)
            print(f"Completed CPU benchmark: {mode}")
    rows = []
    for (variant, mode), values in timings.items():
        array = np.asarray(values, dtype=float)
        if len(array) != len(texts) * measurementRounds:
            raise RuntimeError("Incomplete latency measurements.")
        rows.append({
            "Model": variant, "Device": "CPU", "Mode": mode,
            "Samples": len(values), "MeanMilliseconds": float(array.mean()),
            "MedianMilliseconds": float(np.median(array)),
            "P95Milliseconds": float(np.percentile(array, 95)),
            "StandardDeviationMilliseconds": float(array.std(ddof=1)),
            "MinimumMilliseconds": float(array.min()),
            "MaximumMilliseconds": float(array.max())
        })
    return pd.DataFrame(rows)


def saveCharts(comparison, latency):
    """Generate publication-ready aggregate comparison figures."""
    figure, axis = plt.subplots(figsize=(7, 4))
    bars = axis.bar(comparison["Model"], comparison["StateDictSizeMB"])
    axis.bar_label(bars, fmt="%.2f")
    axis.set(ylabel="Weight archive size (MB)", title="FP32 and INT8 model storage")
    axis.set_ylim(0, comparison["StateDictSizeMB"].max() * 1.2)
    figure.tight_layout()
    figure.savefig(outputFolder / "StorageComparison.png", dpi=220)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(8, 4.5))
    positions = np.arange(4)
    metricNames = ["Accuracy", "MacroPrecision", "MacroRecall", "MacroF1"]
    for index, variant in enumerate(variants):
        row = comparison.set_index("Model").loc[variant]
        axis.bar(positions + (index - 0.5) * 0.35,
                 [row[name] * 100 for name in metricNames], 0.35, label=variant)
    axis.set_xticks(positions, ["Accuracy", "Precision", "Recall", "F1"])
    axis.set(ylabel="Performance (%)", ylim=(0, 105), title="Validation classification performance")
    axis.legend()
    figure.tight_layout()
    figure.savefig(outputFolder / "ClassificationComparison.png", dpi=220)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(8, 4.5))
    positions = np.arange(len(modes))
    for index, variant in enumerate(variants):
        subset = latency.loc[latency["Model"] == variant].set_index("Mode")
        bars = axis.bar(positions + (index - 0.5) * 0.35,
                        subset.loc[list(modes), "MedianMilliseconds"], 0.35, label=variant)
        axis.bar_label(bars, fmt="%.2f", fontsize=9)
    axis.set_xticks(positions, ["Model only", "Local pipeline"])
    axis.set(ylabel="Median latency (ms)", title="CPU inference latency")
    axis.set_ylim(0, latency["MedianMilliseconds"].max() * 1.2)
    axis.legend()
    figure.tight_layout()
    figure.savefig(outputFolder / "LatencyComparison.png", dpi=220)
    plt.close(figure)


def main():
    """Run the controlled compression experiment and retain aggregate evidence."""
    print("STUDENT COMPLAINT AI - INT8 QUANTISATION")
    torch.set_num_threads(cpuThreads)
    torch.manual_seed(randomSeed)
    engine, supported = selectEngine()
    if outputFolder.exists() or modelFolder.exists():
        raise FileExistsError("Experiment folder already exists. Preserve it before repeating.")

    configuration = readJson(configurationPath)
    original = readJson(baselinePath)
    if original["PyTorchVersion"] != str(torch.__version__) or original["TransformersVersion"] != transformers.__version__:
        raise RuntimeError("The baseline software environment has changed.")
    if original["MaximumTokenLength"] != maximumLength:
        raise ValueError("The baseline maximum token length has changed.")
    texts, actual, mapping, validationHash = loadValidation(configuration, original)
    categories = sorted(mapping, key=mapping.get)
    sourceWeights = sourceFolder / "model.safetensors"
    sourceHash = fileChecksum(sourceWeights)
    sourceSize = sourceWeights.stat().st_size / 1_000_000
    if not np.isclose(sourceSize, original["ModelWeightSizeMB"], atol=0.000001, rtol=0):
        raise ValueError("Original weight size differs from the baseline record.")

    tokenizer = AutoTokenizer.from_pretrained(sourceFolder, local_files_only=True)
    fp32 = AutoModelForSequenceClassification.from_pretrained(
        sourceFolder, local_files_only=True, trust_remote_code=False).cpu().float().eval()
    if fp32.config.label2id != mapping or fp32.config.num_labels != 5:
        raise ValueError("Model label mapping does not match the dataset.")
    parameterCount = sum(parameter.numel() for parameter in fp32.parameters())
    if parameterCount != original["TotalParameters"]:
        raise ValueError("Original model parameter count mismatch.")
    originalLayers = sum(isinstance(layer, nn.Linear) for layer in fp32.modules())
    int8 = convertModel(fp32)
    convertedLayers = quantisedLayerCount(int8)
    if convertedLayers != originalLayers or convertedLayers != 38:
        raise RuntimeError("Unexpected number of converted linear layers.")
    encoded = [encode(tokenizer, text) for text in texts]
    truncated = sum(len(tokenizer(text, truncation=False)["input_ids"]) > maximumLength
                    for text in texts)
    models = {"FP32": fp32, "INT8": int8}
    outputFolder.mkdir(parents=True)
    modelFolder.mkdir(parents=True)
    fp32.config.save_pretrained(modelFolder)
    tokenizer.save_pretrained(modelFolder)

    print(f"Validation records: {len(texts)} | CPU backend: {engine}")
    print(f"Quantised linear layers: {convertedLayers}")
    rows, predictions, logits = [], {}, {}
    for variant, model in models.items():
        logits[variant] = collectLogits(model, encoded)
        row, predictions[variant] = evaluateVariant(variant, logits[variant], actual, categories)
        weights = modelFolder / f"{variant}State.pt"
        # A common serialisation format ensures a fair weight-size comparison.
        torch.save(model.state_dict(), weights)
        restored = restoreModel(variant, weights)
        restoredLogits = collectLogits(restored, encoded)
        torch.testing.assert_close(restoredLogits, logits[variant], rtol=1e-5, atol=1e-5)
        if not torch.equal(restoredLogits.argmax(dim=1), logits[variant].argmax(dim=1)):
            raise RuntimeError("Reloaded model predictions differ.")
        if variant == "INT8" and quantisedLayerCount(restored) != convertedLayers:
            raise RuntimeError("Reloaded INT8 architecture differs.")
        row.update({"StateDictSizeMB": weights.stat().st_size / 1_000_000,
                    "StateDictSHA256": fileChecksum(weights),
                    "ReloadVerified": True,
                    "ReloadMaximumLogitDifference": float((restoredLogits - logits[variant]).abs().max()),
                    "QuantisedLinearLayers": convertedLayers if variant == "INT8" else 0})
        rows.append(row)
        print(f"{variant}: accuracy={row['Accuracy']:.4f}, macro F1={row['MacroF1']:.4f}, reload passed")
        del restored, restoredLogits
        gc.collect()

    comparison = pd.DataFrame(rows)
    floatSize, intSize = comparison["StateDictSizeMB"].tolist()
    latency = benchmark(models, tokenizer, texts, encoded)
    speed = []
    for mode in modes:
        values = latency.loc[latency["Mode"] == mode].set_index("Model")
        fp = float(values.loc["FP32", "MedianMilliseconds"])
        quant = float(values.loc["INT8", "MedianMilliseconds"])
        speed.append({"Mode": mode, "MedianSpeedup": fp / quant,
                      "MedianLatencyReductionPercent": (1 - quant / fp) * 100})
    differences = (logits["FP32"] - logits["INT8"]).abs()
    agreement = int(np.sum(predictions["FP32"] == predictions["INT8"]))
    if fileChecksum(sourceWeights) != sourceHash or fileChecksum(validationPath) != validationHash:
        raise RuntimeError("Original model weights or validation data changed.")

    comparison.to_csv(outputFolder / "QuantisationComparison.csv", index=False)
    latency.to_csv(outputFolder / "InferenceBenchmark.csv", index=False)
    pd.DataFrame(speed).to_csv(outputFolder / "LatencyComparison.csv", index=False)
    saveCharts(comparison, latency)
    summary = {
        "Experiment": "DynamicINT8Quantisation", "Model": "DistilBERT",
        "SourceModel": str(sourceFolder.relative_to(projectRoot)),
        "SourceModelSHA256": sourceHash, "SourceSafetensorsMB": sourceSize,
        "ValidationChecksum": validationHash, "ValidationRecords": len(texts),
        "LabelMapping": mapping, "OriginalParameters": parameterCount,
        "OriginalLinearLayers": originalLayers, "QuantisedLinearLayers": convertedLayers,
        "QuantisedWeightType": "torch.qint8", "Backend": engine,
        "SupportedBackends": supported, "CPU": platform.processor(),
        "CPUThreads": torch.get_num_threads(), "CPUInteropThreads": torch.get_num_interop_threads(),
        "PythonVersion": platform.python_version(), "PyTorchVersion": str(torch.__version__),
        "TransformersVersion": transformers.__version__, "ScikitLearnVersion": sklearn.__version__,
        "RandomSeed": randomSeed, "MaximumTokenLength": maximumLength,
        "TruncatedValidationRecords": truncated, "BatchSize": 1,
        "WarmupIterationsPerCondition": warmupIterations,
        "MeasurementRounds": measurementRounds,
        "MeasurementsPerCondition": len(texts) * measurementRounds,
        "BenchmarkOrder": "Seeded record permutations; alternating FP32/INT8 order",
        "ModelOnlyDefinition": "Forward pass with pretokenised inputs",
        "PipelineDefinition": "Tokenisation, forward pass, softmax, argmax and confidence extraction",
        "ModelLoadingIncluded": False, "NetworkLatencyIncluded": False,
        "StorageReductionPercent": (1 - intSize / floatSize) * 100,
        "StorageInterpretation": "Both state_dict archives; excludes shared config and tokenizer",
        "PredictionAgreementCount": agreement, "PredictionAgreementPercent": agreement / len(texts) * 100,
        "MeanAbsoluteLogitDifference": float(differences.mean()),
        "MaximumAbsoluteLogitDifference": float(differences.max()),
        "AccuracyChangePercentagePoints": (rows[1]["Accuracy"] - rows[0]["Accuracy"]) * 100,
        "MacroF1ChangePercentagePoints": (rows[1]["MacroF1"] - rows[0]["MacroF1"]) * 100,
        "ClassificationResults": rows, "LatencyResults": latency.to_dict(orient="records"),
        "LatencyComparison": speed, "IndependentTestUsed": False, "TrainingPerformed": False,
        "OriginalWeightsAndValidationUnchanged": True
    }
    (outputFolder / "QuantisationSummary.json").write_text(
        json.dumps(summary, indent=4, allow_nan=False), encoding="utf-8")
    print("\nCLASSIFICATION AND STORAGE")
    print(comparison.drop(columns="StateDictSHA256").round(4).to_string(index=False))
    print("\nCPU INFERENCE BENCHMARK")
    print(latency.round(4).to_string(index=False))
    print(f"\nWeight archive reduction: {summary['StorageReductionPercent']:.2f}%")
    print(f"Prediction agreement: {agreement}/{len(texts)}")
    print("Both saved models reloaded successfully.")
    print("No training performed. Independent test dataset was not accessed.")
    print("Original weights and validation file remain unchanged.")
    print("Quantisation experiment completed successfully.")
    print(outputFolder)


if __name__ == "__main__":
    main()
