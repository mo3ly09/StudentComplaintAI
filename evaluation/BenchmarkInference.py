"""
StudentComplaintAI - Inference Latency Benchmarking

Author: Mohammed Aly
Module: 6500CSQR - Final Year Project
Supervisor: Dr. Hafeez Ur Rehman

This script measures the inference latency of the saved
BERT, DistilBERT and ALBERT baseline classifiers.

The experiments compare CPU and GPU execution using
identical validation complaints and fixed input lengths.

Model-only latency and complete local classification
pipeline latency are measured separately.

The independent testing dataset is not accessed.
"""

from pathlib import Path
from contextlib import nullcontext
from time import perf_counter_ns

import gc
import hashlib
import json
import os
import platform

import numpy as np
import pandas as pd
import torch
import transformers
import matplotlib

# Export figures without opening graphical windows.
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)


# Locate the experimental files and output directory.
projectRoot = Path(__file__).resolve().parents[1]

modelsFolder = projectRoot / "models"
resultsFolder = projectRoot / "results"

outputFolder = resultsFolder / "benchmark"

validationPath = (
    projectRoot / "data" / "processed" / "validation.csv"
)

configurationPath = (
    resultsFolder / "SplitConfiguration.json"
)

modelNames = {
    "bert": "BERT",
    "distilbert": "DistilBERT",
    "albert": "ALBERT"
}

modelColours = {
    "BERT": "#315B85",
    "DistilBERT": "#39866F",
    "ALBERT": "#7656A6"
}

# Fixed settings ensure comparable benchmark conditions.
maximumLength = 128
warmupIterations = 15
measurementRounds = 3
cpuThreads = min(4, os.cpu_count() or 1)


def loadJson(filePath):
    """Load recorded experimental configuration."""

    return json.loads(
        filePath.read_text(encoding="utf-8")
    )


def loadValidationComplaints(configuration):
    """Load validation text after verifying dataset integrity."""

    checksum = hashlib.sha256(
        validationPath.read_bytes()
    ).hexdigest()

    if checksum != configuration["Checksums"]["Validation"]:
        raise ValueError(
            "Validation dataset checksum has changed."
        )

    dataset = pd.read_csv(
        validationPath,
        dtype=str,
        keep_default_na=False
    )

    if len(dataset) != configuration["ValidationRecords"]:
        raise ValueError(
            "Unexpected validation dataset size."
        )

    if "Complaint_Description" not in dataset.columns:
        raise ValueError(
            "Complaint description column is missing."
        )

    texts = dataset["Complaint_Description"].tolist()

    if not texts or any(not text.strip() for text in texts):
        raise ValueError(
            "Empty complaint descriptions detected."
        )

    return texts


def synchronise(device):
    """Wait for pending GPU operations before recording time."""

    if device == "cuda":
        torch.cuda.synchronize()


def precisionContext(device, precision):
    """Select the requested numerical precision."""

    if device == "cuda" and precision == "FP16":

        return torch.autocast(
            device_type="cuda",
            dtype=torch.float16
        )

    return nullcontext()


def tokeniseComplaint(tokenizer, text, device):
    """Convert one complaint into fixed-length model inputs."""

    return tokenizer(
        text,
        padding="max_length",
        truncation=True,
        max_length=maximumLength,
        return_tensors="pt"
    ).to(device)


def measureOperation(operation, device):
    """Measure one completed operation in milliseconds."""

    synchronise(device)

    startTime = perf_counter_ns()

    result = operation()

    synchronise(device)

    endTime = perf_counter_ns()

    # Release the result only after the operation has completed.
    del result

    return (endTime - startTime) / 1_000_000


def calculateStatistics(measurements):
    """Summarise repeated latency measurements."""

    values = np.asarray(
        measurements,
        dtype=np.float64
    )

    return {
        "Samples": int(values.size),
        "MeanMilliseconds": float(values.mean()),
        "MedianMilliseconds": float(np.median(values)),
        "P95Milliseconds": float(np.percentile(values, 95)),
        "StandardDeviationMilliseconds": float(
            values.std(ddof=1)
        ),
        "MinimumMilliseconds": float(values.min()),
        "MaximumMilliseconds": float(values.max())
    }


def benchmarkMode(
    model,
    tokenizer,
    texts,
    device,
    precision,
    mode
):
    """Benchmark either model execution or the local pipeline."""

    measurements = []

    if mode == "ModelOnly":

        # Tokenisation and device transfer are deliberately
        # completed before timing the model forward pass.
        preparedInputs = [
            tokeniseComplaint(tokenizer, text, device)
            for text in texts
        ]

        def operation(index):
            return model(**preparedInputs[index]).logits

    elif mode == "Pipeline":

        # Pipeline timing includes tokenisation, input transfer,
        # model execution and retrieving the predicted category.
        def operation(index):

            inputs = tokeniseComplaint(
                tokenizer,
                texts[index],
                device
            )

            logits = model(**inputs).logits

            return logits.argmax(dim=1).item()

    else:

        raise ValueError(
            f"Unknown benchmark mode: {mode}"
        )

    # Disable gradient tracking during inference.
    # Keep the precision context consistent throughout the run.
    with torch.inference_mode():

        with precisionContext(device, precision):

            # Warm-up reduces the effect of initial kernel
            # setup and other first-execution overheads.
            for index in range(warmupIterations):

                operation(index % len(texts))

            synchronise(device)

            # Each round processes every validation complaint.
            for roundNumber in range(measurementRounds):

                roundMeasurements = []

                for index in range(len(texts)):

                    latency = measureOperation(
                        lambda: operation(index),
                        device
                    )

                    roundMeasurements.append(latency)

                measurements.extend(roundMeasurements)

                roundMean = np.mean(roundMeasurements)

                print(
                    f"  {mode}, round {roundNumber + 1}: "
                    f"{roundMean:.3f} ms"
                )

    return calculateStatistics(measurements)


def benchmarkModel(
    modelKey,
    modelName,
    texts,
    configuration,
    device,
    precision
):
    """Load a saved classifier and benchmark its execution."""

    modelPath = (
        modelsFolder / modelKey / "baselineSeed42" / "final"
    )

    if not modelPath.is_dir():
        raise FileNotFoundError(
            f"Saved model not found: {modelName}"
        )

    summary = loadJson(
        resultsFolder / "baseline"
        / modelKey / "TrainingSummary.json"
    )

    if summary["DatasetChecksums"] != configuration["Checksums"]:
        raise ValueError(
            f"Dataset mismatch for {modelName}"
        )

    if summary["MaximumTokenLength"] != maximumLength:
        raise ValueError(
            f"Sequence length mismatch for {modelName}"
        )

    print(
        f"\n{modelName} | {device.upper()} | {precision}"
    )

    # Load the trained checkpoint locally without retraining.
    tokenizer = AutoTokenizer.from_pretrained(
        modelPath,
        local_files_only=True
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        modelPath,
        local_files_only=True
    )

    if model.config.label2id != configuration["LabelMapping"]:
        raise ValueError(
            f"Category mapping mismatch for {modelName}"
        )

    model = model.to(
        device=device,
        dtype=torch.float32
    )

    model.eval()

    records = []

    for mode in ["ModelOnly", "Pipeline"]:

        statistics = benchmarkMode(
            model,
            tokenizer,
            texts,
            device,
            precision,
            mode
        )

        records.append({
            "Model": modelName,
            "Device": device.upper(),
            "Precision": precision,
            "Mode": mode,
            **statistics
        })

    # Release the model before benchmarking another architecture.
    del model, tokenizer

    gc.collect()

    if device == "cuda":
        torch.cuda.empty_cache()

    return records


def createLatencyChart(results, device, precision):
    """Generate a research figure comparing median latency."""

    selected = results.loc[
        (results["Device"] == device)
        & (results["Precision"] == precision)
    ]

    positions = np.arange(len(modelNames))

    figure, axis = plt.subplots(figsize=(10, 6))

    modes = ["ModelOnly", "Pipeline"]

    labels = [
        "Model-only inference",
        "Classification pipeline"
    ]

    colours = ["#315B85", "#39866F"]

    for index, mode in enumerate(modes):

        values = (
            selected.loc[selected["Mode"] == mode]
            .set_index("Model")
            .reindex(list(modelNames.values()))
            ["MedianMilliseconds"]
        )

        bars = axis.bar(
            positions + (index - 0.5) * 0.34,
            values,
            width=0.34,
            color=colours[index],
            label=labels[index]
        )

        axis.bar_label(
            bars,
            fmt="%.2f",
            padding=4
        )

    axis.set_xticks(positions)
    axis.set_xticklabels(list(modelNames.values()))

    axis.set_ylabel("Median latency (milliseconds)")

    axis.set_title(
        f"{device} {precision} Inference Latency Comparison",
        fontsize=15,
        fontweight="bold",
        pad=18
    )

    axis.set_ylim(
        0,
        selected["MedianMilliseconds"].max() * 1.25
    )

    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)

    axis.set_axisbelow(True)

    axis.grid(
        axis="y",
        linestyle="--",
        alpha=0.25
    )

    axis.legend(frameon=False)

    figure.tight_layout()

    figure.savefig(
        outputFolder / f"{device}{precision}Latency.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(figure)


def main():
    """Execute the complete controlled inference benchmark."""

    print("=" * 60)
    print("STUDENT COMPLAINT AI - INFERENCE BENCHMARK")
    print("=" * 60)

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable. Verify the GPU environment."
        )

    if outputFolder.exists():
        raise FileExistsError(
            "Benchmark results already exist. "
            "Preserve them before repeating the experiment."
        )

    torch.set_num_threads(cpuThreads)

    # Explicitly disable TF32 for the GPU FP32 experiment.
    torch.backends.cuda.matmul.allow_tf32 = False

    configuration = loadJson(configurationPath)

    texts = loadValidationComplaints(configuration)

    print("Validation complaints:", len(texts))
    print("Measurement rounds:", measurementRounds)
    print("Warm-up iterations:", warmupIterations)
    print("CPU threads:", cpuThreads)
    print("GPU:", torch.cuda.get_device_name(0))

    benchmarkSettings = [
        ("cpu", "FP32"),
        ("cuda", "FP32"),
        ("cuda", "FP16")
    ]

    allRecords = []

    # Run models sequentially to avoid simultaneous GPU
    # memory consumption and competing inference workloads.
    for device, precision in benchmarkSettings:

        for modelKey, modelName in modelNames.items():

            records = benchmarkModel(
                modelKey,
                modelName,
                texts,
                configuration,
                device,
                precision
            )

            allRecords.extend(records)

    results = pd.DataFrame(allRecords)

    # Create the output directory after successful measurements.
    outputFolder.mkdir(
        parents=True,
        exist_ok=False
    )

    results.to_csv(
        outputFolder / "InferenceBenchmark.csv",
        index=False
    )

    results.to_json(
        outputFolder / "InferenceBenchmark.json",
        orient="records",
        indent=4
    )

    benchmarkConfiguration = {
        "ValidationRecords": len(texts),
        "BatchSize": 1,
        "MaximumTokenLength": maximumLength,
        "WarmupIterations": warmupIterations,
        "MeasurementRounds": measurementRounds,
        "MeasurementsPerCondition": (
            len(texts) * measurementRounds
        ),
        "CPUThreads": cpuThreads,
        "CPU": (
            os.environ.get("PROCESSOR_IDENTIFIER")
            or platform.processor()
        ),
        "GPU": torch.cuda.get_device_name(0),
        "PythonVersion": platform.python_version(),
        "PyTorchVersion": str(torch.__version__),
        "TransformersVersion": transformers.__version__,
        "GPUFP32TF32Enabled": False,
        "ValidationChecksum": (
            configuration["Checksums"]["Validation"]
        ),
        "IndependentTestUsed": False,
        "ModelLoadingIncluded": False,
        "NetworkLatencyIncluded": False
    }

    (
        outputFolder / "BenchmarkConfiguration.json"
    ).write_text(
        json.dumps(benchmarkConfiguration, indent=4),
        encoding="utf-8"
    )

    for device, precision in benchmarkSettings:

        createLatencyChart(
            results,
            device.upper(),
            precision
        )

    displayColumns = [
        "Model",
        "Device",
        "Precision",
        "Mode",
        "MeanMilliseconds",
        "MedianMilliseconds",
        "P95Milliseconds"
    ]

    summaryText = "\n".join([
        "STUDENT COMPLAINT AI - INFERENCE BENCHMARK SUMMARY",
        "=" * 60,
        f"Validation complaints: {len(texts)}",
        f"Measurements per condition: "
        f"{len(texts) * measurementRounds}",
        f"Benchmark conditions: {len(results)}",
        "",
        results[displayColumns].round(4).to_string(index=False),
        "",
        "All latency measurements are in milliseconds.",
        "Model loading and network latency are excluded.",
        "The independent test dataset was not accessed.",
        "No complaint descriptions were exported.",
        "",
        "Inference benchmarking completed successfully."
    ])

    (
        outputFolder / "BenchmarkSummary.txt"
    ).write_text(
        summaryText,
        encoding="utf-8"
    )

    print("\n" + summaryText)

    print("\nResults directory:")
    print(outputFolder)


# Run the benchmark only when executed directly.
if __name__ == "__main__":

    try:
        main()

    except Exception as error:

        print(f"\nBenchmark Error: {error}")
        raise
