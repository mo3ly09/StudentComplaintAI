"""
StudentComplaintAI - Comparative Baseline Evaluation

Author: Mohammed Aly
Module: 6500CSQR - Final Year Project
Supervisor: Dr. Hafeez Ur Rehman

This script evaluates the saved BERT, DistilBERT and ALBERT
baseline models using the same validation dataset.

It generates classification reports, confusion matrices,
learning curves and computational efficiency comparisons.

Only aggregate experimental results are exported.
The independent testing dataset is not used.
"""

from pathlib import Path
import hashlib
import json
import gc

import numpy as np
import pandas as pd
import torch
import matplotlib

# Save research figures without opening graphical windows.
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)


# Locate project files independently of the terminal location.
projectRoot = Path(__file__).resolve().parents[1]

modelsFolder = projectRoot / "models"
resultsFolder = projectRoot / "results"
baselineFolder = resultsFolder / "baseline"
outputFolder = resultsFolder / "comparison"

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

# Maintain consistent visual styling across research figures.
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 15,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white"
})


def loadJson(filePath):
    """Load previously recorded experimental information."""

    return json.loads(
        filePath.read_text(encoding="utf-8")
    )


def calculateChecksum(filePath):
    """Verify that the experimental dataset remains unchanged."""

    return hashlib.sha256(
        filePath.read_bytes()
    ).hexdigest()


def saveFigure(figure, filename):
    """Export a high-resolution figure for academic reporting."""

    figure.tight_layout()

    figure.savefig(
        outputFolder / filename,
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(figure)


def loadValidationDataset(configuration):
    """Load the original experimental validation split."""

    expectedChecksum = (
        configuration["Checksums"]["Validation"]
    )

    if calculateChecksum(validationPath) != expectedChecksum:

        raise ValueError(
            "Validation dataset checksum has changed."
        )

    dataset = pd.read_csv(
        validationPath,
        dtype=str,
        keep_default_na=False
    )

    requiredColumns = {
        "Complaint_Description",
        "Category"
    }

    if not requiredColumns.issubset(dataset.columns):

        raise ValueError(
            "Required validation columns are missing."
        )

    if len(dataset) != configuration["ValidationRecords"]:

        raise ValueError(
            "Unexpected number of validation records."
        )

    if dataset["Complaint_Description"].str.strip().eq("").any():

        raise ValueError(
            "Empty validation complaint descriptions detected."
        )

    return dataset


def verifyExperiment(summary, configuration, modelKey):
    """Ensure the baseline experiment used the correct dataset."""

    if summary["Model"] != modelKey:

        raise ValueError(
            "Incorrect model summary detected."
        )

    if summary["DatasetChecksums"] != configuration["Checksums"]:

        raise ValueError(
            f"Dataset mismatch detected for {modelKey}."
        )

    if summary["IndependentTestUsed"]:

        raise ValueError(
            "The independent testing dataset was used."
        )

    if (
        summary["TrainingRecords"] != configuration["TrainingRecords"]
        or summary["ValidationRecords"] != configuration["ValidationRecords"]
    ):

        raise ValueError(
            f"Dataset record counts differ for {modelKey}."
        )


def predictComplaints(modelKey, texts, labelMapping, summary):
    """Generate predictions using the saved local model."""

    modelPath = (
        modelsFolder / modelKey / "baselineSeed42" / "final"
    )

    # Load existing models without downloading or retraining.
    tokenizer = AutoTokenizer.from_pretrained(
        modelPath,
        local_files_only=True
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        modelPath,
        local_files_only=True
    )

    if model.config.label2id != labelMapping:

        raise ValueError(
            f"Incorrect category mapping for {modelKey}."
        )

    model = model.to("cuda")
    model.eval()

    predictions = []

    batchSize = summary["BatchSize"]
    maximumLength = summary["MaximumTokenLength"]

    # Disable gradient calculation because this is evaluation,
    # not additional model training.
    with torch.inference_mode():

        for start in range(0, len(texts), batchSize):

            batch = texts[start:start + batchSize]

            inputs = tokenizer(
                batch,
                padding="max_length",
                truncation=True,
                max_length=maximumLength,
                return_tensors="pt"
            ).to("cuda")

            # Match the baseline mixed-precision configuration.
            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16
            ):

                outputs = model(**inputs)

            batchPredictions = (
                outputs.logits.float()
                .argmax(dim=1)
                .cpu()
                .tolist()
            )

            predictions.extend(batchPredictions)

    # Release GPU memory before loading the next architecture.
    del outputs, inputs, model, tokenizer

    gc.collect()
    torch.cuda.empty_cache()

    return predictions


def evaluateModel(
    modelKey,
    modelName,
    dataset,
    labelMapping,
    summary
):
    """Generate aggregate and per-category classification results."""

    categories = sorted(
        labelMapping,
        key=labelMapping.get
    )

    labelNumbers = list(range(len(categories)))

    actualLabels = (
        dataset["Category"]
        .map(labelMapping)
        .astype(int)
        .tolist()
    )

    predictions = predictComplaints(
        modelKey,
        dataset["Complaint_Description"].tolist(),
        labelMapping,
        summary
    )

    # Evaluate every category, including categories that
    # the model may have failed to predict.
    report = classification_report(
        actualLabels,
        predictions,
        labels=labelNumbers,
        target_names=categories,
        output_dict=True,
        zero_division=0
    )

    matrix = confusion_matrix(
        actualLabels,
        predictions,
        labels=labelNumbers
    )

    # Save aggregate category-level metrics.
    categoryReport = (
        pd.DataFrame(report)
        .transpose()
        .loc[categories]
    )

    categoryReport.to_csv(
        outputFolder / f"{modelName}CategoryReport.csv",
        index_label="Category"
    )

    # Save numerical confusion matrix for reproducibility.
    pd.DataFrame(
        matrix,
        index=categories,
        columns=categories
    ).to_csv(
        outputFolder / f"{modelName}ConfusionMatrix.csv",
        index_label="Actual Category"
    )

    # Visualise the relationship between actual and
    # predicted complaint categories.
    figure, axis = plt.subplots(figsize=(9, 7))

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=categories
    )

    display.plot(
        ax=axis,
        cmap="Blues",
        values_format="d",
        xticks_rotation=30,
        colorbar=False
    )

    axis.set_title(
        f"{modelName} Validation Confusion Matrix",
        pad=18
    )

    saveFigure(
        figure,
        f"{modelName}ConfusionMatrix.png"
    )

    accuracy = accuracy_score(actualLabels, predictions)
    macroF1 = report["macro avg"]["f1-score"]

    # Compare the reloaded model against its recorded metrics.
    # Small differences may arise from numerical execution.
    metricsMatch = (
        np.isclose(
            accuracy,
            summary["ValidationAccuracy"],
            atol=1e-6,
            rtol=0
        )
        and np.isclose(
            macroF1,
            summary["ValidationMacroF1"],
            atol=1e-6,
            rtol=0
        )
    )

    print(f"\n{modelName}")
    print("-" * 50)
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro F1: {macroF1:.4f}")
    print(f"Recorded metrics match: {metricsMatch}")

    if not metricsMatch:

        print(
            "Warning: Re-evaluation differs from the "
            "original training summary."
        )

    print("\nPer-category results:")
    print(categoryReport.round(4).to_string())

    return {
        "Model": modelName,
        "Accuracy": float(accuracy),
        "MacroPrecision": report["macro avg"]["precision"],
        "MacroRecall": report["macro avg"]["recall"],
        "MacroF1": macroF1,
        "TotalParameters": summary["TotalParameters"],
        "TrainableParameters": summary["TrainableParameters"],
        "WeightSizeMB": summary["ModelWeightSizeMB"],
        "TrainingSeconds": summary["TrainingRuntimeSeconds"],
        "PeakGPUMemoryGiB": summary["PeakAllocatedGPUMemoryGiB"],
        "RecordedMetricsMatch": bool(metricsMatch)
    }


def plotClassificationMetrics(comparison):
    """Compare the four principal classification metrics."""

    metrics = [
        "Accuracy",
        "MacroPrecision",
        "MacroRecall",
        "MacroF1"
    ]

    metricLabels = [
        "Accuracy",
        "Macro Precision",
        "Macro Recall",
        "Macro F1"
    ]

    positions = np.arange(len(metrics))
    barWidth = 0.24

    figure, axis = plt.subplots(figsize=(12, 7))

    for index, record in comparison.iterrows():

        modelName = record["Model"]

        values = [
            record[metric] * 100
            for metric in metrics
        ]

        bars = axis.bar(
            positions + (index - 1) * barWidth,
            values,
            width=barWidth,
            color=modelColours[modelName],
            label=modelName
        )

        axis.bar_label(
            bars,
            fmt="%.1f",
            padding=3,
            fontsize=9
        )

    axis.set_xticks(positions)
    axis.set_xticklabels(metricLabels)
    axis.set_ylim(0, 105)
    axis.set_ylabel("Performance (%)")

    axis.set_title(
        "Comparative Transformer Classification Performance",
        pad=18
    )

    axis.legend(frameon=False)
    axis.set_axisbelow(True)
    axis.grid(axis="y", linestyle="--", alpha=0.25)

    saveFigure(
        figure,
        "ClassificationComparison.png"
    )


def plotResourceComparison(
    comparison,
    column,
    title,
    axisLabel,
    filename
):
    """Compare measured model resource requirements."""

    figure, axis = plt.subplots(figsize=(10, 6))

    bars = axis.bar(
        comparison["Model"],
        comparison[column],
        color=[
            modelColours[name]
            for name in comparison["Model"]
        ],
        width=0.55
    )

    axis.bar_label(
        bars,
        fmt="%.2f",
        padding=5
    )

    axis.set_ylim(
        0,
        comparison[column].max() * 1.20
    )

    axis.set_title(title, pad=18)
    axis.set_ylabel(axisLabel)

    axis.set_axisbelow(True)
    axis.grid(axis="y", linestyle="--", alpha=0.25)

    saveFigure(figure, filename)


def plotLearningCurves():
    """Compare validation learning behaviour across epochs."""

    figure, axis = plt.subplots(figsize=(10, 6))

    for modelKey, modelName in modelNames.items():

        history = loadJson(
            baselineFolder / modelKey / "TrainingHistory.json"
        )

        # Retain the first evaluation at each epoch.
        # The final restored-checkpoint evaluation is not
        # an additional training epoch.
        evaluations = {}

        for entry in history:

            if "eval_f1" in entry:

                epoch = int(entry["epoch"])

                if epoch not in evaluations:

                    evaluations[epoch] = (
                        entry["eval_f1"] * 100
                    )

        axis.plot(
            sorted(evaluations),
            [
                evaluations[epoch]
                for epoch in sorted(evaluations)
            ],
            marker="o",
            linewidth=2.5,
            label=modelName,
            color=modelColours[modelName]
        )

    axis.set_title(
        "Validation Macro F1 Learning Curves",
        pad=18
    )

    axis.set_xlabel("Training epoch")
    axis.set_ylabel("Macro F1-score (%)")
    axis.set_xticks(range(1, 6))
    axis.set_ylim(0, 100)

    axis.legend(frameon=False)
    axis.grid(linestyle="--", alpha=0.25)

    saveFigure(
        figure,
        "MacroF1LearningCurves.png"
    )


def plotLossCurves():
    """Visualise training and validation loss for each model."""

    for modelKey, modelName in modelNames.items():

        history = loadJson(
            baselineFolder / modelKey / "TrainingHistory.json"
        )

        trainingLoss = {}
        validationLoss = {}

        for entry in history:

            epoch = int(entry["epoch"])

            if "loss" in entry:

                trainingLoss.setdefault(
                    epoch,
                    entry["loss"]
                )

            if "eval_loss" in entry:

                validationLoss.setdefault(
                    epoch,
                    entry["eval_loss"]
                )

        figure, axis = plt.subplots(figsize=(10, 6))

        axis.plot(
            sorted(trainingLoss),
            [
                trainingLoss[epoch]
                for epoch in sorted(trainingLoss)
            ],
            marker="o",
            linewidth=2,
            label="Training loss",
            color="#315B85"
        )

        axis.plot(
            sorted(validationLoss),
            [
                validationLoss[epoch]
                for epoch in sorted(validationLoss)
            ],
            marker="s",
            linewidth=2,
            label="Validation loss",
            color="#C48436"
        )

        axis.set_title(
            f"{modelName} Training and Validation Loss",
            pad=18
        )

        axis.set_xlabel("Training epoch")
        axis.set_ylabel("Loss")
        axis.set_xticks(range(1, 6))
        axis.legend(frameon=False)
        axis.grid(linestyle="--", alpha=0.25)

        saveFigure(
            figure,
            f"{modelName}LossCurves.png"
        )


def main():
    """Run the complete comparative baseline evaluation."""

    print("=" * 60)
    print("STUDENT COMPLAINT AI - BASELINE COMPARISON")
    print("=" * 60)

    if not torch.cuda.is_available():

        raise RuntimeError(
            "CUDA is unavailable. Verify the GPU environment."
        )

    configuration = loadJson(configurationPath)

    labelMapping = configuration["LabelMapping"]

    dataset = loadValidationDataset(configuration)

    if not dataset["Category"].isin(labelMapping).all():

        raise ValueError(
            "Unexpected validation category labels."
        )

    summaries = {}

    # Verify every experiment before generating predictions.
    for modelKey in modelNames:

        summary = loadJson(
            baselineFolder / modelKey / "TrainingSummary.json"
        )

        verifyExperiment(
            summary,
            configuration,
            modelKey
        )

        summaries[modelKey] = summary

    outputFolder.mkdir(
        parents=True,
        exist_ok=True
    )

    comparisonRecords = []

    for modelKey, modelName in modelNames.items():

        result = evaluateModel(
            modelKey,
            modelName,
            dataset,
            labelMapping,
            summaries[modelKey]
        )

        comparisonRecords.append(result)

    comparison = pd.DataFrame(comparisonRecords)

    # BERT is the reference architecture for resource reductions.
    bert = comparison.loc[
        comparison["Model"] == "BERT"
    ].iloc[0]

    comparison["ParameterReductionPercent"] = (
        1 - comparison["TotalParameters"]
        / bert["TotalParameters"]
    ) * 100

    comparison["SizeReductionPercent"] = (
        1 - comparison["WeightSizeMB"]
        / bert["WeightSizeMB"]
    ) * 100

    comparison.to_csv(
        outputFolder / "BaselineComparison.csv",
        index=False
    )

    comparison.to_json(
        outputFolder / "BaselineComparison.json",
        orient="records",
        indent=4
    )

    plotClassificationMetrics(comparison)

    plotResourceComparison(
        comparison,
        "WeightSizeMB",
        "Transformer Model Weight Size",
        "Weight size (MB)",
        "ModelSizeComparison.png"
    )

    plotResourceComparison(
        comparison.assign(
            ParametersMillions=(
                comparison["TotalParameters"] / 1_000_000
            )
        ),
        "ParametersMillions",
        "Transformer Parameter Count",
        "Parameters (millions)",
        "ParameterComparison.png"
    )

    plotResourceComparison(
        comparison,
        "TrainingSeconds",
        "Transformer Training Runtime",
        "Training time (seconds)",
        "TrainingTimeComparison.png"
    )

    plotResourceComparison(
        comparison,
        "PeakGPUMemoryGiB",
        "Peak Allocated GPU Memory",
        "GPU memory (GiB)",
        "GPUMemoryComparison.png"
    )

    plotLearningCurves()
    plotLossCurves()

    # Record aggregate evaluation results without saving
    # complaint descriptions or individual predictions.
    summaryText = "\n".join([
        "STUDENT COMPLAINT AI - BASELINE COMPARISON",
        "=" * 60,
        f"Validation records: {len(dataset)}",
        f"Models evaluated: {len(comparison)}",
        "",
        comparison.round(4).to_string(index=False),
        "",
        "Independent test predictions were not generated.",
        "No models were retrained or modified.",
        "No individual complaint descriptions were exported.",
        "Inference latency requires a separate benchmark.",
        "",
        "Comparative baseline evaluation completed."
    ])

    (
        outputFolder / "ComparisonSummary.txt"
    ).write_text(
        summaryText,
        encoding="utf-8"
    )

    print("\n" + summaryText)

    print("\nOutput directory:")
    print(outputFolder)


# Execute the evaluation only when called directly.
if __name__ == "__main__":

    try:
        main()

    except Exception as error:

        print(f"\nEvaluation Error: {error}")
        raise
