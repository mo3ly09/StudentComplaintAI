"""
StudentComplaintAI - Layer Freezing Optimisation

Author: Mohammed Aly
Module: 6500CSQR - Final Year Project
Supervisor: Dr. Hafeez Ur Rehman

Investigates the effect of partial layer freezing on
DistilBERT classification performance, trainable parameter
count, training duration and GPU memory consumption.

Full fine-tuning and partial freezing are compared using
identical group-aware cross-validation folds.

The independent test dataset remains reserved.
Existing datasets and trained models remain unchanged.
"""

from pathlib import Path

import gc
import hashlib
import json

import numpy as np
import pandas as pd
import torch

from sklearn.metrics import confusion_matrix

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    set_seed
)

from training import TrainClassifier as baseline
from evaluation import PlanCrossValidation as planner
from evaluation import RunCrossValidation as crossValidation
from optimisation.TrainWeightedClassifier import WeightedTrainer


# Establish independent locations for this experiment.
projectRoot = Path(__file__).resolve().parents[1]

resultsFolder = projectRoot / "results"

outputFolder = (
    resultsFolder / "optimisation"
    / "layerFreezing" / "distilbertSeed42"
)

workingFolder = (
    projectRoot / "models"
    / "layerFreezing" / "distilbertSeed42"
)

randomSeed = 42

approaches = ["Full", "Frozen"]


def freezeLayers(model):
    """Freeze embeddings and the first three transformer layers."""

    encoder = model.distilbert

    if len(encoder.transformer.layer) != 6:
        raise ValueError("Unexpected transformer architecture.")

    # Prevent embedding parameters from receiving gradients.
    encoder.embeddings.requires_grad_(False)

    # Retain the upper layers for task-specific fine-tuning.
    for layer in encoder.transformer.layer[:3]:
        layer.requires_grad_(False)


def frozenChecksum(model):
    """Verify that frozen parameter values remain unchanged."""

    checksum = hashlib.sha256()

    for name, parameter in model.named_parameters():

        if not parameter.requires_grad:

            checksum.update(name.encode("utf-8"))

            values = (
                parameter.detach()
                .cpu()
                .contiguous()
                .numpy()
            )

            checksum.update(values.tobytes())

    return checksum.hexdigest()


def runExperiment(
    foldNumber,
    approach,
    train,
    validation,
    labelMapping,
    categories,
    original
):
    """Train and evaluate one controlled optimisation run."""

    print("\n" + "=" * 60)
    print(f"FOLD {foldNumber} - {approach.upper()}")
    print("=" * 60)

    # Initialise every run from the original pretrained model.
    set_seed(randomSeed)

    tokenizer = AutoTokenizer.from_pretrained(
        original["PretrainedModel"],
        revision=original["PretrainedRevision"],
        trust_remote_code=False
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        original["PretrainedModel"],
        revision=original["PretrainedRevision"],
        num_labels=len(categories),
        label2id=labelMapping,
        id2label={
            number: category
            for category, number in labelMapping.items()
        },
        trust_remote_code=False
    )

    if approach == "Frozen":
        freezeLayers(model)

    totalParameters, trainableParameters = (
        baseline.countParameters(model)
    )

    frozenParameters = (
        totalParameters - trainableParameters
    )

    if totalParameters != original["TotalParameters"]:
        raise ValueError("Unexpected total parameter count.")

    if approach == "Full" and frozenParameters != 0:
        raise ValueError("Full model contains frozen parameters.")

    if approach == "Frozen" and frozenParameters == 0:
        raise ValueError("Layer freezing was not applied.")

    reduction = (
        frozenParameters / totalParameters * 100
    )

    # Capture frozen parameter integrity before training.
    initialChecksum = (
        frozenChecksum(model)
        if approach == "Frozen" else None
    )

    trainDataset, truncatedTrain = baseline.prepareDataset(
        train,
        tokenizer,
        labelMapping
    )

    validationDataset, truncatedValidation = (
        baseline.prepareDataset(
            validation,
            tokenizer,
            labelMapping
        )
    )

    runName = f"Fold{foldNumber}{approach}"

    print("Training records:", len(train))
    print("Validation records:", len(validation))
    print("Total parameters:", totalParameters)
    print("Trainable parameters:", trainableParameters)
    print("Frozen parameters:", frozenParameters)
    print(f"Trainable parameter reduction: {reduction:.2f}%")

    # Reuse the verified fixed-epoch training configuration.
    arguments = crossValidation.buildTrainingArguments(
        original,
        workingFolder / runName
    )

    # Unit class weights maintain standard cross-entropy
    # consistently with the earlier cross-validation control.
    trainer = WeightedTrainer(
        model=model,
        args=arguments,
        train_dataset=trainDataset,
        processing_class=tokenizer,
        classWeights=np.ones(
            len(categories),
            dtype=np.float32
        )
    )

    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    trainingResult = trainer.train()

    torch.cuda.synchronize()

    peakMemory = (
        torch.cuda.max_memory_allocated()
        / (1024 ** 3)
    )

    # Confirm that frozen parameters were not updated.
    unchanged = None

    if approach == "Frozen":

        unchanged = (
            initialChecksum == frozenChecksum(model)
        )

        if not unchanged:
            raise RuntimeError(
                "Frozen parameter values changed during training."
            )

    # Evaluate the held-out fold only after training completes.
    predictionOutput = trainer.predict(validationDataset)

    predicted = np.argmax(
        predictionOutput.predictions,
        axis=-1
    )

    actual = np.asarray(predictionOutput.label_ids)

    expected = (
        validation["Category"]
        .map(labelMapping)
        .astype(int)
        .to_numpy()
    )

    if not np.array_equal(actual, expected):
        raise ValueError("Validation prediction order mismatch.")

    report = crossValidation.calculateReport(
        actual,
        predicted,
        categories
    )

    metrics = crossValidation.extractMetrics(report)

    record = {
        "Fold": foldNumber,
        "Approach": approach,
        "TrainingRecords": len(train),
        "ValidationRecords": len(validation),
        **metrics,
        "TotalParameters": totalParameters,
        "TrainableParameters": trainableParameters,
        "FrozenParameters": frozenParameters,
        "TrainableReductionPercent": reduction,
        "FrozenParametersUnchanged": unchanged,
        "TrainingSeconds": float(
            trainingResult.metrics["train_runtime"]
        ),
        "PeakGPUMemoryGiB": peakMemory,
        "TruncatedTrainingRecords": truncatedTrain,
        "TruncatedValidationRecords": truncatedValidation
    }

    # Preserve aggregate evidence for every completed run.
    crossValidation.saveJson(
        outputFolder / f"{runName}Summary.json",
        {
            **record,
            "TrainingHistory": trainer.state.log_history,
            "FrozenEmbeddings": approach == "Frozen",
            "FrozenTransformerLayers": (
                3 if approach == "Frozen" else 0
            ),
            "IndependentTestUsed": False
        }
    )

    pd.DataFrame(report).transpose().loc[
        categories
    ].to_csv(
        outputFolder / f"{runName}CategoryReport.csv",
        index_label="Category"
    )

    print(f"Accuracy: {metrics['Accuracy'] * 100:.2f}%")
    print(f"Macro F1: {metrics['MacroF1'] * 100:.2f}%")

    print(
        "Administrative recall: "
        f"{metrics['AdministrativeRecall'] * 100:.2f}%"
    )

    print(
        f"Peak GPU memory: {peakMemory:.4f} GiB"
    )

    print(
        f"Training time: {record['TrainingSeconds']:.4f} seconds"
    )

    # Release training resources before starting another run.
    del trainer, model, tokenizer
    del trainDataset, validationDataset, predictionOutput

    return record, predicted


def exportPooledResults(
    development,
    predictions,
    labelMapping,
    categories
):
    """Evaluate all out-of-fold predictions."""

    actual = (
        development["Category"]
        .map(labelMapping)
        .astype(int)
        .to_numpy()
    )

    results = []

    for approach in approaches:

        predicted = predictions[approach]

        if np.any(predicted < 0):
            raise ValueError("Incomplete out-of-fold predictions.")

        report = crossValidation.calculateReport(
            actual,
            predicted,
            categories
        )

        metrics = crossValidation.extractMetrics(report)

        matrix = confusion_matrix(
            actual,
            predicted,
            labels=list(range(len(categories)))
        )

        results.append({
            "Approach": approach,
            "EvaluatedRecords": len(actual),
            **metrics
        })

        pd.DataFrame(report).transpose().loc[
            categories
        ].to_csv(
            outputFolder / f"{approach}PooledCategoryReport.csv",
            index_label="Category"
        )

        pd.DataFrame(
            matrix,
            index=categories,
            columns=categories
        ).to_csv(
            outputFolder / f"{approach}PooledConfusionMatrix.csv",
            index_label="Actual Category"
        )

    return pd.DataFrame(results)


def main():
    """Execute and compare all six optimisation experiments."""

    print("=" * 60)
    print("STUDENT COMPLAINT AI - LAYER FREEZING")
    print("=" * 60)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable.")

    if outputFolder.exists() or workingFolder.exists():
        raise FileExistsError(
            "An existing layer freezing experiment was found. "
            "Preserve the previous results before repeating."
        )

    configuration = baseline.loadConfiguration()

    plan = crossValidation.loadJson(
        resultsFolder / "crossValidation"
        / "CrossValidationConfiguration.json"
    )

    original = crossValidation.loadJson(
        resultsFolder / "baseline"
        / "distilbert" / "TrainingSummary.json"
    )

    # Verify the original experimental environment and data.
    crossValidation.verifyConfiguration(
        configuration,
        plan,
        original
    )

    development = planner.loadDevelopmentPool(
        configuration
    )

    labelMapping = configuration["LabelMapping"]

    categories = sorted(
        labelMapping,
        key=labelMapping.get
    )

    folds = crossValidation.prepareFolds(
        development,
        plan,
        categories
    )

    outputFolder.mkdir(parents=True)
    workingFolder.mkdir(parents=True)

    predictions = {
        approach: np.full(
            len(development),
            -1,
            dtype=int
        )
        for approach in approaches
    }

    foldRecords = []

    for foldNumber, trainIndices, validationIndices in folds:

        train = development.iloc[
            trainIndices
        ].reset_index(drop=True)

        validation = development.iloc[
            validationIndices
        ].reset_index(drop=True)

        # Alternate run order to reduce systematic timing bias.
        order = (
            approaches
            if foldNumber % 2 == 1
            else list(reversed(approaches))
        )

        for approach in order:

            record, predicted = runExperiment(
                foldNumber,
                approach,
                train,
                validation,
                labelMapping,
                categories,
                original
            )

            foldRecords.append(record)

            predictions[approach][validationIndices] = (
                predicted
            )

            pd.DataFrame(foldRecords).to_csv(
                outputFolder / "FoldResults.csv",
                index=False
            )

            gc.collect()
            torch.cuda.empty_cache()

    foldResults = pd.DataFrame(foldRecords)

    metrics = [
        "Accuracy",
        "MacroPrecision",
        "MacroRecall",
        "MacroF1",
        "AdministrativeRecall",
        "TrainingSeconds",
        "PeakGPUMemoryGiB"
    ]

    comparisons = []

    for approach in approaches:

        selected = foldResults.loc[
            foldResults["Approach"] == approach
        ]

        if len(selected) != 3:
            raise ValueError("Incomplete experiment results.")

        comparison = {
            "Approach": approach,
            "CompletedFolds": len(selected),
            "TotalParameters": int(
                selected["TotalParameters"].iloc[0]
            ),
            "TrainableParameters": int(
                selected["TrainableParameters"].iloc[0]
            ),
            "TrainableReductionPercent": float(
                selected["TrainableReductionPercent"].iloc[0]
            )
        }

        for metric in metrics:

            comparison[f"Mean{metric}"] = float(
                selected[metric].mean()
            )

            comparison[f"Std{metric}"] = float(
                selected[metric].std(ddof=1)
            )

        comparisons.append(comparison)

    comparisonTable = pd.DataFrame(comparisons)

    comparisonTable.to_csv(
        outputFolder / "LayerFreezingComparison.csv",
        index=False
    )

    pooledTable = exportPooledResults(
        development,
        predictions,
        labelMapping,
        categories
    )

    pooledTable.to_csv(
        outputFolder / "PooledResults.csv",
        index=False
    )

    summary = {
        "Experiment": "LayerFreezing",
        "Model": "DistilBERT",
        "PretrainedModel": original["PretrainedModel"],
        "PretrainedRevision": original["PretrainedRevision"],
        "RandomSeed": randomSeed,
        "NumberOfFolds": len(folds),
        "CompletedExperiments": len(foldResults),
        "DevelopmentRecords": len(development),
        "FrozenEmbeddings": True,
        "FrozenTransformerLayers": 3,
        "Epochs": original["Epochs"],
        "BatchSize": original["BatchSize"],
        "MaximumTokenLength": original["MaximumTokenLength"],
        "LearningRate": original["LearningRate"],
        "CheckpointSelection": "Fixed final epoch",
        "SourceChecksums": plan["SourceChecksums"],
        "IndependentTestUsed": False,
        "Environment": {
            "PythonVersion": original["PythonVersion"],
            "PyTorchVersion": original["PyTorchVersion"],
            "TransformersVersion": original["TransformersVersion"],
            "GPU": torch.cuda.get_device_name(0)
        },
        "FoldResults": foldRecords,
        "MeanResults": comparisons,
        "PooledResults": pooledTable.to_dict(
            orient="records"
        )
    }

    crossValidation.saveJson(
        outputFolder / "LayerFreezingSummary.json",
        summary
    )

    print("\nINDIVIDUAL FOLD RESULTS")

    print(
        foldResults[
            [
                "Fold",
                "Approach",
                "Accuracy",
                "MacroF1",
                "TrainableParameters",
                "TrainingSeconds",
                "PeakGPUMemoryGiB"
            ]
        ].round(4).to_string(index=False)
    )

    print("\nLAYER FREEZING COMPARISON")
    print(comparisonTable.round(4).to_string(index=False))

    print("\nPOOLED OUT-OF-FOLD RESULTS")
    print(pooledTable.round(4).to_string(index=False))

    print("\nAll six experiments completed successfully.")
    print("Frozen parameter integrity verified.")
    print("Independent test dataset was not accessed.")
    print("Existing trained models remain unchanged.")

    print("\nResults directory:")
    print(outputFolder)


# Run the optimisation experiment as a Python module.
if __name__ == "__main__":
    main()
