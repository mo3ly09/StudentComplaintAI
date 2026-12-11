"""
StudentComplaintAI - Group-Aware Cross-Validation

Author: Mohammed Aly
Module: 6500CSQR - Final Year Project
Supervisor: Dr. Hafeez Ur Rehman

Compares standard and class-weighted DistilBERT across
three verified group-aware cross-validation folds.

Each experiment begins from the same pretrained model
and uses a fixed five-epoch training schedule.

Held-out folds are evaluated only after training.
The independent test dataset remains reserved.
"""

from pathlib import Path

import gc
import json
import platform

import numpy as np
import pandas as pd
import sklearn
import torch
import transformers
import accelerate

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.utils.class_weight import compute_class_weight

from sklearn.metrics import (
    classification_report,
    confusion_matrix
)

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    set_seed
)

# Reuse the existing, verified project utilities.
from training import TrainClassifier as baseline

from evaluation import PlanCrossValidation as planner

from optimisation.TrainWeightedClassifier import (
    WeightedTrainer
)


# Establish consistent project and experiment locations.
projectRoot = Path(__file__).resolve().parents[1]

resultsFolder = projectRoot / "results"

planningFolder = resultsFolder / "crossValidation"

outputFolder = planningFolder / "distilbertSeed42"

workingFolder = (
    projectRoot / "models"
    / "crossValidation"
    / "distilbertSeed42"
)

modelKey = "distilbert"

randomSeed = 42
numberOfFolds = 3

approaches = ["Standard", "Weighted"]


def loadJson(filePath):
    """Read an existing experimental configuration."""

    return json.loads(
        filePath.read_text(encoding="utf-8")
    )


def saveJson(filePath, content):
    """Store structured research evidence."""

    filePath.write_text(
        json.dumps(content, indent=4),
        encoding="utf-8"
    )


def verifyConfiguration(configuration, plan, original):
    """Confirm that the recorded experiment settings agree."""

    expectedChecksums = {
        "Training": configuration["Checksums"]["Training"],
        "Validation": configuration["Checksums"]["Validation"]
    }

    if plan["SourceChecksums"] != expectedChecksums:
        raise ValueError("Cross-validation dataset mismatch.")

    if plan["LabelMapping"] != configuration["LabelMapping"]:
        raise ValueError("Category mapping mismatch.")

    if plan["ScikitLearnVersion"] != sklearn.__version__:
        raise ValueError("Scikit-learn version has changed.")

    if plan["NumberOfFolds"] != numberOfFolds:
        raise ValueError("Unexpected number of folds.")

    if plan["RandomSeed"] != randomSeed:
        raise ValueError("Cross-validation seed mismatch.")

    if original["DatasetChecksums"] != configuration["Checksums"]:
        raise ValueError("Original dataset checksums differ.")

    if original["TransformersVersion"] != transformers.__version__:
        raise ValueError("Transformers version has changed.")

    if original["PyTorchVersion"] != str(torch.__version__):
        raise ValueError("PyTorch version has changed.")

    if original["AccelerateVersion"] != accelerate.__version__:
        raise ValueError("Accelerate version has changed.")

    if original["GPU"] != torch.cuda.get_device_name(0):
        raise ValueError("GPU differs from the original experiment.")


def prepareFolds(development, plan, categories):
    """Reconstruct and verify the previously planned folds."""

    splitter = StratifiedGroupKFold(
        n_splits=numberOfFolds,
        shuffle=True,
        random_state=randomSeed
    )

    folds = []

    coverage = np.zeros(
        len(development),
        dtype=int
    )

    for foldNumber, indices in enumerate(
        splitter.split(
            development,
            development["Category"],
            groups=development["Complaint_Group_ID"]
        ),
        start=1
    ):

        trainIndices, validationIndices = indices

        summary, categoryRecords = planner.inspectFold(
            foldNumber,
            development,
            trainIndices,
            validationIndices,
            categories
        )

        # Confirm that the reconstructed fold matches
        # the previously approved experimental plan.
        expected = plan["FoldSummaries"][foldNumber - 1]

        if summary != expected:
            raise ValueError(
                f"Fold {foldNumber} differs from the plan."
            )

        coverage[validationIndices] += 1

        folds.append((
            foldNumber,
            trainIndices,
            validationIndices
        ))

    if not np.all(coverage == 1):
        raise ValueError("Invalid validation coverage.")

    return folds


def buildTrainingArguments(original, runFolder):
    """Use fixed training settings without checkpoint selection."""

    return TrainingArguments(
        output_dir=str(runFolder),
        num_train_epochs=original["Epochs"],
        per_device_train_batch_size=original["BatchSize"],
        per_device_eval_batch_size=original["BatchSize"],
        gradient_accumulation_steps=1,
        learning_rate=original["LearningRate"],
        weight_decay=original["WeightDecay"],
        optim="adamw_torch",
        lr_scheduler_type="linear",
        eval_strategy="no",
        save_strategy="no",
        logging_strategy="epoch",
        load_best_model_at_end=False,
        fp16=True,
        seed=randomSeed,
        data_seed=randomSeed,
        dataloader_num_workers=0,
        report_to="none",
        push_to_hub=False
    )


def calculateReport(actual, predicted, categories):
    """Calculate overall and category-level performance."""

    return classification_report(
        actual,
        predicted,
        labels=list(range(len(categories))),
        target_names=categories,
        output_dict=True,
        zero_division=0
    )


def extractMetrics(report):
    """Extract consistent metrics from a classification report."""

    return {
        "Accuracy": float(report["accuracy"]),
        "MacroPrecision": float(
            report["macro avg"]["precision"]
        ),
        "MacroRecall": float(
            report["macro avg"]["recall"]
        ),
        "MacroF1": float(
            report["macro avg"]["f1-score"]
        ),
        "AdministrativeRecall": float(
            report["Administrative"]["recall"]
        ),
        "AdministrativeF1": float(
            report["Administrative"]["f1-score"]
        )
    }


def runExperiment(
    foldNumber,
    approach,
    train,
    validation,
    labelMapping,
    categories,
    original
):
    """Train and evaluate one independent fold experiment."""

    print("\n" + "=" * 60)
    print(f"FOLD {foldNumber} - {approach.upper()}")
    print("=" * 60)

    # Reset the seed before every model initialisation.
    set_seed(randomSeed)

    modelIdentifier = original["PretrainedModel"]
    modelRevision = original["PretrainedRevision"]

    tokenizer = AutoTokenizer.from_pretrained(
        modelIdentifier,
        revision=modelRevision,
        trust_remote_code=False
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        modelIdentifier,
        revision=modelRevision,
        num_labels=len(categories),
        label2id=labelMapping,
        id2label={
            number: category
            for category, number in labelMapping.items()
        },
        trust_remote_code=False
    )

    totalParameters, trainableParameters = (
        baseline.countParameters(model)
    )

    if totalParameters != original["TotalParameters"]:
        raise ValueError("Unexpected model parameter count.")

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

    trainingLabels = (
        train["Category"]
        .map(labelMapping)
        .astype(int)
        .to_numpy()
    )

    labelNumbers = np.arange(len(categories))

    # Both approaches use the same custom loss implementation.
    # Unit weights reproduce ordinary mean cross-entropy.
    # Balanced weights adjust minority-category contributions.
    if approach == "Standard":

        weights = np.ones(
            len(categories),
            dtype=np.float32
        )

    else:

        weights = compute_class_weight(
            class_weight="balanced",
            classes=labelNumbers,
            y=trainingLabels
        )

    classWeights = {
        category: float(weights[index])
        for index, category in enumerate(categories)
    }

    print("Training records:", len(train))
    print("Validation records:", len(validation))
    print("Class weights:", classWeights)

    runName = f"Fold{foldNumber}{approach}"

    trainer = WeightedTrainer(
        model=model,
        args=buildTrainingArguments(
            original,
            workingFolder / runName
        ),
        train_dataset=trainDataset,
        processing_class=tokenizer,
        classWeights=weights
    )

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    # Train without evaluating the held-out fold.
    trainingResult = trainer.train()

    peakMemory = (
        torch.cuda.max_memory_allocated()
        / (1024 ** 3)
    )

    # Evaluate the final model once training is complete.
    predictionOutput = trainer.predict(
        validationDataset
    )

    predicted = np.argmax(
        predictionOutput.predictions,
        axis=-1
    )

    actual = np.asarray(
        predictionOutput.label_ids
    )

    expectedLabels = (
        validation["Category"]
        .map(labelMapping)
        .astype(int)
        .to_numpy()
    )

    if not np.array_equal(actual, expectedLabels):
        raise ValueError("Validation prediction order mismatch.")

    report = calculateReport(
        actual,
        predicted,
        categories
    )

    metrics = extractMetrics(report)

    administrativeLabel = labelMapping["Administrative"]

    record = {
        "Fold": foldNumber,
        "Approach": approach,
        "TrainingRecords": len(train),
        "ValidationRecords": len(validation),
        "TrainingGroups": int(
            train["Complaint_Group_ID"].nunique()
        ),
        "ValidationGroups": int(
            validation["Complaint_Group_ID"].nunique()
        ),
        **metrics,
        "AdministrativeCorrect": int(
            np.sum(
                (actual == administrativeLabel)
                & (predicted == administrativeLabel)
            )
        ),
        "AdministrativeSupport": int(
            np.sum(actual == administrativeLabel)
        ),
        "TotalParameters": totalParameters,
        "TrainableParameters": trainableParameters,
        "TrainingSeconds": float(
            trainingResult.metrics["train_runtime"]
        ),
        "PeakGPUMemoryGiB": peakMemory,
        "TruncatedTrainingRecords": truncatedTrain,
        "TruncatedValidationRecords": truncatedValidation
    }

    # Export only aggregate research evidence.
    # Complaint descriptions and individual IDs are excluded.
    saveJson(
        outputFolder / f"{runName}Summary.json",
        {
            **record,
            "ClassWeights": classWeights,
            "TrainingHistory": trainer.state.log_history,
            "IndependentTestUsed": False
        }
    )

    categoryReport = (
        pd.DataFrame(report)
        .transpose()
        .loc[categories]
    )

    categoryReport.to_csv(
        outputFolder / f"{runName}CategoryReport.csv",
        index_label="Category"
    )

    print(
        f"Accuracy: {metrics['Accuracy'] * 100:.2f}%"
    )

    print(
        f"Macro F1: {metrics['MacroF1'] * 100:.2f}%"
    )

    print(
        "Administrative recall: "
        f"{metrics['AdministrativeRecall'] * 100:.2f}%"
    )

    # Release GPU resources before the next experiment.
    del trainer, model, tokenizer
    del trainDataset, validationDataset, predictionOutput

    gc.collect()
    torch.cuda.empty_cache()

    return record, predicted


def exportPooledResults(
    development,
    predictions,
    labelMapping,
    categories
):
    """Evaluate the combined out-of-fold predictions."""

    actual = (
        development["Category"]
        .map(labelMapping)
        .astype(int)
        .to_numpy()
    )

    pooledRecords = []

    for approach in approaches:

        predicted = predictions[approach]

        if np.any(predicted < 0):
            raise ValueError(
                f"Incomplete predictions for {approach}."
            )

        report = calculateReport(
            actual,
            predicted,
            categories
        )

        matrix = confusion_matrix(
            actual,
            predicted,
            labels=list(range(len(categories)))
        )

        administrativeLabel = (
            labelMapping["Administrative"]
        )

        pooledRecords.append({
            "Approach": approach,
            "EvaluatedRecords": len(actual),
            **extractMetrics(report),
            "AdministrativeCorrect": int(
                matrix[
                    administrativeLabel,
                    administrativeLabel
                ]
            ),
            "AdministrativeSupport": int(
                np.sum(actual == administrativeLabel)
            )
        })

        categoryReport = (
            pd.DataFrame(report)
            .transpose()
            .loc[categories]
        )

        categoryReport.to_csv(
            outputFolder
            / f"{approach}PooledCategoryReport.csv",
            index_label="Category"
        )

        pd.DataFrame(
            matrix,
            index=categories,
            columns=categories
        ).to_csv(
            outputFolder
            / f"{approach}PooledConfusionMatrix.csv",
            index_label="Actual Category"
        )

    return pd.DataFrame(pooledRecords)


def main():
    """Execute all six controlled experiments."""

    print("=" * 60)
    print("STUDENT COMPLAINT AI - CROSS-VALIDATION")
    print("=" * 60)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable.")

    if outputFolder.exists() or workingFolder.exists():
        raise FileExistsError(
            "Cross-validation experiment already exists. "
            "Preserve the existing results before repeating."
        )

    configuration = baseline.loadConfiguration()

    plan = loadJson(
        planningFolder
        / "CrossValidationConfiguration.json"
    )

    original = loadJson(
        resultsFolder / "baseline"
        / modelKey / "TrainingSummary.json"
    )

    verifyConfiguration(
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

    if len(development) != plan["DevelopmentRecords"]:
        raise ValueError("Development record count mismatch.")

    if development["Complaint_Group_ID"].nunique() != (
        plan["DevelopmentGroups"]
    ):
        raise ValueError("Development group count mismatch.")

    folds = prepareFolds(
        development,
        plan,
        categories
    )

    outputFolder.mkdir(parents=True)
    workingFolder.mkdir(parents=True)

    # Predictions are kept in memory, indexed by their
    # original position in the development dataset.
    predictions = {
        approach: np.full(
            len(development),
            -1,
            dtype=int
        )
        for approach in approaches
    }

    foldRecords = []

    # Both approaches are evaluated using identical folds.
    for foldNumber, trainIndices, validationIndices in folds:

        train = (
            development.iloc[trainIndices]
            .reset_index(drop=True)
        )

        validation = (
            development.iloc[validationIndices]
            .reset_index(drop=True)
        )

        for approach in approaches:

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

            # Preserve completed fold metrics after each run.
            pd.DataFrame(foldRecords).to_csv(
                outputFolder / "FoldResults.csv",
                index=False
            )

    foldResults = pd.DataFrame(foldRecords)

    metrics = [
        "Accuracy",
        "MacroPrecision",
        "MacroRecall",
        "MacroF1",
        "AdministrativeRecall",
        "AdministrativeF1"
    ]

    # Report the mean and sample standard deviation
    # across the three experimental folds.
    comparisonRecords = []

    for approach in approaches:

        selected = foldResults.loc[
            foldResults["Approach"] == approach
        ]

        comparison = {
            "Approach": approach,
            "CompletedFolds": len(selected)
        }

        for metric in metrics:

            comparison[f"Mean{metric}"] = float(
                selected[metric].mean()
            )

            comparison[f"Std{metric}"] = float(
                selected[metric].std(ddof=1)
            )

        comparisonRecords.append(comparison)

    comparisonTable = pd.DataFrame(
        comparisonRecords
    )

    comparisonTable.to_csv(
        outputFolder / "CrossValidationComparison.csv",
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

    # Record the full experimental environment and protocol.
    summary = {
        "Model": modelKey,
        "PretrainedModel": original["PretrainedModel"],
        "PretrainedRevision": original["PretrainedRevision"],
        "RandomSeed": randomSeed,
        "NumberOfFolds": numberOfFolds,
        "CompletedExperiments": len(foldResults),
        "DevelopmentRecords": len(development),
        "Epochs": original["Epochs"],
        "BatchSize": original["BatchSize"],
        "LearningRate": original["LearningRate"],
        "WeightDecay": original["WeightDecay"],
        "MaximumTokenLength": original["MaximumTokenLength"],
        "CheckpointSelection": "Fixed final epoch",
        "ValidationDuringTraining": False,
        "PythonVersion": platform.python_version(),
        "PyTorchVersion": str(torch.__version__),
        "TransformersVersion": transformers.__version__,
        "AccelerateVersion": accelerate.__version__,
        "ScikitLearnVersion": sklearn.__version__,
        "GPU": torch.cuda.get_device_name(0),
        "SourceChecksums": plan["SourceChecksums"],
        "IndependentTestUsed": False,
        "FoldResults": foldRecords,
        "MeanResults": comparisonRecords,
        "PooledResults": pooledTable.to_dict(
            orient="records"
        )
    }

    saveJson(
        outputFolder / "CrossValidationSummary.json",
        summary
    )

    displayColumns = [
        "Fold",
        "Approach",
        "Accuracy",
        "MacroF1",
        "AdministrativeRecall"
    ]

    print("\nINDIVIDUAL FOLD RESULTS")

    print(
        foldResults[displayColumns]
        .round(4)
        .to_string(index=False)
    )

    print("\nMEAN CROSS-VALIDATION PERFORMANCE")

    print(
        comparisonTable.round(4)
        .to_string(index=False)
    )

    print("\nPOOLED OUT-OF-FOLD PERFORMANCE")

    print(
        pooledTable.round(4)
        .to_string(index=False)
    )

    print("\nAll six experiments completed successfully.")

    print("Independent test dataset was not accessed.")
    print("Existing baseline models remain unchanged.")
    print("No individual complaint descriptions exported.")

    print("\nResults directory:")
    print(outputFolder)


# Execute only when called directly as a Python module.
if __name__ == "__main__":

    try:
        main()

    except Exception as error:

        print(f"\nCross-validation Error: {error}")
        raise
