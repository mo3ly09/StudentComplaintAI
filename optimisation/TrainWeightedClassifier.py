"""
StudentComplaintAI - Class-Weighted Transformer Training

Author: Mohammed Aly
Module: 6500CSQR - Final Year Project
Supervisor: Dr. Hafeez Ur Rehman

This experiment investigates whether balanced class weights
improve classification performance on underrepresented
university complaint categories.

The original pretrained model, experimental dataset splits
and baseline training configuration are preserved.

Existing baseline models are not modified. The independent
testing dataset is not used for training or model selection.
"""

from pathlib import Path
import argparse
import json
import platform

# Reuse the established baseline training utilities.
from training import TrainClassifier as baseline

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as functional

import transformers
import accelerate

from sklearn.utils.class_weight import compute_class_weight

from sklearn.metrics import (
    classification_report,
    confusion_matrix
)

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
    set_seed
)


# Locate project files independently of the working directory.
projectRoot = Path(__file__).resolve().parents[1]

resultsFolder = projectRoot / "results"
modelsFolder = projectRoot / "models"

experimentName = "classWeighted"


class WeightedTrainer(Trainer):
    """Apply class-weighted loss during model training."""

    def __init__(self, *args, classWeights, **kwargs):

        super().__init__(*args, **kwargs)

        self.classWeights = torch.tensor(
            classWeights,
            dtype=torch.float32
        )

        # The custom loss uses the mean loss of each batch.
        # Gradient accumulation remains fixed at one step.
        self.model_accepts_loss_kwargs = False

    def compute_loss(
        self,
        model,
        inputs,
        return_outputs=False,
        num_items_in_batch=None
    ):
        """Use weighted training loss and ordinary validation loss."""

        # Keep validation loss comparable with the original
        # baseline experiments.
        if not model.training:

            return super().compute_loss(
                model,
                inputs,
                return_outputs=return_outputs,
                num_items_in_batch=num_items_in_batch
            )

        # Copy the input dictionary before separating labels.
        modelInputs = dict(inputs)

        labels = modelInputs.pop("labels").long()

        outputs = model(**modelInputs)

        logits = outputs.logits.float()

        # Class weights must reside on the same device
        # as the model predictions.
        weights = self.classWeights.to(logits.device)

        loss = functional.cross_entropy(
            logits,
            labels,
            weight=weights,
            reduction="mean"
        )

        if return_outputs:

            return loss, outputs

        return loss


def loadBaselineSummary(modelKey):
    """Retrieve the original baseline experiment configuration."""

    summaryPath = (
        resultsFolder / "baseline"
        / modelKey / "TrainingSummary.json"
    )

    return json.loads(
        summaryPath.read_text(encoding="utf-8")
    )


def verifyBaseline(summary, configuration, modelKey):
    """Prevent accidental changes to experimental conditions."""

    expectedSettings = {
        "Model": modelKey,
        "PretrainedModel": baseline.availableModels[modelKey],
        "RandomSeed": baseline.randomSeed,
        "Epochs": baseline.epochs,
        "BatchSize": baseline.batchSize,
        "MaximumTokenLength": baseline.maximumLength,
        "LearningRate": baseline.learningRate,
        "WeightDecay": baseline.weightDecay,
        "Precision": "FP16 mixed precision",
        "IndependentTestUsed": False
    }

    for setting, expectedValue in expectedSettings.items():

        if summary.get(setting) != expectedValue:

            raise ValueError(
                f"Baseline configuration mismatch: {setting}"
            )

    if summary["DatasetChecksums"] != configuration["Checksums"]:

        raise ValueError(
            "The experimental dataset checksums have changed."
        )

    if summary["GPU"] != torch.cuda.get_device_name(0):

        raise ValueError(
            "The current GPU differs from the baseline GPU."
        )

    if summary["PyTorchVersion"] != str(torch.__version__):

        raise ValueError(
            "The PyTorch version differs from the baseline."
        )

    if summary["TransformersVersion"] != transformers.__version__:

        raise ValueError(
            "The Transformers version differs from the baseline."
        )


def calculateClassWeights(train, labelMapping):
    """Calculate balanced weights using training labels only."""

    categories = sorted(
        labelMapping,
        key=labelMapping.get
    )

    if not train["Category"].isin(labelMapping).all():

        raise ValueError(
            "Unexpected complaint category in training data."
        )

    labels = (
        train["Category"]
        .map(labelMapping)
        .astype(int)
        .to_numpy()
    )

    classNumbers = np.arange(len(categories))

    counts = np.bincount(
        labels,
        minlength=len(categories)
    )

    if np.any(counts == 0):

        raise ValueError(
            "Every category must have training examples."
        )

    # Balanced weights increase the loss contribution of
    # underrepresented categories.
    weights = compute_class_weight(
        class_weight="balanced",
        classes=classNumbers,
        y=labels
    )

    weightTable = pd.DataFrame({
        "Category": categories,
        "Label": classNumbers,
        "TrainingRecords": counts,
        "ClassWeight": weights
    })

    return weights, weightTable


def createTrainingArguments(experimentFolder):
    """Preserve the original baseline training configuration."""

    return TrainingArguments(
        output_dir=str(
            experimentFolder / "checkpoints"
        ),
        num_train_epochs=baseline.epochs,
        per_device_train_batch_size=baseline.batchSize,
        per_device_eval_batch_size=baseline.batchSize,
        gradient_accumulation_steps=1,
        learning_rate=baseline.learningRate,
        weight_decay=baseline.weightDecay,
        optim="adamw_torch",
        lr_scheduler_type="linear",
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        save_total_limit=1,
        save_safetensors=True,
        fp16=True,
        seed=baseline.randomSeed,
        data_seed=baseline.randomSeed,
        dataloader_num_workers=0,
        report_to="none",
        push_to_hub=False
    )


def main():
    """Run the class-weighted transformer experiment."""

    parser = argparse.ArgumentParser(
        description="Train a class-weighted complaint classifier."
    )

    parser.add_argument(
        "--model",
        required=True,
        choices=baseline.availableModels.keys()
    )

    arguments = parser.parse_args()

    modelKey = arguments.model

    print("=" * 60)
    print("STUDENT COMPLAINT AI - CLASS-WEIGHTED TRAINING")
    print("=" * 60)

    if not torch.cuda.is_available():

        raise RuntimeError(
            "CUDA is unavailable."
        )

    configuration = baseline.loadConfiguration()

    originalSummary = loadBaselineSummary(modelKey)

    verifyBaseline(
        originalSummary,
        configuration,
        modelKey
    )

    labelMapping = configuration["LabelMapping"]

    reverseMapping = {
        number: category
        for category, number in labelMapping.items()
    }

    categories = sorted(
        labelMapping,
        key=labelMapping.get
    )

    # Verify dataset integrity before starting training.
    train = baseline.loadDataset(
        "train.csv",
        configuration["Checksums"]["Training"],
        configuration["TrainingRecords"]
    )

    validation = baseline.loadDataset(
        "validation.csv",
        configuration["Checksums"]["Validation"],
        configuration["ValidationRecords"]
    )

    classWeights, weightTable = calculateClassWeights(
        train,
        labelMapping
    )

    experimentFolder = (
        modelsFolder / modelKey / "classWeightedSeed42"
    )

    outputFolder = (
        resultsFolder / "optimisation"
        / experimentName / modelKey
    )

    # Do not overwrite an existing experimental run.
    if experimentFolder.exists() or outputFolder.exists():

        raise FileExistsError(
            "This experiment already exists. "
            "Preserve the existing results before repeating it."
        )

    print("\nTRAINING CATEGORY WEIGHTS")
    print("-" * 60)

    print(
        weightTable.round(4).to_string(index=False)
    )

    # Initialise the original pretrained architecture using
    # the same revision and random seed as the baseline.
    set_seed(baseline.randomSeed)

    modelIdentifier = originalSummary["PretrainedModel"]

    modelRevision = originalSummary["PretrainedRevision"]

    tokenizer = AutoTokenizer.from_pretrained(
        modelIdentifier,
        revision=modelRevision,
        trust_remote_code=False
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        modelIdentifier,
        revision=modelRevision,
        num_labels=len(labelMapping),
        id2label=reverseMapping,
        label2id=labelMapping,
        trust_remote_code=False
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

    totalParameters, trainableParameters = (
        baseline.countParameters(model)
    )

    if totalParameters != originalSummary["TotalParameters"]:

        raise ValueError(
            "The model parameter count differs from the baseline."
        )

    experimentFolder.mkdir(parents=True)
    outputFolder.mkdir(parents=True)

    weightTable.to_csv(
        outputFolder / "ClassWeights.csv",
        index=False
    )

    trainer = WeightedTrainer(
        model=model,
        args=createTrainingArguments(experimentFolder),
        train_dataset=trainDataset,
        eval_dataset=validationDataset,
        processing_class=tokenizer,
        compute_metrics=baseline.calculateMetrics,
        classWeights=classWeights
    )

    # Record peak allocated GPU memory during fine-tuning.
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    print("\nStarting class-weighted fine-tuning...\n")

    trainingResult = trainer.train()

    peakMemory = (
        torch.cuda.max_memory_allocated() / (1024 ** 3)
    )

    # Trainer restores the checkpoint with the best macro F1.
    validationOutput = trainer.predict(
        validationDataset,
        metric_key_prefix="validation"
    )

    predictedLabels = np.argmax(
        validationOutput.predictions,
        axis=-1
    )

    actualLabels = validationOutput.label_ids

    labelNumbers = list(range(len(categories)))

    report = classification_report(
        actualLabels,
        predictedLabels,
        labels=labelNumbers,
        target_names=categories,
        output_dict=True,
        zero_division=0
    )

    matrix = confusion_matrix(
        actualLabels,
        predictedLabels,
        labels=labelNumbers
    )

    categoryReport = (
        pd.DataFrame(report)
        .transpose()
        .loc[categories]
    )

    categoryReport.to_csv(
        outputFolder / "CategoryReport.csv",
        index_label="Category"
    )

    pd.DataFrame(
        matrix,
        index=categories,
        columns=categories
    ).to_csv(
        outputFolder / "ConfusionMatrix.csv",
        index_label="Actual Category"
    )

    # Save customised weights separately from baseline weights.
    finalModelPath = experimentFolder / "final"

    trainer.save_model(str(finalModelPath))

    tokenizer.save_pretrained(str(finalModelPath))

    weightBytes = sum(
        file.stat().st_size
        for file in finalModelPath.glob("*.safetensors")
    )

    if weightBytes == 0:

        raise RuntimeError(
            "The saved model weights could not be verified."
        )

    # Retrieve the best checkpoint without exporting local paths.
    bestCheckpoint = trainer.state.best_model_checkpoint

    bestCheckpointName = (
        Path(bestCheckpoint).name
        if bestCheckpoint else None
    )

    accuracy = float(report["accuracy"])

    macroPrecision = float(
        report["macro avg"]["precision"]
    )

    macroRecall = float(
        report["macro avg"]["recall"]
    )

    macroF1 = float(
        report["macro avg"]["f1-score"]
    )

    administrativeRecall = float(
        report["Administrative"]["recall"]
    )

    administrativeF1 = float(
        report["Administrative"]["f1-score"]
    )

    summary = {
        "Experiment": experimentName,
        "Model": modelKey,
        "PretrainedModel": modelIdentifier,
        "PretrainedRevision": modelRevision,
        "RandomSeed": baseline.randomSeed,
        "TrainingRecords": len(trainDataset),
        "ValidationRecords": len(validationDataset),
        "Epochs": baseline.epochs,
        "BatchSize": baseline.batchSize,
        "MaximumTokenLength": baseline.maximumLength,
        "LearningRate": baseline.learningRate,
        "WeightDecay": baseline.weightDecay,
        "Precision": "FP16 mixed precision",
        "TrainingLossFunction": "Balanced weighted cross-entropy",
        "ValidationLossFunction": "Standard cross-entropy",
        "ClassWeights": {
            category: float(classWeights[index])
            for index, category in enumerate(categories)
        },
        "TotalParameters": totalParameters,
        "TrainableParameters": trainableParameters,
        "ModelWeightSizeMB": weightBytes / 1_000_000,
        "PeakAllocatedGPUMemoryGiB": peakMemory,
        "TrainingRuntimeSeconds": float(
            trainingResult.metrics["train_runtime"]
        ),
        "BestCheckpoint": bestCheckpointName,
        "BestValidationF1": float(
            trainer.state.best_metric
        ),
        "ValidationAccuracy": accuracy,
        "ValidationMacroPrecision": macroPrecision,
        "ValidationMacroRecall": macroRecall,
        "ValidationMacroF1": macroF1,
        "ValidationLoss": float(
            validationOutput.metrics["validation_loss"]
        ),
        "AdministrativeRecall": administrativeRecall,
        "AdministrativeF1": administrativeF1,
        "AdministrativeCorrectPredictions": int(
            matrix[
                labelMapping["Administrative"],
                labelMapping["Administrative"]
            ]
        ),
        "AccuracyChangePercentagePoints": (
            accuracy - originalSummary["ValidationAccuracy"]
        ) * 100,
        "MacroF1ChangePercentagePoints": (
            macroF1 - originalSummary["ValidationMacroF1"]
        ) * 100,
        "TruncatedTrainingRecords": truncatedTrain,
        "TruncatedValidationRecords": truncatedValidation,
        "PythonVersion": platform.python_version(),
        "PyTorchVersion": str(torch.__version__),
        "TransformersVersion": transformers.__version__,
        "AccelerateVersion": accelerate.__version__,
        "GPU": torch.cuda.get_device_name(0),
        "DatasetChecksums": configuration["Checksums"],
        "IndependentTestUsed": False
    }

    baseline.saveJson(
        outputFolder / "TrainingSummary.json",
        summary
    )

    baseline.saveJson(
        outputFolder / "TrainingHistory.json",
        trainer.state.log_history
    )

    print("\n" + "=" * 60)
    print("CLASS-WEIGHTED VALIDATION RESULTS")
    print("=" * 60)

    print(f"Accuracy: {accuracy * 100:.2f}%")

    print(f"Macro precision: {macroPrecision * 100:.2f}%")

    print(f"Macro recall: {macroRecall * 100:.2f}%")

    print(f"Macro F1: {macroF1 * 100:.2f}%")

    print(
        f"Administrative recall: "
        f"{administrativeRecall * 100:.2f}%"
    )

    print(
        f"Administrative F1: "
        f"{administrativeF1 * 100:.2f}%"
    )

    print(
        f"Macro F1 change: "
        f"{summary['MacroF1ChangePercentagePoints']:+.2f} "
        f"percentage points"
    )

    print("\nPER-CATEGORY CLASSIFICATION RESULTS")

    print(
        categoryReport.round(4).to_string()
    )

    print("\nIndependent test dataset was not used.")

    print("Baseline model files remain unchanged.")

    print("Class-weighted experiment completed successfully.")

    print("\nResults directory:")

    print(outputFolder)


# Execute the experiment only when called directly.
if __name__ == "__main__":

    try:

        main()

    except Exception as error:

        print(f"\nOptimisation Error: {error}")

        raise
