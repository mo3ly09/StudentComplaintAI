"""
StudentComplaintAI - Transformer Classification Training

Author: Mohammed Aly
Module: 6500CSQR - Final Year Project
Supervisor: Dr. Hafeez Ur Rehman

This script fine-tunes pretrained transformer models for
university student complaint classification.

A shared training pipeline ensures that BERT, DistilBERT
and ALBERT are evaluated under comparable conditions.

The independent testing dataset is deliberately excluded
from training and model selection.
"""

from pathlib import Path
import argparse
import hashlib
import json
import os
import platform

# Disable optional telemetry before importing model libraries.
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

import numpy as np
import pandas as pd
import torch
import transformers
import accelerate

from datasets import Dataset
from huggingface_hub import HfApi

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support
)

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
    set_seed
)


# Project directories and experimental dataset locations.
projectRoot = Path(__file__).resolve().parents[1]

dataFolder = projectRoot / "data" / "processed"
modelsFolder = projectRoot / "models"
resultsFolder = projectRoot / "results"

configurationPath = (
    resultsFolder / "SplitConfiguration.json"
)


# Pretrained architectures selected by the supervisor.
availableModels = {
    "bert": "google-bert/bert-base-uncased",
    "distilbert": "distilbert/distilbert-base-uncased",
    "albert": "albert/albert-base-v2"
}


# Initial settings are shared across all baseline experiments.
randomSeed = 42
maximumLength = 128
batchSize = 8
epochs = 5
learningRate = 0.00002
weightDecay = 0.01


def calculateChecksum(filePath):
    """Return a SHA-256 checksum for dataset verification."""

    return hashlib.sha256(
        filePath.read_bytes()
    ).hexdigest()


def loadConfiguration():
    """Load the approved experimental split configuration."""

    configuration = json.loads(
        configurationPath.read_text(encoding="utf-8")
    )

    expectedMapping = {
        "Academic": 0,
        "Administrative": 1,
        "Finance": 2,
        "Infrastructure": 3,
        "Technical": 4
    }

    if configuration["LabelMapping"] != expectedMapping:
        raise ValueError(
            "The experimental category mapping has changed."
        )

    return configuration


def loadDataset(filename, expectedChecksum, expectedCount):
    """Load a dataset after verifying its integrity."""

    filePath = dataFolder / filename

    if not filePath.is_file():
        raise FileNotFoundError(
            f"Required dataset not found: {filename}"
        )

    if calculateChecksum(filePath) != expectedChecksum:
        raise ValueError(
            f"Dataset checksum has changed: {filename}"
        )

    dataset = pd.read_csv(
        filePath,
        dtype=str,
        keep_default_na=False
    )

    requiredColumns = {
        "Complaint_Description",
        "Category"
    }

    if not requiredColumns.issubset(dataset.columns):
        raise ValueError(
            f"Missing required columns in {filename}"
        )

    if len(dataset) != expectedCount:
        raise ValueError(
            f"Unexpected number of records in {filename}"
        )

    if dataset["Complaint_Description"].str.strip().eq("").any():
        raise ValueError(
            f"Empty complaint descriptions in {filename}"
        )

    return dataset


def prepareDataset(dataset, tokenizer, labelMapping):
    """Convert complaint text and category labels into model inputs."""

    if not dataset["Category"].isin(labelMapping).all():
        raise ValueError(
            "The dataset contains unexpected category labels."
        )

    texts = dataset["Complaint_Description"].tolist()

    labels = (
        dataset["Category"]
        .map(labelMapping)
        .astype(int)
        .tolist()
    )

    # Measure token lengths before applying truncation.
    originalTokens = tokenizer(
        texts,
        truncation=False,
        verbose=False
    )

    truncatedCount = sum(
        len(tokens) > maximumLength
        for tokens in originalTokens["input_ids"]
    )

    # Fixed-length padding provides a consistent baseline
    # configuration across the three transformer architectures.
    tokenised = tokenizer(
        texts,
        truncation=True,
        padding="max_length",
        max_length=maximumLength
    )

    # Only tokenised complaint text and category labels are
    # supplied to the model. Group identifiers are not inputs.
    modelDataset = Dataset.from_dict({
        **dict(tokenised),
        "labels": labels
    })

    return modelDataset, int(truncatedCount)


def calculateMetrics(evaluation):
    """Calculate classification metrics during validation."""

    logits, actualLabels = evaluation

    predictedLabels = np.argmax(logits, axis=-1)

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            actualLabels,
            predictedLabels,
            labels=list(range(5)),
            average="macro",
            zero_division=0
        )
    )

    return {
        "accuracy": float(
            accuracy_score(actualLabels, predictedLabels)
        ),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1)
    }


def countParameters(model):
    """Measure total and trainable model parameters."""

    total = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    trainable = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    return total, trainable


def saveJson(filePath, content):
    """Save structured aggregate experimental results."""

    filePath.write_text(
        json.dumps(content, indent=4),
        encoding="utf-8"
    )


def main():
    """Execute a selected transformer baseline experiment."""

    parser = argparse.ArgumentParser(
        description="Train a complaint classification model."
    )

    parser.add_argument(
        "--model",
        choices=availableModels.keys(),
        required=True
    )

    arguments = parser.parse_args()

    modelName = arguments.model
    modelIdentifier = availableModels[modelName]

    print("=" * 60)
    print("STUDENT COMPLAINT AI - MODEL TRAINING")
    print("=" * 60)

    # Prevent an unnoticed fallback to slow CPU training.
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable. Verify the GPU environment."
        )

    # Set the seed before initialising the classification layer.
    set_seed(randomSeed)

    configuration = loadConfiguration()

    labelMapping = configuration["LabelMapping"]

    reverseMapping = {
        number: category
        for category, number in labelMapping.items()
    }

    train = loadDataset(
        "train.csv",
        configuration["Checksums"]["Training"],
        configuration["TrainingRecords"]
    )

    validation = loadDataset(
        "validation.csv",
        configuration["Checksums"]["Validation"],
        configuration["ValidationRecords"]
    )

    # Keep model weights and checkpoints outside Git tracking.
    experimentFolder = (
        modelsFolder / modelName / "baselineSeed42"
    )

    outputFolder = (
        resultsFolder / "baseline" / modelName
    )

    if experimentFolder.exists() or outputFolder.exists():
        raise FileExistsError(
            "An experiment with this name already exists. "
            "Preserve existing results before starting another run."
        )

    # Record the exact pretrained model revision for reproducibility.
    modelRevision = HfApi().model_info(
        modelIdentifier
    ).sha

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

    trainDataset, truncatedTrain = prepareDataset(
        train,
        tokenizer,
        labelMapping
    )

    validationDataset, truncatedValidation = prepareDataset(
        validation,
        tokenizer,
        labelMapping
    )

    totalParameters, trainableParameters = countParameters(model)

    print("\nModel:", modelIdentifier)
    print("GPU:", torch.cuda.get_device_name(0))
    print("Training records:", len(trainDataset))
    print("Validation records:", len(validationDataset))
    print("Total parameters:", f"{totalParameters:,}")
    print("Trainable parameters:", f"{trainableParameters:,}")
    print("Truncated training records:", truncatedTrain)
    print("Truncated validation records:", truncatedValidation)

    experimentFolder.mkdir(parents=True)
    outputFolder.mkdir(parents=True)

    # Evaluate at the end of each epoch and retain the model
    # with the highest validation macro F1-score.
    trainingArguments = TrainingArguments(
        output_dir=str(experimentFolder / "checkpoints"),
        num_train_epochs=epochs,
        per_device_train_batch_size=batchSize,
        per_device_eval_batch_size=batchSize,
        learning_rate=learningRate,
        weight_decay=weightDecay,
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
        seed=randomSeed,
        data_seed=randomSeed,
        dataloader_num_workers=0,
        report_to="none",
        push_to_hub=False
    )

    trainer = Trainer(
        model=model,
        args=trainingArguments,
        train_dataset=trainDataset,
        eval_dataset=validationDataset,
        processing_class=tokenizer,
        compute_metrics=calculateMetrics
    )

    # Measure peak allocated GPU memory during the training run.
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    print("\nStarting baseline fine-tuning...\n")

    trainingResult = trainer.train()

    peakMemory = (
        torch.cuda.max_memory_allocated() / (1024 ** 3)
    )

    # Evaluate the selected checkpoint using validation data only.
    validationResults = trainer.evaluate()

    finalModelPath = experimentFolder / "final"

    trainer.save_model(str(finalModelPath))
    tokenizer.save_pretrained(str(finalModelPath))

    # Measure saved model weight size separately from tokenizer
    # files and temporary training checkpoints.
    weightBytes = sum(
        file.stat().st_size
        for file in finalModelPath.glob("*.safetensors")
    )

    if weightBytes == 0:
        raise RuntimeError(
            "The saved model weights could not be verified."
        )

    summary = {
        "Model": modelName,
        "PretrainedModel": modelIdentifier,
        "PretrainedRevision": modelRevision,
        "RandomSeed": randomSeed,
        "TrainingRecords": len(trainDataset),
        "ValidationRecords": len(validationDataset),
        "Epochs": epochs,
        "BatchSize": batchSize,
        "MaximumTokenLength": maximumLength,
        "LearningRate": learningRate,
        "WeightDecay": weightDecay,
        "Precision": "FP16 mixed precision",
        "TotalParameters": totalParameters,
        "TrainableParameters": trainableParameters,
        "ModelWeightSizeMB": weightBytes / 1_000_000,
        "PeakAllocatedGPUMemoryGiB": peakMemory,
        "TrainingRuntimeSeconds": (
            trainingResult.metrics["train_runtime"]
        ),
        "TruncatedTrainingRecords": truncatedTrain,
        "TruncatedValidationRecords": truncatedValidation,
        "BestValidationF1": float(trainer.state.best_metric),
        "ValidationAccuracy": validationResults["eval_accuracy"],
        "ValidationMacroPrecision": validationResults["eval_precision"],
        "ValidationMacroRecall": validationResults["eval_recall"],
        "ValidationMacroF1": validationResults["eval_f1"],
        "ValidationLoss": validationResults["eval_loss"],
        "PythonVersion": platform.python_version(),
        "PyTorchVersion": str(torch.__version__),
        "TransformersVersion": transformers.__version__,
        "AccelerateVersion": accelerate.__version__,
        "GPU": torch.cuda.get_device_name(0),
        "DatasetChecksums": configuration["Checksums"],
        "IndependentTestUsed": False
    }

    # Export aggregate metrics only. Complaint text and model
    # weights must remain outside the GitHub repository.
    saveJson(
        outputFolder / "TrainingSummary.json",
        summary
    )

    saveJson(
        outputFolder / "TrainingHistory.json",
        trainer.state.log_history
    )

    print("\n" + "=" * 60)
    print("VALIDATION RESULTS")
    print("=" * 60)

    print(
        f"Accuracy: "
        f"{summary['ValidationAccuracy']:.4f}"
    )

    print(
        f"Macro Precision: "
        f"{summary['ValidationMacroPrecision']:.4f}"
    )

    print(
        f"Macro Recall: "
        f"{summary['ValidationMacroRecall']:.4f}"
    )

    print(
        f"Macro F1-score: "
        f"{summary['ValidationMacroF1']:.4f}"
    )

    print(
        f"Total parameters: {totalParameters:,}"
    )

    print(
        f"Model weight size: "
        f"{summary['ModelWeightSizeMB']:.2f} MB"
    )

    print(
        f"Training runtime: "
        f"{summary['TrainingRuntimeSeconds']:.2f} seconds"
    )

    print(
        f"Peak allocated GPU memory: {peakMemory:.2f} GiB"
    )

    print("\nIndependent test dataset was not used.")
    print("Training completed successfully.")
    print("=" * 60)


# Execute the training pipeline only when called directly.
if __name__ == "__main__":

    try:
        main()

    except Exception as error:
        print(f"\nTraining Error: {error}")
        raise
