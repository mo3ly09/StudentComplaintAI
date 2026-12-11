"""
StudentComplaintAI - LoRA Parameter-Efficient Fine-Tuning

Author: Mohammed Aly
Module: 6500CSQR - Final Year Project
Supervisor: Dr. Hafeez Ur Rehman

This experiment investigates Low-Rank Adaptation as an
alternative to conventional full fine-tuning.

Both approaches are evaluated using identical group-aware
cross-validation folds and pretrained DistilBERT weights.

Classification performance, trainable parameter counts,
training duration, GPU memory consumption and adapter
storage requirements are recorded.

The independent test dataset remains reserved.
Original datasets and previous experiments remain unchanged.
"""

from pathlib import Path

import gc
import hashlib
import platform

import numpy as np
import pandas as pd
import torch
import transformers
import accelerate
import sklearn
import peft

from peft import (
    LoraConfig,
    TaskType,
    get_peft_model
)

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    set_seed
)

from sklearn.metrics import confusion_matrix

# Reuse the established project utilities to maintain
# consistency with the previous controlled experiments.
from training import TrainClassifier as baseline
from evaluation import PlanCrossValidation as planner
from evaluation import RunCrossValidation as crossValidation

from optimisation.TrainWeightedClassifier import (
    WeightedTrainer
)


# Separate the new experiment from existing research outputs.
projectRoot = Path(__file__).resolve().parents[1]

resultsFolder = projectRoot / "results"

outputFolder = (
    resultsFolder / "optimisation"
    / "lora" / "distilbertSeed42"
)

workingFolder = (
    projectRoot / "models"
    / "lora" / "distilbertSeed42"
)

randomSeed = 42

approaches = ["Full", "LoRA"]

loraRank = 8
loraAlpha = 16
loraDropout = 0.1
loraLearningRate = 2e-4

targetModules = ["q_lin", "v_lin"]

classificationModules = [
    "pre_classifier",
    "classifier"
]


def calculateFrozenChecksum(model):
    """Calculate a checksum of all non-trainable parameters."""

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


def configureLora(model):
    """Introduce low-rank adapters into DistilBERT."""

    configuration = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=loraRank,
        lora_alpha=loraAlpha,
        lora_dropout=loraDropout,
        target_modules=targetModules,
        modules_to_save=classificationModules,
        bias="none"
    )

    adaptedModel = get_peft_model(
        model,
        configuration
    )

    # Only adapters and the classification head should
    # remain trainable after PEFT applies its configuration.
    unexpected = [
        name
        for name, parameter in adaptedModel.named_parameters()
        if parameter.requires_grad
        and "lora_" not in name
        and "modules_to_save" not in name
    ]

    if unexpected:
        raise ValueError(
            f"Unexpected trainable parameters: {unexpected}"
        )

    adapterParameters = sum(
        parameter.numel()
        for name, parameter in adaptedModel.named_parameters()
        if parameter.requires_grad and "lora_" in name
    )

    headParameters = sum(
        parameter.numel()
        for name, parameter in adaptedModel.named_parameters()
        if parameter.requires_grad
        and "modules_to_save" in name
    )

    if adapterParameters == 0 or headParameters == 0:
        raise ValueError(
            "Required LoRA components are not trainable."
        )

    return (
        adaptedModel,
        adapterParameters,
        headParameters
    )


def saveAdapter(model, tokenizer, runFolder):
    """Preserve adapter weights and their configuration."""

    adapterFolder = runFolder / "adapter"

    model.save_pretrained(
        adapterFolder,
        safe_serialization=True
    )

    tokenizer.save_pretrained(adapterFolder)

    weightFiles = list(
        adapterFolder.glob("adapter_model*.safetensors")
    )

    if not weightFiles:
        raise FileNotFoundError(
            "Saved LoRA adapter weights were not found."
        )

    weightBytes = sum(
        file.stat().st_size
        for file in weightFiles
    )

    return weightBytes / 1_000_000


def runExperiment(
    foldNumber,
    approach,
    train,
    validation,
    labelMapping,
    categories,
    original
):
    """Train and evaluate one independent experiment."""

    print("\n" + "=" * 65)
    print(f"FOLD {foldNumber} - {approach.upper()}")
    print("=" * 65)

    # Reset the seed before every model initialisation.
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

    originalParameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    if originalParameters != original["TotalParameters"]:
        raise ValueError(
            "Original model parameter count has changed."
        )

    adapterParameters = 0
    headParameters = 0

    initialChecksum = None

    if approach == "LoRA":

        model, adapterParameters, headParameters = (
            configureLora(model)
        )

        initialChecksum = calculateFrozenChecksum(model)

    totalParameters, trainableParameters = (
        baseline.countParameters(model)
    )

    if approach == "Full":

        if trainableParameters != originalParameters:
            raise ValueError(
                "Full fine-tuning contains frozen parameters."
            )

    else:

        if trainableParameters != (
            adapterParameters + headParameters
        ):
            raise ValueError(
                "LoRA trainable parameter count mismatch."
            )

    # Compare trainable parameters against the original
    # full fine-tuning architecture, not the PEFT wrapper.
    parameterReduction = (
        1 - trainableParameters / originalParameters
    ) * 100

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

    runFolder = workingFolder / runName

    arguments = crossValidation.buildTrainingArguments(
        original,
        runFolder
    )

    learningRate = original["LearningRate"]

    if approach == "LoRA":
        learningRate = loraLearningRate

    arguments.learning_rate = learningRate

    # Explicit labels allow the Trainer to identify the
    # classification target when using the PEFT wrapper.
    arguments.label_names = ["labels"]

    print("Training records:", len(train))
    print("Validation records:", len(validation))
    print("Original parameters:", originalParameters)
    print("Total parameters:", totalParameters)
    print("Trainable parameters:", trainableParameters)
    print("LoRA adapter parameters:", adapterParameters)
    print("Trainable head parameters:", headParameters)
    print("Learning rate:", learningRate)

    print(
        f"Trainable parameter reduction: "
        f"{parameterReduction:.4f}%"
    )

    # Unit class weights retain standard cross-entropy.
    # This prevents class weighting from becoming another
    # experimental variable in the comparison.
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

    # No validation is performed during training.
    # Every experiment uses the fixed final epoch.
    trainingResult = trainer.train()

    torch.cuda.synchronize()

    peakMemory = (
        torch.cuda.max_memory_allocated()
        / (1024 ** 3)
    )

    frozenUnchanged = None

    if approach == "LoRA":

        frozenUnchanged = (
            initialChecksum
            == calculateFrozenChecksum(model)
        )

        if not frozenUnchanged:
            raise RuntimeError(
                "Frozen pretrained weights changed."
            )

    # Evaluate the held-out complaint groups only after
    # the complete training schedule has finished.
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

    expected = (
        validation["Category"]
        .map(labelMapping)
        .astype(int)
        .to_numpy()
    )

    if not np.array_equal(actual, expected):
        raise ValueError(
            "Validation prediction order mismatch."
        )

    report = crossValidation.calculateReport(
        actual,
        predicted,
        categories
    )

    metrics = crossValidation.extractMetrics(report)

    adapterWeightSize = None

    # Save the compact LoRA adapters locally.
    # Full baseline model weights already exist separately.
    if approach == "LoRA":

        adapterWeightSize = saveAdapter(
            model,
            tokenizer,
            runFolder
        )

    record = {
        "Fold": foldNumber,
        "Approach": approach,
        "TrainingRecords": len(train),
        "ValidationRecords": len(validation),
        "LearningRate": learningRate,
        **metrics,
        "OriginalParameters": originalParameters,
        "TotalParameters": totalParameters,
        "TrainableParameters": trainableParameters,
        "AdapterParameters": adapterParameters,
        "TrainableHeadParameters": headParameters,
        "TrainableReductionPercent": parameterReduction,
        "FrozenParametersUnchanged": frozenUnchanged,
        "AdapterWeightSizeMB": adapterWeightSize,
        "TrainingSeconds": float(
            trainingResult.metrics["train_runtime"]
        ),
        "PeakGPUMemoryGiB": peakMemory,
        "TruncatedTrainingRecords": truncatedTrain,
        "TruncatedValidationRecords": truncatedValidation
    }

    # Store aggregate experimental evidence without
    # exporting individual complaints or identifiers.
    crossValidation.saveJson(
        outputFolder / f"{runName}Summary.json",
        {
            **record,
            "TrainingHistory": trainer.state.log_history,
            "IndependentTestUsed": False
        }
    )

    pd.DataFrame(report).transpose().loc[
        categories
    ].to_csv(
        outputFolder / f"{runName}CategoryReport.csv",
        index_label="Category"
    )

    print(f"\nAccuracy: {metrics['Accuracy'] * 100:.2f}%")

    print(
        f"Macro F1: {metrics['MacroF1'] * 100:.2f}%"
    )

    print(
        "Administrative recall: "
        f"{metrics['AdministrativeRecall'] * 100:.2f}%"
    )

    print(
        f"Peak GPU memory: {peakMemory:.4f} GiB"
    )

    print(
        f"Training duration: "
        f"{record['TrainingSeconds']:.4f} seconds"
    )

    if adapterWeightSize is not None:

        print(
            f"Adapter weight size: "
            f"{adapterWeightSize:.4f} MB"
        )

    # Release resources before the next controlled run.
    del trainer, model, tokenizer
    del trainDataset, validationDataset, predictionOutput

    return record, predicted


def exportPooledResults(
    development,
    predictions,
    labelMapping,
    categories
):
    """Combine and evaluate all out-of-fold predictions."""

    actual = (
        development["Category"]
        .map(labelMapping)
        .astype(int)
        .to_numpy()
    )

    records = []

    for approach in approaches:

        predicted = predictions[approach]

        if np.any(predicted < 0):
            raise ValueError(
                "Incomplete out-of-fold predictions."
            )

        report = crossValidation.calculateReport(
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

        records.append({
            "Approach": approach,
            "EvaluatedRecords": len(actual),
            **crossValidation.extractMetrics(report),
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

    return pd.DataFrame(records)


def summariseExperiments(foldResults):
    """Calculate descriptive statistics across the folds."""

    metrics = [
        "Accuracy",
        "MacroPrecision",
        "MacroRecall",
        "MacroF1",
        "AdministrativeRecall",
        "AdministrativeF1",
        "TrainingSeconds",
        "PeakGPUMemoryGiB"
    ]

    comparisons = []

    for approach in approaches:

        selected = foldResults.loc[
            foldResults["Approach"] == approach
        ]

        if len(selected) != 3:
            raise ValueError(
                "Incomplete experiment results."
            )

        comparison = {
            "Approach": approach,
            "CompletedFolds": len(selected),
            "OriginalParameters": int(
                selected["OriginalParameters"].iloc[0]
            ),
            "TotalParameters": int(
                selected["TotalParameters"].iloc[0]
            ),
            "TrainableParameters": int(
                selected["TrainableParameters"].iloc[0]
            ),
            "TrainableReductionPercent": float(
                selected["TrainableReductionPercent"].iloc[0]
            ),
            "MeanAdapterWeightSizeMB": (
                float(selected["AdapterWeightSizeMB"].mean())
                if approach == "LoRA" else None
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

    return comparisons


def main():
    """Execute the six LoRA comparison experiments."""

    print("=" * 65)
    print("STUDENT COMPLAINT AI - LORA OPTIMISATION")
    print("=" * 65)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable.")

    if peft.__version__ != "0.18.0":
        raise ValueError(
            "Unexpected PEFT version. Expected 0.18.0."
        )

    # Prevent accidental overwriting of previous experiments.
    if outputFolder.exists() or workingFolder.exists():
        raise FileExistsError(
            "An existing LoRA experiment was found. "
            "Preserve its evidence before repeating."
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

    crossValidation.verifyConfiguration(
        configuration,
        plan,
        original
    )

    # Only the original training and validation records
    # are included in the development pool.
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

        # Alternate the run order to reduce systematic
        # bias from GPU warm-up and execution sequence.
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

    comparisons = summariseExperiments(foldResults)

    comparisonTable = pd.DataFrame(comparisons)

    comparisonTable.to_csv(
        outputFolder / "LoraComparison.csv",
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

    # Record the environment, experimental settings and
    # results required to reproduce this investigation.
    summary = {
        "Experiment": "LoRA",
        "Model": "DistilBERT",
        "PretrainedModel": original["PretrainedModel"],
        "PretrainedRevision": original["PretrainedRevision"],
        "RandomSeed": randomSeed,
        "NumberOfFolds": len(folds),
        "CompletedExperiments": len(foldResults),
        "DevelopmentRecords": len(development),
        "Epochs": original["Epochs"],
        "BatchSize": original["BatchSize"],
        "MaximumTokenLength": original["MaximumTokenLength"],
        "WeightDecay": original["WeightDecay"],
        "FullLearningRate": original["LearningRate"],
        "LoraLearningRate": loraLearningRate,
        "Precision": original["Precision"],
        "LoraRank": loraRank,
        "LoraAlpha": loraAlpha,
        "LoraDropout": loraDropout,
        "TargetModules": targetModules,
        "TrainableClassificationModules": classificationModules,
        "CheckpointSelection": "Fixed final epoch",
        "ValidationDuringTraining": False,
        "IndependentTestUsed": False,
        "SourceChecksums": plan["SourceChecksums"],
        "Environment": {
            "PythonVersion": platform.python_version(),
            "PyTorchVersion": str(torch.__version__),
            "TransformersVersion": transformers.__version__,
            "AccelerateVersion": accelerate.__version__,
            "ScikitLearnVersion": sklearn.__version__,
            "PeftVersion": peft.__version__,
            "GPU": torch.cuda.get_device_name(0)
        },
        "FoldResults": foldRecords,
        "MeanResults": comparisons,
        "PooledResults": pooledTable.to_dict(
            orient="records"
        ),
        "StorageInterpretation": (
            "Adapter weight size excludes pretrained base "
            "model weights and tokenizer files."
        )
    }

    crossValidation.saveJson(
        outputFolder / "LoraSummary.json",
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
                "AdministrativeRecall",
                "TrainableParameters",
                "TrainingSeconds",
                "PeakGPUMemoryGiB"
            ]
        ].round(4).to_string(index=False)
    )

    print("\nLORA COMPARISON")

    print(
        comparisonTable.round(4).to_string(index=False)
    )

    print("\nPOOLED OUT-OF-FOLD RESULTS")

    print(
        pooledTable.round(4).to_string(index=False)
    )

    print("\nAll six experiments completed successfully.")
    print("Frozen parameter integrity verified.")
    print("LoRA adapters saved locally.")
    print("Independent test dataset was not accessed.")
    print("Original datasets and models remain unchanged.")

    print("\nResults directory:")
    print(outputFolder)


# Execute the experiment as a Python module.
if __name__ == "__main__":
    main()
