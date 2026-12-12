"""StudentComplaintAI - Transformer severity prediction experiment.

Author: Mohammed Aly
Module: 6500CSQR - Final Year Project
Supervisor: Dr. Hafeez Ur Rehman

Compare standard and class-balanced DistilBERT fine-tuning against the
completed classical severity baselines on the same development partitions.
Use fixed five-epoch training, without selecting checkpoints on the evaluation
fold. No held-out test records or external complaint data are read.
"""

from pathlib import Path
import gc
import json
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import torch
import transformers
import accelerate
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.utils.class_weight import compute_class_weight
from torch import nn
from torch.utils.data import Dataset
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          Trainer, TrainingArguments, set_seed)

from evaluation import EvaluateSeverityBaselines as baseline


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "severityTransformer"
MODELS = ROOT / "models" / "severity" / "distilbertSeed42"
REFERENCE = ROOT / "results" / "severityBaseline"
PRETRAINED = "distilbert/distilbert-base-uncased"
REVISION = "12040accade4e8a0f71eabdb258fecc2e7e948be"
SEED = 42
LIMIT = 128
EPOCHS = 5
BATCH = 8
METHODS = ["DistilBERT", "WeightedDistilBERT"]
LEVELS = baseline.levels
MAPPING = baseline.levelMapping


class ComplaintDataset(Dataset):
    """Expose tokenised complaint text and its severity label to Trainer."""

    def __init__(self, frame, tokenizer):
        texts = frame[baseline.textColumn].tolist()
        full = tokenizer(texts, padding=False, truncation=False)
        self.truncated = sum(len(ids) > LIMIT for ids in full["input_ids"])
        self.inputs = tokenizer(texts, padding="max_length", truncation=True,
                                max_length=LIMIT, return_tensors="pt")
        self.labels = torch.tensor(frame[baseline.severityColumn].map(MAPPING).to_numpy(),
                                   dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return {**{key: value[index] for key, value in self.inputs.items()},
                "labels": self.labels[index]}


class SeverityTrainer(Trainer):
    """Apply optional class weights only to training cross-entropy."""

    def __init__(self, *args, weights, **kwargs):
        super().__init__(*args, **kwargs)
        self.weights = torch.as_tensor(weights, dtype=torch.float32)
        # The loss is already averaged over the current batch.
        self.model_accepts_loss_kwargs = False

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs["labels"]
        outputs = model(**{key: value for key, value in inputs.items() if key != "labels"})
        logits = outputs.logits.float()
        weights = self.weights.to(logits.device) if model.training else None
        loss = nn.functional.cross_entropy(logits, labels, weight=weights)
        return (loss, outputs) if return_outputs else loss


def jsonFile(path, obj):
    """Store valid JSON without silently accepting non-finite values."""
    # Encode before touching the destination, then publish the complete file.
    payload = json.dumps(obj, indent=4, allow_nan=False)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(payload, encoding="utf-8")
    temporary.replace(path)


def auditTrainingHistory(history):
    """Preserve non-finite gradient diagnostics without emitting invalid JSON.

    FP16 gradient scaling can encounter overflow. A logged gradient norm is
    not itself a count of skipped optimizer updates. Record the original
    non-finite value and its location, and use null only for that diagnostic.
    Any other non-finite training statistic is rejected rather than hidden.
    """
    cleanHistory, events = [], []
    for index, entry in enumerate(history):
        row = dict(entry)
        for key, value in row.items():
            if isinstance(value, (float, np.floating)) and not math.isfinite(value):
                if key != "grad_norm":
                    raise RuntimeError(f"Non-finite training statistic: {key} at log entry {index}.")
                events.append({"LogEntry": index, "Epoch": row.get("epoch"),
                               "Step": row.get("step"), "Field": key,
                               "OriginalValue": str(value)})
                row[key] = None
        cleanHistory.append(row)
    return cleanHistory, events


def verifyBaseline(train, valid, fingerprints):
    """Rebuild the exact baseline protocol and check its aggregate evidence.

    Recomputing the classical baselines verifies reproducibility on the local
    installation. The deterministic fold construction is also repeated below.
    """
    summaryPath = REFERENCE / "SeverityBaselineSummary.json"
    summary = json.loads(summaryPath.read_text(encoding="utf-8"))
    if (summary["SourceChecksums"] != fingerprints or summary["SeverityMapping"] != MAPPING
            or summary["RandomSeed"] != SEED or summary["ScikitLearnVersion"] != sklearn.__version__
            or summary["IndependentTestAccessed"] is not False):
        raise ValueError("The existing severity baseline protocol does not match.")
    development, results, reports, matrices, folds, distribution = baseline.runEvaluation(train, valid)
    for filename, rows in [("SeverityBaselineComparison.csv", results),
                           ("SeverityCategoryReport.csv", reports),
                           ("SeverityConfusionMatrices.csv", matrices),
                           ("SeverityFoldSummary.csv", folds),
                           ("SeverityDistribution.csv", distribution)]:
        expected = pd.read_csv(REFERENCE / filename)
        pd.testing.assert_frame_equal(pd.DataFrame(rows), expected, check_dtype=False,
                                      check_exact=False, rtol=1e-9, atol=1e-10)
    return development, results, folds


def trainOne(train, valid, tokenizer, method, protocol, fold):
    """Train a fresh four-output model and score only its evaluation portion."""
    name = f"{protocol}Fold{fold}{method}"
    print(f"\n{name}", flush=True)
    set_seed(SEED)
    model = AutoModelForSequenceClassification.from_pretrained(
        PRETRAINED, revision=REVISION, local_files_only=True, trust_remote_code=False,
        num_labels=4, label2id=MAPPING, id2label={v: k for k, v in MAPPING.items()})
    trainSet, validSet = ComplaintDataset(train, tokenizer), ComplaintDataset(valid, tokenizer)
    if trainSet.truncated or validSet.truncated:
        raise ValueError("Unexpected truncation at the established 128-token limit.")
    yTrain = trainSet.labels.numpy()
    actual = validSet.labels.numpy()
    if set(yTrain) != set(range(4)) or set(actual) != set(range(4)):
        raise ValueError("A severity level is missing from an evaluation partition.")
    weights = np.ones(4, dtype=np.float32)
    if method == "WeightedDistilBERT":
        weights = compute_class_weight(class_weight="balanced", classes=np.arange(4), y=yTrain)
    # No checkpoint is selected using validation predictions. All runs use
    # the final epoch, allowing a fair fixed-budget comparison across folds.
    args = TrainingArguments(
        output_dir=str(MODELS / name), num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH, per_device_eval_batch_size=BATCH,
        learning_rate=2e-5, weight_decay=0.01, warmup_ratio=0.0,
        lr_scheduler_type="linear", optim="adamw_torch", fp16=True,
        seed=SEED, data_seed=SEED, gradient_accumulation_steps=1,
        logging_strategy="epoch", logging_nan_inf_filter=False,
        eval_strategy="no", save_strategy="no",
        load_best_model_at_end=False, report_to="none", dataloader_num_workers=0,
        disable_tqdm=False, save_safetensors=True,
    )
    trainer = SeverityTrainer(model=model, args=args, train_dataset=trainSet,
                              processing_class=tokenizer, weights=weights)
    if trainer.args.device.type != "cuda":
        raise RuntimeError("CUDA training is required for this experiment.")
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    trained = trainer.train()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() / (1024 ** 3)
    history, gradientEvents = auditTrainingHistory(trainer.state.log_history)
    if not math.isfinite(float(trained.metrics["train_loss"])):
        raise RuntimeError("Non-finite aggregate training loss.")
    # A transient overflow diagnostic is not proof of corrupted weights.
    # Reject invalid parameters and logits before accepting model results.
    with torch.no_grad():
        if any(not torch.isfinite(parameter).all().item() for parameter in model.parameters()):
            raise RuntimeError("Non-finite model parameters after training.")
    if gradientEvents:
        print(f"WARNING: {len(gradientEvents)} non-finite gradient norm log entries; "
              "original values will be recorded in the training history.", flush=True)
    result = trainer.predict(validSet)
    if not np.array_equal(result.label_ids, actual):
        raise RuntimeError("Evaluation record order mismatch.")
    if result.predictions.shape != (len(valid), 4) or not np.isfinite(result.predictions).all():
        raise RuntimeError("Invalid severity logits.")
    predicted = result.predictions.argmax(axis=-1)
    run = {"Protocol": protocol, "Fold": fold, "Method": method,
           "TrainingRecords": len(train), "ValidationRecords": len(valid),
           "Seed": SEED, "Epochs": EPOCHS, "TrainingSeconds": float(trained.metrics["train_runtime"]),
           "PeakAllocatedGPUMemoryGiB": float(peak), "TotalParameters": total,
           "TrainableParameters": trainable,
           "ClassWeights": {label: float(weights[i]) for label, i in MAPPING.items()},
           "TruncatedTrainingRecords": trainSet.truncated,
           "TruncatedValidationRecords": validSet.truncated,
           "LoggedNonFiniteGradientNorms": len(gradientEvents),
           "FinalParametersFinite": True,
           "EvaluationLogitsFinite": True,
           "SavedFixedSplitModel": protocol == "FixedDevelopmentSplit"}
    # Retain only the two fixed-split models for subsequent development work.
    # Cross-validation fold weights are not needed for the aggregate metrics.
    if run["SavedFixedSplitModel"]:
        destination = MODELS / name / "final"
        trainer.save_model(str(destination))
        tokenizer.save_pretrained(destination)
        weightPath = destination / "model.safetensors"
        if not weightPath.is_file():
            raise RuntimeError("Expected saved severity model weights are missing.")
        run["ModelWeightSHA256"] = baseline.checksum(weightPath)
        run["ModelWeightSizeMB"] = weightPath.stat().st_size / 1e6
        run["ModelFolder"] = destination.relative_to(ROOT).as_posix()
    jsonFile(OUTPUT / f"{name}Training.json", {**run, "TrainingHistory": history,
                                               "NonFiniteGradientNormEvents": gradientEvents})
    del trainer, model, trainSet, validSet, trained, result
    gc.collect()
    torch.cuda.empty_cache()
    return predicted, run


def makeFigure(comparison):
    """Compare accuracy and safety-related error metrics on pooled folds."""
    frame = comparison[comparison.Protocol == "PooledSeverityGroupCV"]
    labels = ["Majority", "TF-IDF", "Weighted TF-IDF", "DistilBERT", "Weighted DistilBERT"]
    frame = frame.set_index("Method").loc[baseline.methods + METHODS]
    for filename, values, title, axis in [
        ("SeverityMacroF1.png", 100 * frame.MacroF1, "Pooled severity classification", "Macro F1 (%)"),
        ("SeverityUndertriage.png", 100 * frame.HighOrUrgentPredictedBelowHigh / frame.HighOrUrgentSupport,
         "High/Urgent complaints predicted below High", "Under-prioritisation rate (%)"),
    ]:
        fig, ax = plt.subplots(figsize=(10, 5.5))
        bars = ax.barh(labels[::-1], values.to_numpy()[::-1], color=["#387E76", "#387E76", "#526B8A", "#526B8A", "#8B939B"])
        ax.bar_label(bars, fmt="%.1f", padding=4)
        ax.set_xlim(0, 110)
        ax.set_xlabel(axis)
        ax.set_title(title, fontweight="bold")
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(OUTPUT / filename, dpi=240)
        plt.close(fig)


def main():
    """Validate sources, train eight models and export aggregate results."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Verify the existing GPU environment.")
    if OUTPUT.exists() or MODELS.exists():
        raise FileExistsError("Severity experiment output already exists; preserve it and inspect before rerunning.")
    sources, fingerprints = baseline.loadSources(baseline.dataFolder, baseline.sourceFiles)
    train, valid, removed = baseline.restoreSeverity(sources)
    if removed != 5 or (len(train), len(valid)) != (214, 54):
        raise ValueError("Unexpected severity dataset reconstruction.")
    development, classical, expectedFolds = verifyBaseline(train, valid, fingerprints)
    if len(development) != 268 or development[baseline.groupColumn].nunique() != 153:
        raise ValueError("Unexpected development pool coverage.")
    tokenizer = AutoTokenizer.from_pretrained(PRETRAINED, revision=REVISION,
                                               local_files_only=True, trust_remote_code=False)
    actual = development[baseline.severityColumn].map(MAPPING).to_numpy()
    splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED)
    partitions = list(splitter.split(development, actual, groups=development[baseline.groupColumn]))
    visits = np.zeros(len(development), dtype=int)
    folds = []
    for fold, (trainIds, validIds) in enumerate(partitions, 1):
        a, b = development.iloc[trainIds], development.iloc[validIds]
        row = {"Fold": fold, "TrainingRecords": len(a), "ValidationRecords": len(b),
               "TrainingGroups": int(a[baseline.groupColumn].nunique()),
               "ValidationGroups": int(b[baseline.groupColumn].nunique()),
               "GroupOverlap": len(set(a[baseline.groupColumn]) & set(b[baseline.groupColumn])),
               "TextOverlap": len(set(a["ComparisonText"]) & set(b["ComparisonText"])),
               "TrainingLevelsPresent": int(a[baseline.severityColumn].nunique()),
               "ValidationLevelsPresent": int(b[baseline.severityColumn].nunique())}
        if row != expectedFolds[fold - 1] or row["GroupOverlap"] or row["TextOverlap"]:
            raise ValueError("Severity fold mismatch or leakage.")
        folds.append(row)
        visits[validIds] += 1
    if not np.all(visits == 1):
        raise ValueError("Invalid out-of-fold record coverage.")
    OUTPUT.mkdir(parents=True)
    MODELS.mkdir(parents=True)
    results, reports, matrices, runs = [], [], [], []
    pooled = {method: np.full(len(development), -1, dtype=int) for method in METHODS}

    def record(y, predictions, method, protocol, fold):
        metrics, report, matrix = baseline.evaluate(y, predictions, method, protocol, fold)
        results.append(metrics)
        reports.extend(report)
        matrices.extend(matrix)
        print(f"{method}: F1={metrics['MacroF1']:.4f}, urgent recall={metrics['UrgentRecall']:.4f}, "
              f"under-prioritised={metrics['HighOrUrgentPredictedBelowHigh']}", flush=True)

    for method in METHODS:
        predictions, run = trainOne(train, valid, tokenizer, method, "FixedDevelopmentSplit", 0)
        runs.append(run)
        record(valid[baseline.severityColumn].map(MAPPING).to_numpy(), predictions, method, "FixedDevelopmentSplit", 0)
        for fold, (trainIds, validIds) in enumerate(partitions, 1):
            predictions, run = trainOne(development.iloc[trainIds], development.iloc[validIds],
                                        tokenizer, method, "SeverityGroupCV", fold)
            runs.append(run)
            pooled[method][validIds] = predictions
            record(actual[validIds], predictions, method, "SeverityGroupCV", fold)
        if (pooled[method] < 0).any():
            raise RuntimeError("Incomplete out-of-fold predictions.")
        record(actual, pooled[method], method, "PooledSeverityGroupCV", 0)
    if any(baseline.checksum(baseline.dataFolder / baseline.sourceFiles[name][0]) != fingerprint
           for name, fingerprint in fingerprints.items()):
        raise ValueError("Source dataset changed during execution.")
    comparison = pd.DataFrame(classical + results)
    comparison = comparison[comparison.Protocol.isin(["FixedDevelopmentSplit", "PooledSeverityGroupCV"])]
    comparison.to_csv(OUTPUT / "SeverityModelComparison.csv", index=False)
    for filename, rows in [("SeverityTransformerResults.csv", results), ("SeverityCategoryReport.csv", reports),
                           ("SeverityConfusionMatrices.csv", matrices), ("SeverityFoldSummary.csv", folds),
                           ("TrainingRuns.csv", runs)]:
        pd.DataFrame(rows).to_csv(OUTPUT / filename, index=False)
    makeFigure(comparison)
    jsonFile(OUTPUT / "SeverityTransformerSummary.json", {
        "Experiment": "DevelopmentSeverityTransformer", "PretrainedModel": PRETRAINED,
        "PretrainedRevision": REVISION, "SeverityMapping": MAPPING, "RandomSeed": SEED,
        "Epochs": EPOCHS, "BatchSize": BATCH, "MaximumTokenLength": LIMIT,
        "LearningRate": 2e-5, "WeightDecay": 0.01, "TrainingPrecision": "FP16 mixed precision",
        "Padding": "Fixed 128 tokens for training and batched evaluation",
        "CheckpointSelection": "Final epoch only; no evaluation-driven checkpoint selection",
        "TrainingRecords": len(train), "ValidationRecords": len(valid), "DevelopmentRecords": len(development),
        "DevelopmentGroups": 153, "SourceChecksums": fingerprints, "SourceFilesUnchanged": True,
        "BaselineReproduced": True, "FoldSummaries": folds, "TrainingRuns": len(runs),
        "LoggingNaNInfFilter": False,
        "LoggedNonFiniteGradientNorms": sum(run["LoggedNonFiniteGradientNorms"] for run in runs),
        "GradientDiagnosticInterpretation": "Logged non-finite norms are not counts of skipped updates; original values are recorded in per-run histories.",
        "AllFinalParametersAndEvaluationLogitsFinite": all(run["FinalParametersFinite"] and run["EvaluationLogitsFinite"] for run in runs),
        "EveryDevelopmentRecordValidatedOncePerMethod": True, "IndependentTestAccessed": False,
        "ExternalDataUsed": False, "LabelsModified": False, "Python": __import__("platform").python_version(),
        "PyTorch": torch.__version__, "Transformers": transformers.__version__, "Accelerate": accelerate.__version__,
        "ScikitLearn": sklearn.__version__, "GPU": torch.cuda.get_device_name(0),
        "OrdinalMAEAssumesEqualRankSteps": True, "Results": results})
    print("\nSEVERITY TRANSFORMER COMPARISON")
    print(comparison[["Protocol", "Method", "Accuracy", "MacroF1", "OrdinalMAE", "UrgentRecall",
                      "HighOrUrgentPredictedBelowHigh"]].to_string(index=False))
    print("\nCompleted. No held-out test data accessed; original datasets unchanged.")
    print("Aggregate evidence:", OUTPUT)


if __name__ == "__main__":
    main()
