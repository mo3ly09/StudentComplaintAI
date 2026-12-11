"""StudentComplaintAI - Multiple-seed stability evaluation.

Author: Mohammed Aly
Module: 6500CSQR - Final Year Project
Supervisor: Dr. Hafeez Ur Rehman

Repeat the established group-aware cross-validation with three training
seeds. Compare standard and class-weighted full fine-tuning, then evaluate
matched FP32 and dynamic INT8 CPU versions of each trained fold model.
Only aggregate evidence is exported; the independent test set is not read.
"""

from pathlib import Path
import gc
import hashlib
import json
import platform

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import transformers
import accelerate
import sklearn
from sklearn.metrics import confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
from torch import nn
from torch.ao.quantization import quantize_dynamic
from torch.ao.nn.quantized.dynamic import Linear
from transformers import AutoTokenizer, AutoModelForSequenceClassification, set_seed

from training import TrainClassifier as baseline
from evaluation import PlanCrossValidation as planner
from evaluation import RunCrossValidation as cv
from optimisation.TrainWeightedClassifier import WeightedTrainer

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "optimisation" / "seedStability" / "distilbert"
WORK = ROOT / "models" / "seedStability" / "distilbert"
SEEDS = [42, 123, 2026]
APPROACHES = ["Standard", "Weighted"]
MODES = ["GPUReference", "CPUFP32", "CPUINT8"]
METRICS = ["Accuracy", "MacroPrecision", "MacroRecall", "MacroF1",
           "AdministrativeRecall", "AdministrativeF1"]
EXPECTED_CHECKSUMS = {
    "Training": "00ecdc09e1e0eda155b857023eb748e2995928ef7933aeeaa8d32439a62f47d2",
    "Validation": "d6ef4031d278e3f38bb2c7d5e121169851bf39fa6bf55e5f313a431a91c52589",
}


def checksum(path):
    """Record source integrity without exporting complaint content."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def writeJson(path, content):
    """Reject non-finite results rather than storing invalid JSON."""
    path.write_text(json.dumps(content, indent=4, allow_nan=False), encoding="utf-8")


def metricsFor(actual, predicted, categories, mapping):
    """Keep metric definitions consistent with the earlier experiments."""
    report = cv.calculateReport(actual, predicted, categories)
    matrix = confusion_matrix(actual, predicted, labels=list(range(len(categories))))
    admin = mapping["Administrative"]
    metrics = {
        **cv.extractMetrics(report),
        "CorrectPredictions": int(np.trace(matrix)),
        "AdministrativeCorrect": int(matrix[admin, admin]),
        "AdministrativeSupport": int(matrix[admin].sum()),
    }
    return metrics, report, matrix


def exportEvaluation(prefix, actual, predicted, categories, mapping):
    """Save category-level statistics only, with no individual predictions."""
    metrics, report, matrix = metricsFor(actual, predicted, categories, mapping)
    pd.DataFrame(report).transpose().loc[categories].to_csv(
        OUTPUT / f"{prefix}CategoryReport.csv", index_label="Category")
    pd.DataFrame(matrix, index=categories, columns=categories).to_csv(
        OUTPUT / f"{prefix}ConfusionMatrix.csv", index_label="Actual Category")
    return metrics


def cpuPredictions(model, inputs):
    """Evaluate variable-length, single-complaint CPU inputs as in Step 23."""
    predictions = []
    model.eval()
    with torch.inference_mode():
        for item in inputs:
            logits = model(**item).logits
            if logits.shape != (1, 5) or not torch.isfinite(logits).all():
                raise RuntimeError("Invalid CPU classification output.")
            predictions.append(int(logits.argmax(dim=-1).item()))
    return np.asarray(predictions, dtype=int)


def runTraining(seed, fold, approach, train, validation, original, mapping, categories):
    """Train from the pinned pretrained revision, never from a fine-tuned fold."""
    name = f"Seed{seed}Fold{fold}{approach}"
    print(f"\n{'=' * 60}\n{name}\n{'=' * 60}", flush=True)
    set_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(
        original["PretrainedModel"], revision=original["PretrainedRevision"],
        trust_remote_code=False, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        original["PretrainedModel"], revision=original["PretrainedRevision"],
        num_labels=len(categories), label2id=mapping,
        id2label={number: label for label, number in mapping.items()},
        trust_remote_code=False, local_files_only=True)
    total, trainable = baseline.countParameters(model)
    if total != original["TotalParameters"] or trainable != total:
        raise ValueError("Unexpected parameter count for full fine-tuning.")

    trainSet, truncatedTrain = baseline.prepareDataset(train, tokenizer, mapping)
    validationSet, truncatedValidation = baseline.prepareDataset(validation, tokenizer, mapping)
    if truncatedTrain or truncatedValidation:
        raise ValueError("Unexpected truncation at the selected 128-token limit.")
    actual = validation["Category"].map(mapping).astype(int).to_numpy()
    trainingLabels = train["Category"].map(mapping).astype(int).to_numpy()
    weights = np.ones(len(categories), dtype=np.float32)
    if approach == "Weighted":
        weights = compute_class_weight(class_weight="balanced",
                                       classes=np.arange(len(categories)), y=trainingLabels)

    # Preserve the previous fixed-epoch protocol, changing only training seed.
    # The fold allocation always uses seed 42, independently of these seeds.
    args = cv.buildTrainingArguments(original, WORK / name)
    args.seed = seed
    args.data_seed = seed
    trainer = WeightedTrainer(model=model, args=args, train_dataset=trainSet,
                              processing_class=tokenizer, classWeights=weights)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    result = trainer.train()
    torch.cuda.synchronize()
    memory = float(torch.cuda.max_memory_allocated() / (1024 ** 3))
    duration = float(result.metrics["train_runtime"])
    prediction = trainer.predict(validationSet)
    if not np.array_equal(np.asarray(prediction.label_ids), actual):
        raise RuntimeError("GPU validation order mismatch.")
    if not np.isfinite(prediction.predictions).all():
        raise RuntimeError("Non-finite GPU predictions.")
    gpu = np.argmax(prediction.predictions, axis=-1)

    # A fresh CPU instance avoids carrying accelerator hooks or autocast wrappers
    # into the CPU comparison. Both CPU variants receive exactly the same weights.
    config = model.config
    state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    history = trainer.state.log_history
    del trainer, model, trainSet, validationSet, prediction, result
    gc.collect()
    torch.cuda.empty_cache()
    cpu = AutoModelForSequenceClassification.from_config(config, trust_remote_code=False)
    cpu.load_state_dict(state, strict=True)
    del state
    cpu = cpu.cpu().float().eval()
    quantised = quantize_dynamic(cpu, {nn.Linear}, dtype=torch.qint8, inplace=False).eval()
    layers = [layer for layer in quantised.modules() if isinstance(layer, Linear)]
    if len(layers) != 38 or any(layer.weight().dtype != torch.qint8 for layer in layers):
        raise RuntimeError("Unexpected dynamic INT8 layer conversion.")
    inputs = [tokenizer(text, return_tensors="pt", truncation=True, padding=False,
                        max_length=original["MaximumTokenLength"])
              for text in validation["Complaint_Description"].tolist()]
    fp32 = cpuPredictions(cpu, inputs)
    int8 = cpuPredictions(quantised, inputs)
    predictions = {"GPUReference": gpu, "CPUFP32": fp32, "CPUINT8": int8}
    agreement = int(np.sum(fp32 == int8))

    trainingRecord = {
        "Seed": seed, "Fold": fold, "Approach": approach,
        "TrainingRecords": len(train), "ValidationRecords": len(validation),
        "TrainableParameters": trainable, "TrainingSeconds": duration,
        "PeakGPUMemoryGiB": memory, "QuantisedLinearLayers": len(layers),
        "CPUAgreementCount": agreement,
        "CPUAgreementPercent": 100.0 * agreement / len(actual),
    }
    rows = []
    for mode, predicted in predictions.items():
        metrics = exportEvaluation(name + mode, actual, predicted, categories, mapping)
        rows.append({"Seed": seed, "Fold": fold, "Approach": approach,
                     "Mode": mode, "EvaluatedRecords": len(actual), **metrics})
        print(f"{mode}: accuracy={metrics['Accuracy']:.4f}, macro F1={metrics['MacroF1']:.4f}, "
              f"Administrative recall={metrics['AdministrativeRecall']:.4f}", flush=True)
    writeJson(OUTPUT / f"{name}Training.json", {
        **trainingRecord,
        "ClassWeights": {label: float(weights[index]) for label, index in mapping.items()},
        "TrainingHistory": history, "IndependentTestUsed": False,
    })
    del cpu, quantised, layers, inputs, tokenizer
    gc.collect()
    return trainingRecord, rows, predictions


def summarise(pooled):
    """Treat each seed's pooled out-of-fold score as one descriptive replicate."""
    rows = []
    for (approach, mode), group in pooled.groupby(["Approach", "Mode"], sort=False):
        if len(group) != len(SEEDS):
            raise RuntimeError("Missing seed-level pooled results.")
        row = {"Approach": approach, "Mode": mode, "Seeds": len(group)}
        for metric in METRICS:
            row[f"Mean{metric}"] = float(group[metric].mean())
            row[f"Std{metric}"] = float(group[metric].std(ddof=1))
            row[f"Min{metric}"] = float(group[metric].min())
            row[f"Max{metric}"] = float(group[metric].max())
        rows.append(row)
    return pd.DataFrame(rows)


def makeFigures(pooled):
    """Show seed variation rather than only a single average score."""
    for metric, title, filename in [
        ("MacroF1", "Pooled macro F1 across training seeds", "MacroF1Stability.png"),
        ("AdministrativeRecall", "Administrative recall across training seeds", "AdministrativeRecallStability.png"),
    ]:
        fig, ax = plt.subplots(figsize=(10, 5.6))
        for approach in APPROACHES:
            for mode in MODES:
                rows = pooled[(pooled["Approach"] == approach) & (pooled["Mode"] == mode)]
                rows = rows.set_index("Seed").loc[SEEDS]
                ax.plot(range(len(SEEDS)), 100 * rows[metric], marker="o", label=f"{approach} / {mode}")
        ax.set_xticks(range(len(SEEDS)), [str(seed) for seed in SEEDS])
        ax.set_xlabel("Training seed (fold allocation held constant)")
        ax.set_ylabel("Score (%)")
        ax.set_ylim(0, 100)
        ax.set_title(title, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(loc="best", fontsize=8, ncol=2)
        fig.tight_layout()
        fig.savefig(OUTPUT / filename, dpi=250, bbox_inches="tight")
        plt.close(fig)


def main():
    print("STUDENT COMPLAINT AI - MULTIPLE-SEED STABILITY", flush=True)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable.")
    if OUTPUT.exists() or WORK.exists():
        raise FileExistsError("An existing experiment directory was found. Preserve it before rerunning.")
    if "onednn" not in torch.backends.quantized.supported_engines:
        raise RuntimeError("The previously verified oneDNN backend is unavailable.")
    torch.backends.quantized.engine = "onednn"
    torch.set_num_threads(4)
    configuration = baseline.loadConfiguration()
    plan = cv.loadJson(ROOT / "results" / "crossValidation" / "CrossValidationConfiguration.json")
    original = cv.loadJson(ROOT / "results" / "baseline" / "distilbert" / "TrainingSummary.json")
    cv.verifyConfiguration(configuration, plan, original)
    if plan["SourceChecksums"] != EXPECTED_CHECKSUMS:
        raise ValueError("Development split differs from the verified experiment.")
    if original["MaximumTokenLength"] != 128 or baseline.maximumLength != 128:
        raise ValueError("Expected the established 128-token configuration.")
    development = planner.loadDevelopmentPool(configuration)
    mapping = configuration["LabelMapping"]
    categories = sorted(mapping, key=mapping.get)
    if len(development) != 268 or development["Complaint_Group_ID"].nunique() != 153:
        raise ValueError("Unexpected development record or group count.")
    folds = cv.prepareFolds(development, plan, categories)
    actual = development["Category"].map(mapping).astype(int).to_numpy()
    OUTPUT.mkdir(parents=True)
    WORK.mkdir(parents=True)
    trainingRows, foldRows, pooledRows, pairedRows = [], [], [], []
    for seed in SEEDS:
        predictions = {(approach, mode): np.full(len(development), -1, dtype=int)
                       for approach in APPROACHES for mode in MODES}
        for fold, trainIndices, validationIndices in folds:
            train = development.iloc[trainIndices].reset_index(drop=True)
            validation = development.iloc[validationIndices].reset_index(drop=True)
            # Same folds and run order as the original comparison.
            for approach in APPROACHES:
                trainingRecord, rows, predicted = runTraining(
                    seed, fold, approach, train, validation, original, mapping, categories)
                trainingRows.append(trainingRecord)
                foldRows.extend(rows)
                for mode in MODES:
                    predictions[(approach, mode)][validationIndices] = predicted[mode]
                pd.DataFrame(trainingRows).to_csv(OUTPUT / "TrainingRuns.csv", index=False)
                pd.DataFrame(foldRows).to_csv(OUTPUT / "FoldResults.csv", index=False)
        for approach in APPROACHES:
            seedMetrics = {}
            for mode in MODES:
                predicted = predictions[(approach, mode)]
                if np.any(predicted < 0):
                    raise RuntimeError("Incomplete out-of-fold coverage.")
                metrics = exportEvaluation(f"Seed{seed}{approach}{mode}Pooled", actual,
                                           predicted, categories, mapping)
                seedMetrics[mode] = metrics
                pooledRows.append({"Seed": seed, "Approach": approach, "Mode": mode,
                                   "EvaluatedRecords": len(actual), **metrics})
            fp = seedMetrics["CPUFP32"]
            quant = seedMetrics["CPUINT8"]
            agreement = int(np.sum(predictions[(approach, "CPUFP32")] ==
                                   predictions[(approach, "CPUINT8")]))
            pairedRows.append({"Seed": seed, "Approach": approach,
                               "EvaluatedRecords": len(actual), "AgreementCount": agreement,
                               "AgreementPercent": agreement * 100.0 / len(actual),
                               "AccuracyChangePP": 100.0 * (quant["Accuracy"] - fp["Accuracy"]),
                               "MacroF1ChangePP": 100.0 * (quant["MacroF1"] - fp["MacroF1"]),
                               "AdministrativeRecallChangePP": 100.0 * (quant["AdministrativeRecall"] - fp["AdministrativeRecall"])})
        pd.DataFrame(pooledRows).to_csv(OUTPUT / "SeedPooledResults.csv", index=False)
        pd.DataFrame(pairedRows).to_csv(OUTPUT / "QuantisationPairedResults.csv", index=False)
    if len(trainingRows) != 18 or len(foldRows) != 54 or len(pooledRows) != 18:
        raise RuntimeError("Unexpected experiment result counts.")
    pooled = pd.DataFrame(pooledRows)
    stability = summarise(pooled)
    stability.to_csv(OUTPUT / "StabilityComparison.csv", index=False)
    makeFigures(pooled)
    for split, filename in [("Training", "train.csv"), ("Validation", "validation.csv")]:
        if checksum(ROOT / "data" / "processed" / filename) != EXPECTED_CHECKSUMS[split]:
            raise RuntimeError(f"Source {split} file changed during evaluation.")
    summary = {
        "Experiment": "MultipleSeedStability",
        "PretrainedModel": original["PretrainedModel"],
        "PretrainedRevision": original["PretrainedRevision"],
        "TrainingSeeds": SEEDS, "FoldAllocationSeed": 42, "Folds": len(folds),
        "DevelopmentRecords": len(development), "DevelopmentGroups": 153,
        "CompletedTrainingRuns": len(trainingRows), "CompletedFoldEvaluations": len(foldRows),
        "Approaches": APPROACHES, "EvaluationModes": MODES,
        "Epochs": original["Epochs"], "BatchSize": original["BatchSize"],
        "LearningRate": original["LearningRate"], "WeightDecay": original["WeightDecay"],
        "MaximumTokenLength": original["MaximumTokenLength"],
        "TrainingPadding": "Fixed 128 tokens, inherited from original CV",
        "CPUEvaluationPadding": "None; batch size 1",
        "CheckpointSelection": "Fixed final epoch; no held-out evaluation during training",
        "SourceChecksums": EXPECTED_CHECKSUMS, "FoldSummaries": plan["FoldSummaries"],
        "Environment": {"Python": platform.python_version(), "PyTorch": str(torch.__version__),
                        "Transformers": transformers.__version__, "Accelerate": accelerate.__version__,
                        "ScikitLearn": sklearn.__version__, "GPU": torch.cuda.get_device_name(0),
                        "CPUThreads": torch.get_num_threads(), "CPUInteropThreads": torch.get_num_interop_threads(),
                        "Backend": torch.backends.quantized.engine},
        "SeedPooledResults": pooledRows, "StabilityComparison": stability.to_dict(orient="records"),
        "QuantisationPairedResults": pairedRows, "IndependentTestUsed": False,
        "SourceFilesUnchanged": True, "FoldModelsSaved": False,
        "Interpretation": "Descriptive seed sensitivity on fixed development folds. Not independent test evidence; GPU and CPU protocols differ.",
    }
    writeJson(OUTPUT / "SeedStabilitySummary.json", summary)
    print("\nPOOLED PERFORMANCE BY TRAINING SEED")
    print(pooled[["Seed", "Approach", "Mode", "Accuracy", "MacroF1", "AdministrativeRecall"]].round(4).to_string(index=False))
    print("\nSTABILITY COMPARISON")
    print(stability[["Approach", "Mode", "MeanMacroF1", "StdMacroF1", "MeanAdministrativeRecall"]].round(4).to_string(index=False))
    print("\n18 training runs and 54 fold evaluations completed.")
    print("Independent test set was not accessed. Source split checksums verified.")
    print("Results:", OUTPUT)


if __name__ == "__main__":
    main()
