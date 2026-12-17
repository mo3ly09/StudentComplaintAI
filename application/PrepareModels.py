"""Prepare the local model registry using frozen development evidence only.

No held-out file, application database, research output or model checkpoint
is modified. Fit only the original severity estimator on its 214 training
records. Validate the actual single-complaint inference adapters before
publishing a local registry and aggregate preparation evidence.
"""
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import subprocess
import tempfile

from application import ModelRegistry as reg
from application import InferenceService as inference

OUTPUT = reg.ROOT / "results/modelIntegrationFoundation/ModelPreparation.json"
BASE = "d0c221a"


def git(*args):
    return subprocess.check_output(["git", *args], cwd=reg.ROOT, text=True).strip()


def readJson(path):
    return json.loads(path.read_text(encoding="utf-8"))


def writeJson(path, value):
    path.write_text(json.dumps(value, indent=4, allow_nan=False) + "\n", encoding="utf-8")


def verifySourceHashes():
    paths = {"DevelopmentPool": "data/processed/trainPool.csv",
             "Training": "data/processed/train.csv", "Validation": "data/processed/validation.csv"}
    result = {key: reg.checksum(reg.ROOT / path) for key, path in paths.items()}
    if result != reg.SOURCE_HASHES:
        raise RuntimeError("Frozen development files differ")
    return result


def verifyPreconditions():
    if (reg.ROOT / reg.LOCAL).exists() or OUTPUT.parent.exists():
        raise FileExistsError("Local model registry or preparation evidence already exists; preserve it and investigate")
    if git("ls-files", "--", "models", "data/processed", "data/raw", "data/review", "data/application"):
        raise RuntimeError("Protected model or data paths are tracked")
    for path in (reg.MANIFEST, reg.SEVERITY_FILE, Path("models/.prepare-example/SeverityPipeline.joblib")):
        if subprocess.run(["git", "check-ignore", "-q", "--", str(path)], cwd=reg.ROOT).returncode:
            raise RuntimeError("Local model artifact path is not excluded by Git")
    if git("diff", "--name-only", BASE, "--", "evaluation", "optimisation", "training", "results",
           "docs/ApplicationArchitectureDraft.md"):
        raise RuntimeError("Frozen research evidence or code differs from reviewed base commit")
    if platform.python_version() != "3.11.9":
        raise RuntimeError("Python version differs from frozen environment")
    inference.requireSoftware(*reg.SOFTWARE)
    verifySourceHashes()
    return git("rev-parse", "HEAD")


def compareMetrics(observed, expected):
    import numpy as np
    for key, old in expected.items():
        new = observed[key]
        if old is None or new is None or isinstance(old, str) or isinstance(new, str):
            matches = old == new
        else:
            matches = bool(np.isclose(new, old, rtol=1e-9, atol=1e-10))
        if not matches:
            raise RuntimeError(f"Frozen validation metric differs: {key}")


def checkEvidence(lock):
    for path, expected in lock["EvidenceAndCodeSHA256"].items():
        if reg.checksum(reg.ROOT / path) != expected:
            raise RuntimeError(f"Frozen evidence hash mismatch: {path}")
    if lock["SourceChecksums"] != reg.SOURCE_HASHES:
        raise RuntimeError("Frozen data source fingerprints differ")


def prepareSeverity(train, valid, destination, lock):
    import numpy as np
    import joblib
    from evaluation import EvaluateSeverityBaselines as baseline
    from evaluation import EvaluateSeverityConfidence as confidence

    estimator = baseline.createModel("WeightedTFIDFLogistic")
    estimator.fit(train[baseline.textColumn].tolist(),
                  train[baseline.severityColumn].map(baseline.levelMapping).to_numpy())
    classifier = estimator.named_steps["classifier"]
    if not np.array_equal(estimator.classes_, np.arange(4)) or np.any(classifier.n_iter_ >= classifier.max_iter):
        raise RuntimeError("Severity class ordering or convergence mismatch")
    texts = valid[baseline.textColumn].tolist()
    scores = estimator.predict_proba(texts)
    actual = valid[baseline.severityColumn].map(baseline.levelMapping).to_numpy()
    results = []
    for old in sorted(lock["FixedValidationReferences"], key=lambda row: row["Threshold"]):
        row = confidence.measure(actual, scores, valid[baseline.groupColumn].to_numpy(),
                                 "WeightedTFIDFLogistic", "FixedDevelopmentSplit", 0, old["Threshold"])[0]
        compareMetrics(row, old)
        results.append(row)
    joblib.dump(estimator, destination, compress=3)
    # Test the same callable used at runtime, after locally serialising the estimator.
    predict = inference.loadSeverity(destination)
    restored = np.asarray([inference.checkedScores(predict(text)[0], 4) for text in texts])
    if not np.allclose(restored, scores, atol=1e-12, rtol=1e-12):
        raise RuntimeError("Serialised severity inference differs")
    if not np.array_equal(restored.argmax(1), scores.argmax(1)) or not np.array_equal(
            restored.max(1) >= .40, scores.max(1) >= .40):
        raise RuntimeError("Serialised severity decision differs")
    return {"TrainingRecords": len(train), "ValidationRecords": len(valid),
            "CorrectPredictions": results[0]["AutomatedCorrect"],
            "RetainedAtThreshold": results[1]["AutomatedRecords"],
            "CorrectRetained": results[1]["AutomatedCorrect"],
            "DeferredAtThreshold": results[1]["DeferredRecords"],
            "AllFrozenMetricsReproduced": True, "SerialisationParity": True}


def validateCategory(valid, reference):
    import numpy as np
    from sklearn.metrics import classification_report
    from evaluation import EvaluateSeverityBaselines as baseline
    predict = inference.loadCategory(reg.ROOT / reg.CATEGORY_DIR)
    outputs = [predict(text) for text in valid[baseline.textColumn].tolist()]
    scores = np.asarray([inference.checkedScores(s, 5) for s, _ in outputs])
    predicted = scores.argmax(1)
    actual = valid["Category"].map(dict(zip(reg.CATEGORIES, range(5)))).to_numpy()
    report = classification_report(actual, predicted, labels=list(range(5)),
                                   target_names=list(reg.CATEGORIES), output_dict=True, zero_division=0)
    correct = int((actual == predicted).sum())
    metrics = {"CorrectPredictions": correct, "Accuracy": correct / len(actual),
               "MacroPrecision": float(report["macro avg"]["precision"]),
               "MacroRecall": float(report["macro avg"]["recall"]),
               "MacroF1": float(report["macro avg"]["f1-score"]),
               "WeightedF1": float(report["weighted avg"]["f1-score"]),
               "AdministrativeRecall": float(report["Administrative"]["recall"])}
    # The matched deployment benchmark contains these six validation metrics.
    # Weighted F1 was not recorded for this condition in that benchmark.
    # Retain its newly observed development value but never call it reproduced.
    frozenKeys = ("CorrectPredictions", "Accuracy", "MacroPrecision", "MacroRecall",
                  "MacroF1", "AdministrativeRecall")
    if any(key not in reference for key in frozenKeys):
        raise RuntimeError("Category benchmark is missing a required frozen validation metric")
    if reference.get("QuantisedLinearLayers") != 38:
        raise RuntimeError("Frozen category quantised layer count differs")
    compareMetrics(metrics, {key: reference[key] for key in frozenKeys})
    return {**metrics, "ValidationRecords": len(actual), "TruncatedRecords": sum(int(t) for _, t in outputs),
            "QuantisedLinearLayers": 38, "FrozenMetricsCompared": list(frozenKeys),
            "WeightedF1PreviouslyRecordedInBenchmark": False,
            "FrozenAggregateMetricsReproduced": True}


def validateRouting(valid, lock):
    import gc
    import numpy as np
    import pandas as pd
    import torch
    from evaluation import EvaluateFinalRouting as frozen
    from evaluation import EvaluateDepartmentRouting as base

    # Original label-free Trainer procedure, only on the development validation split.
    with tempfile.TemporaryDirectory(prefix="routingAdapterReference") as scratch:
        referenceScores, referenceTruncated = frozen.predictScores(valid, Path(scratch))
    expectedMatrix = pd.read_csv(reg.ROOT / "results/routingCandidates/RoutingCandidateMatrices.csv")
    expectedMatrix = expectedMatrix[(expectedMatrix.Protocol == frozen.FIXED) &
                                    (expectedMatrix.Method == frozen.METHOD)].set_index("ActualDepartment")
    expectedMatrix = expectedMatrix.loc[list(reg.DEPARTMENTS), list(reg.DEPARTMENTS)].to_numpy()
    def check(scores, truncated):
        measured = frozen.measure(valid, scores, frozen.FIXED)
        frozen.assertReference(measured[0], lock["FixedModelReference"])
        for row, old in zip(measured[2], sorted(lock["FixedPolicyReferences"], key=lambda x: x["Threshold"]), strict=True):
            frozen.assertReference(row, old)
        matrix = pd.DataFrame(measured[1]).set_index("ActualDepartment")
        matrix = matrix.loc[list(reg.DEPARTMENTS), list(reg.DEPARTMENTS)].to_numpy()
        if not np.array_equal(matrix, expectedMatrix) or truncated != 0:
            raise RuntimeError("Frozen routing matrix or truncation differs")
        return measured
    check(referenceScores, referenceTruncated)
    gc.collect()
    torch.cuda.empty_cache()
    predict = inference.loadRouting(reg.ROOT / reg.ROUTING_DIR)
    outputs = [predict(text) for text in valid[base.TEXT].tolist()]
    adapterScores = np.asarray([inference.checkedScores(s, 10) for s, _ in outputs])
    truncated = sum(int(t) for _, t in outputs)
    measured = check(adapterScores, truncated)
    referenceOrder = np.argsort(-referenceScores, axis=1, kind="stable")[:, :3]
    adapterOrder = np.argsort(-adapterScores, axis=1, kind="stable")[:, :3]
    delta = float(np.max(np.abs(adapterScores - referenceScores)))
    # Single-complaint CUDA FP16 is a new serving batch size. Require exact
    # ranked decisions and flags, and bound numerical score drift on validation.
    if (not np.array_equal(referenceOrder, adapterOrder)
            or not np.array_equal(referenceScores.max(1) >= .20, adapterScores.max(1) >= .20)
            or delta > .005):
        raise RuntimeError(f"Single-complaint routing parity failed; max score difference {delta:.8f}")
    return {"ValidationRecords": len(valid), "CorrectPredictions": measured[0]["Correct"],
            "Top2Accuracy": measured[0]["Top2Accuracy"], "Top3Accuracy": measured[0]["Top3Accuracy"],
            "RetainedAtThreshold": measured[2][1]["Accepted"],
            "CorrectRetained": measured[2][1]["CorrectAccepted"],
            "DeferredAtThreshold": measured[2][1]["Deferred"],
            "TruncatedRecords": truncated, "FrozenMetricsAndMatrixReproduced": True,
            "SingleComplaintTopThreeAndFlagsMatch": True, "MaximumScoreDifference": delta,
            "MaximumAllowedScoreDifference": .005, "ReferenceBatchSize": 8, "ServingBatchSize": 1}


def main():
    head = verifyPreconditions()
    print("Frozen code, software and development data verified.", flush=True)
    import torch
    from evaluation import EvaluateSeverityBaselines as severity
    from evaluation import EvaluateDepartmentRouting as routing

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for matched routing validation")
    benchmark = readJson(reg.ROOT / "results/benchmarkFinal/FinalBenchmarkSummary.json")
    severityLock = readJson(reg.ROOT / "results/severitySelection/SeveritySelection.json")
    routingLock = readJson(reg.ROOT / "results/routingSelection/RoutingSelection.json")
    checkEvidence(severityLock)
    checkEvidence(routingLock)
    if (severityLock["SelectedModel"], severityLock["SelectedThreshold"]) != ("WeightedTFIDFLogistic", .40):
        raise RuntimeError("Frozen severity policy differs")
    if (routingLock["SelectedMethod"], routingLock["SelectedThreshold"]) != ("WeightedDistilBERT", .20):
        raise RuntimeError("Frozen routing policy differs")
    if (benchmark["IndependentTestUsed"] or benchmark["ValidationChecksum"] != reg.SOURCE_HASHES["Validation"]
            or benchmark["SourceModelChecksums"]["WeightedDistilBERT"] != reg.CATEGORY_WEIGHT
            or routingLock["ModelFilesSHA256"] != reg.ROUTING_FILES):
        raise RuntimeError("Frozen transformer references differ")
    categoryFiles = reg.folderHashes(reg.ROOT / reg.CATEGORY_DIR)
    routingFiles = reg.folderHashes(reg.ROOT / reg.ROUTING_DIR)
    reg.verifyPinned("Category", categoryFiles)
    reg.verifyPinned("Routing", routingFiles)
    sources, hashes = severity.loadSources(severity.dataFolder, severity.sourceFiles)
    train, valid, removed = severity.restoreSeverity(sources)
    if hashes != reg.SOURCE_HASHES or (len(train), len(valid), removed) != (214, 54, 5):
        raise RuntimeError("Frozen severity development reconstruction differs")
    routingTrain, routingValid = routing.loadDevelopment()
    if (len(routingTrain), len(routingValid)) != (214, 54):
        raise RuntimeError("Frozen routing development reconstruction differs")
    categoryReference = next(row for row in benchmark["ClassificationResults"]
                             if row["Condition"] == reg.SPECS["Category"].name)

    # The only model fit is the prescribed severity fit; never fit on validation.
    with tempfile.TemporaryDirectory(prefix="modelPreparation", dir=reg.ROOT / "models") as scratch:
        local = Path(scratch) / "application"
        local.mkdir()
        print("Preparing severity pipeline and reproducing validation...", flush=True)
        severityEvidence = prepareSeverity(train, valid, local / reg.SEVERITY_FILE.name, severityLock)
        print("Verifying CPU INT8 category adapter on validation...", flush=True)
        categoryEvidence = validateCategory(sources["Validation"], categoryReference)
        print("Verifying CUDA FP16 routing adapter on validation...", flush=True)
        routingEvidence = validateRouting(routingValid, routingLock)
        verifySourceHashes()
        checkEvidence(severityLock)
        checkEvidence(routingLock)
        if (reg.folderHashes(reg.ROOT / reg.CATEGORY_DIR) != categoryFiles
                or reg.folderHashes(reg.ROOT / reg.ROUTING_DIR) != routingFiles):
            raise RuntimeError("Source model artifacts changed")
        entries = {"Category": reg.taskEntry("Category", categoryFiles),
                   "Severity": reg.taskEntry("Severity", {reg.SEVERITY_FILE.name: reg.checksum(local / reg.SEVERITY_FILE.name)}),
                   "Routing": reg.taskEntry("Routing", routingFiles)}
        manifest = {"schemaVersion": 1, "sourceHashes": reg.SOURCE_HASHES,
                    "software": reg.SOFTWARE, "tasks": entries}
        writeJson(local / reg.MANIFEST.name, manifest)
        report = {"Experiment": "LocalModelPreparation", "BaseCommit": head,
                  "PythonVersion": platform.python_version(), "Software": reg.SOFTWARE,
                  "GPU": torch.cuda.get_device_name(0), "SourceChecksums": reg.SOURCE_HASHES,
                  "Category": categoryEvidence, "Severity": severityEvidence, "Routing": routingEvidence,
                  "ArtifactFingerprints": {key: value["artifactFingerprint"] for key, value in entries.items()},
                  "SourceWeightsUnchanged": True, "SourceDatasetsUnchanged": True,
                  "IndependentTestAccessed": False, "TransformerTrainingPerformed": False,
                  "SeverityFitOnOriginalTrainingOnly": True, "ThresholdsChanged": False,
                  "ApplicationDatabaseAccessed": False, "StaffConfirmationRequired": True,
                  "Limitations": "Same-source fixed development reproduction only. No new test or operational accuracy claim. Scores are uncalibrated. Category ancillary assets are fingerprinted locally; only weights had a historical pinned digest."}
        # Publish only after all validation and integrity checks succeed.
        if (reg.ROOT / reg.LOCAL).exists() or OUTPUT.parent.exists():
            raise FileExistsError("Output appeared during preparation; refusing overwrite")
        os.rename(local, reg.ROOT / reg.LOCAL)
        OUTPUT.parent.mkdir()
        writeJson(OUTPUT, report)
    print(json.dumps(report, indent=4, allow_nan=False))


if __name__ == "__main__":
    main()
