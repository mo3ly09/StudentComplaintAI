"""StudentComplaintAI - Development-only severity baseline evaluation.

Compare a majority-class reference with standard and class-balanced
TF-IDF logistic regression. Recover the original severity annotations
from the prepared development pool without changing the category splits.
The held-out test file is deliberately never opened by this module.
"""

from pathlib import Path
import hashlib
import json
import unicodedata

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, mean_absolute_error,
                             precision_score, recall_score)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline


# Keep the original experiment's file names and fixed development checksums.
projectRoot = Path(__file__).resolve().parents[1]
dataFolder = projectRoot / "data" / "processed"
outputFolder = projectRoot / "results" / "severityBaseline"
sourceFiles = {
    "DevelopmentPool": ("trainPool.csv", "c5045648cbd3d19bc563d7b28312e67779d67c0d4e49bfebef9f25335f0629f7", 273),
    "Training": ("train.csv", "00ecdc09e1e0eda155b857023eb748e2995928ef7933aeeaa8d32439a62f47d2", 214),
    "Validation": ("validation.csv", "d6ef4031d278e3f38bb2c7d5e121169851bf39fa6bf55e5f313a431a91c52589", 54),
}
textColumn = "Complaint_Description"
groupColumn = "Complaint_Group_ID"
severityColumn = "Severity"
levels = ["Low", "Medium", "High", "Urgent"]
levelMapping = {label: index for index, label in enumerate(levels)}
seed = 42
methods = ["Majority", "TFIDFLogistic", "WeightedTFIDFLogistic"]


def checksum(path):
    """Return the SHA-256 fingerprint of a source file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normaliseText(text):
    """Match the existing category split's duplicate-text convention."""
    return " ".join(unicodedata.normalize("NFC", str(text)).casefold().split())


def loadSources(folder, specification):
    """Reject missing, modified or structurally invalid source files."""
    sources = {}
    fingerprints = {}
    for name, (filename, expectedHash, expectedCount) in specification.items():
        path = folder / filename
        actualHash = checksum(path)
        if actualHash != expectedHash:
            raise ValueError(f"{name}: checksum mismatch; stop and investigate.")
        data = pd.read_csv(path, dtype=str, keep_default_na=False)
        required = [textColumn, groupColumn, "Category"]
        if name == "DevelopmentPool":
            required.append(severityColumn)
        if len(data) != expectedCount or not set(required).issubset(data.columns):
            raise ValueError(f"{name}: unexpected row count or missing columns.")
        if any(data[column].str.strip().eq("").any() for column in required):
            raise ValueError(f"{name}: blank required values detected.")
        data["ComparisonText"] = data[textColumn].map(normaliseText)
        sources[name] = data
        fingerprints[name] = actualHash
    return sources, fingerprints


def restoreSeverity(sources):
    """Recover severity labels for the existing 214/54 group-aware split."""
    pool = sources["DevelopmentPool"]
    if set(pool[severityColumn]) != set(levels):
        raise ValueError("Unexpected severity labels in development pool.")
    # A duplicated description must not have inconsistent target annotations.
    duplicates = pool.groupby("ComparisonText")
    for column in ["Category", groupColumn, severityColumn]:
        if (duplicates[column].nunique() > 1).any():
            raise ValueError(f"Conflicting duplicate annotations in {column}.")
    unique = pool.drop_duplicates("ComparisonText", keep="first")
    keys = ["ComparisonText", groupColumn, "Category"]
    restored = {}
    for split in ["Training", "Validation"]:
        part = sources[split]
        if part["ComparisonText"].duplicated().any():
            raise ValueError(f"{split}: repeated complaint descriptions.")
        if severityColumn in part.columns:
            part = part.drop(columns=[severityColumn])
        part = part.merge(unique[keys + [severityColumn]], on=keys,
                          how="left", validate="one_to_one", sort=False)
        if part[severityColumn].isna().any():
            raise ValueError(f"{split}: unresolved severity label.")
        restored[split] = part
    train, valid = restored["Training"], restored["Validation"]
    if set(train[groupColumn]) & set(valid[groupColumn]):
        raise ValueError("Complaint group leakage detected.")
    if set(train["ComparisonText"]) & set(valid["ComparisonText"]):
        raise ValueError("Exact-text leakage detected.")
    if set(train["ComparisonText"]) | set(valid["ComparisonText"]) != set(unique["ComparisonText"]):
        raise ValueError("The restored splits do not cover the unique development pool.")
    return train, valid, len(pool) - len(unique)


def createModel(method):
    """Build a fresh estimator for each split; never fit on validation text."""
    if method == "Majority":
        return DummyClassifier(strategy="most_frequent")
    # Unigrams and bigrams provide a transparent classical NLP reference.
    # The entire vocabulary and IDF weighting are learned within each fit.
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1,
                                  sublinear_tf=True, max_features=10000)),
        ("classifier", LogisticRegression(C=1.0, max_iter=2000,
                                          random_state=seed,
                                          class_weight="balanced" if method == "WeightedTFIDFLogistic" else None))
    ])


def evaluate(actual, predicted, method, protocol, fold):
    """Return aggregate nominal and ordered severity metrics."""
    actual = np.asarray(actual)
    predicted = np.asarray(predicted)
    matrix = confusion_matrix(actual, predicted, labels=np.arange(len(levels)))
    urgent = actual == levelMapping["Urgent"]
    severe = actual >= levelMapping["High"]
    result = {
        "Protocol": protocol, "Fold": fold, "Method": method,
        "Records": int(len(actual)), "CorrectPredictions": int((actual == predicted).sum()),
        "Accuracy": float(accuracy_score(actual, predicted)),
        "MacroPrecision": float(precision_score(actual, predicted, labels=np.arange(4), average="macro", zero_division=0)),
        "MacroRecall": float(recall_score(actual, predicted, labels=np.arange(4), average="macro", zero_division=0)),
        "MacroF1": float(f1_score(actual, predicted, labels=np.arange(4), average="macro", zero_division=0)),
        "WeightedF1": float(f1_score(actual, predicted, labels=np.arange(4), average="weighted", zero_division=0)),
        "OrdinalMAE": float(mean_absolute_error(actual, predicted)),
        "UnderestimatedRecords": int((predicted < actual).sum()),
        "OverestimatedRecords": int((predicted > actual).sum()),
        "UrgentSupport": int(urgent.sum()),
        "UrgentCorrect": int((urgent & (predicted == levelMapping["Urgent"])).sum()),
        "UrgentRecall": float((predicted[urgent] == levelMapping["Urgent"]).mean()) if urgent.any() else None,
        "HighOrUrgentSupport": int(severe.sum()),
        "HighOrUrgentPredictedBelowHigh": int((severe & (predicted < levelMapping["High"])).sum()),
    }
    report = classification_report(actual, predicted, labels=np.arange(4), target_names=levels,
                                   output_dict=True, zero_division=0)
    categoryRows = [dict(Protocol=protocol, Fold=fold, Method=method, Severity=label, **report[label]) for label in levels]
    matrixRows = [dict(Protocol=protocol, Fold=fold, Method=method, ActualSeverity=label,
                       **{target: int(matrix[i, j]) for j, target in enumerate(levels)}) for i, label in enumerate(levels)]
    return result, categoryRows, matrixRows


def fitPredict(train, valid, method):
    """Fit only on the training portion; use complaint text as the sole feature."""
    model = createModel(method)
    yTrain = train[severityColumn].map(levelMapping).to_numpy()
    if len(set(yTrain)) < 2:
        raise ValueError("Fewer than two severity classes in a training portion.")
    if method == "Majority":
        model.fit(np.zeros((len(train), 1)), yTrain)
        return model.predict(np.zeros((len(valid), 1)))
    model.fit(train[textColumn].tolist(), yTrain)
    return model.predict(valid[textColumn].tolist())


def runEvaluation(train, valid):
    """Evaluate the fixed split and a separate severity-stratified group CV."""
    development = pd.concat([train, valid], ignore_index=True)
    actual = development[severityColumn].map(levelMapping).to_numpy()
    results, reports, matrices, foldRows, distributions = [], [], [], [], []

    def record(y, predictions, method, protocol, fold):
        metrics, rows, matrix = evaluate(y, predictions, method, protocol, fold)
        results.append(metrics)
        reports.extend(rows)
        matrices.extend(matrix)

    def distribution(part, protocol, fold, split):
        for label in levels:
            subset = part[part[severityColumn] == label]
            distributions.append({"Protocol": protocol, "Fold": fold, "Split": split,
                                  "Severity": label, "Records": len(subset),
                                  "DistinctGroups": int(subset[groupColumn].nunique())})

    distribution(train, "FixedDevelopmentSplit", 0, "Training")
    distribution(valid, "FixedDevelopmentSplit", 0, "Validation")
    for method in methods:
        record(valid[severityColumn].map(levelMapping).to_numpy(), fitPredict(train, valid, method),
               method, "FixedDevelopmentSplit", 0)

    # Keep all related complaints in one fold. This is a new severity-specific
    # partition, not a claim that the earlier category folds were reused.
    splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed)
    pooled = {method: np.full(len(development), -1, dtype=int) for method in methods}
    visits = np.zeros(len(development), dtype=int)
    for fold, (trainIds, validIds) in enumerate(splitter.split(development, actual, groups=development[groupColumn]), 1):
        foldTrain, foldValid = development.iloc[trainIds], development.iloc[validIds]
        groupOverlap = len(set(foldTrain[groupColumn]) & set(foldValid[groupColumn]))
        textOverlap = len(set(foldTrain["ComparisonText"]) & set(foldValid["ComparisonText"]))
        if groupOverlap or textOverlap:
            raise ValueError("Cross-validation leakage detected.")
        visits[validIds] += 1
        foldRows.append({"Fold": fold, "TrainingRecords": len(foldTrain), "ValidationRecords": len(foldValid),
                         "TrainingGroups": int(foldTrain[groupColumn].nunique()), "ValidationGroups": int(foldValid[groupColumn].nunique()),
                         "GroupOverlap": groupOverlap, "TextOverlap": textOverlap,
                         "TrainingLevelsPresent": int(foldTrain[severityColumn].nunique()),
                         "ValidationLevelsPresent": int(foldValid[severityColumn].nunique())})
        distribution(foldTrain, "SeverityGroupCV", fold, "Training")
        distribution(foldValid, "SeverityGroupCV", fold, "Validation")
        for method in methods:
            prediction = fitPredict(foldTrain, foldValid, method)
            pooled[method][validIds] = prediction
            record(actual[validIds], prediction, method, "SeverityGroupCV", fold)
    if not np.all(visits == 1):
        raise ValueError("Every development record must be validated exactly once.")
    for method in methods:
        if (pooled[method] < 0).any():
            raise ValueError("Missing out-of-fold prediction.")
        record(actual, pooled[method], method, "PooledSeverityGroupCV", 0)
    return development, results, reports, matrices, foldRows, distributions


def saveFigure(results, folder):
    """Plot comparable metrics without revealing individual complaints."""
    frame = pd.DataFrame(results)
    fig, ax = plt.subplots(figsize=(9, 5))
    positions = np.arange(len(methods))
    for offset, protocol, label, colour in [(-.18, "FixedDevelopmentSplit", "Fixed validation", "#345E80"),
                                             (.18, "PooledSeverityGroupCV", "Pooled group CV", "#368578")]:
        scores = frame[frame["Protocol"] == protocol].set_index("Method").loc[methods, "MacroF1"]
        bars = ax.bar(positions + offset, scores, width=.34, label=label, color=colour)
        ax.bar_label(bars, labels=[f"{score:.2f}" for score in scores], padding=3)
    ax.set_xticks(positions, ["Majority", "TF-IDF logistic", "Weighted TF-IDF logistic"])
    ax.set_ylabel("Macro F1-score")
    ax.set_ylim(0, 1.12)
    ax.set_title("Development-only severity classification baselines", fontweight="bold")
    ax.legend(loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(folder / "SeverityBaselineComparison.png", dpi=220)
    plt.close(fig)


def main():
    """Run the complete development experiment and save aggregate evidence."""
    sources, fingerprints = loadSources(dataFolder, sourceFiles)
    train, valid, removed = restoreSeverity(sources)
    if removed != 5 or len(train) != 214 or len(valid) != 54:
        raise ValueError("Unexpected development split reconstruction.")
    development, results, reports, matrices, folds, distribution = runEvaluation(train, valid)
    if len(development) != 268 or development[groupColumn].nunique() != 153:
        raise ValueError("Unexpected development pool coverage.")
    # Check original inputs again before exporting aggregate statistics.
    if any(checksum(dataFolder / sourceFiles[name][0]) != fingerprint for name, fingerprint in fingerprints.items()):
        raise ValueError("A source file changed during execution.")
    outputFolder.mkdir(parents=True, exist_ok=True)
    for filename, rows in [("SeverityDistribution.csv", distribution), ("SeverityFoldSummary.csv", folds),
                           ("SeverityBaselineComparison.csv", results), ("SeverityCategoryReport.csv", reports),
                           ("SeverityConfusionMatrices.csv", matrices)]:
        pd.DataFrame(rows).to_csv(outputFolder / filename, index=False)
    summary = {"Experiment": "DevelopmentSeverityBaselines", "SeverityMapping": levelMapping,
               "TrainingRecords": len(train), "ValidationRecords": len(valid), "DevelopmentRecords": len(development),
               "DevelopmentGroups": int(development[groupColumn].nunique()), "RemovedRepeatedTexts": removed,
               "SourceChecksums": fingerprints, "SourceFilesUnchanged": True, "IndependentTestAccessed": False,
               "ExternalDataUsed": False, "LabelsModified": False, "RandomSeed": seed, "ScikitLearnVersion": sklearn.__version__,
               "Features": "Complaint description only", "Methods": methods,
               "CrossValidation": "3-fold severity-stratified group CV; pooled out-of-fold metrics",
               "EveryDevelopmentRecordValidatedOnceInCV": True, "GroupAndTextOverlap": 0,
               "OrdinalMAEDefinition": "Mean absolute error of ordered labels 0 to 3; equal rank steps assumed",
               "UndertriageDefinition": "True High/Urgent predicted Low/Medium",
               "SeverityLabelsAreSourceAnnotationsNotClinicalOrInstitutionalRiskDecisions": True,
               "FoldSummaries": folds, "Results": results}
    (outputFolder / "SeverityBaselineSummary.json").write_text(json.dumps(summary, indent=4, allow_nan=False), encoding="utf-8")
    saveFigure(results, outputFolder)
    display = pd.DataFrame(results)
    display = display[display["Protocol"] != "SeverityGroupCV"]
    print("STUDENT COMPLAINT AI - SEVERITY BASELINES")
    print(display[["Protocol", "Method", "Accuracy", "MacroF1", "OrdinalMAE", "UrgentRecall", "HighOrUrgentPredictedBelowHigh"]].to_string(index=False))
    print("\nSource files unchanged; no held-out test data accessed.")
    print("Aggregate results saved to:", outputFolder)


if __name__ == "__main__":
    main()
