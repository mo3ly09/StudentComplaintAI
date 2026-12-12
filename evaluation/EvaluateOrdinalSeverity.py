"""Compare cumulative ordinal severity classifiers on development data only.

StudentComplaintAI research experiment: three binary logistic models estimate
P(severity > threshold), following the general approach of Frank and Hall
(2001). Independent estimates are projected onto a monotone sequence before
recovering four class probabilities. No test data or review key is opened.
"""

from pathlib import Path
import json
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.isotonic import isotonic_regression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold

from evaluation import EvaluateSeverityBaselines as baseline

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "severityOrdinal"
REFERENCE = ROOT / "results" / "severityBaseline" / "SeverityBaselineSummary.json"
METHODS = ("OrdinalTFIDF", "WeightedOrdinalTFIDF")
LEVELS = baseline.levels
SEED = baseline.seed
METRICS = ("Accuracy", "MacroPrecision", "MacroRecall", "MacroF1", "WeightedF1",
           "OrdinalMAE", "UrgentRecall", "HighOrUrgentPredictedBelowHigh",
           "CorrectPredictions", "Records")


def orderedProbabilities(cumulative):
    """Project each set of threshold estimates to a valid survival curve.

    The projection uses only a record's three predictions, not its true label.
    It enforces q0 >= q1 >= q2 and is not probability calibration.
    """
    cumulative = np.asarray(cumulative, dtype=float)
    if cumulative.ndim != 2 or cumulative.shape[1] != 3:
        raise ValueError("Expected three cumulative probabilities per record.")
    if not np.isfinite(cumulative).all() or (cumulative < 0).any() or (cumulative > 1).any():
        raise ValueError("Invalid cumulative probability estimates.")
    crossed = np.any(np.diff(cumulative, axis=1) > 1e-12, axis=1)
    corrected = cumulative.copy()
    for i in np.flatnonzero(crossed):
        corrected[i] = isotonic_regression(cumulative[i], increasing=False,
                                           y_min=0.0, y_max=1.0)
    probabilities = np.column_stack((1 - corrected[:, 0],
                                     corrected[:, 0] - corrected[:, 1],
                                     corrected[:, 1] - corrected[:, 2],
                                     corrected[:, 2]))
    if (probabilities < -1e-10).any() or not np.allclose(probabilities.sum(axis=1), 1):
        raise ValueError("Monotonic projection did not produce valid class probabilities.")
    # Remove only negligible floating-point negatives, then normalise.
    probabilities = np.maximum(probabilities, 0)
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    return probabilities, crossed, corrected


def fitOrdinal(train, valid, method):
    """Fit one text vectoriser and three threshold estimators on training data."""
    if method not in METHODS:
        raise ValueError(f"Unknown ordinal method: {method}")
    y = train[baseline.severityColumn].map(baseline.levelMapping).to_numpy()
    if set(y) != set(range(4)):
        raise ValueError("All four severity classes must occur in the training partition.")
    # Match the nominal baseline's TF-IDF settings and logistic regularisation.
    vectoriser = TfidfVectorizer(ngram_range=(1, 2), min_df=1,
                                sublinear_tf=True, max_features=10000)
    xTrain = vectoriser.fit_transform(train[baseline.textColumn].tolist())
    xValid = vectoriser.transform(valid[baseline.textColumn].tolist())
    cumulative, counts = [], []
    for threshold in range(3):
        target = (y > threshold).astype(int)
        # Balanced weights, when requested, are computed independently for
        # each binary threshold and only from its training labels.
        estimator = LogisticRegression(C=1.0, max_iter=2000, random_state=SEED,
                                       class_weight="balanced" if method == METHODS[1] else None)
        estimator.fit(xTrain, target)
        if np.any(estimator.n_iter_ >= estimator.max_iter):
            raise RuntimeError("Logistic regression reached its iteration limit.")
        cumulative.append(estimator.predict_proba(xValid)[:, 1])
        counts.append({"Threshold": f"Above {LEVELS[threshold]}",
                       "PositiveTrainingRecords": int(target.sum()),
                       "NegativeTrainingRecords": int((target == 0).sum())})
    raw = np.column_stack(cumulative)
    probabilities, crossed, corrected = orderedProbabilities(raw)
    # Use argmax for both variants, as in the nominal baseline. Cost-aware
    # decisions are deliberately left to a separate experiment.
    prediction = probabilities.argmax(axis=1)
    diagnostics = {"Records": len(valid), "CrossingRecords": int(crossed.sum()),
                   "MeanAbsoluteProjectionChange": float(np.abs(raw - corrected).mean())}
    return prediction, diagnostics, counts


def runOrdinal(train, valid):
    """Use the established fixed split and severity-specific group CV."""
    development = pd.concat([train, valid], ignore_index=True)
    actual = development[baseline.severityColumn].map(baseline.levelMapping).to_numpy()
    results, reports, matrices, folds, diagnostics, thresholds = [], [], [], [], [], []
    pooled = {method: np.full(len(development), -1, dtype=int) for method in METHODS}
    visits = np.zeros(len(development), dtype=int)

    def evaluate(y, prediction, method, protocol, fold):
        metrics, report, matrix = baseline.evaluate(y, prediction, method, protocol, fold)
        results.append(metrics)
        reports.extend(report)
        matrices.extend(matrix)

    def fitPartition(partTrain, partValid, protocol, fold, indices=None):
        if set(partTrain[baseline.groupColumn]) & set(partValid[baseline.groupColumn]):
            raise ValueError("Complaint group overlap detected.")
        if set(partTrain["ComparisonText"]) & set(partValid["ComparisonText"]):
            raise ValueError("Complaint text overlap detected.")
        for part in (partTrain, partValid):
            if set(part[baseline.severityColumn]) != set(LEVELS):
                raise ValueError("A partition lacks a severity level.")
        y = partValid[baseline.severityColumn].map(baseline.levelMapping).to_numpy()
        for method in METHODS:
            prediction, diagnostic, counts = fitOrdinal(partTrain, partValid, method)
            evaluate(y, prediction, method, protocol, fold)
            key = dict(Protocol=protocol, Fold=fold, Method=method)
            diagnostics.append(dict(**key, **diagnostic))
            thresholds.extend(dict(**key, **row) for row in counts)
            if indices is not None:
                pooled[method][indices] = prediction

    fitPartition(train, valid, "FixedDevelopmentSplit", 0)
    splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED)
    for fold, (trainIds, validIds) in enumerate(splitter.split(development, actual,
                                                               groups=development[baseline.groupColumn]), 1):
        partTrain, partValid = development.iloc[trainIds], development.iloc[validIds]
        visits[validIds] += 1
        folds.append(dict(Fold=fold, TrainingRecords=len(partTrain), ValidationRecords=len(partValid),
                          TrainingGroups=int(partTrain[baseline.groupColumn].nunique()),
                          ValidationGroups=int(partValid[baseline.groupColumn].nunique()),
                          GroupOverlap=len(set(partTrain[baseline.groupColumn]) & set(partValid[baseline.groupColumn])),
                          TextOverlap=len(set(partTrain["ComparisonText"]) & set(partValid["ComparisonText"])),
                          TrainingLevelsPresent=int(partTrain[baseline.severityColumn].nunique()),
                          ValidationLevelsPresent=int(partValid[baseline.severityColumn].nunique())))
        fitPartition(partTrain, partValid, "SeverityGroupCV", fold, validIds)
    if not np.all(visits == 1):
        raise ValueError("Each record must have exactly one out-of-fold prediction.")
    for method in METHODS:
        if (pooled[method] < 0).any():
            raise ValueError("Missing ordinal out-of-fold predictions.")
        evaluate(actual, pooled[method], method, "PooledSeverityGroupCV", 0)
    return results, reports, matrices, folds, diagnostics, thresholds


def verifyReference(train, valid, reference):
    """Reproduce previously recorded nominal baselines before comparison."""
    _, results, reports, _, folds, _ = baseline.runEvaluation(train, valid)
    if folds != reference["FoldSummaries"]:
        raise ValueError("Severity fold summaries differ from the saved baseline.")
    def key(row):
        return row["Protocol"], row["Fold"], row["Method"]
    saved = {key(row): row for row in reference["Results"]}
    if len(saved) != len(results) or set(saved) != {key(row) for row in results}:
        raise ValueError("Baseline comparison keys do not match.")
    for row in results:
        for metric in METRICS:
            if not np.isclose(row[metric], saved[key(row)][metric], rtol=0, atol=1e-10):
                raise ValueError(f"Recorded baseline mismatch: {key(row)}, {metric}")
    return results, reports, folds


def buildComparison(results, reports):
    """Include the clinically neutral annotation-based error measures."""
    low = {(r["Protocol"], r["Fold"], r["Method"]): r["recall"]
           for r in reports if r["Severity"] == "Low"}
    comparison = []
    for row in results:
        if row["Protocol"] == "SeverityGroupCV":
            continue
        key = row["Protocol"], row["Fold"], row["Method"]
        comparison.append(dict(**row, LowRecall=float(low[key]),
                               SignificantUnderprioritisationPercent=100 * row["HighOrUrgentPredictedBelowHigh"] / row["HighOrUrgentSupport"]))
    return comparison


def saveFigure(comparison, folder):
    """Plot balanced performance and significant under-prioritisation together."""
    rows = [row for row in comparison if row["Protocol"] == "PooledSeverityGroupCV"]
    labels = {"Majority": "Majority", "TFIDFLogistic": "Nominal TF-IDF",
              "WeightedTFIDFLogistic": "Weighted nominal",
              "OrdinalTFIDF": "Ordinal TF-IDF", "WeightedOrdinalTFIDF": "Weighted ordinal"}
    fig, ax = plt.subplots(figsize=(10, 5.5))
    positions = np.arange(len(rows))
    for offset, values, label, colour in [(-.18, [100*r["MacroF1"] for r in rows], "Macro F1 (higher is better)", "#345E80"),
                                         (.18, [r["SignificantUnderprioritisationPercent"] for r in rows], "Under-prioritisation (lower is better)", "#B77936")]:
        bars = ax.bar(positions + offset, values, width=.34, label=label, color=colour)
        ax.bar_label(bars, labels=[f"{v:.1f}" for v in values], padding=3, fontsize=9)
    ax.set_xticks(positions, [labels[r["Method"]] for r in rows], rotation=12, ha="right")
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(0, 110)
    ax.set_title("Ordinal severity evaluation — pooled group cross-validation", fontweight="bold")
    ax.legend(loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(folder / "OrdinalSeverityComparison.png", dpi=220)
    plt.close(fig)


def main():
    """Verify source integrity, run experiments, and publish aggregate evidence."""
    if OUTPUT.exists():
        raise FileExistsError(f"Results already exist: {OUTPUT}. Preserve them before rerunning.")
    sources, fingerprints = baseline.loadSources(baseline.dataFolder, baseline.sourceFiles)
    train, valid, removed = baseline.restoreSeverity(sources)
    development = pd.concat([train, valid], ignore_index=True)
    if (len(train), len(valid), len(development), development[baseline.groupColumn].nunique(), removed) != (214, 54, 268, 153, 5):
        raise ValueError("Unexpected development coverage.")
    referenceHash = baseline.checksum(REFERENCE)
    reference = json.loads(REFERENCE.read_text(encoding="utf-8"))
    if reference["SourceChecksums"] != fingerprints:
        raise ValueError("Baseline source checksums do not match.")
    nominal, nominalReports, referenceFolds = verifyReference(train, valid, reference)
    results, reports, matrices, folds, diagnostics, thresholds = runOrdinal(train, valid)
    if folds != referenceFolds:
        raise ValueError("Ordinal and nominal fold summaries differ.")
    if any(baseline.checksum(baseline.dataFolder / baseline.sourceFiles[name][0]) != value for name, value in fingerprints.items()):
        raise ValueError("A source dataset changed during execution.")
    if baseline.checksum(REFERENCE) != referenceHash:
        raise ValueError("Baseline reference changed during execution.")
    comparison = buildComparison(nominal + results, nominalReports + reports)
    summary = dict(Experiment="DevelopmentOrdinalSeverity", SourceChecksums=fingerprints,
                   BaselineSummarySHA256=referenceHash, BaselineMetricsReproduced=True,
                   TrainingRecords=len(train), ValidationRecords=len(valid), DevelopmentRecords=len(development),
                   DevelopmentGroups=int(development[baseline.groupColumn].nunique()),
                   SeverityMapping=baseline.levelMapping, RandomSeed=SEED, ScikitLearnVersion=sklearn.__version__,
                   Features="Complaint description only; TF-IDF unigrams and bigrams, fitted inside each partition",
                   LogisticRegressionC=1.0, Methods=list(METHODS), Thresholds=["Above Low", "Above Medium", "Above High"],
                   Weighting="Balanced binary target weights for weighted variant only",
                   Projection="Per-record decreasing isotonic projection; not probability calibration",
                   DecisionRule="Argmax; ties select first ordered label", CrossValidation="3-fold severity-stratified group CV",
                   EveryDevelopmentRecordValidatedOnce=True, FoldSummaries=folds,
                   IndependentTestAccessed=False, LabelsModified=False, SourceFilesUnchanged=True,
                   ReviewLabelsUsed=False, ExternalDataUsed=False, EvaluationScope="Exploratory development comparison; not independent confirmation",
                   Comparison=comparison, ProbabilityDiagnostics=diagnostics)
    # Complete every file in a temporary sibling directory before publication.
    # A failed export cannot be mistaken for a completed experiment.
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="OrdinalStage-", dir=OUTPUT.parent) as staging:
        folder = Path(staging) / "complete"
        folder.mkdir()
        for filename, rows in [("OrdinalSeverityComparison.csv", comparison), ("OrdinalSeverityResults.csv", results),
                               ("OrdinalSeverityReport.csv", reports), ("OrdinalSeverityConfusionMatrices.csv", matrices),
                               ("OrdinalSeverityFoldSummary.csv", folds), ("OrdinalProbabilityDiagnostics.csv", diagnostics),
                               ("OrdinalThresholdTrainingCounts.csv", thresholds)]:
            pd.DataFrame(rows).to_csv(folder / filename, index=False)
        saveFigure(comparison, folder)
        (folder / "OrdinalSeveritySummary.json").write_text(json.dumps(summary, indent=4, allow_nan=False), encoding="utf-8")
        if OUTPUT.exists():
            raise FileExistsError("Output directory appeared during execution.")
        folder.rename(OUTPUT)
    print("STUDENT COMPLAINT AI - ORDINAL SEVERITY EVALUATION")
    print(pd.DataFrame(comparison)[["Protocol", "Method", "MacroF1", "LowRecall", "UrgentRecall", "OrdinalMAE", "HighOrUrgentPredictedBelowHigh"]].to_string(index=False))
    print("\nCompleted. Baseline reproduced; source files unchanged; no held-out test data accessed.")
    print("Aggregate results saved to:", OUTPUT)


if __name__ == "__main__":
    main()
