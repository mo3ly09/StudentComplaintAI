"""Freeze and evaluate a severity recommendation policy.

Selection is retrospective on development evidence, before severity-specific
held-out scoring. All exports are aggregate only. Staff decisions are not
simulated. Run --freeze, commit the protocol and this script, then --evaluate.
"""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd
import sklearn

from evaluation import EvaluateSeverityBaselines as baseline
from evaluation import EvaluateSeverityConfidence as confidence

ROOT = Path(__file__).resolve().parents[1]
COMBINED = ROOT / "results/severityTransformerConfidence/CombinedConfidenceComparison.csv"
TRANSFORMER = ROOT / "results/severityTransformerConfidence/TransformerConfidenceSummary.json"
CLASSICAL = ROOT / "results/severityConfidence/ConfidenceSummary.json"
LOCK = ROOT / "results/severitySelection/SeveritySelection.json"
OUTPUT = ROOT / "results/severityIndependent"
TESTHASH = "6ab53a1b7798684c2662007cad63587514cac2384796831499b345ccc5b27dd0"
FIXED = "FixedDevelopmentSplit"
POOLED = "PooledSeverityGroupCV"
MODELS = ("TFIDFLogistic", "WeightedTFIDFLogistic", "DistilBERT", "WeightedDistilBERT")
THRESHOLDS = (0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
LEVELS = baseline.levels
KEYS = ["Protocol", "Model", "Threshold"]


def readJson(path):
    return json.loads(path.read_text(encoding="utf-8"))


def writeJson(path, value):
    path.write_text(json.dumps(value, indent=4, allow_nan=False) + "\n", encoding="utf-8")


def asRecords(frame):
    return json.loads(frame.to_json(orient="records", double_precision=15))


def fileHashes():
    paths = [COMBINED, TRANSFORMER, CLASSICAL, Path(__file__).resolve(),
             Path(baseline.__file__).resolve(), Path(confidence.__file__).resolve()]
    return {p.relative_to(ROOT).as_posix(): baseline.checksum(p) for p in paths}


def select(frame):
    """Select maximum pooled coverage subject to both development constraints."""
    wanted = {(p, m, t) for p in (FIXED, POOLED) for m in MODELS for t in THRESHOLDS}
    actual = set(frame[KEYS].itertuples(index=False, name=None))
    if len(frame) != 64 or actual != wanted:
        raise ValueError("Incomplete or duplicated development comparisons.")
    for p, n in ((FIXED, 54), (POOLED, 268)):
        part = frame[frame.Protocol == p]
        if not (part.Records.eq(n).all()
                and (part.AutomatedRecords + part.DeferredRecords).eq(n).all()
                and (part.AutomatedCorrect + part.AutomatedIncorrect).eq(part.AutomatedRecords).all()):
            raise ValueError("Unexpected comparison counts.")
    rows = []
    for model in MODELS:
        for threshold in THRESHOLDS:
            z = frame[(frame.Model == model) & (frame.Threshold == threshold)].set_index("Protocol")
            a, b = z.loc[FIXED], z.loc[POOLED]
            eligible = bool(a.AutomatedRecords > 0 and b.AutomatedRecords > 0
                            and a.ResidualAutomatedUnderprioritised == 0
                            and b.ResidualAutomatedUnderprioritised == 0)
            rows.append(dict(Model=model, Threshold=threshold, Eligible=eligible,
                             FixedAccepted=int(a.AutomatedRecords), PooledAccepted=int(b.AutomatedRecords),
                             FixedUnder=int(a.ResidualAutomatedUnderprioritised),
                             PooledUnder=int(b.ResidualAutomatedUnderprioritised),
                             PooledRetainedMacroF1=b.RetainedMacroF1,
                             PooledRetainedAccuracy=b.RetainedAccuracy))
    ranking = pd.DataFrame(rows).sort_values(
        ["Eligible", "PooledAccepted", "FixedAccepted", "PooledRetainedMacroF1", "Model", "Threshold"],
        ascending=[False, False, False, False, True, True])
    if not ranking.iloc[0].Eligible:
        raise ValueError("No eligible configuration.")
    chosen = ranking.iloc[0]
    return ranking, str(chosen.Model), float(chosen.Threshold)


def freeze():
    if LOCK.parent.exists() or OUTPUT.exists():
        raise FileExistsError("Selection or held-out output already exists; do not overwrite.")
    a, b = readJson(TRANSFORMER), readJson(CLASSICAL)
    expected = {k: v[1] for k, v in baseline.sourceFiles.items()}
    for summary in (a, b):
        if (summary["SourceChecksums"] != expected or summary["IndependentTestAccessed"]
                or summary["LabelsModified"] or not summary["SourceFilesUnchanged"]
                or summary["ReviewLabelsUsed"] or summary["ProbabilityCalibrationPerformed"]
                or summary["FinalThresholdSelected"] or summary["HumanReviewOutcomesObserved"]):
            raise ValueError("Development evidence integrity mismatch.")
    if not a["AllComparedAggregateMetricsMatch"] or not b["NominalArgmaxMetricsReproduced"]:
        raise ValueError("Baseline reproduction check failed.")
    if a["ClassicalReferenceSHA256"] != baseline.checksum(CLASSICAL):
        raise ValueError("Classical reference checksum mismatch.")
    if a["FoldSummaries"] != b["FoldSummaries"]:
        raise ValueError("Severity folds differ.")
    if b["ScikitLearnVersion"] != sklearn.__version__:
        raise ValueError("Scikit-learn version mismatch.")
    frame = pd.read_csv(COMBINED)
    reference = pd.DataFrame(b["Comparison"] + a["Comparison"])
    pd.testing.assert_frame_equal(
        frame.sort_values(KEYS).reset_index(drop=True),
        reference[frame.columns].sort_values(KEYS).reset_index(drop=True),
        check_dtype=False, check_exact=False, rtol=1e-9, atol=1e-10)
    ranking, model, threshold = select(frame)
    # This implementation's final evaluation uses the selected classical model.
    if (model, threshold) != ("WeightedTFIDFLogistic", 0.4):
        raise ValueError("Selection differs from reviewed evidence; investigate before any test access.")
    chosen = frame[(frame.Model == model) & (frame.Threshold == threshold)]
    lock = dict(Experiment="SeverityPolicySelection", SelectionRetrospectiveOnDevelopment=True,
                IndependentSeverityTestScored=False, IndependentTestAccessedByThisStep=False,
                PriorCategoryEvaluationOnSameTestSet=True,
                SelectionRule="Require nonzero accepted records and zero observed High/Urgent-to-Low/Medium automated errors in both development protocols; maximise pooled accepted count; break ties by fixed accepted count, pooled retained macro F1, model name and threshold.",
                SelectedModel=model, SelectedThreshold=threshold,
                EligibleConfigurations=int(ranking.Eligible.sum()), ConfigurationsCompared=32,
                DevelopmentResults=asRecords(chosen),
                FixedValidationReferences=asRecords(frame[(frame.Protocol == FIXED) & (frame.Model == model) & frame.Threshold.isin([0.0, threshold])]),
                TrainingPolicy="Fit existing weighted TF-IDF pipeline on original 214 training records only; do not refit on validation.",
                HeldOutComparatorThreshold=0.0, HeldOutExpectedRecords=59, HeldOutExpectedSHA256=TESTHASH,
                ScikitLearnVersion=sklearn.__version__, SourceChecksums=expected, EvidenceAndCodeSHA256=fileHashes(),
                HumanReviewOutcomesObserved=False, ProbabilityCalibrationPerformed=False,
                OperationalApproval=False, DeploymentPolicy="All severity suggestions require staff confirmation; low-score cases flagged for manual review. No automatic downgrades or emergency determinations.",
                Interpretation="Zero observed errors is not a guarantee. The test set is same-source and previously used for category evaluation; no claim of external validation. No threshold changes after severity test scoring.")
    LOCK.parent.mkdir(parents=True)
    ranking.to_csv(LOCK.parent / "SeveritySelectionComparison.csv", index=False)
    writeJson(LOCK, lock)
    print(ranking[ranking.Eligible].to_string(index=False))
    print(json.dumps(lock, indent=4, allow_nan=False))


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def evaluate():
    if OUTPUT.exists():
        raise FileExistsError("Held-out output/attempt exists. Preserve it; document any failure before retry.")
    lock = readJson(LOCK)
    if git("status", "--porcelain"):
        raise RuntimeError("Commit and verify the protocol and script before scoring.")
    for path in (LOCK, Path(__file__).resolve()):
        git("ls-files", "--error-unmatch", path.relative_to(ROOT).as_posix())
    if fileHashes() != lock["EvidenceAndCodeSHA256"] or sklearn.__version__ != lock["ScikitLearnVersion"]:
        raise ValueError("Frozen evidence, code or software differs.")
    model, threshold = lock["SelectedModel"], lock["SelectedThreshold"]
    if (model, threshold, lock["HeldOutComparatorThreshold"], lock["HeldOutExpectedSHA256"]) != ("WeightedTFIDFLogistic", 0.4, 0.0, TESTHASH):
        raise ValueError("Unexpected frozen policy.")
    sources, hashes = baseline.loadSources(baseline.dataFolder, baseline.sourceFiles)
    train, valid, removed = baseline.restoreSeverity(sources)
    if hashes != lock["SourceChecksums"] or (len(train), len(valid), removed) != (214, 54, 5):
        raise ValueError("Unexpected development source.")
    estimator = baseline.createModel(model)
    estimator.fit(train[baseline.textColumn].tolist(), train[baseline.severityColumn].map(baseline.levelMapping).to_numpy())
    classifier = estimator.named_steps["classifier"]
    if not np.array_equal(estimator.classes_, np.arange(4)) or np.any(classifier.n_iter_ >= classifier.max_iter):
        raise ValueError("Class ordering or convergence mismatch.")
    def score(part, protocol):
        y = part[baseline.severityColumn].map(baseline.levelMapping).to_numpy()
        p = estimator.predict_proba(part[baseline.textColumn].tolist())
        return [confidence.measure(y, p, part[baseline.groupColumn].to_numpy(), model, protocol, 0, t)
                for t in (0.0, threshold)]
    fixed = score(valid, FIXED)
    # Strict fixed-development reproduction before reading the held-out file.
    for result, old in zip(fixed, sorted(lock["FixedValidationReferences"], key=lambda r: r["Threshold"])):
        row = result[0]
        for key, value in old.items():
            current = row[key]
            if value is None or current is None or isinstance(value, str):
                match = current == value
            else:
                match = np.isclose(current, value, atol=1e-10, rtol=1e-9)
            if not match:
                raise ValueError(f"Fixed validation mismatch: {key}")
    # An attempt marker prevents accidental repeat scoring after an interruption.
    OUTPUT.mkdir(parents=True)
    writeJson(OUTPUT / "EvaluationAttempt.json", {"Status": "Started", "ProtocolSHA256": baseline.checksum(LOCK), "GitCommit": git("rev-parse", "HEAD")})
    testPath = baseline.dataFolder / "test.csv"
    if baseline.checksum(testPath) != TESTHASH:
        raise ValueError("Held-out checksum mismatch.")
    test = pd.read_csv(testPath, dtype=str, keep_default_na=False)
    required = [baseline.textColumn, baseline.groupColumn, baseline.severityColumn]
    if len(test) != 59 or not set(required).issubset(test.columns):
        raise ValueError("Held-out row count or schema mismatch.")
    if any(test[k].str.strip().eq("").any() for k in required):
        raise ValueError("Blank required held-out field.")
    if not set(test[baseline.severityColumn]).issubset(set(LEVELS)):
        raise ValueError("Unexpected held-out severity labels.")
    test["ComparisonText"] = test[baseline.textColumn].map(baseline.normaliseText)
    development = pd.concat([train, valid], ignore_index=True)
    if set(test[baseline.groupColumn]) & set(development[baseline.groupColumn]) or set(test["ComparisonText"]) & set(development["ComparisonText"]):
        raise ValueError("Development/held-out leakage.")
    held = score(test, "HeldOutSeverity")
    if baseline.checksum(testPath) != TESTHASH or any(baseline.checksum(baseline.dataFolder / baseline.sourceFiles[name][0]) != value for name, value in hashes.items()):
        raise ValueError("Source data changed during evaluation.")
    allResults = fixed + held
    rows = [x[0] for x in allResults]
    pd.DataFrame(rows).to_csv(OUTPUT / "SeverityIndependentComparison.csv", index=False)
    pd.DataFrame([r for x in allResults for r in x[1]]).to_csv(OUTPUT / "SeverityIndependentByLevel.csv", index=False)
    pd.DataFrame([r for x in allResults for r in x[2]]).to_csv(OUTPUT / "SeverityIndependentMatrices.csv", index=False)
    summary = dict(Experiment="FrozenSeverityHeldOutEvaluation", ProtocolSHA256=baseline.checksum(LOCK),
                   SelectedModel=model, SelectedThreshold=threshold, ComparatorThreshold=0.0,
                   TrainingRecords=len(train), ValidationRecords=len(valid), HeldOutRecords=len(test),
                   HeldOutGroups=int(test[baseline.groupColumn].nunique()),
                   HeldOutRepeatedTexts=int(test["ComparisonText"].duplicated().sum()),
                   HeldOutSeveritySupport={k:int((test[baseline.severityColumn]==k).sum()) for k in LEVELS},
                   HeldOutChecksum=TESTHASH, SourceChecksums=hashes, SourceFilesUnchanged=True,
                   FixedValidationReproduced=True, GroupOverlap=0, TextOverlap=0,
                   PriorCategoryEvaluationOnSameTestSet=True, ProbabilityCalibrationPerformed=False,
                   HumanReviewOutcomesObserved=False, ThresholdTunedOnTest=False,
                   Results=rows)
    writeJson(OUTPUT / "SeverityIndependentSummary.json", summary)
    writeJson(OUTPUT / "EvaluationAttempt.json", {"Status": "Completed", "ProtocolSHA256": baseline.checksum(LOCK), "GitCommit": git("rev-parse", "HEAD")})
    print(json.dumps(summary, indent=4, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze", action="store_true")
    mode.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    if args.freeze:
        freeze()
    else:
        evaluate()
