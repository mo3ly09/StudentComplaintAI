"""Development-only confidence-based referral for student complaint severity.

Compare selective classification policies using the existing nominal TF-IDF
models. A deferred prediction represents an unresolved staff review task,
not an assumed correct human prediction. No test records, review annotations,
or individual predictions are read/exported by this experiment.
"""
from pathlib import Path
import json
import tempfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from evaluation import EvaluateSeverityBaselines as baseline

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'results' / 'severityConfidence'
REFERENCE = ROOT / 'results' / 'severityCostSensitive' / 'CostSensitiveSummary.json'
MODELS = ('TFIDFLogistic', 'WeightedTFIDFLogistic')
THRESHOLDS = (0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
LEVELS = baseline.levels


def ratio(a, b):
    """Undefined rates are null, rather than a misleading zero."""
    return float(a / b) if b else None


def measure(y, p, groups, model, protocol, fold, threshold):
    """Measure retained errors and staff workload without assuming review outcomes."""
    y, p, groups = np.asarray(y), np.asarray(p), np.asarray(groups)
    if p.shape != (len(y), 4) or not np.isfinite(p).all() or (p < 0).any() or not np.allclose(p.sum(axis=1), 1):
        raise ValueError('Invalid model score matrix.')
    pred = p.argmax(axis=1)
    score = p.max(axis=1)
    accepted = score >= threshold
    deferred = ~accepted
    correct = pred == y
    serious, urgent, nonserious = y >= 2, y == 3, y < 2
    under = serious & (pred < 2)
    over = nonserious & (pred >= 2)
    n, a, d = len(y), int(accepted.sum()), int(deferred.sum())
    count = lambda mask: int(mask.sum())
    row = dict(Protocol=protocol, Fold=fold, Model=model, Threshold=threshold,
               Records=n, AutomatedRecords=a, DeferredRecords=d,
               AutomatedCoverage=ratio(a, n), StaffReviewRate=ratio(d, n),
               DistinctGroups=int(len(set(groups))), GroupsWithDeferredRecords=int(len(set(groups[deferred]))),
               AutomatedCorrect=count(accepted & correct), AutomatedIncorrect=count(accepted & ~correct),
               DeferredOriginallyCorrect=count(deferred & correct), DeferredOriginallyIncorrect=count(deferred & ~correct),
               RetainedAccuracy=ratio(count(accepted & correct), a),
               RetainedMacroF1=float(f1_score(y[accepted], pred[accepted], labels=np.arange(4), average='macro', zero_division=0)) if a else None,
               RetainedOrdinalMAE=float(np.abs(y[accepted] - pred[accepted]).mean()) if a else None,
               RetainedActualLevels=int(len(set(y[accepted]))),
               SeriousSupport=count(serious), SeriousAutomated=count(serious & accepted), SeriousDeferred=count(serious & deferred),
               BaselineUnderprioritised=count(under), ResidualAutomatedUnderprioritised=count(under & accepted),
               UnderprioritisedDeferred=count(under & deferred),
               ResidualUnderprioritisationRateAllSerious=ratio(count(under & accepted), count(serious)),
               RetainedUnderprioritisationRate=ratio(count(under & accepted), count(serious & accepted)),
               UnderprioritisationErrorsDeferredFraction=ratio(count(under & deferred), count(under)),
               NonseriousSupport=count(nonserious), NonseriousAutomated=count(nonserious & accepted),
               ResidualAutomatedOverprioritised=count(over & accepted),
               ResidualOverprioritisationRateAllNonserious=ratio(count(over & accepted), count(nonserious)),
               UrgentSupport=count(urgent), UrgentDeferred=count(urgent & deferred),
               UrgentAutomated=count(urgent & accepted), UrgentCorrectAutomated=count(urgent & accepted & (pred == 3)),
               UrgentIncorrectAutomated=count(urgent & accepted & (pred != 3)),
               AutomatedUrgentRecallAllUrgent=ratio(count(urgent & accepted & (pred == 3)), count(urgent)),
               RetainedUrgentRecall=ratio(count(urgent & accepted & (pred == 3)), count(urgent & accepted)),
               MeanMaximumScore=float(score.mean()))
    byLevel, matrix = [], []
    for index, level in enumerate(LEVELS):
        mask = y == index
        support = count(mask)
        kept = count(mask & accepted)
        byLevel.append(dict(Protocol=protocol, Fold=fold, Model=model, Threshold=threshold, Severity=level,
                            Support=support, Automated=kept, Deferred=count(mask & deferred),
                            AutomatedCorrect=count(mask & accepted & correct),
                            RetainedRecall=ratio(count(mask & accepted & correct), kept),
                            AutomatedRecallAllSupport=ratio(count(mask & accepted & correct), support),
                            ClassCoverage=ratio(kept, support)))
        matrix.append(dict(Protocol=protocol, Fold=fold, Model=model, Threshold=threshold, ActualSeverity=level,
                           **{label: count(mask & accepted & (pred == j)) for j, label in enumerate(LEVELS)},
                           Deferred=count(mask & deferred)))
    if a + d != n or row['ResidualAutomatedUnderprioritised'] + row['UnderprioritisedDeferred'] != row['BaselineUnderprioritised']:
        raise ValueError('Referral accounting failed.')
    return row, byLevel, matrix


def runExperiment(train, valid):
    """Fit only on each training partition and retain scores in memory for pooling."""
    development = pd.concat([train, valid], ignore_index=True)
    actual = development[baseline.severityColumn].map(baseline.levelMapping).to_numpy()
    pooled = {model: np.full((len(development), 4), np.nan) for model in MODELS}
    visits = np.zeros(len(development), dtype=int)
    results, reports, matrices, folds, references = [], [], [], [], []

    def record(y, p, groups, model, protocol, fold):
        if protocol != 'SeverityGroupCV':
            refs, _, _ = baseline.evaluate(y, p.argmax(axis=1), model, protocol, fold)
            refs['LowRecall'] = float((p.argmax(axis=1)[y == 0] == 0).mean())
            references.append(refs)
        for threshold in THRESHOLDS:
            row, report, matrix = measure(y, p, groups, model, protocol, fold, threshold)
            results.append(row)
            reports.extend(report)
            matrices.extend(matrix)

    def partition(a, b, protocol, fold, ids=None):
        if set(a[baseline.groupColumn]) & set(b[baseline.groupColumn]) or set(a['ComparisonText']) & set(b['ComparisonText']):
            raise ValueError('Group or exact-text leakage detected.')
        if any(set(part[baseline.severityColumn]) != set(LEVELS) for part in (a, b)):
            raise ValueError('Missing severity level in partition.')
        yTrain = a[baseline.severityColumn].map(baseline.levelMapping).to_numpy()
        y = b[baseline.severityColumn].map(baseline.levelMapping).to_numpy()
        for model in MODELS:
            estimator = baseline.createModel(model)
            estimator.fit(a[baseline.textColumn].tolist(), yTrain)
            classifier = estimator.named_steps['classifier']
            if np.any(classifier.n_iter_ >= classifier.max_iter):
                raise RuntimeError('Logistic regression reached iteration limit.')
            if not np.array_equal(estimator.classes_, np.arange(4)):
                raise ValueError('Unexpected class ordering.')
            p = estimator.predict_proba(b[baseline.textColumn].tolist())
            record(y, p, b[baseline.groupColumn], model, protocol, fold)
            if ids is not None:
                pooled[model][ids] = p

    partition(train, valid, 'FixedDevelopmentSplit', 0)
    splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=baseline.seed)
    for fold, (a, b) in enumerate(splitter.split(development, actual, groups=development[baseline.groupColumn]), 1):
        x, z = development.iloc[a], development.iloc[b]
        visits[b] += 1
        folds.append(dict(Fold=fold, TrainingRecords=len(x), ValidationRecords=len(z),
                          TrainingGroups=int(x[baseline.groupColumn].nunique()), ValidationGroups=int(z[baseline.groupColumn].nunique()),
                          GroupOverlap=len(set(x[baseline.groupColumn]) & set(z[baseline.groupColumn])),
                          TextOverlap=len(set(x['ComparisonText']) & set(z['ComparisonText'])),
                          TrainingLevelsPresent=int(x[baseline.severityColumn].nunique()), ValidationLevelsPresent=int(z[baseline.severityColumn].nunique())))
        partition(x, z, 'SeverityGroupCV', fold, b)
    if not np.all(visits == 1):
        raise ValueError('Every development record must be evaluated once.')
    for model, p in pooled.items():
        if not np.isfinite(p).all():
            raise ValueError('Missing out-of-fold scores.')
        record(actual, p, development[baseline.groupColumn], model, 'PooledSeverityGroupCV', 0)
    return results, reports, matrices, folds, references


def verifyReference(references, folds, reference):
    if folds != reference['FoldSummaries']:
        raise ValueError('Severity CV folds differ from cost-sensitive reference.')
    saved = {(r['Protocol'], r['Model']): r for r in reference['Comparison'] if r['Policy'] == 'Argmax'}
    if len(references) != 4 or len(saved) != 4:
        raise ValueError('Expected four nominal baseline comparisons.')
    for row in references:
        old = saved[(row['Protocol'], row['Method'])]
        for metric in ('Records', 'CorrectPredictions', 'Accuracy', 'MacroPrecision', 'MacroRecall', 'MacroF1', 'WeightedF1', 'OrdinalMAE', 'UrgentRecall', 'LowRecall', 'HighOrUrgentPredictedBelowHigh'):
            if not np.isclose(row[metric], old[metric], rtol=0, atol=1e-10):
                raise ValueError(f'Baseline metric mismatch: {row["Method"]}, {metric}')


def saveFigures(comparison, folder):
    """Plot development-only coverage and residual error; nulls remain gaps."""
    frame = pd.DataFrame(comparison)
    frame = frame[frame.Protocol == 'PooledSeverityGroupCV']
    for metric, ylabel, filename in [
        ('RetainedAccuracy', 'Accuracy among automated records (%)', 'ConfidenceCoverageAccuracy.png'),
        ('ResidualUnderprioritisationRateAllSerious', 'Automated under-prioritisation / all serious records (%)', 'ConfidenceCoverageUndertriage.png')]:
        fig, ax = plt.subplots(figsize=(9, 5.5))
        for model in MODELS:
            part = frame[frame.Model == model].sort_values('Threshold')
            x = part.AutomatedCoverage.astype(float) * 100
            y = part[metric].astype(float) * 100
            ax.plot(x, y, marker='o', label=model)
        ax.set(xlabel='Automated prediction coverage (%)', ylabel=ylabel, title='Confidence-based referral — pooled group CV', xlim=(-2, 102), ylim=(-2, 102))
        ax.grid(alpha=.2)
        ax.legend()
        fig.tight_layout()
        fig.savefig(folder / filename, dpi=220)
        plt.close(fig)


def main():
    if OUTPUT.exists():
        raise FileExistsError(f'Results already exist: {OUTPUT}. Preserve before rerunning.')
    sources, hashes = baseline.loadSources(baseline.dataFolder, baseline.sourceFiles)
    train, valid, removed = baseline.restoreSeverity(sources)
    development = pd.concat([train, valid], ignore_index=True)
    if (len(train), len(valid), len(development), development[baseline.groupColumn].nunique(), removed) != (214, 54, 268, 153, 5):
        raise ValueError('Unexpected development coverage.')
    referenceHash = baseline.checksum(REFERENCE)
    reference = json.loads(REFERENCE.read_text(encoding='utf-8'))
    if reference['SourceChecksums'] != hashes or not reference['NominalArgmaxMetricsReproduced']:
        raise ValueError('Reference integrity mismatch.')
    results, reports, matrices, folds, refs = runExperiment(train, valid)
    verifyReference(refs, folds, reference)
    if any(baseline.checksum(baseline.dataFolder / baseline.sourceFiles[name][0]) != value for name, value in hashes.items()) or baseline.checksum(REFERENCE) != referenceHash:
        raise ValueError('Source or reference changed during execution.')
    comparison = [r for r in results if r['Protocol'] != 'SeverityGroupCV']
    summary = dict(Experiment='DevelopmentConfidenceReferral', SourceChecksums=hashes,
                   CostSensitiveReferenceSHA256=referenceHash, NominalArgmaxMetricsReproduced=True,
                   TrainingRecords=len(train), ValidationRecords=len(valid), DevelopmentRecords=len(development),
                   DevelopmentGroups=int(development[baseline.groupColumn].nunique()), SeverityMapping=baseline.levelMapping,
                   RandomSeed=baseline.seed, ScikitLearnVersion=sklearn.__version__, Models=list(MODELS), Thresholds=list(THRESHOLDS),
                   ScoreDefinition='Maximum uncalibrated model-estimated class probability',
                   Policy='Keep argmax prediction if maximum score >= threshold; otherwise refer to staff',
                   ProbabilityCalibrationPerformed=False, HumanReviewOutcomesObserved=False,
                   WeightedScoresMayNotRepresentPopulationProbabilities=True,
                   StaffWorkloadDefinition='Number of deferred records; not measured staff time',
                   RetainedMacroF1Definition='All four severity labels included; absent classes have zero F1; undefined when no records retained',
                   ResidualRiskDefinition='Automated errors relative to source labels; deferred records remain unresolved',
                   ThresholdsExploratoryNotInstitutionalPolicy=True, FinalThresholdSelected=False,
                   EveryDevelopmentRecordValidatedOnce=True, FoldSummaries=folds,
                   IndependentTestAccessed=False, ReviewLabelsUsed=False, ExternalDataUsed=False, LabelsModified=False, SourceFilesUnchanged=True,
                   EvaluationScope='Exploratory development-only; scores are not calibrated operational risk estimates', Comparison=comparison)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='ConfidenceStage-', dir=OUTPUT.parent) as tmp:
        folder = Path(tmp) / 'complete'
        folder.mkdir()
        for filename, rows in [('ConfidenceComparison.csv', comparison), ('ConfidenceResults.csv', results),
                               ('ConfidenceBySeverity.csv', reports), ('ConfidenceReferralMatrices.csv', matrices), ('ConfidenceFoldSummary.csv', folds)]:
            pd.DataFrame(rows).to_csv(folder / filename, index=False)
        saveFigures(comparison, folder)
        (folder / 'ConfidenceSummary.json').write_text(json.dumps(summary, indent=4, allow_nan=False), encoding='utf-8')
        if OUTPUT.exists():
            raise FileExistsError('Output already exists.')
        folder.rename(OUTPUT)
    print('STUDENT COMPLAINT AI - CONFIDENCE-BASED SEVERITY REFERRAL')
    print(pd.DataFrame(comparison)[['Protocol', 'Model', 'Threshold', 'AutomatedRecords', 'DeferredRecords', 'RetainedAccuracy', 'ResidualAutomatedUnderprioritised']].to_string(index=False))
    print('\nCompleted. Nominal baselines reproduced; source files unchanged; no held-out test data accessed.')
    print('Aggregate results saved to:', OUTPUT)


if __name__ == '__main__':
    main()
