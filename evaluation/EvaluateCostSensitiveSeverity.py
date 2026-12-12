"""Development-only cost-sensitive severity decision experiment.

Fit the existing nominal TF-IDF models once per partition and compare their
argmax decisions with asymmetric ordinal expected-cost decisions. This tests
an inference-time decision policy, not a new cost-sensitive training loss.
No held-out test records or diagnostic review annotations are used.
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
from sklearn.model_selection import StratifiedGroupKFold
from evaluation import EvaluateSeverityBaselines as baseline

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'results' / 'severityCostSensitive'
REFERENCE = ROOT / 'results' / 'severityOrdinal' / 'OrdinalSeveritySummary.json'
MODELS = ('TFIDFLogistic', 'WeightedTFIDFLogistic')
POLICIES = ('Argmax', 'Cost1', 'Cost2', 'Cost4')
LEVELS = baseline.levels


def costMatrix(multiplier):
    """Rows are actual severity; columns are proposed decisions."""
    distance = np.arange(4)[:, None] - np.arange(4)[None, :]
    return np.maximum(distance, 0) * multiplier + np.maximum(-distance, 0)


def decide(probabilities, policy):
    """Use training-model scores only. Resolve cost ties toward higher severity."""
    p = np.asarray(probabilities, dtype=float)
    if p.ndim != 2 or p.shape[1] != 4 or not np.isfinite(p).all() or (p < 0).any() or not np.allclose(p.sum(axis=1), 1):
        raise ValueError('Invalid probability matrix.')
    if policy == 'Argmax':
        return p.argmax(axis=1)
    if policy not in POLICIES:
        raise ValueError('Unknown policy.')
    expected = p @ costMatrix(int(policy[-1]))
    return 3 - expected[:, ::-1].argmin(axis=1)


def runExperiment(train, valid):
    """Return fixed-split and pooled group CV metrics, never individual rows."""
    development = pd.concat([train, valid], ignore_index=True)
    actual = development[baseline.severityColumn].map(baseline.levelMapping).to_numpy()
    keys = [(model, policy) for model in MODELS for policy in POLICIES]
    pooled = {key: np.full(len(development), -1, dtype=int) for key in keys}
    visits = np.zeros(len(development), dtype=int)
    results, reports, matrices, folds = [], [], [], []

    def record(y, pred, model, policy, protocol, fold):
        method = f'{model}-{policy}'
        row, report, matrix = baseline.evaluate(y, pred, method, protocol, fold)
        low = y == 0
        serious = y >= 2
        nonserious = y < 2
        row.update(Model=model, Policy=policy,
                   LowRecall=float((pred[low] == 0).mean()),
                   SignificantUnderprioritisationPercent=100 * row['HighOrUrgentPredictedBelowHigh'] / int(serious.sum()),
                   LowMediumSupport=int(nonserious.sum()),
                   LowMediumPredictedHighUrgent=int((nonserious & (pred >= 2)).sum()),
                   SignificantOverprioritisationPercent=100 * float((pred[nonserious] >= 2).mean()),
                   PredictedUrgent=int((pred == 3).sum()),
                   UrgentPrecision=float(((pred == 3) & (y == 3)).sum() / (pred == 3).sum()) if (pred == 3).any() else 0.0,
                   MeanCommonCost2=float(costMatrix(2)[y, pred].mean()),
                   MeanCommonCost4=float(costMatrix(4)[y, pred].mean()))
        results.append(row)
        reports.extend(report)
        matrices.extend(matrix)

    def partition(a, b, protocol, fold, ids=None):
        if set(a[baseline.groupColumn]) & set(b[baseline.groupColumn]) or set(a['ComparisonText']) & set(b['ComparisonText']):
            raise ValueError('Group or text leakage detected.')
        if any(set(part[baseline.severityColumn]) != set(LEVELS) for part in (a, b)):
            raise ValueError('All severity levels must occur in each partition.')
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
            probabilities = estimator.predict_proba(b[baseline.textColumn].tolist())
            for policy in POLICIES:
                prediction = decide(probabilities, policy)
                record(y, prediction, model, policy, protocol, fold)
                if ids is not None:
                    pooled[(model, policy)][ids] = prediction

    partition(train, valid, 'FixedDevelopmentSplit', 0)
    splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=baseline.seed)
    for fold, (a, b) in enumerate(splitter.split(development, actual, groups=development[baseline.groupColumn]), 1):
        x, z = development.iloc[a], development.iloc[b]
        visits[b] += 1
        folds.append(dict(Fold=fold, TrainingRecords=len(x), ValidationRecords=len(z),
                          TrainingGroups=int(x[baseline.groupColumn].nunique()), ValidationGroups=int(z[baseline.groupColumn].nunique()),
                          GroupOverlap=len(set(x[baseline.groupColumn]) & set(z[baseline.groupColumn])),
                          TextOverlap=len(set(x['ComparisonText']) & set(z['ComparisonText'])),
                          TrainingLevelsPresent=int(x[baseline.severityColumn].nunique()),
                          ValidationLevelsPresent=int(z[baseline.severityColumn].nunique())))
        partition(x, z, 'SeverityGroupCV', fold, b)
    if not np.all(visits == 1):
        raise ValueError('Each development record must be evaluated once in CV.')
    for (model, policy), pred in pooled.items():
        if (pred < 0).any():
            raise ValueError('Missing prediction.')
        record(actual, pred, model, policy, 'PooledSeverityGroupCV', 0)
    return results, reports, matrices, folds


def verifyReference(results, folds, reference):
    """Verify nominal argmax results reproduce the preceding experiment."""
    if folds != reference['FoldSummaries']:
        raise ValueError('Severity CV folds differ from ordinal reference.')
    saved = {(r['Protocol'], r['Method']): r for r in reference['Comparison']}
    count = 0
    for row in results:
        if row['Policy'] != 'Argmax' or row['Protocol'] == 'SeverityGroupCV':
            continue
        old = saved[(row['Protocol'], row['Model'])]
        for metric in ('Records', 'CorrectPredictions', 'Accuracy', 'MacroPrecision', 'MacroRecall', 'MacroF1', 'WeightedF1', 'OrdinalMAE', 'UrgentRecall', 'LowRecall', 'HighOrUrgentPredictedBelowHigh'):
            if not np.isclose(row[metric], old[metric], rtol=0, atol=1e-10):
                raise ValueError(f'Baseline metric mismatch: {row["Method"]}, {metric}')
        count += 1
    if count != 4:
        raise ValueError('Expected four reference comparisons.')


def saveFigure(comparison, folder):
    """Show the trade-off between missed serious cases and false escalation."""
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for model, colour, marker in zip(MODELS, ('#345E80', '#B77936'), ('o', 's')):
        rows = [r for r in comparison if r['Protocol'] == 'PooledSeverityGroupCV' and r['Model'] == model]
        x = [r['SignificantOverprioritisationPercent'] for r in rows]
        y = [r['SignificantUnderprioritisationPercent'] for r in rows]
        ax.plot(x, y, marker=marker, color=colour, label=model)
        for a, b, row in zip(x, y, rows):
            ax.annotate(row['Policy'], (a, b), xytext=(4, 5), textcoords='offset points', fontsize=8)
    ax.set(xlabel='Low/Medium predicted High/Urgent (%)', ylabel='High/Urgent predicted Low/Medium (%)',
           title='Cost-sensitive severity decisions — pooled group CV')
    ax.grid(alpha=.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(folder / 'CostSensitiveTradeoff.png', dpi=220)
    plt.close(fig)


def main():
    if OUTPUT.exists():
        raise FileExistsError(f'Results already exist: {OUTPUT}. Preserve them before rerunning.')
    sources, hashes = baseline.loadSources(baseline.dataFolder, baseline.sourceFiles)
    train, valid, removed = baseline.restoreSeverity(sources)
    development = pd.concat([train, valid], ignore_index=True)
    if (len(train), len(valid), len(development), development[baseline.groupColumn].nunique(), removed) != (214, 54, 268, 153, 5):
        raise ValueError('Unexpected development coverage.')
    referenceHash = baseline.checksum(REFERENCE)
    reference = json.loads(REFERENCE.read_text(encoding='utf-8'))
    if reference['SourceChecksums'] != hashes or not reference['BaselineMetricsReproduced']:
        raise ValueError('Reference integrity mismatch.')
    results, reports, matrices, folds = runExperiment(train, valid)
    verifyReference(results, folds, reference)
    if any(baseline.checksum(baseline.dataFolder / baseline.sourceFiles[name][0]) != value for name, value in hashes.items()) or baseline.checksum(REFERENCE) != referenceHash:
        raise ValueError('Source or reference changed during execution.')
    comparison = [r for r in results if r['Protocol'] != 'SeverityGroupCV']
    summary = dict(Experiment='DevelopmentCostSensitiveSeverity', SourceChecksums=hashes,
                   OrdinalReferenceSHA256=referenceHash, NominalArgmaxMetricsReproduced=True,
                   TrainingRecords=len(train), ValidationRecords=len(valid), DevelopmentRecords=len(development),
                   DevelopmentGroups=int(development[baseline.groupColumn].nunique()), SeverityMapping=baseline.levelMapping,
                   RandomSeed=baseline.seed, ScikitLearnVersion=sklearn.__version__, Models=list(MODELS), Policies=list(POLICIES),
                   CostMatrices={p: costMatrix(int(p[-1])).tolist() for p in POLICIES if p != 'Argmax'},
                   CostMatrixOrientation='Rows actual, columns predicted', CostDefinition='Ordinal distance; underestimation weighted by 1, 2 or 4; overestimation weighted by 1',
                   CostRatiosAreExploratoryNotInstitutionalPolicy=True, DecisionRule='Minimum model-estimated expected cost; ties favour higher severity; argmax ties favour lower severity',
                   ProbabilityCalibrationPerformed=False, WeightedScoresMayNotRepresentPopulationProbabilities=True,
                   CommonCostDefinition='All methods evaluated with identical realised Cost2 and Cost4 matrices for comparable costs',
                   EveryDevelopmentRecordValidatedOnce=True, FoldSummaries=folds, IndependentTestAccessed=False,
                   ReviewLabelsUsed=False, ExternalDataUsed=False, LabelsModified=False, SourceFilesUnchanged=True,
                   EvaluationScope='Exploratory development-only; source annotations are not verified operational risk', Comparison=comparison)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='CostStage-', dir=OUTPUT.parent) as tmp:
        folder = Path(tmp) / 'complete'
        folder.mkdir()
        for filename, rows in [('CostSensitiveComparison.csv', comparison), ('CostSensitiveResults.csv', results), ('CostSensitiveReport.csv', reports), ('CostSensitiveConfusionMatrices.csv', matrices), ('CostSensitiveFoldSummary.csv', folds)]:
            pd.DataFrame(rows).to_csv(folder / filename, index=False)
        saveFigure(comparison, folder)
        (folder / 'CostSensitiveSummary.json').write_text(json.dumps(summary, indent=4, allow_nan=False), encoding='utf-8')
        if OUTPUT.exists():
            raise FileExistsError('Output already exists.')
        folder.rename(OUTPUT)
    print('STUDENT COMPLAINT AI - COST-SENSITIVE SEVERITY')
    print(pd.DataFrame(comparison)[['Protocol', 'Method', 'MacroF1', 'UrgentRecall', 'SignificantUnderprioritisationPercent', 'SignificantOverprioritisationPercent', 'MeanCommonCost2']].to_string(index=False))
    print('\nCompleted. Nominal baselines reproduced; source files unchanged; no held-out test data accessed.')
    print('Aggregate results saved to:', OUTPUT)


if __name__ == '__main__':
    main()
