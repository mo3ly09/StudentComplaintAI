"""StudentComplaintAI — development-only primary department routing baselines.

Compare a global majority reference, category-to-department mapping with
known categories (diagnostic only), a predicted-category mapping proxy, and
text-only logistic regression. The original held-out files are never opened.
All outputs contain aggregate metrics, not complaint text or group IDs.
"""
from pathlib import Path
import hashlib
import json
import unicodedata
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/processed'
OUTPUT = ROOT / 'results/departmentRouting'
SOURCES = {
    'DevelopmentPool': ('trainPool.csv', 'c5045648cbd3d19bc563d7b28312e67779d67c0d4e49bfebef9f25335f0629f7', 273),
    'Training': ('train.csv', '00ecdc09e1e0eda155b857023eb748e2995928ef7933aeeaa8d32439a62f47d2', 214),
    'Validation': ('validation.csv', 'd6ef4031d278e3f38bb2c7d5e121169851bf39fa6bf55e5f313a431a91c52589', 54),
}
TEXT, GROUP, CAT, DEPT = 'Complaint_Description', 'Complaint_Group_ID', 'Category', 'Primary_Department'
KEY = 'ComparisonText'
DEPARTMENTS = sorted(['Maintenance', 'IT', 'Department Head', 'Transport & Parking', 'Finance',
                      'Student Welfare', 'Library', 'Proctorial', 'Registrar', 'Canteen'])
CATEGORIES = ['Academic', 'Administrative', 'Finance', 'Infrastructure', 'Technical']
METHODS = ['MajorityDepartment', 'KnownCategoryMapping', 'PredictedCategoryMapping',
           'TFIDFLogistic', 'WeightedTFIDFLogistic']
SEED = 42


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalise(text):
    return ' '.join(unicodedata.normalize('NFC', str(text)).casefold().split())


def loadDevelopment():
    """Restore routing labels using the same text/group/category keys as severity."""
    sources = {}
    for name, (filename, digest, size) in SOURCES.items():
        path = DATA / filename
        if checksum(path) != digest:
            raise ValueError(f'{name}: source checksum mismatch')
        frame = pd.read_csv(path, dtype=str, keep_default_na=False)
        columns = [TEXT, GROUP, CAT] + ([DEPT] if name == 'DevelopmentPool' else [])
        if len(frame) != size or not set(columns).issubset(frame.columns):
            raise ValueError(f'{name}: unexpected structure')
        if any(frame[c].str.strip().eq('').any() for c in columns):
            raise ValueError(f'{name}: blank required fields')
        frame[KEY] = frame[TEXT].map(normalise)
        sources[name] = frame
    pool = sources['DevelopmentPool']
    if set(pool[CAT]) != set(CATEGORIES) or set(pool[DEPT]) != set(DEPARTMENTS):
        raise ValueError('Unexpected category or department labels')
    for col in [CAT, GROUP, DEPT]:
        if (pool.groupby(KEY)[col].nunique() > 1).any():
            raise ValueError(f'Conflicting duplicate annotation: {col}')
    unique = pool.drop_duplicates(KEY, keep='first')
    if (unique.groupby(GROUP)[DEPT].nunique() > 1).any():
        raise ValueError('Department disagreement within a complaint group')
    keys = [KEY, GROUP, CAT]
    parts = []
    for name in ['Training', 'Validation']:
        part = sources[name]
        if part[KEY].duplicated().any():
            raise ValueError(f'{name}: repeated text')
        original = part[DEPT].tolist() if DEPT in part else None
        part = part.drop(columns=[DEPT], errors='ignore').merge(unique[keys + [DEPT]], on=keys,
                           how='left', validate='one_to_one', sort=False)
        if part[DEPT].isna().any() or (original is not None and original != part[DEPT].tolist()):
            raise ValueError(f'{name}: routing label reconstruction failed')
        parts.append(part)
    train, valid = parts
    verifySeparation(train, valid)
    if set(train[KEY]) | set(valid[KEY]) != set(unique[KEY]):
        raise ValueError('Restored splits do not cover development pool')
    development = pd.concat(parts, ignore_index=True)
    if (len(pool)-len(unique), len(train), len(valid), development[GROUP].nunique()) != (5,214,54,153):
        raise ValueError('Unexpected split counts')
    return train, valid


def verifySeparation(train, valid):
    if set(train[GROUP]) & set(valid[GROUP]) or set(train[KEY]) & set(valid[KEY]):
        raise ValueError('Group or exact-text overlap detected')


def majority(values):
    """Deterministic lexical tie breaking."""
    counts = pd.Series(values).value_counts()
    return sorted(counts[counts == counts.max()].index)[0]


def createModel(weighted):
    return Pipeline([
        ('tfidf', TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True, max_features=10000)),
        ('classifier', LogisticRegression(C=1.0, max_iter=2000, random_state=SEED,
                                          class_weight='balanced' if weighted else None))])


def predict(train, valid):
    """All fitted mappings and feature extraction are training-only."""
    fallback = majority(train[DEPT])
    mapping = {category: majority(part[DEPT]) for category, part in train.groupby(CAT)}
    categoryModel = createModel(True)
    categoryModel.fit(train[TEXT], train[CAT])
    predictedCategories = categoryModel.predict(valid[TEXT])
    results = {
        'MajorityDepartment': np.repeat(fallback, len(valid)),
        'KnownCategoryMapping': np.array([mapping.get(c, fallback) for c in valid[CAT]]),
        'PredictedCategoryMapping': np.array([mapping.get(c, fallback) for c in predictedCategories]),
    }
    for method, weighted in [('TFIDFLogistic', False), ('WeightedTFIDFLogistic', True)]:
        model = createModel(weighted)
        model.fit(train[TEXT], train[DEPT])
        results[method] = model.predict(valid[TEXT])
    return results, mapping, fallback


def evaluate(train, valid):
    """Evaluate fixed and pooled out-of-fold predictions on ten known labels.

    Missing labels in training are recorded; they are not removed from the
    validation denominator. The known-category mapping uses oracle labels
    and is not a deployable end-to-end model.
    """
    development = pd.concat([train, valid], ignore_index=True)
    results, reports, matrices, foldRows, coverage, maps = [], [], [], [], [], []
    def record(y, prediction, method, protocol, fold):
        y, prediction = np.asarray(y), np.asarray(prediction)
        if not set(y).issubset(DEPARTMENTS) or not set(prediction).issubset(DEPARTMENTS):
            raise ValueError('Unexpected target or prediction')
        matrix = confusion_matrix(y, prediction, labels=DEPARTMENTS)
        supported = sorted(set(y))
        results.append({'Protocol': protocol, 'Fold': fold, 'Method': method, 'Records': len(y),
                        'Correct': int((y == prediction).sum()), 'Accuracy': float(accuracy_score(y, prediction)),
                        'MacroF1AllTen': float(f1_score(y, prediction, labels=DEPARTMENTS, average='macro', zero_division=0)),
                        'MacroF1Supported': float(f1_score(y, prediction, labels=supported, average='macro', zero_division=0)),
                        'WeightedF1': float(f1_score(y, prediction, labels=DEPARTMENTS, average='weighted', zero_division=0)),
                        'ActualDepartmentsPresent': len(supported), 'PredictedDepartmentsPresent': len(set(prediction)),
                        'KnownCategoryDiagnosticOnly': method == 'KnownCategoryMapping'})
        report = classification_report(y, prediction, labels=DEPARTMENTS, output_dict=True, zero_division=0)
        for i, label in enumerate(DEPARTMENTS):
            reports.append(dict(Protocol=protocol, Fold=fold, Method=method, Department=label, **report[label]))
            matrices.append(dict(Protocol=protocol, Fold=fold, Method=method, ActualDepartment=label,
                                 **{d:int(matrix[i,j]) for j,d in enumerate(DEPARTMENTS)}))
    def run(a, b, protocol, fold):
        verifySeparation(a, b)
        missing = sorted(set(b[DEPT]) - set(a[DEPT]))
        foldRows.append({'Protocol': protocol, 'Fold': fold, 'TrainingRecords': len(a), 'ValidationRecords': len(b),
                         'TrainingGroups': int(a[GROUP].nunique()), 'ValidationGroups': int(b[GROUP].nunique()),
                         'GroupOverlap': 0, 'TextOverlap': 0, 'MissingTrainingDepartmentsPresentInValidation': '; '.join(missing),
                         'ValidationRecordsWithUnseenTrainingDepartment': int(b[DEPT].isin(missing).sum())})
        for label in DEPARTMENTS:
            for split, part in [('Training', a), ('Validation', b)]:
                subset = part[part[DEPT] == label]
                coverage.append(dict(Protocol=protocol, Fold=fold, Split=split, Department=label,
                                     Records=len(subset), DistinctGroups=int(subset[GROUP].nunique())))
        preds, mapping, fallback = predict(a,b)
        for category in CATEGORIES:
            maps.append(dict(Protocol=protocol, Fold=fold, Category=category,
                             MappedDepartment=mapping.get(category, fallback), UsedGlobalFallback=category not in mapping))
        for method, pred in preds.items():
            record(b[DEPT], pred, method, protocol, fold)
        return preds
    run(train, valid, 'FixedDevelopmentSplit', 0)
    # Department-specific folds; rare departments with only one group cannot
    # appear in every training fold. No group is split to force representation.
    cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED)
    visits = np.zeros(len(development), dtype=int)
    pooled = {method: np.full(len(development), '', dtype=object) for method in METHODS}
    for fold, (a,b) in enumerate(cv.split(development, development[DEPT], groups=development[GROUP]), 1):
        preds = run(development.iloc[a], development.iloc[b], 'DepartmentGroupCV', fold)
        visits[b] += 1
        for method, pred in preds.items(): pooled[method][b] = pred
    if not np.all(visits == 1): raise ValueError('Out-of-fold visit mismatch')
    for method,pred in pooled.items(): record(development[DEPT],pred,method,'PooledDepartmentGroupCV',0)
    return results, reports, matrices, foldRows, coverage, maps


def saveFigure(comparison, output):
    fig, ax = plt.subplots(figsize=(11,5.5))
    labels = ['Majority','Known category\n(diagnostic)','Predicted category\n(proxy)','TF-IDF','Weighted TF-IDF']
    x = np.arange(len(METHODS))
    for offset, protocol, title, colour in [(-.18,'FixedDevelopmentSplit','Fixed validation','#345E80'),
        (.18,'PooledDepartmentGroupCV','Pooled group CV','#368578')]:
        scores = comparison[comparison.Protocol==protocol].set_index('Method').loc[METHODS,'MacroF1AllTen']
        bars = ax.bar(x+offset,scores,.35,label=title,color=colour)
        ax.bar_label(bars,fmt='%.2f',padding=3)
    ax.set_xticks(x,labels); ax.set_ylim(0,1.12); ax.set_ylabel('Macro F1 (all ten labels)')
    ax.set_title('Primary department routing: development-only baselines'); ax.legend(); fig.tight_layout()
    fig.savefig(output/'DepartmentRoutingComparison.png',dpi=220); plt.close(fig)


def main():
    if OUTPUT.exists(): raise FileExistsError('Routing output already exists; preserve it and investigate before rerunning')
    train, valid = loadDevelopment()
    results, reports, matrices, folds, coverage, mappings = evaluate(train,valid)
    if any(checksum(DATA / filename) != digest for filename,digest,_ in SOURCES.values()):
        raise ValueError('Source files changed during experiment')
    comparison = pd.DataFrame(results)
    comparison = comparison[comparison.Protocol.isin(['FixedDevelopmentSplit','PooledDepartmentGroupCV'])]
    summary = dict(Experiment='DevelopmentPrimaryDepartmentRouting', TrainingRecords=len(train), ValidationRecords=len(valid),
                   DevelopmentRecords=len(train)+len(valid), DevelopmentGroups=int(pd.concat([train,valid])[GROUP].nunique()),
                   Departments=DEPARTMENTS, Methods=METHODS, RandomSeed=SEED, ScikitLearnVersion=sklearn.__version__,
                   CrossValidation='3-fold department-stratified group CV; no group or text overlap',
                   EveryRecordValidatedOnce=True, SourceChecksums={k:v[1] for k,v in SOURCES.items()},
                   SourceFilesUnchanged=True, HeldOutAccessed=False, LabelsModified=False, ExternalDataUsed=False,
                   Target='Existing Primary_Department annotation only; not verified institutional routing policy',
                   KnownCategoryMapping='Diagnostic oracle using true broad category, not deployable',
                   PredictedCategoryMapping='Training-only weighted TF-IDF category proxy, not deployed DistilBERT',
                   MacroF1Definition='All ten labels, zero contribution for absent or unpredicted labels; supported-only also reported',
                   FoldSummaries=folds, Results=comparison.to_dict(orient='records'))
    OUTPUT.mkdir(parents=True,exist_ok=False)
    for filename,rows in [('DepartmentRoutingResults.csv',results),('DepartmentRoutingReport.csv',reports),
                          ('DepartmentRoutingMatrices.csv',matrices),('DepartmentRoutingFolds.csv',folds),
                          ('DepartmentRoutingCoverage.csv',coverage),('DepartmentRoutingMappings.csv',mappings)]:
        pd.DataFrame(rows).to_csv(OUTPUT/filename,index=False)
    comparison.to_csv(OUTPUT/'DepartmentRoutingComparison.csv',index=False)
    saveFigure(comparison,OUTPUT)
    (OUTPUT/'DepartmentRoutingSummary.json').write_text(json.dumps(summary,indent=4,allow_nan=False),encoding='utf-8')
    print('STUDENT COMPLAINT AI - PRIMARY DEPARTMENT ROUTING')
    print(comparison[['Protocol','Method','Accuracy','MacroF1AllTen','MacroF1Supported']].to_string(index=False))
    print('\nDevelopment routing completed. No held-out records accessed. Aggregate outputs saved.')


if __name__=='__main__':
    main()
