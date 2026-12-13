"""Development-only transformer severity referral experiment.

Reuse the fixed-split severity checkpoints and repeat the six CV fits because
previous fold logits and weights were not retained. Only aggregate metrics
are exported. No held-out records, review annotations or original weights
are modified. New CV fits are replication runs, not the original fits.
"""
from pathlib import Path
import gc
import json
import tempfile
import math

import numpy as np
import pandas as pd
import torch
import sklearn
import transformers
import accelerate
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.utils.class_weight import compute_class_weight
from transformers import AutoModelForSequenceClassification, AutoTokenizer, TrainingArguments, set_seed
from evaluation import EvaluateSeverityBaselines as baseline
from evaluation import EvaluateSeverityConfidence as confidence
from training import TrainSeverityClassifier as severity

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'results' / 'severityTransformerConfidence'
REFERENCE = ROOT / 'results' / 'severityTransformer' / 'SeverityTransformerSummary.json'
CLASSICAL = ROOT / 'results' / 'severityConfidence' / 'ConfidenceSummary.json'
METHODS = tuple(severity.METHODS)
THRESHOLDS = confidence.THRESHOLDS


def scorePartition(train, valid, tokenizer, method, protocol, fold, scratch):
    """Use verified fixed weights or fit a fresh five-epoch fold model."""
    name = f'{protocol}Fold{fold}{method}'
    print(name, flush=True)
    set_seed(severity.SEED)
    fixed = protocol == 'FixedDevelopmentSplit'
    trainSet = severity.ComplaintDataset(train, tokenizer)
    validSet = severity.ComplaintDataset(valid, tokenizer)
    if trainSet.truncated or validSet.truncated:
        raise ValueError('Unexpected token truncation.')
    yTrain = trainSet.labels.numpy()
    actual = validSet.labels.numpy()
    if set(yTrain) != set(range(4)) or set(actual) != set(range(4)):
        raise ValueError('Missing severity level.')
    weights = np.ones(4, dtype=np.float32)
    if method == 'WeightedDistilBERT':
        weights = compute_class_weight(class_weight='balanced', classes=np.arange(4), y=yTrain)
    sourceHash = None
    source = None
    if fixed:
        previous = json.loads((REFERENCE.parent / f'{name}Training.json').read_text(encoding='utf-8'))
        source = severity.MODELS / name / 'final'
        sourceHash = baseline.checksum(source / 'model.safetensors')
        if sourceHash != previous['ModelWeightSHA256']:
            raise ValueError('Fixed model checksum differs from original experiment.')
        model = AutoModelForSequenceClassification.from_pretrained(str(source), local_files_only=True, trust_remote_code=False)
        if model.config.label2id != severity.MAPPING:
            raise ValueError('Unexpected saved severity label mapping.')
        fixedTokenizer = AutoTokenizer.from_pretrained(str(source), local_files_only=True, trust_remote_code=False)
        fixedValid = severity.ComplaintDataset(valid, fixedTokenizer)
        if set(fixedValid.inputs) != set(validSet.inputs) or any(not torch.equal(fixedValid.inputs[k], validSet.inputs[k]) for k in validSet.inputs):
            raise ValueError('Fixed tokenizer differs on validation inputs.')
    else:
        model = AutoModelForSequenceClassification.from_pretrained(
            severity.PRETRAINED, revision=severity.REVISION, local_files_only=True,
            trust_remote_code=False, num_labels=4, label2id=severity.MAPPING,
            id2label={v: k for k, v in severity.MAPPING.items()})
    args = TrainingArguments(output_dir=str(scratch / name), num_train_epochs=severity.EPOCHS,
        per_device_train_batch_size=severity.BATCH, per_device_eval_batch_size=severity.BATCH,
        learning_rate=2e-5, weight_decay=0.01, warmup_ratio=0.0,
        lr_scheduler_type='linear', optim='adamw_torch', fp16=True,
        seed=severity.SEED, data_seed=severity.SEED, gradient_accumulation_steps=1,
        logging_strategy='epoch', logging_nan_inf_filter=False, eval_strategy='no',
        save_strategy='no', load_best_model_at_end=False, report_to='none',
        dataloader_num_workers=0, disable_tqdm=False, save_safetensors=True)
    trainer = severity.SeverityTrainer(model=model, args=args, train_dataset=trainSet,
                                      processing_class=tokenizer, weights=weights)
    if trainer.args.device.type != 'cuda':
        raise RuntimeError('Expected CUDA device.')
    events = []
    runtime = None
    if not fixed:
        trained = trainer.train()
        runtime = float(trained.metrics['train_runtime'])
        if not math.isfinite(float(trained.metrics['train_loss'])):
            raise RuntimeError('Non-finite training loss.')
        _, events = severity.auditTrainingHistory(trainer.state.log_history)
    with torch.no_grad():
        if any(not torch.isfinite(p).all().item() for p in model.parameters()):
            raise RuntimeError('Non-finite model parameter.')
    result = trainer.predict(validSet)
    logits = np.asarray(result.predictions, dtype=np.float64)
    if not np.array_equal(result.label_ids, actual) or logits.shape != (len(valid), 4) or not np.isfinite(logits).all():
        raise RuntimeError('Invalid evaluation logits or label order.')
    scores = np.exp(logits - logits.max(axis=1, keepdims=True))
    scores /= scores.sum(axis=1, keepdims=True)
    if fixed and baseline.checksum(source / 'model.safetensors') != sourceHash:
        raise RuntimeError('Original model changed.')
    run = dict(Protocol=protocol, Fold=fold, Model=method, TrainingPerformed=not fixed,
               TrainingRecords=len(train), ValidationRecords=len(valid), TrainingSeconds=runtime,
               FixedWeightSHA256=sourceHash, LoggedNonFiniteGradientNorms=len(events), GradientEvents=events)
    del result, trainer, model, trainSet, validSet
    gc.collect()
    torch.cuda.empty_cache()
    return scores, run


def main():
    if OUTPUT.exists():
        raise FileExistsError(f'Preserve existing results before rerunning: {OUTPUT}')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required for comparable fold replication.')
    sources, hashes = baseline.loadSources(baseline.dataFolder, baseline.sourceFiles)
    train, valid, removed = baseline.restoreSeverity(sources)
    development = pd.concat([train, valid], ignore_index=True)
    if (len(train), len(valid), len(development), development[baseline.groupColumn].nunique(), removed) != (214, 54, 268, 153, 5):
        raise ValueError('Unexpected development coverage.')
    refHash, classicalHash = baseline.checksum(REFERENCE), baseline.checksum(CLASSICAL)
    ref = json.loads(REFERENCE.read_text(encoding='utf-8'))
    classical = json.loads(CLASSICAL.read_text(encoding='utf-8'))
    for item in (ref, classical):
        if item['SourceChecksums'] != hashes or item['IndependentTestAccessed'] is not False or item['SeverityMapping'] != severity.MAPPING or item['RandomSeed'] != severity.SEED:
            raise ValueError('Reference protocol mismatch.')
    for field, value in [('PyTorch', torch.__version__), ('Transformers', transformers.__version__), ('Accelerate', accelerate.__version__), ('ScikitLearn', sklearn.__version__)]:
        if ref[field] != value:
            raise ValueError(f'Environment mismatch: {field}: {value} versus {ref[field]}')
    if list(THRESHOLDS) != classical['Thresholds']:
        raise ValueError('Thresholds differ from classical experiment.')
    actual = development[baseline.severityColumn].map(severity.MAPPING).to_numpy()
    splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=severity.SEED)
    partitions = list(splitter.split(development, actual, groups=development[baseline.groupColumn]))
    visits = np.zeros(len(development), dtype=int)
    folds = []
    for fold, (a, b) in enumerate(partitions, 1):
        x, z = development.iloc[a], development.iloc[b]
        row = dict(Fold=fold, TrainingRecords=len(x), ValidationRecords=len(z),
                   TrainingGroups=int(x[baseline.groupColumn].nunique()), ValidationGroups=int(z[baseline.groupColumn].nunique()),
                   GroupOverlap=len(set(x[baseline.groupColumn]) & set(z[baseline.groupColumn])), TextOverlap=len(set(x.ComparisonText) & set(z.ComparisonText)),
                   TrainingLevelsPresent=int(x[baseline.severityColumn].nunique()), ValidationLevelsPresent=int(z[baseline.severityColumn].nunique()))
        if row['GroupOverlap'] or row['TextOverlap']:
            raise ValueError('Leakage detected.')
        visits[b] += 1
        folds.append(row)
    if not np.all(visits == 1) or folds != ref['FoldSummaries'] or folds != classical['FoldSummaries']:
        raise ValueError('Fold mismatch.')
    tokenizer = AutoTokenizer.from_pretrained(severity.PRETRAINED, revision=severity.REVISION, local_files_only=True, trust_remote_code=False)
    results, reports, matrices, runs, reproduction = [], [], [], [], []
    old = {(r['Protocol'], r['Fold'], r['Method']): r for r in ref['Results']}
    def record(y, p, groups, method, protocol, fold):
        metrics, _, _ = baseline.evaluate(y, p.argmax(axis=1), method, protocol, fold)
        saved = old[(protocol, fold, method)]
        checks = ('Records', 'CorrectPredictions', 'Accuracy', 'MacroF1', 'OrdinalMAE', 'UrgentRecall', 'HighOrUrgentPredictedBelowHigh')
        match = all(np.isclose(metrics[k], saved[k], rtol=0, atol=1e-10) for k in checks)
        reproduction.append(dict(Protocol=protocol, Fold=fold, Model=method, AggregateMetricsMatch=bool(match), OriginalMacroF1=saved['MacroF1'], CurrentMacroF1=metrics['MacroF1'], OriginalCorrect=saved['CorrectPredictions'], CurrentCorrect=metrics['CorrectPredictions']))
        for threshold in THRESHOLDS:
            row, byLevel, matrix = confidence.measure(y, p, groups, method, protocol, fold, threshold)
            results.append(row); reports.extend(byLevel); matrices.extend(matrix)
    with tempfile.TemporaryDirectory(prefix='SeverityConfidenceTraining-') as temp:
        scratch = Path(temp)
        for method in METHODS:
            p, run = scorePartition(train, valid, tokenizer, method, 'FixedDevelopmentSplit', 0, scratch)
            runs.append(run)
            record(valid[baseline.severityColumn].map(severity.MAPPING).to_numpy(), p, valid[baseline.groupColumn], method, 'FixedDevelopmentSplit', 0)
            pooled = np.full((len(development), 4), np.nan)
            for fold, (a, b) in enumerate(partitions, 1):
                p, run = scorePartition(development.iloc[a], development.iloc[b], tokenizer, method, 'SeverityGroupCV', fold, scratch)
                runs.append(run); pooled[b] = p
                record(actual[b], p, development.iloc[b][baseline.groupColumn], method, 'SeverityGroupCV', fold)
            if not np.isfinite(pooled).all():
                raise ValueError('Missing out-of-fold predictions.')
            record(actual, pooled, development[baseline.groupColumn], method, 'PooledSeverityGroupCV', 0)
    if any(baseline.checksum(baseline.dataFolder / baseline.sourceFiles[n][0]) != h for n,h in hashes.items()) or baseline.checksum(REFERENCE) != refHash or baseline.checksum(CLASSICAL) != classicalHash:
        raise RuntimeError('Source or reference changed.')
    comparison = [r for r in results if r['Protocol'] != 'SeverityGroupCV']
    combined = classical['Comparison'] + comparison
    summary = dict(Experiment='TransformerSeverityConfidence', SourceChecksums=hashes, TransformerReferenceSHA256=refHash,
                   ClassicalReferenceSHA256=classicalHash, TrainingRecords=len(train), ValidationRecords=len(valid), DevelopmentRecords=len(development),
                   DevelopmentGroups=153, SeverityMapping=severity.MAPPING, RandomSeed=severity.SEED, Models=list(METHODS), Thresholds=list(THRESHOLDS),
                   FoldSummaries=folds, FixedModelsReused=True, CVFitsRepeated=6, OriginalFoldScoresAvailable=False,
                   Reproduction= reproduction, AllComparedAggregateMetricsMatch=all(r['AggregateMetricsMatch'] for r in reproduction), TrainingRuns=runs,
                   ProbabilityCalibrationPerformed=False, HumanReviewOutcomesObserved=False, FinalThresholdSelected=False,
                   IndependentTestAccessed=False, ReviewLabelsUsed=False, LabelsModified=False, SourceFilesUnchanged=True,
                   EvaluationScope='Exploratory development replication; aggregate metric agreement does not prove prediction identity; deferred cases unresolved', Comparison=comparison)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='TransformerConfidenceStage-', dir=OUTPUT.parent) as temp:
        folder = Path(temp) / 'complete'; folder.mkdir()
        for filename, rows in [('TransformerConfidenceComparison.csv', comparison), ('CombinedConfidenceComparison.csv', combined), ('TransformerConfidenceResults.csv', results), ('TransformerConfidenceBySeverity.csv', reports), ('TransformerConfidenceMatrices.csv', matrices), ('TransformerConfidenceReproduction.csv', reproduction), ('TransformerConfidenceFolds.csv', folds)]:
            pd.DataFrame(rows).to_csv(folder / filename, index=False)
        frame = pd.DataFrame(combined); frame = frame[frame.Protocol == 'PooledSeverityGroupCV']
        for metric, label, filename in [('RetainedAccuracy','Retained accuracy (%)','CombinedCoverageAccuracy.png'), ('ResidualUnderprioritisationRateAllSerious','Residual under-prioritisation / all serious (%)','CombinedCoverageUndertriage.png')]:
            fig, ax = plt.subplots(figsize=(9,5.5))
            for method, part in frame.groupby('Model'):
                part = part.sort_values('Threshold')
                ax.plot(part.AutomatedCoverage*100, pd.to_numeric(part[metric])*100, marker='o', label=method)
            ax.set(xlabel='Automated coverage (%)', ylabel=label, title='Severity referral — pooled group CV'); ax.grid(alpha=.2); ax.legend(); fig.tight_layout(); fig.savefig(folder/filename,dpi=220); plt.close(fig)
        (folder/'TransformerConfidenceSummary.json').write_text(json.dumps(summary,indent=4,allow_nan=False),encoding='utf-8')
        if OUTPUT.exists():
            raise FileExistsError('Output already exists.')
        folder.rename(OUTPUT)
    print(pd.DataFrame(comparison)[['Protocol','Model','Threshold','AutomatedRecords','DeferredRecords','RetainedAccuracy','ResidualAutomatedUnderprioritised']].to_string(index=False))
    print('All original aggregate metrics reproduced:', summary['AllComparedAggregateMetricsMatch'])
    print('Completed. No held-out test access. Results:', OUTPUT)


if __name__ == '__main__':
    main()
