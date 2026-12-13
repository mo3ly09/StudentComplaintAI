"""StudentComplaintAI — freeze and evaluate the final department routing policy.

Select a research candidate from the existing development evidence before
opening the held-out department labels. Reuse the exact saved fixed-split
weighted DistilBERT checkpoint; never retrain or change the threshold after
held-out scoring. Export only aggregate metrics. All routing decisions remain
subject to authorised staff confirmation.
"""
from pathlib import Path
import argparse
import json
import subprocess
import tempfile

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import confusion_matrix, f1_score

from evaluation import EvaluateDepartmentRouting as base
from evaluation import EvaluateRoutingCandidates as candidates

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / 'results/routingCandidates'
SELECTION = ROOT / 'results/routingSelection'
LOCK = SELECTION / 'RoutingSelection.json'
OUTPUT = ROOT / 'results/routingIndependent'
FIXED = 'FixedDevelopmentSplit'
POOLED = 'PooledDepartmentGroupCV'
HELD = 'HeldOutDepartmentRouting'
METHOD = 'WeightedDistilBERT'
THRESHOLD = 0.2
MIN_ACCURACY = 0.85
LABELS = base.DEPARTMENTS
TEST_HASH = '6ab53a1b7798684c2662007cad63587514cac2384796831499b345ccc5b27dd0'
MODEL_FOLDER = ROOT / 'models/routing/distilbertSeed42/FixedDevelopmentSplitFold0WeightedDistilBERT/final'
MODEL_HASH = 'b96258efed0c134f46b7ab067b1b81b4b7e1d65ea567268e0e82e2d4d469ddaa'
KEYS = ['Protocol', 'Fold', 'Method']
POLICY_KEYS = KEYS + ['Threshold']


def readJson(path):
    return json.loads(path.read_text(encoding='utf-8'))


def writeJson(path, value):
    """Write strict JSON atomically; never silently serialize NaN."""
    payload = json.dumps(value, indent=4, allow_nan=False)
    scratch = path.with_suffix('.tmp')
    scratch.write_text(payload, encoding='utf-8')
    scratch.replace(path)


def records(frame):
    """Use JSON null for genuinely undefined metrics."""
    return json.loads(frame.to_json(orient='records', double_precision=15))


def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT, text=True).strip()


def sourceHashes():
    return {name: spec[1] for name, spec in base.SOURCES.items()}


def verifySources():
    if any(base.checksum(base.DATA / filename) != digest for filename, digest, _ in base.SOURCES.values()):
        raise ValueError('Development source checksum mismatch')


def evidenceHashes():
    """Fingerprint all evidence used to freeze and reproduce the candidate."""
    names = ['RoutingCandidateSummary.json', 'RoutingCandidateComparison.csv',
             'RoutingConfidenceComparison.csv', 'RoutingCandidateMatrices.csv',
             'RoutingCandidateDepartments.csv', 'RoutingTrainingRuns.csv',
             'RoutingBaselineReproduction.csv', 'FixedDevelopmentSplitFold0WeightedDistilBERTTraining.json']
    paths = [EVIDENCE / name for name in names] + [Path(__file__).resolve(),
        Path(base.__file__).resolve(), Path(candidates.__file__).resolve(),
        ROOT / 'training/TrainSeverityClassifier.py']
    return {p.relative_to(ROOT).as_posix(): base.checksum(p) for p in paths}


def modelHashes():
    """Check the original weight fingerprint and freeze all checkpoint assets."""
    if base.checksum(MODEL_FOLDER / 'model.safetensors') != MODEL_HASH:
        raise ValueError('Original routing model weight checksum mismatch')
    if not (MODEL_FOLDER / 'config.json').is_file():
        raise ValueError('Missing checkpoint configuration')
    return {p.relative_to(MODEL_FOLDER).as_posix(): base.checksum(p)
            for p in sorted(MODEL_FOLDER.rglob('*')) if p.is_file()}


def software():
    """Record the inference stack, without reading any complaint data."""
    import torch, transformers, accelerate
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for matched fixed-checkpoint inference')
    return dict(PyTorchVersion=torch.__version__, TransformersVersion=transformers.__version__,
                AccelerateVersion=accelerate.__version__, ScikitLearnVersion=sklearn.__version__,
                GPU=torch.cuda.get_device_name(0))


def rankPolicies(frame):
    """Retrospective development rule; no held-out information is consulted.

    Require at least 85% retained accuracy and nonzero coverage in both
    protocols. Maximise pooled accepted count, then fixed accepted count,
    then pooled retained accuracy and macro F1, with deterministic final ties.
    The 85% floor is an exploratory design choice, not a safety standard.
    """
    expected = {(p, m, t) for p in [FIXED, POOLED] for m in candidates.METHODS for t in candidates.THRESHOLDS}
    actual = set(zip(frame.Protocol, frame.Method, frame.Threshold))
    if len(frame) != len(expected) or actual != expected or not frame.Fold.eq(0).all():
        raise ValueError('Unexpected confidence comparison coverage')
    if not ((frame.Accepted + frame.Deferred == frame.Records).all()
            and (frame.CorrectAccepted + frame.IncorrectAccepted == frame.Accepted).all()
            and (frame[['Accepted','Deferred','CorrectAccepted','IncorrectAccepted','ErrorsDeferred']] >= 0).all().all()):
        raise ValueError('Invalid referral accounting')
    for protocol, n in [(FIXED, 54), (POOLED, 268)]:
        if not frame.loc[frame.Protocol == protocol, 'Records'].eq(n).all():
            raise ValueError('Unexpected reference record count')
    for _, part in frame.groupby(['Protocol','Method']):
        part = part.sort_values('Threshold')
        if part.Accepted.iloc[0] != part.Records.iloc[0] or not (part.IncorrectAccepted + part.ErrorsDeferred).eq(part.IncorrectAccepted.iloc[0]).all():
            raise ValueError('Baseline error accounting mismatch')
        if (part.Accepted.diff().dropna() > 0).any():
            raise ValueError('Coverage increases with threshold')
    if not np.allclose(frame.Coverage, frame.Accepted / frame.Records) or not np.allclose(frame.ReviewRate, frame.Deferred / frame.Records):
        raise ValueError('Coverage mismatch')
    if not np.allclose(frame.RetainedAccuracy, frame.CorrectAccepted / frame.Accepted.replace(0, np.nan), equal_nan=True):
        raise ValueError('Retained accuracy mismatch')
    fixed = frame[frame.Protocol == FIXED].set_index(['Method','Threshold'])
    pooled = frame[frame.Protocol == POOLED].set_index(['Method','Threshold'])
    rank = pd.DataFrame(dict(FixedAccepted=fixed.Accepted, PooledAccepted=pooled.Accepted,
        FixedRetainedAccuracy=fixed.RetainedAccuracy, PooledRetainedAccuracy=pooled.RetainedAccuracy,
        FixedIncorrect=fixed.IncorrectAccepted, PooledIncorrect=pooled.IncorrectAccepted,
        PooledRetainedMacroF1=pooled.RetainedMacroF1AllTen)).reset_index()
    rank['Eligible'] = ((rank.FixedAccepted > 0) & (rank.PooledAccepted > 0) &
        (rank.FixedRetainedAccuracy >= MIN_ACCURACY) & (rank.PooledRetainedAccuracy >= MIN_ACCURACY))
    rank = rank.sort_values(['Eligible','PooledAccepted','FixedAccepted','PooledRetainedAccuracy',
                             'PooledRetainedMacroF1','Method','Threshold'],
                            ascending=[False,False,False,False,False,True,True]).reset_index(drop=True)
    if not rank.Eligible.any():
        raise ValueError('No eligible research candidate')
    return rank


def freeze():
    """Create the pre-test policy lock and selection table; do not open test.csv."""
    if SELECTION.exists() or OUTPUT.exists():
        raise FileExistsError('Selection or held-out attempt already exists; preserve it')
    summary = readJson(EVIDENCE / 'RoutingCandidateSummary.json')
    if (summary['SourceChecksums'] != sourceHashes() or not summary['SourceFilesUnchanged']
            or summary['HeldOutAccessed'] or summary['LabelsModified'] or summary['FinalModelSelected']
            or summary['ProbabilityCalibrationPerformed'] or summary['HumanReviewOutcomesObserved']
            or summary['Departments'] != LABELS or summary['Methods'] != candidates.METHODS
            or summary['Thresholds'] != candidates.THRESHOLDS or summary['ClassicalMatricesMatched'] != 10
            or summary['TransformerTrainingRuns'] != 8 or not summary['EveryRecordValidatedOnce']):
        raise ValueError('Development summary differs from expected protocol')
    versions = software()
    for name in ['PyTorchVersion','TransformersVersion','AccelerateVersion','ScikitLearnVersion']:
        if summary[name] != versions[name]:
            raise ValueError(f'Software version differs: {name}')
    verifySources()
    comp = pd.read_csv(EVIDENCE / 'RoutingCandidateComparison.csv')
    pd.testing.assert_frame_equal(comp, pd.DataFrame(summary['Results'])[comp.columns],
        check_dtype=False, check_exact=False, rtol=1e-9, atol=1e-10)
    policy = pd.read_csv(EVIDENCE / 'RoutingConfidenceComparison.csv')
    rank = rankPolicies(policy)
    winner = rank.iloc[0]
    if (winner.Method, winner.Threshold, int(rank.Eligible.sum())) != (METHOD, THRESHOLD, 9):
        raise ValueError('Selection differs from reviewed development evidence')
    trainRun = readJson(EVIDENCE / 'FixedDevelopmentSplitFold0WeightedDistilBERTTraining.json')
    if (trainRun['ModelWeightSHA256'] != MODEL_HASH or trainRun['ModelFolder'] != MODEL_FOLDER.relative_to(ROOT).as_posix()
            or not trainRun['FinalParametersFinite'] or not trainRun['EvaluationLogitsFinite']
            or trainRun['TrainingRecords'] != 214 or trainRun['TrainingDepartments'] != LABELS):
        raise ValueError('Original fixed-checkpoint metadata mismatch')
    fixed = policy[(policy.Protocol == FIXED) & (policy.Method == METHOD) & policy.Threshold.isin([0., THRESHOLD])]
    chosen = policy[(policy.Method == METHOD) & (policy.Threshold == THRESHOLD)]
    lock = dict(Experiment='RoutingPolicySelection', SelectionRetrospectiveOnDevelopment=True,
        HeldOutRoutingScored=False, HeldOutAccessedByThisStep=False,
        PriorCategoryAndSeverityEvaluationOnSameTestSet=True, SelectedMethod=METHOD, SelectedThreshold=THRESHOLD,
        ComparatorThreshold=0., MinimumRetainedAccuracyBothProtocols=MIN_ACCURACY,
        SelectionRule='Nonzero accepted records and retained accuracy >= 0.85 in both development protocols; maximise pooled accepted count, then fixed accepted count, pooled retained accuracy, pooled retained macro F1, lexical method, lower threshold.',
        ConfigurationsCompared=len(rank), EligibleConfigurations=int(rank.Eligible.sum()),
        DevelopmentResults=records(chosen), FixedPolicyReferences=records(fixed),
        FixedModelReference=records(comp[(comp.Protocol == FIXED) & (comp.Method == METHOD)])[0],
        SourceChecksums=sourceHashes(), EvidenceAndCodeSHA256=evidenceHashes(), Software=versions,
        ModelFolder=MODEL_FOLDER.relative_to(ROOT).as_posix(), ModelWeightSHA256=MODEL_HASH,
        ModelFilesSHA256=modelHashes(), TrainingRecords=214, ValidationRecords=54, ExpectedHeldOutRecords=59,
        ExpectedHeldOutSHA256=TEST_HASH, MaximumTokens=128, BatchSize=8, InferencePrecision='FP16 mixed precision on CUDA',
        TrainingPolicy='Reuse original saved fixed-split checkpoint without retraining or refitting',
        ProbabilityCalibrationPerformed=False, HumanReviewOutcomesObserved=False, OperationalApproval=False,
        DeploymentPolicy='Top-three suggestions for staff; below-threshold cases flagged for review. All routes require staff confirmation, including above-threshold recommendations. No autonomous forwarding.',
        Interpretation='The 85% development target was chosen retrospectively; not a validated operational requirement. Same-source held-out records were previously evaluated for category and severity. No threshold tuning on held-out routing results.')
    SELECTION.mkdir(parents=True, exist_ok=False)
    rank.to_csv(SELECTION / 'RoutingSelectionComparison.csv', index=False)
    writeJson(LOCK, lock)
    print(rank[rank.Eligible].to_string(index=False))
    print(json.dumps(lock, indent=4, allow_nan=False))


def predictScores(part, scratch):
    """Reproduce the original label-free FP16 Trainer prediction procedure."""
    import torch
    from torch.utils.data import Dataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer, TrainingArguments, set_seed
    set_seed(candidates.SEED)
    model = AutoModelForSequenceClassification.from_pretrained(str(MODEL_FOLDER), local_files_only=True, trust_remote_code=False)
    expected = {label: i for i, label in enumerate(LABELS)}
    if model.config.label2id != expected or model.config.num_labels != len(LABELS):
        raise ValueError('Unexpected saved routing label mapping')
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_FOLDER), local_files_only=True, trust_remote_code=False)
    texts = part[base.TEXT].tolist()
    untruncated = tokenizer(texts, padding=False, truncation=False)
    truncated = sum(len(ids) > candidates.LIMIT for ids in untruncated['input_ids'])
    class TextDataset(Dataset):
        def __init__(self):
            self.inputs = tokenizer(texts, padding='max_length', truncation=True,
                                    max_length=candidates.LIMIT, return_tensors='pt')
        def __len__(self):
            return len(self.inputs['input_ids'])
        def __getitem__(self, index):
            return {key: value[index] for key, value in self.inputs.items()}
    args = TrainingArguments(output_dir=str(scratch), num_train_epochs=candidates.EPOCHS,
        per_device_train_batch_size=candidates.BATCH, per_device_eval_batch_size=candidates.BATCH,
        learning_rate=2e-5, weight_decay=0.01, warmup_ratio=0.0, lr_scheduler_type='linear',
        optim='adamw_torch', fp16=True, seed=candidates.SEED, data_seed=candidates.SEED,
        gradient_accumulation_steps=1, logging_strategy='epoch', logging_nan_inf_filter=False,
        eval_strategy='no', save_strategy='no', load_best_model_at_end=False, report_to='none',
        dataloader_num_workers=0, save_safetensors=True)
    trainer = Trainer(model=model, args=args, processing_class=tokenizer)
    if trainer.args.device.type != 'cuda':
        raise RuntimeError('Expected CUDA device')
    with torch.no_grad():
        if any(not torch.isfinite(p).all().item() for p in model.parameters()):
            raise ValueError('Non-finite saved parameters')
    logits = trainer.predict(TextDataset()).predictions
    if logits.shape != (len(part), len(LABELS)) or not np.isfinite(logits).all():
        raise ValueError('Invalid inference logits')
    scores = torch.softmax(torch.tensor(logits, dtype=torch.float32), dim=1).numpy()
    aligned, available = candidates.alignScores(scores, LABELS)
    if not available.all():
        raise ValueError('Unexpected absent fixed-checkpoint department')
    del trainer, model
    torch.cuda.empty_cache()
    return aligned, int(truncated)


def measure(part, scores, protocol):
    """Compute top-k and the two frozen referral policies only."""
    y = np.array([LABELS.index(label) for label in part[base.DEPT]], dtype=int)
    scores = np.asarray(scores)
    if scores.shape != (len(y), len(LABELS)) or not np.isfinite(scores).all() or (scores < 0).any() or not np.allclose(scores.sum(1), 1, atol=1e-6):
        raise ValueError('Invalid scores')
    order = np.argsort(-scores, axis=1, kind='stable')
    predicted = order[:, 0]
    correct = predicted == y
    top2 = (order[:, :2] == y[:, None]).any(axis=1)
    top3 = (order[:, :3] == y[:, None]).any(axis=1)
    confidence = scores[np.arange(len(y)), predicted]
    matrix = confusion_matrix(y, predicted, labels=np.arange(len(LABELS)))
    support = matrix.sum(1)
    f1 = f1_score(y, predicted, labels=np.arange(len(LABELS)), average=None, zero_division=0)
    common = dict(Protocol=protocol, Fold=0, Method=METHOD)
    result = dict(**common, Records=len(y), Correct=int(correct.sum()), Accuracy=float(correct.mean()),
        MacroF1AllTen=float(f1.mean()), MacroF1Supported=float(f1[support > 0].mean()),
        WeightedF1=float(np.dot(f1, support)/len(y)), Top2Accuracy=float(top2.mean()),
        Top3Accuracy=float(top3.mean()), UnseenTrainingDepartmentRecords=0)
    rows = [dict(**common, ActualDepartment=label, **{d:int(matrix[i,j]) for j,d in enumerate(LABELS)})
            for i,label in enumerate(LABELS)]
    policies, departments, referrals = [], [], []
    for threshold in [0., THRESHOLD]:
        accepted = confidence >= threshold
        n = int(accepted.sum()); hits = int((accepted & correct).sum())
        policies.append(dict(**common, Threshold=threshold, Records=len(y), Accepted=n, Deferred=len(y)-n,
            Coverage=n/len(y), ReviewRate=1-n/len(y), CorrectAccepted=hits, IncorrectAccepted=n-hits,
            ErrorsDeferred=int((~accepted & ~correct).sum()), RetainedAccuracy=hits/n if n else None,
            RetainedMacroF1AllTen=float(f1_score(y[accepted], predicted[accepted], labels=np.arange(len(LABELS)), average='macro', zero_division=0)) if n else None,
            AcceptedTop2Correct=int((accepted & top2).sum()), AcceptedTop3Correct=int((accepted & top3).sum()),
            DeferredTop3Correct=int((~accepted & top3).sum()), DistinctGroups=int(part[base.GROUP].nunique()),
            GroupsWithDeferredRecords=int(part.loc[~accepted, base.GROUP].nunique())))
        retained = (confusion_matrix(y[accepted], predicted[accepted], labels=np.arange(len(LABELS)))
                    if n else np.zeros((len(LABELS), len(LABELS)), dtype=int))
        for i,label in enumerate(LABELS):
            mask = y == i
            count = int((mask & accepted).sum())
            deferred = int((mask & ~accepted).sum())
            matched = int((mask & accepted & correct).sum())
            departments.append(dict(**common, Threshold=threshold, Department=label, Support=int(support[i]),
                Accepted=count, Deferred=deferred, CorrectAccepted=matched,
                RetainedRecall=matched/count if count else None,
                Top1Correct=int((mask & correct).sum()), Top2Correct=int((mask & top2).sum()),
                Top3Correct=int((mask & top3).sum())))
            referrals.append(dict(**common, Threshold=threshold, ActualDepartment=label,
                **{d:int(retained[i,j]) for j,d in enumerate(LABELS)}, Deferred=deferred))
    return result, rows, policies, departments, referrals


def assertReference(observed, reference):
    """Compare all recorded reference fields, allowing only float roundoff."""
    for key, expected in reference.items():
        value = observed[key]
        if isinstance(expected, str) or expected is None or isinstance(value, str) or value is None:
            match = expected == value
        else:
            match = np.isclose(value, expected, rtol=1e-9, atol=1e-10)
        if not match:
            raise ValueError(f'Fixed validation reproduction mismatch: {key}')


def evaluate():
    """Score held-out routing once, only after committed protocol verification."""
    if OUTPUT.exists():
        raise FileExistsError('Held-out attempt exists; preserve and investigate before any retry')
    lock = readJson(LOCK)
    if git('status', '--porcelain'):
        raise RuntimeError('Commit the selection, script and evidence before scoring')
    for path in [LOCK.relative_to(ROOT).as_posix(), (SELECTION / 'RoutingSelectionComparison.csv').relative_to(ROOT).as_posix(), *lock['EvidenceAndCodeSHA256']]:
        git('ls-files', '--error-unmatch', path)
    if git('ls-files', 'models', 'data/raw', 'data/processed', 'data/review'):
        raise RuntimeError('Sensitive paths are tracked; investigate before evaluation')
    if (lock['SelectedMethod'], lock['SelectedThreshold'], lock['ComparatorThreshold'], lock['ExpectedHeldOutSHA256']) != (METHOD, THRESHOLD, 0., TEST_HASH):
        raise ValueError('Frozen policy differs')
    if (lock['EvidenceAndCodeSHA256'] != evidenceHashes() or lock['ModelFilesSHA256'] != modelHashes()
            or lock['Software'] != software() or lock['SourceChecksums'] != sourceHashes()):
        raise ValueError('Frozen evidence, checkpoint, software or sources differ')
    train, valid = base.loadDevelopment()
    if len(train) != 214 or len(valid) != 54:
        raise ValueError('Unexpected fixed development sizes')
    with tempfile.TemporaryDirectory(prefix='routingEvaluation') as folder:
        scores, fixedTruncated = predictScores(valid, Path(folder) / 'fixed')
        fixed = measure(valid, scores, FIXED)
        assertReference(fixed[0], lock['FixedModelReference'])
        for observed, old in zip(fixed[2], sorted(lock['FixedPolicyReferences'], key=lambda x: x['Threshold']), strict=True):
            assertReference(observed, old)
        reference = pd.read_csv(EVIDENCE / 'RoutingCandidateMatrices.csv')
        old = reference[(reference.Protocol == FIXED) & (reference.Method == METHOD)].set_index('ActualDepartment').loc[LABELS, LABELS]
        new = pd.DataFrame(fixed[1]).set_index('ActualDepartment').loc[LABELS, LABELS]
        if not np.array_equal(old.to_numpy(), new.to_numpy()) or fixedTruncated != 0:
            raise ValueError('Fixed validation matrix or token truncation mismatch')
        # Only now may the test file be opened. A durable attempt marker
        # prevents accidental repeated scoring following an interruption.
        OUTPUT.mkdir(parents=True, exist_ok=False)
        attempt = dict(Status='Started', ProtocolSHA256=base.checksum(LOCK), GitCommit=git('rev-parse', 'HEAD'))
        writeJson(OUTPUT / 'EvaluationAttempt.json', attempt)
        path = base.DATA / 'test.csv'
        if base.checksum(path) != TEST_HASH:
            raise ValueError('Held-out checksum mismatch')
        test = pd.read_csv(path, dtype=str, keep_default_na=False)
        required = [base.TEXT, base.GROUP, base.DEPT]
        if len(test) != 59 or not set(required).issubset(test.columns) or any(test[c].str.strip().eq('').any() for c in required):
            raise ValueError('Held-out record count or schema mismatch')
        if not set(test[base.DEPT]).issubset(LABELS):
            raise ValueError('Unexpected held-out department labels')
        test[base.KEY] = test[base.TEXT].map(base.normalise)
        base.verifySeparation(pd.concat([train, valid], ignore_index=True), test)
        scores, heldTruncated = predictScores(test, Path(folder) / 'held')
        held = measure(test, scores, HELD)
    verifySources()
    if base.checksum(path) != TEST_HASH or modelHashes() != lock['ModelFilesSHA256'] or evidenceHashes() != lock['EvidenceAndCodeSHA256']:
        raise ValueError('A frozen input changed during evaluation')
    for filename, rows in [('RoutingIndependentComparison.csv', [fixed[0],held[0]]),
            ('RoutingIndependentMatrices.csv', fixed[1]+held[1]), ('RoutingIndependentConfidence.csv', fixed[2]+held[2]),
            ('RoutingIndependentByDepartment.csv', fixed[3]+held[3]), ('RoutingIndependentReferralMatrices.csv', fixed[4]+held[4])]:
        pd.DataFrame(rows).to_csv(OUTPUT / filename, index=False)
    summary = dict(Experiment='FrozenRoutingHeldOutEvaluation', ProtocolSHA256=attempt['ProtocolSHA256'],
        GitCommit=attempt['GitCommit'], SelectedMethod=METHOD, SelectedThreshold=THRESHOLD,
        ComparatorThreshold=0., ModelWeightSHA256=MODEL_HASH, TrainingPerformed=False,
        TrainingRecords=len(train), ValidationRecords=len(valid), HeldOutRecords=len(test),
        HeldOutGroups=int(test[base.GROUP].nunique()), HeldOutRepeatedTexts=int(test[base.KEY].duplicated().sum()),
        HeldOutDepartmentSupport={d:int((test[base.DEPT]==d).sum()) for d in LABELS},
        HeldOutChecksum=TEST_HASH, SourceChecksums=sourceHashes(), SourceFilesAndModelUnchanged=True,
        FixedValidationReproduced=True, GroupOverlap=0, TextOverlap=0,
        FixedTruncatedRecords=fixedTruncated, HeldOutTruncatedRecords=heldTruncated,
        PriorCategoryAndSeverityEvaluationOnSameTestSet=True, ProbabilityCalibrationPerformed=False,
        HumanReviewOutcomesObserved=False, ThresholdTunedOnTest=False, OperationalApproval=False,
        Results=[fixed[0],held[0]], ReferralResults=fixed[2]+held[2], DeploymentPolicy=lock['DeploymentPolicy'])
    writeJson(OUTPUT / 'RoutingIndependentSummary.json', summary)
    writeJson(OUTPUT / 'EvaluationAttempt.json', dict(**{k:v for k,v in attempt.items() if k!='Status'}, Status='Completed'))
    print(json.dumps(summary, indent=4, allow_nan=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--freeze', action='store_true', help='Freeze selection without test access')
    mode.add_argument('--evaluate', action='store_true', help='Score committed frozen policy')
    args = parser.parse_args()
    freeze() if args.freeze else evaluate()
