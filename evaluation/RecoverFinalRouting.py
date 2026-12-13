"""StudentComplaintAI — documented recovery of the frozen routing evaluation.

The original evaluation stopped at its held-out label-vocabulary guard, before
held-out inference. Preserve that attempt and its pre-test selection protocol.
Use the exact frozen checkpoint, inference procedure and threshold. The only
methodological amendment is to count previously unseen actual departments as
unmatchable targets, rather than aborting or excluding their complaints.

All 59 records remain in the evaluation. Unknown actual labels do not affect
prediction or referral decisions. No new class, alias, score threshold, model
training, or test-driven selection is introduced. All exports are aggregate.
Commit this recovery script and the original attempt marker before execution.
"""
from pathlib import Path
import json
import subprocess
import tempfile

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

from evaluation import EvaluateFinalRouting as frozen
from evaluation import EvaluateDepartmentRouting as base

ROOT = frozen.ROOT
ORIGINAL = frozen.OUTPUT
OUTPUT = ROOT / 'results/routingIndependentRecovery'
ORIGINAL_COMMIT = '072696a'
LABELS = list(frozen.LABELS)
OUTSIDE = 'OutsideTrainingVocabulary'


def committed(path):
    """Require the file to be tracked in the clean, committed working tree."""
    frozen.git('ls-files', '--error-unmatch', path.relative_to(ROOT).as_posix())
    frozen.git('cat-file', '-e', 'HEAD:' + path.relative_to(ROOT).as_posix())


def verifyFrozen():
    """Verify the original failed attempt, lock, checkpoint and evidence."""
    if OUTPUT.exists():
        raise FileExistsError('Recovery attempt exists; preserve it and investigate')
    if frozen.git('status', '--porcelain'):
        raise RuntimeError('Commit the recovery script and original attempt marker first')
    if frozen.git('ls-files', 'models', 'data/raw', 'data/processed', 'data/review'):
        raise RuntimeError('Sensitive paths are tracked')
    if not ORIGINAL.is_dir() or {p.name for p in ORIGINAL.iterdir()} != {'EvaluationAttempt.json'}:
        raise ValueError('Original attempt folder must contain only its unmodified attempt marker')
    originalPath = ORIGINAL / 'EvaluationAttempt.json'
    original = frozen.readJson(originalPath)
    lock = frozen.readJson(frozen.LOCK)
    origin = frozen.git('rev-parse', ORIGINAL_COMMIT)
    if (original.get('Status') != 'Started' or original.get('GitCommit') != origin
            or original.get('ProtocolSHA256') != base.checksum(frozen.LOCK)):
        raise ValueError('Original attempt marker does not match the frozen protocol')
    if subprocess.run(['git', 'merge-base', '--is-ancestor', origin, 'HEAD'], cwd=ROOT).returncode:
        raise ValueError('Original freeze commit is not an ancestor of current HEAD')
    paths = [frozen.LOCK, frozen.SELECTION / 'RoutingSelectionComparison.csv',
             *[ROOT / name for name in lock['EvidenceAndCodeSHA256']]]
    for path in [*paths, originalPath, Path(__file__).resolve()]:
        committed(path)
    # The pre-test files must remain unchanged relative to the original commit.
    if frozen.git('diff', '--name-only', origin, 'HEAD', '--',
                  *[p.relative_to(ROOT).as_posix() for p in paths]):
        raise ValueError('Original frozen protocol or evidence changed')
    if (lock['SelectedMethod'], lock['SelectedThreshold'], lock['ComparatorThreshold'],
            lock['ExpectedHeldOutSHA256']) != (frozen.METHOD, frozen.THRESHOLD, 0., frozen.TEST_HASH):
        raise ValueError('Frozen policy differs')
    if (lock['EvidenceAndCodeSHA256'] != frozen.evidenceHashes()
            or lock['ModelFilesSHA256'] != frozen.modelHashes()
            or lock['Software'] != frozen.software()
            or lock['SourceChecksums'] != frozen.sourceHashes()):
        raise ValueError('Frozen evidence, checkpoint, software or sources differ')
    frozen.verifySources()
    return lock, original, base.checksum(originalPath), origin


def measure(part, scores, protocol):
    """Score every record, including actual labels outside the frozen head.

    The model still predicts only the ten training departments. For metrics,
    each distinct unseen actual department receives its own temporary index.
    It therefore contributes zero recall/F1 and can never match Top-1/2/3.
    The exported matrices combine unseen actual departments into one row;
    expanded macro F1 uses their distinct internal indices, not that row.
    """
    actual = part[base.DEPT].tolist()
    unknown = sorted(set(actual) - set(LABELS))
    allLabels = LABELS + unknown
    mapping = {label: i for i, label in enumerate(allLabels)}
    y = np.asarray([mapping[label] for label in actual], dtype=int)
    n = len(y)
    k = len(LABELS)
    scores = np.asarray(scores)
    if (not n or scores.shape != (n, k) or not np.isfinite(scores).all()
            or (scores < 0).any() or not np.allclose(scores.sum(1), 1, atol=1e-6)):
        raise ValueError('Invalid prediction scores')
    order = np.argsort(-scores, axis=1, kind='stable')
    predicted = order[:, 0]
    correct = predicted == y
    top2 = (order[:, :2] == y[:, None]).any(axis=1)
    top3 = (order[:, :3] == y[:, None]).any(axis=1)
    confidence = scores[np.arange(n), predicted]
    outside = y >= k
    if (correct[outside].any() or top2[outside].any() or top3[outside].any()):
        raise AssertionError('An unseen actual class matched a frozen prediction')
    ids = np.arange(len(allLabels))
    matrix = confusion_matrix(y, predicted, labels=ids)
    support = matrix.sum(1)
    f1 = f1_score(y, predicted, labels=ids, average=None, zero_division=0)
    common = dict(Protocol=protocol, Fold=0, Method=frozen.METHOD)
    result = dict(**common, Records=n, Correct=int(correct.sum()), Accuracy=float(correct.mean()),
        MacroF1AllTen=float(f1[:k].mean()), MacroF1Supported=float(f1[support > 0].mean()),
        WeightedF1=float(np.dot(f1, support)/n), Top2Accuracy=float(top2.mean()),
        Top3Accuracy=float(top3.mean()), UnseenTrainingDepartmentRecords=int(outside.sum()),
        DistinctUnseenActualDepartments=len(unknown), ExpandedLabelCount=len(allLabels),
        MacroF1ExpandedVocabulary=float(f1.mean()), KnownVocabularyRecords=int((~outside).sum()),
        KnownVocabularyAccuracy=float(correct[~outside].mean()) if (~outside).any() else None,
        VocabularyCoverageCeiling=float((~outside).mean()))
    # Unseen ground-truth labels never become output classes. The combined
    # row is for reporting only; no raw unseen label names are exported.
    masks = [(label, y == i) for i, label in enumerate(LABELS)]
    if unknown:
        masks.append((OUTSIDE, outside))
    rows, policies, departments, referrals = [], [], [], []
    for label, mask in masks:
        counts = np.bincount(predicted[mask], minlength=k)
        rows.append(dict(**common, ActualDepartment=label,
                         **{d: int(counts[j]) for j, d in enumerate(LABELS)}))
    for threshold in [0., frozen.THRESHOLD]:
        # The review flag uses prediction scores only, not actual labels.
        accepted = confidence >= threshold
        count = int(accepted.sum())
        hits = int((accepted & correct).sum())
        retainedF1 = (f1_score(y[accepted], predicted[accepted], labels=ids,
                              average=None, zero_division=0) if count else None)
        policies.append(dict(**common, Threshold=threshold, Records=n, Accepted=count,
            Deferred=n-count, Coverage=count/n, ReviewRate=1-count/n,
            CorrectAccepted=hits, IncorrectAccepted=count-hits,
            ErrorsDeferred=int((~accepted & ~correct).sum()),
            RetainedAccuracy=hits/count if count else None,
            RetainedMacroF1AllTen=float(retainedF1[:k].mean()) if count else None,
            RetainedMacroF1ExpandedVocabulary=float(retainedF1.mean()) if count else None,
            AcceptedTop2Correct=int((accepted & top2).sum()),
            AcceptedTop3Correct=int((accepted & top3).sum()),
            DeferredTop3Correct=int((~accepted & top3).sum()),
            DistinctGroups=int(part[base.GROUP].nunique()),
            GroupsWithDeferredRecords=int(part.loc[~accepted, base.GROUP].nunique()),
            UnseenActualAccepted=int((outside & accepted).sum()),
            UnseenActualDeferred=int((outside & ~accepted).sum())))
        for label, mask in masks:
            kept = int((mask & accepted).sum())
            deferred = int((mask & ~accepted).sum())
            matched = int((mask & accepted & correct).sum())
            departments.append(dict(**common, Threshold=threshold, Department=label,
                Support=int(mask.sum()), Accepted=kept, Deferred=deferred, CorrectAccepted=matched,
                RetainedRecall=matched/kept if kept else None,
                Top1Correct=int((mask & correct).sum()), Top2Correct=int((mask & top2).sum()),
                Top3Correct=int((mask & top3).sum())))
            counts = np.bincount(predicted[mask & accepted], minlength=k)
            referrals.append(dict(**common, Threshold=threshold, ActualDepartment=label,
                **{d: int(counts[j]) for j, d in enumerate(LABELS)}, Deferred=deferred))
    if sum(sum(r[d] for d in LABELS) for r in rows) != n:
        raise AssertionError('Matrix does not cover all records')
    return result, rows, policies, departments, referrals


def main():
    """Resume the failed evaluation without overwriting any original result."""
    lock, original, originalHash, origin = verifyFrozen()
    train, valid = base.loadDevelopment()
    if len(train) != 214 or len(valid) != 54:
        raise ValueError('Unexpected fixed split sizes')
    scriptHash = base.checksum(Path(__file__).resolve())
    with tempfile.TemporaryDirectory(prefix='routingRecovery') as folder:
        scores, fixedTruncated = frozen.predictScores(valid, Path(folder) / 'fixed')
        fixed = measure(valid, scores, frozen.FIXED)
        # Ensure the amendment does not alter the known-vocabulary metrics.
        oldFixed = frozen.measure(valid, scores, frozen.FIXED)
        frozen.assertReference(fixed[0], oldFixed[0])
        frozen.assertReference(fixed[0], lock['FixedModelReference'])
        for current, old, reference in zip(fixed[2], oldFixed[2], sorted(lock['FixedPolicyReferences'],
                key=lambda x: x['Threshold']), strict=True):
            frozen.assertReference(current, old)
            frozen.assertReference(current, reference)
        reference = pd.read_csv(frozen.EVIDENCE / 'RoutingCandidateMatrices.csv')
        old = reference[(reference.Protocol == frozen.FIXED) & (reference.Method == frozen.METHOD)].set_index('ActualDepartment').loc[LABELS, LABELS]
        new = pd.DataFrame(fixed[1]).set_index('ActualDepartment').loc[LABELS, LABELS]
        if not np.array_equal(old.to_numpy(), new.to_numpy()) or fixedTruncated != 0:
            raise ValueError('Fixed validation matrix or truncation mismatch')
        # Preserve the first attempt and create a separate durable recovery marker.
        OUTPUT.mkdir(parents=True, exist_ok=False)
        attempt = dict(Status='Started', OriginalFreezeCommit=origin,
            OriginalAttemptSHA256=originalHash, OriginalFailure='Unexpected held-out department labels',
            OriginalFailureStage='Label-vocabulary guard before held-out inference in original source',
            ProtocolSHA256=base.checksum(frozen.LOCK), RecoveryGitCommit=frozen.git('rev-parse', 'HEAD'),
            RecoveryScriptSHA256=scriptHash)
        frozen.writeJson(OUTPUT / 'EvaluationAttempt.json', attempt)
        path = base.DATA / 'test.csv'
        if base.checksum(path) != frozen.TEST_HASH:
            raise ValueError('Held-out checksum mismatch')
        test = pd.read_csv(path, dtype=str, keep_default_na=False)
        required = [base.TEXT, base.GROUP, base.DEPT]
        if len(test) != 59 or not set(required).issubset(test.columns) or any(test[c].str.strip().eq('').any() for c in required):
            raise ValueError('Held-out count or schema mismatch')
        test[base.KEY] = test[base.TEXT].map(base.normalise)
        base.verifySeparation(pd.concat([train, valid], ignore_index=True), test)
        if test[base.KEY].duplicated().any() or test[base.GROUP].nunique() != 33:
            raise ValueError('Unexpected held-out group or repeated text counts')
        unseenCounts = test.loc[~test[base.DEPT].isin(LABELS), base.DEPT].value_counts()
        if unseenCounts.empty:
            raise ValueError('Original vocabulary failure was not reproduced; stop and investigate')
        scores, heldTruncated = frozen.predictScores(test, Path(folder) / 'held')
        held = measure(test, scores, frozen.HELD)
    frozen.verifySources()
    if (base.checksum(path) != frozen.TEST_HASH or frozen.modelHashes() != lock['ModelFilesSHA256']
            or frozen.evidenceHashes() != lock['EvidenceAndCodeSHA256']
            or base.checksum(ORIGINAL / 'EvaluationAttempt.json') != originalHash
            or base.checksum(frozen.LOCK) != original['ProtocolSHA256']
            or base.checksum(Path(__file__).resolve()) != scriptHash):
        raise ValueError('A frozen input or the original attempt changed during recovery')
    for filename, rows in [('RoutingIndependentComparison.csv', [fixed[0], held[0]]),
            ('RoutingIndependentMatrices.csv', fixed[1]+held[1]),
            ('RoutingIndependentConfidence.csv', fixed[2]+held[2]),
            ('RoutingIndependentByDepartment.csv', fixed[3]+held[3]),
            ('RoutingIndependentReferralMatrices.csv', fixed[4]+held[4])]:
        pd.DataFrame(rows).to_csv(OUTPUT / filename, index=False)
    summary = dict(Experiment='FrozenRoutingHeldOutVocabularyRecovery',
        OriginalFreezeCommit=origin, OriginalAttemptSHA256=originalHash,
        OriginalAttemptPreserved=True, OriginalFailure=attempt['OriginalFailure'],
        OriginalHeldOutInferenceReached=False,
        ProtocolSHA256=attempt['ProtocolSHA256'], RecoveryGitCommit=attempt['RecoveryGitCommit'],
        RecoveryScriptSHA256=scriptHash, AmendmentAfterLabelVocabularyFailure=True,
        Amendment='Score all original records; unseen actual departments cannot match any frozen output. No aliases, relabelling, exclusions, model or threshold changes. Unknown actual labels are not used to decide referral.',
        SelectedMethod=frozen.METHOD, SelectedThreshold=frozen.THRESHOLD, ComparatorThreshold=0.,
        ModelWeightSHA256=frozen.MODEL_HASH, TrainingPerformed=False,
        TrainingRecords=len(train), ValidationRecords=len(valid), HeldOutRecords=len(test),
        HeldOutGroups=int(test[base.GROUP].nunique()), HeldOutRepeatedTexts=int(test[base.KEY].duplicated().sum()),
        HeldOutDepartmentSupport={**{d:int((test[base.DEPT]==d).sum()) for d in LABELS}, OUTSIDE:int(unseenCounts.sum())},
        DistinctUnseenActualDepartments=len(unseenCounts), UnseenDepartmentRecordCountsSorted=sorted(int(x) for x in unseenCounts),
        UnseenLabelNamesExported=False, HeldOutChecksum=frozen.TEST_HASH, SourceChecksums=frozen.sourceHashes(),
        SourceFilesAndModelUnchanged=True, FixedValidationReproduced=True, GroupOverlap=0, TextOverlap=0,
        FixedTruncatedRecords=fixedTruncated, HeldOutTruncatedRecords=heldTruncated,
        MacroF1Definition='AllTen averages ten trained classes; false positives from unseen actual labels are included. ExpandedVocabulary averages those ten plus each distinct unseen actual label with F1 zero. Supported averages actual supported classes including unseen labels. Retained versions use the same protocol-specific label sets.',
        MatrixDefinition='OutsideTrainingVocabulary combines unseen actual labels for display only; every record is counted. There is no outside-vocabulary prediction column.',
        PriorCategoryAndSeverityEvaluationOnSameTestSet=True, ProbabilityCalibrationPerformed=False,
        HumanReviewOutcomesObserved=False, ThresholdTunedOnTest=False, OperationalApproval=False,
        Results=[fixed[0], held[0]], ReferralResults=fixed[2]+held[2], DeploymentPolicy=lock['DeploymentPolicy'])
    frozen.writeJson(OUTPUT / 'RoutingIndependentSummary.json', summary)
    frozen.writeJson(OUTPUT / 'EvaluationAttempt.json', dict(attempt, Status='Completed'))
    print(json.dumps(summary, indent=4, allow_nan=False))


if __name__ == '__main__':
    main()
