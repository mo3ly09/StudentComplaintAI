"""StudentComplaintAI: development-only direct routing candidate evaluation.

Compare two text-only logistic regressions and two fresh DistilBERT variants
on the same department-stratified group folds as Step 31. No held-out data
are opened. Evaluate top-k suggestions and exploratory confidence referral
in one pass; neither a final model nor an operational threshold is selected.
"""
from pathlib import Path
import gc
import hashlib
import json
import math
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from evaluation import EvaluateDepartmentRouting as base

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / 'results/departmentRouting'
OUTPUT = ROOT / 'results/routingCandidates'
MODELS = ROOT / 'models/routing/distilbertSeed42'
LABELS = base.DEPARTMENTS
CLASSICAL = ['TFIDFLogistic', 'WeightedTFIDFLogistic']
TRANSFORMERS = ['DistilBERT', 'WeightedDistilBERT']
METHODS = CLASSICAL + TRANSFORMERS
THRESHOLDS = [0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
PRETRAINED = 'distilbert/distilbert-base-uncased'
REVISION = '12040accade4e8a0f71eabdb258fecc2e7e948be'
SEED, LIMIT, EPOCHS, BATCH = 42, 128, 5, 8


def writeJson(path, value):
    payload = json.dumps(value, indent=4, allow_nan=False)
    temp = path.with_suffix('.tmp')
    temp.write_text(payload, encoding='utf-8')
    temp.replace(path)


def alignScores(scores, classes):
    """Use zero probability for classes absent from the training fold."""
    scores = np.asarray(scores, dtype=float)
    classes = list(classes)
    if (len(set(classes)) != len(classes) or not set(classes).issubset(LABELS)
            or scores.ndim != 2 or scores.shape[1] != len(classes)
            or not np.isfinite(scores).all() or (scores < 0).any()
            or not np.allclose(scores.sum(axis=1), 1, atol=1e-6)):
        raise ValueError('Invalid prediction probability matrix')
    aligned = np.zeros((len(scores), len(LABELS)), dtype=float)
    for i, label in enumerate(classes):
        aligned[:, LABELS.index(label)] = scores[:, i]
    # Mask absent labels explicitly, so a top-k list cannot include one.
    available = np.zeros(len(LABELS), dtype=bool)
    available[[LABELS.index(label) for label in classes]] = True
    return aligned, np.broadcast_to(available, aligned.shape).copy()


def scorePolicy(actual, scores, available, method, protocol, fold):
    """Return aggregate metrics, preserving the original ten-label denominator."""
    y = np.array([LABELS.index(x) for x in actual], dtype=int)
    scores, available = np.asarray(scores), np.asarray(available, dtype=bool)
    if scores.shape != (len(y), len(LABELS)) or available.shape != scores.shape:
        raise ValueError('Unexpected score dimensions')
    if (not np.isfinite(scores).all() or not np.allclose(scores.sum(1), 1, atol=1e-6)
            or (scores[~available] != 0).any() or not available.any(axis=1).all()):
        raise ValueError('Invalid aligned scores')
    order = np.argsort(-np.where(available, scores, -np.inf), axis=1, kind='stable')
    pred = order[:, 0]
    correct = pred == y
    top = {k: np.any((order[:, :k] == y[:, None]) & np.take_along_axis(available, order[:, :k], 1), axis=1)
           for k in (1, 2, 3)}
    conf = scores[np.arange(len(y)), pred]
    common = dict(Protocol=protocol, Fold=fold, Method=method)
    matrix = confusion_matrix(y, pred, labels=np.arange(len(LABELS)))
    support = matrix.sum(axis=1)
    f1 = f1_score(y, pred, labels=np.arange(len(LABELS)), average=None, zero_division=0)
    summary = dict(**common, Records=len(y), Correct=int(correct.sum()), Accuracy=float(correct.mean()),
                   MacroF1AllTen=float(f1.mean()), MacroF1Supported=float(f1[support > 0].mean()),
                   WeightedF1=float(np.dot(f1, support)/len(y)),
                   Top2Accuracy=float(top[2].mean()), Top3Accuracy=float(top[3].mean()),
                   UnseenTrainingDepartmentRecords=int((~available[np.arange(len(y)), y]).sum()))
    matrixRows = [dict(**common, ActualDepartment=label, **{d:int(matrix[i,j]) for j,d in enumerate(LABELS)})
                  for i,label in enumerate(LABELS)]
    byDept = [dict(**common, Department=label, Support=int(support[i]), Correct=int(matrix[i,i]),
                   Recall=float(matrix[i,i]/support[i]) if support[i] else None,
                   Precision=float(matrix[i,i]/matrix[:,i].sum()) if matrix[:,i].sum() else 0.0,
                   F1=float(f1[i]), Top2Correct=int((top[2] & (y==i)).sum()),
                   Top3Correct=int((top[3] & (y==i)).sum())) for i,label in enumerate(LABELS)]
    policy = []
    for threshold in THRESHOLDS:
        accepted = conf >= threshold
        n = int(accepted.sum()); hits = int((accepted & correct).sum())
        policy.append(dict(**common, Threshold=threshold, Records=len(y), Accepted=n,
                           Deferred=len(y)-n, Coverage=n/len(y), ReviewRate=1-n/len(y),
                           CorrectAccepted=hits, IncorrectAccepted=n-hits,
                           ErrorsDeferred=int((~accepted & ~correct).sum()),
                           RetainedAccuracy=hits/n if n else None,
                           RetainedMacroF1AllTen=float(f1_score(y[accepted],pred[accepted],labels=np.arange(len(LABELS)),average='macro',zero_division=0)) if n else None))
    return summary, matrixRows, byDept, policy


def transformerScores(train, valid, method, protocol, fold):
    """Fresh checkpoint; train only on labels present in this training partition."""
    import torch
    from torch.utils.data import Dataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, TrainingArguments, set_seed
    from training.TrainSeverityClassifier import SeverityTrainer, auditTrainingHistory
    from sklearn.utils.class_weight import compute_class_weight
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for these transformer experiments')
    name = f'{protocol}Fold{fold}{method}'
    print(f'\n{name}', flush=True)
    classes = sorted(set(train[base.DEPT]))
    mapping = {label:i for i,label in enumerate(classes)}
    tokenizer = AutoTokenizer.from_pretrained(PRETRAINED, revision=REVISION, local_files_only=True, trust_remote_code=False)
    class TextDataset(Dataset):
        def __init__(self, frame):
            texts = frame[base.TEXT].tolist()
            full = tokenizer(texts, padding=False, truncation=False)
            self.truncated = sum(len(ids)>LIMIT for ids in full['input_ids'])
            self.inputs = tokenizer(texts, padding='max_length', truncation=True, max_length=LIMIT, return_tensors='pt')
            self.labels = torch.tensor([mapping[label] for label in frame[base.DEPT]], dtype=torch.long) if all(label in mapping for label in frame[base.DEPT]) else None
        def __len__(self):
            return len(self.inputs['input_ids'])
        def __getitem__(self, i):
            row = {k:v[i] for k,v in self.inputs.items()}
            if self.labels is not None: row['labels'] = self.labels[i]
            return row
    a = TextDataset(train)
    # Always evaluate without labels: unseen departments must remain in the
    # denominator, but cannot be encoded in this fold's classifier head.
    b = TextDataset(valid); b.labels = None
    set_seed(SEED)
    model = AutoModelForSequenceClassification.from_pretrained(PRETRAINED, revision=REVISION,
        local_files_only=True, trust_remote_code=False, num_labels=len(classes),
        label2id=mapping, id2label={i:label for label,i in mapping.items()})
    weights = np.ones(len(classes), dtype=np.float32)
    if method == 'WeightedDistilBERT':
        weights = compute_class_weight(class_weight='balanced', classes=np.arange(len(classes)), y=a.labels.numpy())
    args = TrainingArguments(output_dir=str(MODELS/name), num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH, per_device_eval_batch_size=BATCH,
        learning_rate=2e-5, weight_decay=0.01, warmup_ratio=0.0, lr_scheduler_type='linear',
        optim='adamw_torch', fp16=True, seed=SEED, data_seed=SEED, gradient_accumulation_steps=1,
        logging_strategy='epoch', logging_nan_inf_filter=False, eval_strategy='no', save_strategy='no',
        load_best_model_at_end=False, report_to='none', dataloader_num_workers=0, save_safetensors=True)
    trainer = SeverityTrainer(model=model, args=args, train_dataset=a, processing_class=tokenizer, weights=weights)
    if trainer.args.device.type != 'cuda': raise RuntimeError('Training device is not CUDA')
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    trained = trainer.train()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()/1024**3
    history, events = auditTrainingHistory(trainer.state.log_history)
    if not math.isfinite(float(trained.metrics['train_loss'])): raise RuntimeError('Invalid training loss')
    with torch.no_grad():
        if any(not torch.isfinite(p).all().item() for p in model.parameters()): raise RuntimeError('Invalid trained parameters')
    logits = trainer.predict(b).predictions
    if logits.shape != (len(valid),len(classes)) or not np.isfinite(logits).all(): raise RuntimeError('Invalid evaluation logits')
    probabilities = torch.softmax(torch.tensor(logits,dtype=torch.float32),dim=1).numpy()
    run = dict(Protocol=protocol,Fold=fold,Method=method,TrainingRecords=len(train),ValidationRecords=len(valid),
               TrainingDepartments=classes,MissingTrainingDepartments=sorted(set(LABELS)-set(classes)),
               ClassWeights={c:float(weights[i]) for i,c in enumerate(classes)},
               TrainingSeconds=float(trained.metrics['train_runtime']),PeakAllocatedGPUMemoryGiB=float(peak),
               TruncatedTrainingRecords=a.truncated,TruncatedValidationRecords=b.truncated,
               LoggedNonFiniteGradientNorms=len(events),FinalParametersFinite=True,EvaluationLogitsFinite=True,
               SavedFixedSplitModel=protocol=='FixedDevelopmentSplit')
    if run['SavedFixedSplitModel']:
        dest = MODELS/name/'final'
        trainer.save_model(str(dest)); tokenizer.save_pretrained(dest)
        weight = dest/'model.safetensors'
        run.update(ModelFolder=dest.relative_to(ROOT).as_posix(), ModelWeightSHA256=base.checksum(weight), ModelWeightSizeMB=weight.stat().st_size/1e6)
    writeJson(OUTPUT/f'{name}Training.json',dict(**run,TrainingHistory=history,NonFiniteGradientNormEvents=events))
    del trainer,model,a,b,trained
    gc.collect(); torch.cuda.empty_cache()
    return alignScores(probabilities,classes),run


def main():
    import torch, transformers, accelerate
    if OUTPUT.exists() or MODELS.exists(): raise FileExistsError('Existing routing experiment: preserve it before investigating or rerunning')
    if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    reference = json.loads((REFERENCE/'DepartmentRoutingSummary.json').read_text(encoding='utf-8'))
    fingerprints = {k:v[1] for k,v in base.SOURCES.items()}
    if reference['SourceChecksums'] != fingerprints or reference['ScikitLearnVersion'] != sklearn.__version__ or reference['HeldOutAccessed'] is not False:
        raise ValueError('Baseline protocol mismatch')
    refMatrices = pd.read_csv(REFERENCE/'DepartmentRoutingMatrices.csv')
    train, valid = base.loadDevelopment()
    development = pd.concat([train,valid],ignore_index=True)
    folds = [('FixedDevelopmentSplit',0,train,valid,None)]
    splitter = StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=SEED)
    visits = np.zeros(len(development),dtype=int)
    for fold,(a,b) in enumerate(splitter.split(development,development[base.DEPT],groups=development[base.GROUP]),1):
        visits[b]+=1; folds.append(('DepartmentGroupCV',fold,development.iloc[a],development.iloc[b],b))
    if not np.all(visits==1): raise ValueError('Invalid fold coverage')
    for (protocol,fold,a,b,_),old in zip(folds,reference['FoldSummaries'],strict=True):
        base.verifySeparation(a,b)
        if (protocol,fold,len(a),len(b),a[base.GROUP].nunique(),b[base.GROUP].nunique()) != (old['Protocol'],old['Fold'],old['TrainingRecords'],old['ValidationRecords'],old['TrainingGroups'],old['ValidationGroups']):
            raise ValueError('Baseline fold mismatch')
    results=[]; matrices=[]; departments=[]; policies=[]; runs=[]; checks=[]
    pooled = {m:(np.zeros((len(development),len(LABELS))),np.zeros((len(development),len(LABELS)),dtype=bool)) for m in METHODS}
    def record(actual,scores,mask,method,protocol,fold):
        result,rows,byDept,policy=scorePolicy(actual,scores,mask,method,protocol,fold)
        if method in CLASSICAL:
            expected=refMatrices[(refMatrices.Protocol==protocol)&(refMatrices.Fold==fold)&(refMatrices.Method==method)].set_index('ActualDepartment').loc[LABELS,LABELS].to_numpy()
            observed=pd.DataFrame(rows).set_index('ActualDepartment').loc[LABELS,LABELS].to_numpy()
            if not np.array_equal(expected,observed): raise ValueError(f'Classical baseline matrix mismatch: {protocol}/{fold}/{method}')
            checks.append(dict(Protocol=protocol,Fold=fold,Method=method,MatrixMatched=True))
        results.append(result); matrices.extend(rows); departments.extend(byDept); policies.extend(policy)
    def runMethod(method):
        for protocol,fold,a,b,indices in folds:
            if method in CLASSICAL:
                model=base.createModel(method=='WeightedTFIDFLogistic')
                model.fit(a[base.TEXT],a[base.DEPT]); scores,mask=alignScores(model.predict_proba(b[base.TEXT]),model.classes_)
            else:
                (scores,mask),run=transformerScores(a,b,method,protocol,fold); runs.append(run)
            record(b[base.DEPT],scores,mask,method,protocol,fold)
            if indices is not None:
                pooled[method][0][indices]=scores; pooled[method][1][indices]=mask
        record(development[base.DEPT],*pooled[method],method,'PooledDepartmentGroupCV',0)
    # Verify every classical matrix before spending GPU time.
    for method in CLASSICAL: runMethod(method)
    OUTPUT.mkdir(parents=True,exist_ok=False)
    for method in TRANSFORMERS: runMethod(method)
    if any(base.checksum(base.DATA/filename)!=digest for filename,digest,_ in base.SOURCES.values()): raise ValueError('Source file changed')
    frame=pd.DataFrame(results)
    comparison=frame[frame.Protocol.isin(['FixedDevelopmentSplit','PooledDepartmentGroupCV'])]
    policyFrame=pd.DataFrame(policies)
    policyComparison=policyFrame[policyFrame.Protocol.isin(['FixedDevelopmentSplit','PooledDepartmentGroupCV'])]
    for filename,rows in [('RoutingCandidateResults.csv',results),('RoutingCandidateMatrices.csv',matrices),('RoutingCandidateDepartments.csv',departments),('RoutingConfidenceResults.csv',policies),('RoutingTrainingRuns.csv',runs),('RoutingBaselineReproduction.csv',checks)]:
        pd.DataFrame(rows).to_csv(OUTPUT/filename,index=False)
    comparison.to_csv(OUTPUT/'RoutingCandidateComparison.csv',index=False)
    policyComparison.to_csv(OUTPUT/'RoutingConfidenceComparison.csv',index=False)
    fig,ax=plt.subplots(figsize=(10,5))
    subset=comparison[comparison.Protocol=='PooledDepartmentGroupCV'].set_index('Method').loc[METHODS]
    x=np.arange(len(METHODS))
    for i,(metric,label) in enumerate([('Accuracy','Top 1'),('Top2Accuracy','Top 2'),('Top3Accuracy','Top 3')]):
        ax.bar(x+(i-1)*.24,subset[metric],.24,label=label)
    ax.set_xticks(x,['TF-IDF','Weighted TF-IDF','DistilBERT','Weighted DistilBERT']); ax.set_ylim(0,1.05); ax.set_ylabel('Accuracy'); ax.set_title('Routing suggestions: pooled group cross-validation'); ax.legend(); fig.tight_layout(); fig.savefig(OUTPUT/'RoutingTopK.png',dpi=220); plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,5))
    for method in METHODS:
        part=policyComparison[(policyComparison.Protocol=='PooledDepartmentGroupCV')&(policyComparison.Method==method)].dropna(subset=['RetainedAccuracy'])
        ax.plot(part.Coverage,part.RetainedAccuracy,marker='o',label=method)
    ax.set(xlim=(0,1.05),ylim=(0,1.05),xlabel='Accepted coverage',ylabel='Retained accuracy',title='Routing confidence: coverage versus retained accuracy'); ax.legend(); fig.tight_layout(); fig.savefig(OUTPUT/'RoutingCoverage.png',dpi=220); plt.close(fig)
    summary=dict(Experiment='DirectRoutingCandidates',Methods=METHODS,Thresholds=THRESHOLDS,Departments=LABELS,
                 SourceChecksums=fingerprints,SourceFilesUnchanged=True,HeldOutAccessed=False,LabelsModified=False,
                 TrainingRecords=len(train),ValidationRecords=len(valid),DevelopmentRecords=len(development),DevelopmentGroups=int(development[base.GROUP].nunique()),
                 FoldSummaries=reference['FoldSummaries'],EveryRecordValidatedOnce=True,ClassicalMatricesMatched=len(checks),TransformerTrainingRuns=len(runs),
                 PretrainedModel=PRETRAINED,PretrainedRevision=REVISION,Seed=SEED,Epochs=EPOCHS,BatchSize=BATCH,MaximumTokens=LIMIT,
                 PyTorchVersion=torch.__version__,TransformersVersion=transformers.__version__,AccelerateVersion=accelerate.__version__,ScikitLearnVersion=sklearn.__version__,
                 ProbabilityCalibrationPerformed=False,HumanReviewOutcomesObserved=False,FinalModelSelected=False,
                 Interpretation='Development-only; ten-label evaluation; fold-local classifier heads exclude unseen training labels; all cases remain in denominator. Top-k is a suggestion list, not successful final routing. Scores uncalibrated; all routes require staff confirmation.',
                 Results=comparison.to_dict(orient='records'))
    writeJson(OUTPUT/'RoutingCandidateSummary.json',summary)
    print(comparison.to_string(index=False)); print('\nCompleted. No held-out records accessed. All source files unchanged.')


if __name__=='__main__':
    main()
