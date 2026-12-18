"""Private local annotation workflow for an eight-category research extension.

The original five-label development pool is never edited. No held-out data,
external data, trained model or live application database is opened.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import hmac
import io
import json
import os
from pathlib import Path
import random
import secrets
import subprocess
import tempfile
import unicodedata

from flask import Flask, abort, redirect, render_template, request, session, url_for

from evaluation.EightCategorySuggestions import VERSION as DRAFT_VERSION, suggestCategory

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'data/processed/trainPool.csv'
REVIEW = ROOT / 'data/review/EightCategoryReview/ReviewDecisions.json'
PREPARATION = ROOT / 'results/eightCategoryReview/EightCategoryPreparation.json'
READINESS = ROOT / 'results/eightCategoryReview/EightCategoryReadiness.json'
SOURCE_SHA = 'c5045648cbd3d19bc563d7b28312e67779d67c0d4e49bfebef9f25335f0629f7'
EXPECTED_COUNTS = (273, 268, 153)
CATEGORIES = ('Academic', 'Assessment', 'Registration', 'Fees', 'Facilities', 'IT', 'Library', 'Student Services')
ORIGINAL = {'Academic', 'Administrative', 'Finance', 'Infrastructure', 'Technical'}
DEPARTMENTS = {'Canteen','Department Head','Finance','IT','Library','Maintenance',
               'Proctorial','Registrar','Student Welfare','Transport & Parking'}
FIELDS = ('Complaint_Description','Category','Primary_Department','Complaint_Group_ID')
METHODS = ('human', 'human-assisted', 'ai-draft')
LABELS = (*CATEGORIES, 'Unclear', 'Out of scope')
CONFIDENCE = ('High','Medium','Low')
SEED = 42
PAGE_SIZE = 12
MIN_GROUPS = 5
GUIDE = (
    ('Academic', 'Teaching, curriculum, course delivery, learning support or instructor conduct related to teaching. Excludes exams or marking.', 'A lecturer regularly cancels teaching sessions.'),
    ('Assessment', 'Exam arrangements, coursework marking, grades, assessment feedback, appeals or assessment deadlines.', 'My marked assignment has not been returned.'),
    ('Registration', 'Admission, enrolment, module registration, add/drop and official registration records. System errors are IT if the technical fault is the primary issue.', 'I cannot enrol because my registration record is incorrect.'),
    ('Fees', 'Tuition, institutional charges, fee statements, refunds, fee payment and fee-related financial arrangements.', 'My tuition invoice includes an incorrect charge.'),
    ('Facilities', 'Physical campus premises, installed facilities, cleanliness, accessibility, building maintenance and physical environment.', 'The classroom air conditioning is broken.'),
    ('IT', 'Computer, network, software, digital access or electronic equipment faults, regardless of location.', 'University Wi-Fi keeps disconnecting.'),
    ('Library', 'Library-specific lending, collections, resource access, library policies and library service or booking processes, excluding primarily technical or physical faults.', 'A required textbook cannot be borrowed because of a library loan-policy problem.'),
    ('Student Services', 'Student-facing administrative or support services not more specifically covered above, including welfare, transport, catering and non-fee support.', 'The student support office has not responded to my request.'),
)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def normalise(text):
    return ' '.join(unicodedata.normalize('NFC',text).casefold().split())


def prepareRows(rawRows):
    """Deduplicate with the existing source rules, blind labels, and shuffle."""
    unique={}
    for row in rawRows:
        if any(not isinstance(row.get(field),str) or not row[field].strip() for field in FIELDS):
            raise ValueError('Missing development field')
        if row['Category'] not in ORIGINAL or row['Primary_Department'] not in DEPARTMENTS:
            raise ValueError('Unexpected source annotation vocabulary')
        key=normalise(row['Complaint_Description'])
        previous=unique.get(key)
        if previous:
            if any(previous[field]!=row[field] for field in FIELDS[1:]):
                raise ValueError('Conflicting duplicate annotations; stop for review')
        else:
            unique[key]=row
    items=list(unique.values())
    random.Random(SEED).shuffle(items)
    records=[{'id':f'ECR{number:03d}','text':row['Complaint_Description'],
              'group':row['Complaint_Group_ID']} for number,row in enumerate(items,1)]
    return records, (len(rawRows),len(records),len({row['group'] for row in records}))


def loadDevelopment(source=SOURCE, expectedDigest=SOURCE_SHA, expectedCounts=EXPECTED_COUNTS):
    # Read the verified development file only. The caller never opens test.csv.
    raw=Path(source).read_bytes()
    if sha(raw)!=expectedDigest:
        raise ValueError('Training pool checksum mismatch; stop and investigate')
    reader=csv.DictReader(io.StringIO(raw.decode('utf-8-sig'),newline=''))
    if not reader.fieldnames or len(set(reader.fieldnames))!=len(reader.fieldnames) or not set(FIELDS)<=set(reader.fieldnames):
        raise ValueError('Invalid development CSV header')
    rows=list(reader)
    if not rows:
        raise ValueError('Empty development pool')
    records,counts=prepareRows(rows)
    if counts!=expectedCounts or sha(Path(source).read_bytes())!=expectedDigest:
        raise ValueError('Unexpected audited source counts or change')
    if expectedDigest==SOURCE_SHA:
        if {r['Category'] for r in rows}!=ORIGINAL or {r['Primary_Department'] for r in rows}!=DEPARTMENTS:
            raise ValueError('Unexpected audited source coverage')
    return records,counts


def verifyPrivatePaths():
    for path in (SOURCE,REVIEW):
        if not path.resolve().is_relative_to(ROOT.resolve()/'data'):
            raise RuntimeError('Review data must remain inside the local data directory')
        relative=path.relative_to(ROOT).as_posix()
        if subprocess.run(['git','check-ignore','-q','--',relative],cwd=ROOT).returncode:
            raise RuntimeError('Expected private path is not Git ignored')
    tracked=subprocess.check_output(['git','ls-files','--','data/processed','data/review'],cwd=ROOT,text=True)
    if tracked.strip():
        raise RuntimeError('Private dataset/review paths contain tracked files')


def freshState(method, digest=SOURCE_SHA):
    if method not in METHODS:
        raise ValueError('Select an honest annotation method')
    return {'schema':1,'sourceSha256':digest,'taxonomy':list(CATEGORIES),
            'annotationMethod':method,'revision':0,'decisions':{}}


def decision(label, confidence, note):
    if not all(isinstance(v,str) for v in (label,confidence,note)):
        raise ValueError('Invalid annotation field')
    note=note.strip()
    if len(note)>300 or any(ord(c)<32 and c not in '\t\n\r' for c in note):
        raise ValueError('Notes must be at most 300 characters without control characters')
    if label=='' and confidence=='' and note=='':
        return None
    if label not in LABELS or confidence not in CONFIDENCE:
        raise ValueError('Choose a category and confidence (or leave all fields blank)')
    if (label in ('Unclear','Out of scope') or confidence=='Low') and not note:
        raise ValueError('Explain uncertain or excluded decisions briefly')
    return {'label':label,'confidence':confidence,'note':note}


def validateState(state, records, digest):
    if (not isinstance(state,dict) or set(state)!={'schema','sourceSha256','taxonomy','annotationMethod','revision','decisions'}
            or type(state['schema']) is not int or state['schema']!=1 or state['sourceSha256']!=digest
            or state['taxonomy']!=list(CATEGORIES) or state['annotationMethod'] not in METHODS
            or type(state['revision']) is not int or state['revision']<0 or not isinstance(state['decisions'],dict)):
        raise ValueError('Review state does not match the verified dataset and taxonomy')
    ids={r['id'] for r in records}
    if set(state['decisions'])-ids:
        raise ValueError('Review includes an unknown record')
    for value in state['decisions'].values():
        if not isinstance(value,dict) or set(value)!={'label','confidence','note'} or decision(**value)!=value:
            raise ValueError('Invalid saved review decision')
    return state


def readState(path, records, digest=SOURCE_SHA):
    return validateState(json.loads(Path(path).read_text(encoding='utf-8')),records,digest)


def writeState(path,state,initial=False):
    path=Path(path)
    value=json.dumps(state,ensure_ascii=True,indent=2,allow_nan=False)+'\n'
    if initial:
        with path.open('x',encoding='utf-8') as handle:
            handle.write(value)
        return
    # Replace within private directory only after complete serialisation.
    temporary=None
    try:
        with tempfile.NamedTemporaryFile(mode='w',encoding='utf-8',dir=path.parent,prefix='Review',suffix='.tmp',delete=False) as handle:
            temporary=Path(handle.name)
            handle.write(value)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary,path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def countsFor(records,state,checkFolds=True):
    decisions=state['decisions']
    supported=Counter()
    groups=defaultdict(set)
    groupLabels=defaultdict(set)
    missing=uncertain=excluded=0
    qualified=[]
    for row in records:
        entry=decisions.get(row['id'])
        if entry is None:
            missing+=1
        elif entry['label']=='Unclear' or entry['confidence']=='Low':
            uncertain+=1
        elif entry['label']=='Out of scope':
            excluded+=1
        else:
            label=entry['label']
            supported[label]+=1
            groups[label].add(row['group'])
            groupLabels[row['group']].add(label)
            qualified.append((row['group'],label))
    coverage=[{'Category':label,'ReviewedRecords':supported[label],
               'DistinctGroups':len(groups[label]),'MeetsScreeningMinimum':len(groups[label])>=MIN_GROUPS}
              for label in CATEGORIES]
    complete=not missing and not uncertain
    enough=all(row['MeetsScreeningMinimum'] for row in coverage)
    foldsFeasible=None
    foldCoverage=[]
    if checkFolds and complete and enough and state['annotationMethod']!='ai-draft':
        from sklearn.model_selection import StratifiedGroupKFold
        groupIds,labels=zip(*qualified)
        splitter=StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=SEED)
        foldsFeasible=True
        for index,(train,validation) in enumerate(splitter.split(list(range(len(labels))),labels,groupIds),1):
            trainLabels={labels[i] for i in train}
            valLabels={labels[i] for i in validation}
            overlap={groupIds[i] for i in train}&{groupIds[i] for i in validation}
            completeFold=trainLabels==set(CATEGORIES) and valLabels==set(CATEGORIES) and not overlap
            foldsFeasible=foldsFeasible and completeFold
            foldCoverage.append({'Fold':index,'TrainingRecords':len(train),'ValidationRecords':len(validation),
                'AllCategoriesInBothPartitions':trainLabels==set(CATEGORIES) and valLabels==set(CATEGORIES),
                'GroupOverlap':len(overlap)})
    return {'AnnotationMethodSelfReported':state['annotationMethod'],'TotalReviewRecords':len(records),
            'DecisionsSaved':len(decisions),'UnreviewedRecords':missing,'UncertainRecords':uncertain,
            'ExcludedOutOfScopeRecords':excluded,'CandidateLabelledRecords':len(qualified),
            'CategoryCoverage':coverage,'GroupsWithMultipleNewLabels':sum(len(v)>1 for v in groupLabels.values()),
            'MinimumDistinctGroupsPerCategory':MIN_GROUPS,'AllRecordsReviewedWithoutUnresolvedLabels':complete,
            'AllCategoriesMeetScreeningMinimum':enough,'ThreeFoldDevelopmentCoverageFeasible':foldsFeasible,
            'FoldCoverage':foldCoverage,
            'EligibleForDevelopmentExperiment':bool(complete and enough and foldsFeasible and state['annotationMethod']!='ai-draft'),
            'GoldLabelsIndependentlyVerified':False,'IndependentTestAccessed':False,
            'TrainingPerformed':False,'ExternalDataUsed':False,
            'LocalPhraseDraftAssistantAvailable':state['annotationMethod']=='human-assisted',
            'LocalPhraseDraftAssistantVersion':DRAFT_VERSION,
            'PerRecordAssistanceProvenanceRecorded':False,
            'Interpretation':'Provisional human-reviewed labels, not independently established ground truth. Passing this screen does not establish predictive accuracy or sufficient sample size.'}


def createReviewApp(records,path,secret,digest=SOURCE_SHA):
    app=Flask(__name__)
    app.config.update(SECRET_KEY=secret,TRUSTED_HOSTS=['127.0.0.1','localhost'],
                      SESSION_COOKIE_HTTPONLY=True,SESSION_COOKIE_SAMESITE='Strict',
                      SESSION_COOKIE_NAME='categoryreviewsession',MAX_CONTENT_LENGTH=65536)
    pages=max(1,(len(records)+PAGE_SIZE-1)//PAGE_SIZE)
    def pageNumber(value):
        if not isinstance(value,str) or len(value)>4 or not value.isascii() or not value.isdecimal():
            abort(400)
        parsed=int(value)
        if str(parsed)!=value or not 1<=parsed<=pages:
            abort(400)
        return parsed
    def pageRecords(page):
        return records[(page-1)*PAGE_SIZE:page*PAGE_SIZE]
    def csrf():
        if 'csrf' not in session:
            session['csrf']=secrets.token_urlsafe(32)
        return session['csrf']
    def render(page,state,error=None,code=200,draft=None):
        # Suggestions consider only the text, never original/routing labels,
        # group IDs, or model predictions. Do not suggest over saved decisions.
        assistance=state['annotationMethod']=='human-assisted'
        rows=[]
        for row in pageRecords(page):
            ident=row['id']
            entry=(draft if draft is not None else state['decisions']).get(ident,{})
            suggestion=suggestCategory(row['text']) if assistance and ident not in state['decisions'] else None
            rows.append({'id':ident,'text':row['text'],'decision':entry,'suggestion':suggestion,
                         'saved':ident in state['decisions']})
        return render_template('EightCategoryReview.html',rows=rows,page=page,pages=pages,
                guide=GUIDE,labels=LABELS,confidence=CONFIDENCE,csrf=csrf(),revision=state['revision'],
                summary=countsFor(records,state,checkFolds=False),error=error,assistance=assistance),code
    @app.after_request
    def headers(response):
        response.headers['Cache-Control']='no-store'
        response.headers['X-Content-Type-Options']='nosniff'
        response.headers['X-Frame-Options']='DENY'
        response.headers['Referrer-Policy']='no-referrer'
        response.headers['Content-Security-Policy']="default-src 'none'; style-src 'self'; script-src 'self'; form-action 'self'; base-uri 'none'; frame-ancestors 'none'"
        return response
    @app.get('/')
    def home():
        if set(request.args)-{'page'} or any(len(request.args.getlist(k))!=1 for k in request.args):
            abort(400)
        page=pageNumber(request.args.get('page','1'))
        return render(page,readState(path,records,digest))
    @app.post('/save')
    def save():
        page=pageNumber(request.form.get('page',''))
        fields={'csrf','page','revision','action'}
        for row in pageRecords(page):
            fields.update(f"{field}{row['id']}" for field in ('label','confidence','note'))
        if request.files or set(request.form)!=fields or any(len(request.form.getlist(k))!=1 for k in fields):
            abort(400)
        expected=session.get('csrf')
        if not isinstance(expected,str) or not hmac.compare_digest(expected.encode(),request.form['csrf'].encode()):
            abort(400)
        if request.form['action'] not in ('save','next'):
            abort(400)
        state=readState(path,records,digest)
        if request.form['revision']!=str(state['revision']):
            return render(page,state,'Review changed since this page was opened. Please reload.',409)
        changes=dict(state['decisions'])
        for row in pageRecords(page):
            ident=row['id']
            try:
                item=decision(*(request.form[field+ident] for field in ('label','confidence','note')))
            except ValueError as error:
                # Redisplay valid submitted values to allow correction; invalid
                # inputs cannot reach the persisted state.
                shown={itemRow['id']:{field:request.form[field+itemRow['id']] for field in ('label','confidence','note')}
                       for itemRow in pageRecords(page)}
                # Summary always reflects saved state; do not count draft rows.
                return render(page,state,f'{ident}: {error}. No changes saved; correct and resubmit.',400,shown)
            if item is None:
                changes.pop(ident,None)
            else:
                changes[ident]=item
        updated={**state,'revision':state['revision']+1,'decisions':changes}
        validateState(updated,records,digest)
        writeState(path,updated)
        target=min(page+1,pages) if request.form['action']=='next' else page
        return redirect(url_for('home',page=target),code=303)
    return app


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('prepare','serve','assess','record'))
    parser.add_argument('--method',choices=METHODS,help='Required with prepare; report actual review method')
    args=parser.parse_args()
    verifyPrivatePaths()
    records,counts=loadDevelopment()
    if args.action=='prepare':
        if args.method is None:
            parser.error('prepare requires --method human, human-assisted, or ai-draft')
        if REVIEW.exists() or PREPARATION.exists():
            raise FileExistsError('Existing review or preparation report must be preserved')
        REVIEW.parent.mkdir(parents=True,exist_ok=False)
        writeState(REVIEW,freshState(args.method),initial=True)
        report={'OriginalDevelopmentRecords':counts[0],'UniqueReviewRecords':counts[1],
                'DistinctComplaintGroups':counts[2],'RepeatedTextsRemoved':counts[0]-counts[1],
                'RequiredCategories':list(CATEGORIES),'DevelopmentPoolSHA256':SOURCE_SHA,
                'BlindedReviewPrepared':True,'AnnotationMethodSelfReported':args.method,
                'LabelsCreated':0,'OriginalSourceUnchanged':sha(SOURCE.read_bytes())==SOURCE_SHA,
                'IndependentTestAccessed':False,'ExternalDataUsed':False,'TrainingPerformed':False}
        PREPARATION.parent.mkdir(parents=True,exist_ok=True)
        writeState(PREPARATION,report,initial=True)
        print(json.dumps(report,indent=2))
    else:
        if args.method is not None:
            parser.error('--method is only used when creating a review')
        state=readState(REVIEW,records)
        if args.action=='serve':
            print('Private review at http://127.0.0.1:5001 — do not expose this server or share complaint text.')
            createReviewApp(records,REVIEW,secrets.token_urlsafe(48)).run(host='127.0.0.1',port=5001,debug=False,threaded=False,use_reloader=False)
        else:
            report=countsFor(records,state)
            report['SourceUnchanged']=sha(SOURCE.read_bytes())==SOURCE_SHA
            if args.action=='record':
                if READINESS.exists():
                    raise FileExistsError('Existing readiness report must be preserved')
                READINESS.parent.mkdir(parents=True,exist_ok=True)
                writeState(READINESS,report,initial=True)
            print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
