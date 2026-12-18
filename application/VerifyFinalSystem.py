"""Final synthetic end-to-end application verification.

Default mode runs the full regression suite, two deterministic integrated
HTTP journeys and a real-model integrated journey using temporary SQLite
databases. No training or research data access. --unit-only omits real
models, persistent inspection, Git checks and the evidence report.
"""
import argparse
from dataclasses import replace
from importlib.metadata import version
import json
from pathlib import Path
import platform
import re
import secrets
import subprocess
import tempfile
import time
import unittest

from application import Database as db, ComplaintWorkflow as wf, ModelRegistry as reg
from application import InferenceService as ai, VerifyComplaintWorkflow as workflow
from application import VerifyStudentPortal as portal, WebApp, VerifyDatabase, VerifyWebApp
from application import VerifyStaffDashboard, VerifyStaffDecision, VerifyComplaintLifecycle
from application import VerifyAdminManagement, VerifyAccountAudit, VerifyInference

OUTPUT=db.ROOT/'results/finalSystem/FinalSystemVerification.json'
ACCOUNT='finalJourneyStudent'
SHORT='Invented test complaint: the classroom projector no longer displays lecture slides.'
LONG='Invented test complaint: the study room booking portal repeatedly displays an error. '+'booking portal error '*100
PRIVATE='Synthetic internal note: private inspection marker.'
PUBLIC='Synthetic public update: inspection has been scheduled.'
REVIEW='Synthetic staff exercise: category, severity and department reviewed independently.'
TASKS=reg.TASKS
ASSESSMENT=('confirmedCategoryId','confirmedSeverity','confirmedDepartmentId','assignedStaffId')


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def rows(path,sql,args=()):
    with db.closingConnection(path,readOnly=True) as connection:
        return [dict(row) for row in connection.execute(sql,args)]


class JourneyStub(workflow.StubInference):
    def run(self,task,text):
        result=super().run(task,text)
        if result.outcome=='Success' and reg.SPECS[task].maximumTokens is not None:
            return replace(result,truncated=len(text)>1000)
        return result


class Journey:
    """Exercise the real Flask views. Service calls are not used for mutations."""
    def __init__(self,path,inference):
        self.path=path
        self.password=secrets.token_urlsafe(24)
        self.newPassword=secrets.token_urlsafe(24)
        portal.buildFixture(path,self.password)
        self.app=WebApp.createApp(path,secretKey=secrets.token_urlsafe(48),testing=True,inferenceService=inference)
        self.admin=self.app.test_client()
        self.staff=self.app.test_client()
        self.owner=self.app.test_client()
        self.peer=self.app.test_client()
        self.aiRecords=[]

    def login(self,client,name,password=None,expected=200):
        response=portal.signIn(client,name,password or self.password)
        require(response.status_code==expected,'Unexpected synthetic login outcome')
        return response

    def query(self,sql,args=()):
        return rows(self.path,sql,args)

    def record(self,reference):
        result=self.query('SELECT * FROM Complaints WHERE reference=?',(reference,))
        require(len(result)==1,'Synthetic complaint missing')
        return result[0]

    def events(self,reference):
        return self.query('SELECT e.* FROM ComplaintEvents e JOIN Complaints c USING(complaintId) WHERE c.reference=? ORDER BY eventId',(reference,))

    def accountEvents(self):
        return self.query("SELECT * FROM AccountEvents WHERE source='WebAdministrator' ORDER BY accountEventId")

    def immutableModels(self):
        return {table:self.query('SELECT * FROM '+table+' ORDER BY rowid')
                for table in ('ModelVersions','InferenceRuns','Suggestions')}

    def form(self,client,url):
        response=client.get(url)
        require(response.status_code==200,'Could not obtain authorised synthetic form')
        body=response.get_data(as_text=True)
        csrf=re.search(r'name="csrf" value="([^"]+)"',body)
        revision=re.search(r'name="revision" value="([0-9a-f]{64})"',body)
        require(csrf is not None and revision is not None,'Missing authenticated form revision')
        return dict(csrf=csrf.group(1),revision=revision.group(1))

    def createOwner(self):
        self.login(self.admin,'demoAdmin')
        url='/admin/users/new'
        response=self.admin.post(url,data=dict(csrf=portal.getToken(self.admin,url),loginName=ACCOUNT,
                  role='student',newPassword=self.password,confirmPassword=self.password))
        require(response.status_code==303,'Administrator could not create synthetic student')
        self.ownerId=int(response.headers['Location'].rsplit('/',1)[-1])
        self.login(self.owner,ACCOUNT)
        self.login(self.peer,'demoStudentTwo')
        self.login(self.staff,'demoStaff')
        require(self.owner.get('/admin').status_code==403 and self.staff.get('/admin/audit').status_code==403,
                'Administrator-only route exposed')
        require(self.owner.get('/student').status_code==200,'New account not usable')

    def submit(self,client,text,case,expectedOutcome,expectedOwner):
        started=time.perf_counter()
        response=portal.submit(client,text)
        seconds=time.perf_counter()-started
        require(response.status_code==303,'Submission did not return a receipt')
        location=response.headers['Location']
        reference=location.rsplit('/',1)[-1]
        require(re.fullmatch('SC-[0-9A-F]{32}',reference) is not None,'Invalid complaint reference')
        row=self.record(reference)
        require(row['studentId']==expectedOwner and row['description']==text and row['status']=='Pending Review'
                and all(row[key] is None for key in ASSESSMENT),'AI prematurely confirmed an assessment or complaint submission failed')
        runs=self.query("""SELECT m.task,m.artifactFingerprint,r.* FROM InferenceRuns r
             JOIN ModelVersions m ON m.modelVersionId=r.modelVersionId WHERE complaintId=? ORDER BY inferenceRunId""",(row['complaintId'],))
        require([r['task'] for r in runs]==list(TASKS),'Expected exactly one persisted outcome per task')
        labels={}
        for run in runs:
            task=run['task']
            suggestions=self.query('SELECT rank,label,score FROM Suggestions WHERE inferenceRunId=? ORDER BY rank',(run['inferenceRunId'],))
            truncated=None if run['truncated'] is None else bool(run['truncated'])
            result=ai.InferenceResult(task,run['outcome'],run['threshold'],run['maximumScore'],bool(run['reviewFlag']),
                truncated,run['latencyMs'],tuple(ai.Suggestion(item['rank'],item['label'],item['score']) for item in suggestions))
            wf.validateResult(task,result)
            require(run['artifactFingerprint']==wf.EXPECTED_FINGERPRINTS[task] and run['outcome']==expectedOutcome,
                    'Unexpected model outcome or unapproved model version')
            if expectedOutcome=='Success':
                require(truncated==(case=='Long' if reg.SPECS[task].maximumTokens is not None else None),
                        'Unexpected synthetic truncation result')
            else:
                require(not suggestions and bool(run['reviewFlag']),'Failed task fabricated a suggestion or missed review flag')
            labels[task]=[item['label'] for item in suggestions]
            self.aiRecords.append(dict(Case=case,Task=task,Outcome=run['outcome'],Suggestions=len(suggestions),
                                       Truncated=truncated,ReviewFlag=bool(run['reviewFlag']),AdapterLatencyMs=run['latencyMs']))
        receipt=client.get(location)
        require(receipt.status_code==200 and b'Pending Review' in receipt.data and b'AI recommendations' not in receipt.data,
                'Student receipt exposed unconfirmed advice or failed to render')
        count=len(self.events(reference))
        require(client.get(location).status_code==200 and len(self.events(reference))==count,'GET refresh changed audit history')
        return reference,labels,seconds

    def assign(self,reference,labels,mode):
        url='/staff/complaints/'+reference
        if mode=='manual':
            names=dict(Category='Infrastructure',Severity='Medium',Routing='Maintenance')
            expected=['ManualNoSuggestion']*3
        elif mode=='override':
            names=dict(Category=next(label for label in reg.CATEGORIES if label!=labels['Category'][0]),
                       Severity=labels['Severity'][0],Routing=labels['Routing'][1])
            expected=['ManualOverride','AcceptedTop','AlternativeRank']
        else:
            names={task:labels[task][0] for task in TASKS}
            expected=['AcceptedTop']*3
        category=self.query('SELECT categoryId FROM Categories WHERE name=?',(names['Category'],))[0]['categoryId']
        department=self.query('SELECT departmentId FROM Departments WHERE name=?',(names['Routing'],))[0]['departmentId']
        form=self.form(self.staff,url)
        form.update(categoryId=category,severity=names['Severity'],departmentId=department,assigneeId=3,
                    reason=REVIEW,acknowledged='yes')
        result=self.staff.post(url+'/assign',data=form)
        require(result.status_code==303 and self.record(reference)['status']=='Assigned','Staff confirmation failed')
        events=[e for e in self.events(reference) if e['eventType'] in ('DecisionConfirmed','DecisionOverridden')]
        last=events[-1]
        details=json.loads(last['detailsJson'])
        require(last['actorId']==3 and details['acknowledged'] is True and details['assignedStaffId']==3
                and [d['decisionMode'] for d in details['decisions']]==expected,
                'Staff decision audit mismatch')
        require([d['finalLabel'] for d in details['decisions']]==[names[t] for t in TASKS],
                'Confirmed labels not recorded accurately')
        require(self.staff.post(url+'/assign',data=form).status_code==409,'Stale review was accepted')
        return expected

    def transition(self,reference,status,student):
        url='/staff/complaints/'+reference
        data=self.form(self.staff,url)
        marker='Synthetic milestone: '+status
        data.update(nextStatus=status,reason='Synthetic staff transition explanation.',studentMessage=marker)
        response=self.staff.post(url+'/transition',data=data)
        require(response.status_code==303 and self.record(reference)['status']==status,'Complaint lifecycle transition failed')
        body=student.get('/student/complaints/'+reference)
        require(body.status_code==200 and status.encode() in body.data and marker.encode() in body.data
                and b'Synthetic staff transition explanation.' not in body.data,'Student status or public update mismatched')

    def note(self,reference,visibility,message):
        url='/staff/complaints/'+reference
        data=self.form(self.staff,url)
        data.update(visibility=visibility,message=message)
        require(self.staff.post(url+'/update',data=data).status_code==303,'Complaint note was not saved')

    def accountAction(self,userId,operation,password=None,expected=303):
        url='/admin/users/'+str(userId)
        data=self.form(self.admin,url)
        if operation=='disable':
            data['acknowledged']='yes'
            endpoint=url+'/disable'
        else:
            data.update(action=operation,newPassword=password,confirmPassword=password)
            endpoint=url+'/password'
        response=self.admin.post(endpoint,data=data)
        require(response.status_code==expected,'Unexpected account operation outcome')

    def checkPrivacy(self,reference):
        ownerPage=self.owner.get('/student/complaints/'+reference)
        staffPage=self.staff.get('/staff/complaints/'+reference)
        require(ownerPage.status_code==200 and PUBLIC.encode() in ownerPage.data and PRIVATE.encode() not in ownerPage.data
                and REVIEW.encode() not in ownerPage.data and b'AI recommendations' not in ownerPage.data
                and staffPage.status_code==200 and PRIVATE.encode() in staffPage.data,
                'Private notes or staff audit leaked or public update missing')

    def success(self):
        self.createOwner()
        first,firstLabels,shortSeconds=self.submit(self.owner,SHORT,'Short','Success',self.ownerId)
        second,secondLabels,longSeconds=self.submit(self.peer,LONG,'Long','Success',2)
        require(self.peer.get('/student/complaints/'+first).status_code==404
                and self.owner.get('/student/complaints/'+second).status_code==404
                and self.owner.get('/staff/complaints/'+first).status_code==403,'Complaint authorisation bypass')
        immutable=self.immutableModels()
        firstModes=self.assign(first,firstLabels,'accept')
        # An account with a live complaint assignment cannot be disabled.
        before=len(self.accountEvents())
        self.accountAction(3,'disable',expected=409)
        require(len(self.accountEvents())==before,'Failed staff disable wrote an account event')
        self.note(first,'Staff',PRIVATE)
        self.note(first,'Student',PUBLIC)
        self.checkPrivacy(first)
        for status in ('In Progress','Resolved','Closed'):
            self.transition(first,status,self.owner)
        # Reopen and require a fresh human assessment; do not rerun inference.
        self.transition(first,'Pending Review',self.owner)
        require(all(self.record(first)[key] is None for key in ASSESSMENT),'Reopened complaint retained confirmed decisions')
        self.assign(first,firstLabels,'accept')
        for status in ('In Progress','Resolved','Closed'):
            self.transition(first,status,self.owner)
        secondModes=self.assign(second,secondLabels,'override')
        for status in ('In Progress','Resolved','Closed'):
            self.transition(second,status,self.peer)
        self.checkPrivacy(first)
        require(self.immutableModels()==immutable,'Staff actions changed immutable model evidence')
        states=[e['newState'] for e in self.events(first) if e['eventType'] in ('StatusChanged','Reopened')]
        require(states==['Pending Review','Assigned','In Progress','Resolved','Closed','Pending Review','Assigned','In Progress','Resolved','Closed'],
                'Full complaint lifecycle audit sequence differs')
        # Account controls preserve complaints and evidence, and revoke old sessions.
        self.accountAction(self.ownerId,'disable')
        require(self.owner.get('/student').status_code==302,'Disabled session remained usable')
        self.login(self.owner,ACCOUNT,expected=401)
        self.accountAction(self.ownerId,'enable',self.newPassword)
        self.login(self.owner,ACCOUNT,password=self.newPassword)
        require(self.owner.get('/student/complaints/'+first).status_code==200,'Reactivated account lost complaint')
        resetPassword=secrets.token_urlsafe(24)
        self.accountAction(self.ownerId,'reset',resetPassword)
        require(self.owner.get('/student').status_code==302,'Old session survived password reset')
        self.login(self.owner,ACCOUNT,password=resetPassword)
        self.checkPrivacy(first)
        events=self.accountEvents()
        require([e['eventType'] for e in events]==['Created','Disabled','Enabled','PasswordReset']
                and all(e['actorLoginName']=='demoAdmin' and e['targetLoginName']==ACCOUNT for e in events),
                'Account audit journey did not match actual actions')
        history=self.admin.get('/admin/audit',query_string={'q':ACCOUNT,'source':'WebAdministrator'})
        require(history.status_code==200 and b'4 matching events' in history.data
                and all(secret.encode() not in history.data for secret in (self.password,self.newPassword,resetPassword)),
                'Audit UI count or secret handling failed')
        queue=self.staff.get('/staff',query_string={'status':'Closed'})
        require(queue.status_code==200 and first.encode() in queue.data and second.encode() in queue.data,
                'Staff dashboard missing closed complaints')
        snapshot=db.inspectDatabase(self.path)
        require(snapshot['TableCounts']['InferenceRuns']==6 and snapshot['TableCounts']['Suggestions']==10
                and snapshot['TableCounts']['ModelVersions']==3,'End-to-end model record counts mismatch')
        require(self.record(first)['status']==self.record(second)['status']=='Closed','Final complaint status mismatch')
        require(self.immutableModels()==immutable,'Account mutations changed model evidence')
        return dict(SyntheticComplaints=2,SuccessfulModelInvocations=6,ModelRecords=self.aiRecords,
                    ShortSubmissionSeconds=round(shortSeconds,3),LongSubmissionSeconds=round(longSeconds,3),
                    FirstDecisionModes=firstModes,SecondDecisionModes=secondModes,
                    FinalStatuses=['Closed','Closed'],ReopenedAndReassessed=True,StaleReviewRejected=True,
                    CrossStudentAccessDenied=True,PrivateNotesHidden=True,ActiveAssignmentDisableBlocked=True,
                    DisableAndPasswordResetRevokedSessions=True,AccountEventsRecorded=len(events),
                    ModelEvidenceUnchanged=True,SyntheticDatabaseIntegrity=snapshot['IntegrityCheck'])

    def failed(self):
        self.createOwner()
        reference,labels,_=self.submit(self.owner,SHORT,'Short','Unavailable',self.ownerId)
        immutable=self.immutableModels()
        modes=self.assign(reference,labels,'manual')
        for status in ('In Progress','Resolved','Closed'):
            self.transition(reference,status,self.owner)
        require(self.immutableModels()==immutable,'Manual fallback altered original failed model evidence')
        result=db.inspectDatabase(self.path)
        require(result['TableCounts']['InferenceRuns']==3 and result['TableCounts']['Suggestions']==0,
                'Manual fallback fabricated model suggestions')
        return dict(SyntheticComplaints=1,UnavailableModelInvocations=3,ModelRecords=self.aiRecords,
                    DecisionModes=modes,FinalStatus='Closed',ManualFallbackVerified=True,
                    ModelEvidenceUnchanged=True,SyntheticDatabaseIntegrity=result['IntegrityCheck'])


class IntegratedTests(unittest.TestCase):
    def testIntegratedSuccessAndReopening(self):
        with tempfile.TemporaryDirectory(prefix='finalStubSuccess') as folder:
            stub=JourneyStub()
            journey=Journey(Path(folder)/'Synthetic.sqlite3',stub)
            result=journey.success()
            self.assertEqual(stub.calls,list(TASKS)*2)
            self.assertEqual(result['FinalStatuses'],['Closed','Closed'])

    def testIntegratedUnavailableModelFallback(self):
        with tempfile.TemporaryDirectory(prefix='finalStubUnavailable') as folder:
            stub=JourneyStub({task:ai.failure(task,'Unavailable',1) for task in TASKS})
            journey=Journey(Path(folder)/'Synthetic.sqlite3',stub)
            result=journey.failed()
            self.assertEqual(stub.calls,list(TASKS))
            self.assertTrue(result['ManualFallbackVerified'])


def runTests():
    suites=(('InferenceContract',VerifyInference.ContractTests),('Database',VerifyDatabase.DatabaseTests),('ComplaintWorkflow',workflow.WorkflowTests),
            ('Authentication',VerifyWebApp.FoundationTests),('StudentPortal',portal.PortalTests),
            ('StaffDashboard',VerifyStaffDashboard.StaffTests),('StaffDecision',VerifyStaffDecision.DecisionTests),
            ('ComplaintLifecycle',VerifyComplaintLifecycle.LifecycleTests),('AdminManagement',VerifyAdminManagement.AdminTests),
            ('Migration',VerifyAccountAudit.MigrationTests),('AccountAudit',VerifyAccountAudit.AuditTests),
            ('IntegratedSynthetic',IntegratedTests))
    result={}
    for name,case in suites:
        print('Running '+name+' tests...',flush=True)
        names=portal.runSuite(case)
        result[name+'TestsExecuted']=len(names)
        result[name+'TestsPassed']=len(names)
        result[name+'TestNames']=names
    total=sum(result[name+'TestsPassed'] for name,_ in suites)
    print('Total automated tests passed:',total,flush=True)
    return result,total


def verifyPrivacy():
    db.verifyPrivatePath()
    private=['models','data/processed','data/application']
    tracked=subprocess.check_output(['git','ls-files','--',*private],cwd=db.ROOT,text=True)
    require(not tracked.strip(),'Tracked private project files detected')
    for relative in (reg.MANIFEST,reg.SEVERITY_FILE,reg.CATEGORY_DIR/'model.safetensors',reg.ROUTING_DIR/'model.safetensors'):
        require(subprocess.run(['git','check-ignore','-q','--',relative.as_posix()],cwd=db.ROOT).returncode==0,
                'Expected private model file is not Git-ignored')


def verifyArtifacts():
    approved=wf.ApprovedRegistry()
    evidence={}
    for task in TASKS:
        approved.verify(task)
        evidence[task]=approved.registry.entry(task)['artifactFingerprint']
    return dict(Fingerprints=evidence,RegistrySHA256=reg.checksum(db.ROOT/reg.MANIFEST))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--unit-only',action='store_true',help='Regression and synthetic HTTP journeys only; no evidence report or real inference')
    args=parser.parse_args()
    if not args.unit_only:
        if OUTPUT.exists():
            raise FileExistsError('Final system verification evidence already exists')
        verifyPrivacy()
        before=db.inspectDatabase()
        print('Verifying approved local model artifacts...',flush=True)
        artifactsBefore=verifyArtifacts()
    result,total=runTests()
    if args.unit_only:
        return
    print('Running real-model end-to-end HTTP journey on invented complaints...',flush=True)
    with tempfile.TemporaryDirectory(prefix='finalRealModelJourney') as folder:
        real=Journey(Path(folder)/'Synthetic.sqlite3',None).success()
    artifactsAfter=verifyArtifacts()
    require(artifactsBefore==artifactsAfter,'Approved model artifact fingerprints changed')
    require(before==db.inspectDatabase(),'Persistent database aggregate state changed')
    verifyPrivacy()
    report=dict(Experiment='FinalSystemVerification',PythonVersion=platform.python_version(),FlaskVersion=version('Flask'),
        WerkzeugVersion=version('Werkzeug'),SQLiteVersion=before['SQLiteVersion'],SchemaVersion=db.VERSION,
        SchemaSHA256=reg.checksum(db.SCHEMA),AccountAuditMigrationSHA256=reg.checksum(db.AUDIT_MIGRATION),
        **result,TotalAutomatedTestsPassed=total,RealModelJourneyPassed=True,RealModelJourney=real,
        VerifiedModelArtifacts=artifactsBefore,ApprovedArtifactsUnchanged=True,TrackedPrivateFiles=False,
        PersistentDatabaseReadOnly=True,PersistentAggregateStateUnchanged=True,
        SyntheticComplaintsOnly=True,ResearchDataAccessed=False,IndependentTestAccessed=False,TrainingPerformed=False,
        Limitations='Local Flask HTTP test client and invented complaint workflow verification, not a production deployment, real-user study, model accuracy evaluation, browser rendering or operational latency benchmark. Adapter latency and submission timing are descriptive single-run measurements.')
    OUTPUT.parent.mkdir(parents=True,exist_ok=True)
    with OUTPUT.open('x',encoding='utf-8') as handle:
        json.dump(report,handle,indent=4,allow_nan=False)
        handle.write('\n')
    print(json.dumps(report,indent=4,allow_nan=False))


if __name__=='__main__':
    main()
