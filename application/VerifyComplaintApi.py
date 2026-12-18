"""Verify the JSON submission API without changing existing application records.

The historical final-system report remains unchanged. Default verification
adds an isolated real-model API journey after the complete previous regression
suite and the new API contract tests. --unit-only avoids real models and all
persistent-state inspection.
"""
import argparse
import json
from pathlib import Path
import secrets
import shutil
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from application import Accounts, Database as db, WebApp, ComplaintWorkflow as wf
from application import ModelRegistry as reg, InferenceService as ai
from application import VerifyStudentPortal as portal, VerifyComplaintWorkflow as checks
from application import VerifyFinalSystem as final

SESSION='/api/v1/session'
COLLECTION='/api/v1/complaints'
OUTPUT=db.ROOT/'results/complaintApi/ComplaintApiVerification.json'
TEXT='Invented complaint: a classroom projector is not displaying a presentation.'


def token(client):
    response=client.get(SESSION)
    if response.status_code!=200:
        raise RuntimeError('Synthetic API session could not be obtained')
    return response.json['csrfToken']


def send(client, description=TEXT):
    return client.post(COLLECTION,json={'description':description},
                       headers={'X-CSRF-Token':token(client)})


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder=tempfile.TemporaryDirectory(prefix='complaintApi')
        cls.addClassCleanup(cls.folder.cleanup)
        cls.base=Path(cls.folder.name)/'Base.sqlite3'
        cls.password=secrets.token_urlsafe(24)
        portal.buildFixture(cls.base, cls.password)

    def setUp(self):
        self.path=Path(self.folder.name)/(self._testMethodName+'.sqlite3')
        shutil.copyfile(self.base,self.path)
        self.stub=checks.StubInference()
        self.app=WebApp.createApp(self.path,secretKey=secrets.token_urlsafe(48),testing=True,
                                  inferenceService=self.stub)
        self.client=self.app.test_client()

    def login(self,name='demoStudentOne',client=None):
        self.assertEqual(portal.signIn(client or self.client,name,self.password).status_code,200)

    def rows(self,sql,args=()):
        return final.rows(self.path,sql,args)

    def unchanged(self):
        self.assertEqual(self.rows("SELECT count(*) AS n FROM Complaints WHERE reference LIKE 'SC-%'")[0]['n'],0)
        self.assertEqual(self.rows("SELECT count(*) AS n FROM InferenceRuns")[0]['n'],0)
        self.assertEqual(self.stub.calls,[])

    def testAnonymousDenied(self):
        self.assertEqual(self.client.get(SESSION).status_code,401)
        self.assertEqual(self.client.post(COLLECTION,json={'description':TEXT}).status_code,401)
        self.assertEqual(self.client.get(COLLECTION+'/DEMO-001').status_code,401)
        self.unchanged()

    def testNonStudentDenied(self):
        for name in ('demoStaff','demoAdmin'):
            client=self.app.test_client()
            self.login(name,client)
            self.assertEqual(client.get(SESSION).status_code,403)
            self.assertEqual(client.post(COLLECTION,json={'description':TEXT}).status_code,403)
            self.assertEqual(client.get(COLLECTION+'/DEMO-001').status_code,403)
        self.unchanged()

    def testSessionTokenAndHeaders(self):
        self.login()
        response=self.client.get(SESSION)
        self.assertEqual(set(response.json),{'role','csrfToken'})
        self.assertEqual(response.json['role'],'student')
        self.assertEqual(response.json['csrfToken'],portal.getToken(self.client,portal.NEW))
        self.assertEqual(response.headers['Cache-Control'],'no-store')
        self.assertEqual(response.headers['X-Content-Type-Options'],'nosniff')
        self.assertNotIn('Access-Control-Allow-Origin',response.headers)
        self.unchanged()

    def testMissingOrIncorrectCsrfRejected(self):
        self.login()
        for header in ({},{'X-CSRF-Token':'incorrect'},{'X-CSRF-Token':token(self.client)+', '+token(self.client)}):
            response=self.client.post(COLLECTION,json={'description':TEXT},headers=header)
            self.assertEqual(response.status_code,400)
            self.assertTrue(response.is_json)
        self.unchanged()

    def testOtherSessionTokenRejected(self):
        self.login()
        peer=self.app.test_client()
        self.login('demoStudentTwo',peer)
        self.assertEqual(self.client.post(COLLECTION,json={'description':TEXT},
            headers={'X-CSRF-Token':token(peer)}).status_code,400)
        self.unchanged()

    def testNonJsonRejected(self):
        self.login()
        self.assertEqual(self.client.post(COLLECTION,data={'description':TEXT},
            headers={'X-CSRF-Token':token(self.client)}).status_code,415)
        self.unchanged()

    def testDuplicateJsonKeysRejected(self):
        self.login()
        self.assertEqual(self.client.post(COLLECTION,data='{"description":"one","description":"two"}',
            content_type='application/json',headers={'X-CSRF-Token':token(self.client)}).status_code,400)
        self.unchanged()

    def testMalformedJsonRejected(self):
        self.login()
        for value in (b'{',b'{"description":"\xff"}',b'['*2000+b']'*2000):
            self.assertEqual(self.client.post(COLLECTION,data=value,content_type='application/json',
                headers={'X-CSRF-Token':token(self.client)}).status_code,400)
        self.unchanged()

    def testUnexpectedFieldsRejected(self):
        self.login()
        for key in ('studentId','status','reference','confirmedSeverity','csrf','category','department'):
            self.assertEqual(self.client.post(COLLECTION,json={'description':TEXT,key:'anything'},
                headers={'X-CSRF-Token':token(self.client)}).status_code,400)
        self.unchanged()

    def testInvalidDescriptionAndBodyRejected(self):
        self.login()
        values=[{},[],None,{'description':None},{'description':[]},{'description':42},
                {'description':'  '},{'description':'x'*4001},{'description':'\x00a'},
                {'description':'\ud800'}]
        for body in values:
            response=self.client.post(COLLECTION,data=json.dumps(body),content_type='application/json',
                                      headers={'X-CSRF-Token':token(self.client)})
            self.assertEqual(response.status_code,400)
        self.unchanged()

    def testOversizedBodyRejected(self):
        self.login()
        response=self.client.post(COLLECTION,json={'description':'x'*70000},
                                  headers={'X-CSRF-Token':token(self.client)})
        self.assertEqual(response.status_code,413)
        self.assertTrue(response.is_json)
        self.unchanged()

    def testUnicodeFourThousandAccepted(self):
        self.login()
        description='🙂'*4000
        response=send(self.client,description)
        self.assertEqual(response.status_code,201)
        self.assertEqual(self.client.get(response.headers['Location']).json['complaint']['description'],description)

    def testSubmitPersistsAllTasksAndReceipt(self):
        self.login()
        response=send(self.client)
        self.assertEqual(response.status_code,201)
        reference=response.json['reference']
        self.assertRegex(reference,r'^SC-[0-9A-F]{32}$')
        self.assertEqual(response.json['status'],'Pending Review')
        self.assertEqual(response.headers['Location'],COLLECTION+'/'+reference)
        self.assertEqual(response.json['detailUrl'],'/student/complaints/'+reference)
        row=self.rows('SELECT * FROM Complaints WHERE reference=?',(reference,))[0]
        self.assertEqual(row['studentId'],1)
        self.assertTrue(all(row[field] is None for field in final.ASSESSMENT))
        self.assertEqual(self.stub.calls,list(reg.TASKS))
        self.assertEqual(len(self.rows('SELECT * FROM InferenceRuns')),3)
        self.assertEqual(len(self.rows('SELECT * FROM Suggestions')),5)
        self.assertEqual(self.client.get(response.json['detailUrl']).status_code,200)

    def testOtherStudentCannotReadReceipt(self):
        self.login()
        url=send(self.client).headers['Location']
        peer=self.app.test_client()
        self.login('demoStudentTwo',peer)
        other=peer.get(url)
        self.assertEqual(other.status_code,404)
        self.assertEqual(other.json,peer.get(COLLECTION+'/NONEXISTENT').json)

    def testOwnerGetHasNoRawAiOrInternalData(self):
        self.login()
        response=send(self.client)
        body=self.client.get(response.headers['Location']).json
        self.assertEqual(set(body),{'complaint','updates'})
        self.assertEqual(set(body['complaint']),{'reference','description','status','createdAt','confirmedCategory',
                         'confirmedSeverity','confirmedDepartment'})
        self.assertEqual(body['updates'],[])
        self.assertIsNone(body['complaint']['confirmedSeverity'])
        self.assertNotIn('complaintId',body['complaint'])

    def testGetDoesNotReprocess(self):
        self.login()
        url=send(self.client).headers['Location']
        events=self.rows('SELECT * FROM ComplaintEvents ORDER BY eventId')
        for _ in range(2):
            self.assertEqual(self.client.get(url).status_code,200)
        self.assertEqual(self.stub.calls,list(reg.TASKS))
        self.assertEqual(self.rows('SELECT * FROM ComplaintEvents ORDER BY eventId'),events)

    def testRevokedSessionDenied(self):
        self.login()
        previous=token(self.client)
        Accounts.provision(self.path,'demoStudentOne',disable=True)
        self.assertEqual(self.client.post(COLLECTION,json={'description':TEXT},
            headers={'X-CSRF-Token':previous}).status_code,401)
        self.assertEqual(self.client.get(SESSION).status_code,401)
        self.unchanged()

    def testUnavailableModelsDoNotManufactureSuggestions(self):
        self.login()
        with patch.object(self.stub,'run',side_effect=lambda task,_: ai.failure(task,'Unavailable',1.0)):
            response=send(self.client)
        self.assertEqual(response.status_code,201)
        self.assertEqual(response.json['status'],'Pending Review')
        self.assertEqual(len(self.rows("SELECT * FROM InferenceRuns WHERE outcome='Unavailable' AND reviewFlag=1")),3)
        self.assertEqual(self.rows('SELECT * FROM Suggestions'),[])

    def testProcessingFailureKeepsCommittedReceipt(self):
        self.login()
        with patch.object(wf.ComplaintWorkflow,'processSubmitted',side_effect=RuntimeError('private synthetic detail')):
            response=send(self.client)
        self.assertEqual(response.status_code,201)
        self.assertEqual(response.json['status'],'Submitted')
        self.assertEqual(self.client.get(response.headers['Location']).json['complaint']['status'],'Submitted')
        self.assertNotIn('private synthetic detail',response.get_data(as_text=True))
        self.assertEqual(len(self.rows("SELECT * FROM Complaints WHERE reference LIKE 'SC-%'")),1)
        self.assertEqual(self.rows('SELECT * FROM InferenceRuns'),[])

    def testInitialPersistenceFailureGeneric(self):
        self.login()
        with patch.object(wf.ComplaintWorkflow,'createSubmission',side_effect=sqlite3.OperationalError('private synthetic detail')):
            response=send(self.client)
        self.assertEqual(response.status_code,503)
        self.assertNotIn('private synthetic detail',response.get_data(as_text=True))
        self.unchanged()

    def testHtmlFormStillSupportsFallback(self):
        self.login()
        page=self.client.get(portal.NEW)
        self.assertIn(b'data-api-url="/api/v1/complaints"',page.data)
        self.assertIn(b'/static/ComplaintApi.js',page.data)
        self.assertIn("script-src 'self'",page.headers['Content-Security-Policy'])
        self.assertIn("connect-src 'self'",page.headers['Content-Security-Policy'])
        with self.client.get('/static/ComplaintApi.js') as asset:
            self.assertEqual(asset.status_code,200)
        response=portal.submit(self.client,TEXT)
        self.assertEqual(response.status_code,303)
        self.assertEqual(self.client.get(response.headers['Location']).status_code,200)
        self.assertEqual(self.stub.calls,list(reg.TASKS))

    def testWrongHttpMethodJsonError(self):
        self.login()
        response=self.client.get(COLLECTION)
        self.assertEqual(response.status_code,405)
        self.assertTrue(response.is_json)
        self.unchanged()

    def testStudentApiExcludesPrivateNotesAfterWorkflow(self):
        with tempfile.TemporaryDirectory(prefix='apiVisibility') as folder:
            journey=final.Journey(Path(folder)/'Synthetic.sqlite3',final.JourneyStub())
            journey.createOwner()
            response=send(journey.owner,final.SHORT)
            self.assertEqual(response.status_code,201)
            ref=response.json['reference']
            labels={task:[row['label'] for row in journey.query("""SELECT s.label FROM Suggestions s
                        JOIN InferenceRuns r USING(inferenceRunId) JOIN ModelVersions m USING(modelVersionId)
                        JOIN Complaints c USING(complaintId) WHERE c.reference=? AND m.task=? ORDER BY s.rank""",(ref,task))]
                    for task in reg.TASKS}
            journey.assign(ref,labels,'accept')
            journey.note(ref,'Staff',final.PRIVATE)
            journey.note(ref,'Student',final.PUBLIC)
            detail=journey.owner.get(response.headers['Location'])
            self.assertEqual(detail.status_code,200)
            self.assertEqual(detail.json['complaint']['status'],'Assigned')
            self.assertEqual(detail.json['complaint']['confirmedCategory'],labels['Category'][0])
            self.assertEqual([u['message'] for u in detail.json['updates']],[final.PUBLIC])
            self.assertNotIn(final.PRIVATE,detail.get_data(as_text=True))
            self.assertEqual(journey.peer.get(response.headers['Location']).status_code,404)


def realApiJourney(path,inference=None):
    password=secrets.token_urlsafe(24)
    portal.buildFixture(path,password)
    app=WebApp.createApp(path,secretKey=secrets.token_urlsafe(48),testing=True,inferenceService=inference)
    client=app.test_client()
    final.require(portal.signIn(client,'demoStudentOne',password).status_code==200,'API login failed')
    records=[]
    for case,description in (('Short',final.SHORT),('Long',final.LONG)):
        response=send(client,description)
        final.require(response.status_code==201 and response.json['status']=='Pending Review','API submission failed')
        reference=response.json['reference']
        received=client.get(response.headers['Location'])
        final.require(received.status_code==200 and received.json['complaint']['description']==description,
                      'API receipt mismatch')
        queries=final.rows(path,"""SELECT m.task,m.artifactFingerprint,r.* FROM InferenceRuns r
            JOIN ModelVersions m USING(modelVersionId) JOIN Complaints c USING(complaintId)
            WHERE c.reference=? ORDER BY inferenceRunId""",(reference,))
        final.require([run['task'] for run in queries]==list(reg.TASKS),'API did not persist all model tasks')
        for run in queries:
            task=run['task']
            suggestions=final.rows(path,'SELECT rank,label,score FROM Suggestions WHERE inferenceRunId=? ORDER BY rank',
                                    (run['inferenceRunId'],))
            truncated=None if run['truncated'] is None else bool(run['truncated'])
            result=ai.InferenceResult(task,run['outcome'],run['threshold'],run['maximumScore'],bool(run['reviewFlag']),
                truncated,run['latencyMs'],tuple(ai.Suggestion(s['rank'],s['label'],s['score']) for s in suggestions))
            wf.validateResult(task,result)
            expected=case=='Long' if reg.SPECS[task].maximumTokens is not None else None
            final.require(run['outcome']=='Success' and run['artifactFingerprint']==wf.EXPECTED_FINGERPRINTS[task]
                          and truncated==expected,'Actual API adapter did not reproduce its approved contract')
            records.append(dict(Case=case,Task=task,Outcome=run['outcome'],SuggestionCount=len(suggestions),
                                Truncated=truncated,ReviewFlag=bool(run['reviewFlag'])))
        final.require(all(received.json['complaint'][name] is None for name in
                          ('confirmedCategory','confirmedSeverity','confirmedDepartment')),
                      'API exposed premature confirmation')
    snapshot=db.inspectDatabase(path)
    final.require(snapshot['TableCounts']['InferenceRuns']==6 and snapshot['TableCounts']['Suggestions']==10,
                  'Actual API suggestion count mismatch')
    return dict(SyntheticComplaints=2,SuccessfulModelInvocations=6,ModelRecords=records,
                ModelSuggestions=10,IntegrityCheck=snapshot['IntegrityCheck'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--unit-only',action='store_true')
    args=parser.parse_args()
    if not args.unit_only:
        if OUTPUT.exists():
            raise FileExistsError('Existing API verification report must be preserved')
        final.verifyPrivacy()
        before=db.inspectDatabase()
        artifacts=final.verifyArtifacts()
    _,previous=final.runTests()
    names=portal.runSuite(ApiTests)
    print('API tests passed:',len(names),'Total regression tests passed:',previous+len(names),flush=True)
    if args.unit_only:
        return
    with tempfile.TemporaryDirectory(prefix='actualComplaintApi') as folder:
        real=realApiJourney(Path(folder)/'Synthetic.sqlite3')
    final.require(before==db.inspectDatabase(),'Existing persistent database aggregate changed')
    final.require(artifacts==final.verifyArtifacts(),'Approved artifacts changed')
    final.verifyPrivacy()
    report=dict(PreviousRegressionTestsPassed=previous,ApiTestsPassed=len(names),
                TotalAutomatedTestsPassed=previous+len(names),ApiTestNames=names,
                RealApiJourney=real,ApprovedArtifactsUnchanged=True,PersistentDatabaseReadOnly=True,
                PersistentAggregateStateUnchanged=True,TrackedPrivateFiles=False,
                ResearchDataAccessed=False,TrainingPerformed=False,
                Limitations='Local HTTP test-client verification using invented complaints; browser JavaScript execution requires manual validation. No operational accuracy or production deployment evaluated.')
    OUTPUT.parent.mkdir(parents=True,exist_ok=True)
    with OUTPUT.open('x',encoding='utf-8') as handle:
        json.dump(report,handle,indent=4,allow_nan=False)
        handle.write('\n')
    print(json.dumps(report,indent=4))


if __name__=='__main__':
    main()
