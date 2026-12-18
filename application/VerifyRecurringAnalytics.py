"""Verify recurring issue reporting, API compatibility and read-only behaviour."""
import argparse
from datetime import date
import hashlib
import json
from pathlib import Path
import secrets
import shutil
import tempfile
import unittest
from unittest.mock import patch

from application import Accounts, Database as db, WebApp, StaffReadService as staff
from application import RecurringAnalyticsService as analytics, ComplaintWorkflow as wf
from application import VerifyStudentPortal as portal, VerifyComplaintWorkflow as workflow
from application import VerifyFinalSystem as final, VerifyComplaintApi as api

OUTPUT = db.ROOT / 'results/recurringAnalytics/RecurringAnalyticsVerification.json'
URL = '/staff/analytics'
TODAY = date(2026, 2, 18)  # Fixed reference clock for reproducible boundary tests.
MARKER = 'Synthetic analytics private complaint text marker'


def insertComplaint(connection, reference, timestamp, category=None, department=None,
                    status='Submitted', owner=1):
    # Synthetic fixture only, preserves the legal database state transitions.
    ident = connection.execute(
        'INSERT INTO Complaints(reference,studentId,description,createdAt) VALUES (?,?,?,?)',
        (reference, owner, MARKER, timestamp)).lastrowid
    if status != 'Submitted':
        connection.execute("UPDATE Complaints SET status='Pending Review' WHERE complaintId=?", (ident,))
    if status in ('Assigned', 'In Progress', 'Resolved', 'Closed'):
        connection.execute("""UPDATE Complaints SET status='Assigned',
            confirmedCategoryId=(SELECT categoryId FROM Categories WHERE name=?),
            confirmedDepartmentId=(SELECT departmentId FROM Departments WHERE name=?),
            confirmedSeverity='Medium',assignedStaffId=3 WHERE complaintId=?""",
            (category, department, ident))
        for nextStatus in ('In Progress', 'Resolved', 'Closed'):
            if status == 'Assigned':
                break
            connection.execute('UPDATE Complaints SET status=? WHERE complaintId=?', (nextStatus, ident))
            if nextStatus == status:
                break
    return ident


class AnalyticsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory(prefix='recurringAnalytics')
        cls.addClassCleanup(cls.folder.cleanup)
        cls.base = Path(cls.folder.name) / 'Base.sqlite3'
        cls.password = secrets.token_urlsafe(24)
        portal.buildFixture(cls.base, cls.password)
        with db.closingConnection(cls.base) as c, db.transaction(c):
            c.execute("UPDATE Complaints SET createdAt='2025-08-24T08:00:00Z'")
            cases = [
                ('PATTERN-A', '2026-01-26T00:00:00Z', 'Technical', 'IT', 'Assigned'),
                ('PATTERN-B', '2026-02-01T23:59:59.999Z', 'Technical', 'IT', 'Resolved'),
                ('PATTERN-C', '2026-02-02T00:00:00Z', 'Technical', 'IT', 'Closed'),
                ('SINGLE-A', '2026-02-18T23:59:59Z', 'Technical', 'Maintenance', 'In Progress'),
                ('SINGLE-B', '2026-02-18T00:00:00Z', 'Academic', 'Department Head', 'Assigned'),
                ('SINGLE-C', '2026-02-09T00:00:00Z', 'Finance', 'Finance', 'Closed'),
                ('UNSUBMITTED-REVIEW', '2026-02-18T11:22:33Z', None, None, 'Submitted'),
                ('BEFORE-WINDOW', '2026-01-25T23:59:59.999Z', 'Finance', 'Finance', 'Assigned'),
                ('LONG-WINDOW', '2025-09-01T08:00:00Z', 'Academic', 'Department Head', 'Assigned'),
                ('OUTSIDE-WINDOW', '2025-08-24T23:59:59Z', 'Technical', 'IT', 'Assigned'),
                ('FUTURE', '2026-02-19T00:00:00Z', 'Technical', 'IT', 'Assigned'),
            ]
            for index, case in enumerate(cases):
                insertComplaint(c, *case, owner=1+(index%2))
            reopened = insertComplaint(c, 'REOPENED', '2026-02-18T12:00:00Z',
                                       'Technical', 'IT', 'Resolved')
            c.execute("""UPDATE Complaints SET status='Pending Review',confirmedCategoryId=NULL,
                confirmedDepartmentId=NULL,confirmedSeverity=NULL,assignedStaffId=NULL WHERE complaintId=?""",
                (reopened,))
            wf.addEvent(c, reopened, 'Reopened', 'Synthetic prior assessment marker',
                        'Resolved', 'Pending Review', 3, {'priorAssessment':{'category':'Technical','department':'IT'}})
            c.execute("INSERT INTO ComplaintUpdates(complaintId,authorId,visibility,message) VALUES (?,3,'Staff',?)",
                      (reopened,'Secret staff analytics note marker'))
        service = wf.ComplaintWorkflow(cls.base, workflow.StubInference())
        receipt = service.createSubmission(1, MARKER+' AI-only')
        service.processSubmitted(receipt.complaintId)
        with db.closingConnection(cls.base) as c, db.transaction(c):
            c.execute("UPDATE Complaints SET createdAt='2026-02-09T09:00:00Z' WHERE complaintId=?",
                      (receipt.complaintId,))
        cls.aiOnly = receipt.complaintId

    def setUp(self):
        self.path = Path(self.folder.name) / (self._testMethodName+'.sqlite3')
        shutil.copyfile(self.base, self.path)
        self.stub = workflow.StubInference()
        self.app = WebApp.createApp(self.path, secretKey=secrets.token_urlsafe(48), testing=True,
                                    inferenceService=self.stub)
        self.client = self.app.test_client()

    def data(self, weeks=4, today=TODAY, actor=3):
        return analytics.readAnalytics(self.path, actor, weeks, today)

    def login(self, name='demoStaff', client=None):
        self.assertEqual(portal.signIn(client or self.client,name,self.password).status_code,200)

    def page(self, query='?weeks=4'):
        with patch.object(analytics,'todayUtc',return_value=TODAY):
            return self.client.get(URL+query)

    def testAnonymousCannotRead(self):
        self.assertEqual(self.page().status_code,302)

    def testStudentCannotRead(self):
        for name in ('demoStudentOne','demoStudentTwo'):
            client=self.app.test_client()
            self.login(name,client)
            self.assertEqual(client.get(URL).status_code,403)

    def testStaffAndAdminRead(self):
        for name,path in (('demoStaff','/staff'),('demoAdmin','/admin')):
            self.client=self.app.test_client()
            self.login(name)
            self.assertIn(b'href="/staff/analytics"',self.client.get(path).data)
            response=self.page()
            self.assertEqual(response.status_code,200)
            self.assertIn(b'Recurring issues',response.data)
            self.assertIn(b'Recurring category and department patterns',response.data)
            self.assertIn(b'Weekly submission trend',response.data)

    def testDirectServiceAuthorisation(self):
        for actor in (1,2,999,True,None,'3',0):
            with self.assertRaises(staff.StaffAccessDenied):
                self.data(actor=actor)
        self.assertEqual(self.data(actor=3),self.data(actor=4))

    def testDisabledStaffSessionDenied(self):
        self.login()
        Accounts.provision(self.path,'demoStaff',disable=True)
        self.assertEqual(self.page().status_code,302)
        with self.assertRaises(staff.StaffAccessDenied):
            self.data()

    def testInvalidHttpFilters(self):
        self.login()
        for query in ('?weeks=','?weeks=5','?weeks=-4','?weeks=04','?weeks=４',
                      '?weeks=4&weeks=12','?q=test','?weeks=4&start=2026-01-01',
                      "?weeks=4+OR+1%3D1"):
            with self.subTest(query=query):
                self.assertEqual(self.page(query).status_code,400)

    def testInvalidServiceFilters(self):
        for value in (True,0,1,5,-4,'4',4.0,None):
            with self.assertRaises(ValueError):
                self.data(weeks=value)
        with self.assertRaises(ValueError):
            self.data(today='2026-02-18')

    def testWindowInclusiveAndFutureExcluded(self):
        result=self.data()
        self.assertEqual((result['start'],result['end']),('2026-01-26','2026-02-18'))
        self.assertEqual(result['summary'],dict(total=9,confirmed=6,unconfirmed=3,recurringPatterns=1))
        self.assertEqual(result['weekly'][0]['total'],2)
        self.assertEqual(result['weekly'][-1]['total'],4)

    def testSelectableReportingPeriods(self):
        self.assertEqual(self.data(12)['start'],'2025-12-01')
        self.assertEqual(self.data(12)['summary']['total'],10)
        self.assertEqual(self.data(26)['start'],'2025-08-25')
        self.assertEqual(self.data(26)['summary']['total'],11)
        self.login()
        body=self.page('?weeks=26').data
        self.assertIn(b'value="26" selected',body)
        self.assertIn(b'2025-08-25',body)

    def testDefaultReportingPeriod(self):
        self.login()
        self.assertIn(b'value="12" selected',self.page('').data)
        self.assertEqual(analytics.readAnalytics(self.path,3,today=TODAY),self.data(12))

    def testWeeklyChronologicalCounts(self):
        rows=self.data()['weekly']
        self.assertEqual([r['start'] for r in rows],['2026-01-26','2026-02-02','2026-02-09','2026-02-16'])
        self.assertEqual([(r['total'],r['confirmed'],r['unconfirmed']) for r in rows],
                         [(2,2,0),(1,1,0),(2,1,1),(4,2,2)])
        self.assertEqual(rows[-1]['end'],'2026-02-18')
        self.assertTrue(rows[-1]['partial'])
        self.assertTrue(all(not row['partial'] for row in rows[:-1]))
        self.assertEqual(self.data()['peak'],4)

    def testSundayEndsCompleteWeek(self):
        result=self.data(today=date(2026,2,15))
        self.assertEqual(result['weekly'][-1]['end'],'2026-02-15')
        self.assertFalse(result['weekly'][-1]['partial'])

    def testZeroWeeksAndEmptyPeriod(self):
        result=self.data(today=date(2027,3,1))
        self.assertEqual(result['summary'],dict(total=0,confirmed=0,unconfirmed=0,recurringPatterns=0))
        self.assertEqual(result['recurring'],[])
        self.assertEqual(result['categories'],[])
        self.assertEqual(result['departments'],[])
        self.assertEqual(len(result['weekly']),4)
        self.assertEqual(result['peak'],1)
        self.assertTrue(all(row['total']==0 for row in result['weekly']))
        self.login()
        with patch.object(analytics,'todayUtc',return_value=date(2027,3,1)):
            body=self.client.get(URL+'?weeks=4').data
        self.assertIn(b'No recurring confirmed',body)
        self.assertIn(b'No confirmed assessments',body)

    def testRepeatedCategoryDepartmentPatterns(self):
        self.assertEqual(self.data()['recurring'],[
            dict(category='Technical',department='IT',total=3,outstanding=1,weeks=2,latest='2026-02-02')])

    def testRepeatedCategoryAndDepartmentBreakdowns(self):
        result=self.data()
        self.assertEqual(result['categories'],[
            dict(label='Technical',total=4,repeated=True),
            dict(label='Academic',total=1,repeated=False),
            dict(label='Finance',total=1,repeated=False)])
        self.assertEqual(result['departments'],[
            dict(label='IT',total=3,repeated=True),
            dict(label='Department Head',total=1,repeated=False),
            dict(label='Finance',total=1,repeated=False),
            dict(label='Maintenance',total=1,repeated=False)])

    def testSameWeekRecurrenceCountsComplaintsNotWeeks(self):
        with db.closingConnection(self.path) as c, db.transaction(c):
            insertComplaint(c,'SAME-WEEK','2026-02-18T16:00:00Z','Academic','Department Head','Assigned')
        result=self.data()
        self.assertEqual(result['recurring'][1],
             dict(category='Academic',department='Department Head',total=2,outstanding=2,weeks=1,latest='2026-02-18'))

    def testMultiPatternStableOrdering(self):
        result=self.data(26)
        self.assertEqual([(r['category'],r['total']) for r in result['recurring']],
                         [('Technical',3),('Academic',2),('Finance',2)])

    def testAiSuggestionsNotCountedAndNoDoubleCounting(self):
        original=self.data()
        result=workflow.StubInference().run('Category','Synthetic')
        with db.closingConnection(self.path) as c, db.transaction(c):
            wf.persistResult(c,self.aiOnly,'Category',result)
        self.assertEqual(self.data(),original)

    def testPendingStaleAssessmentExcluded(self):
        original=self.data()
        with db.closingConnection(self.path) as c, db.transaction(c):
            c.execute("""UPDATE Complaints SET confirmedCategoryId=(SELECT categoryId FROM Categories WHERE name='Technical'),
                       confirmedDepartmentId=(SELECT departmentId FROM Departments WHERE name='IT'),
                       confirmedSeverity='Medium',assignedStaffId=3 WHERE reference='REOPENED'""")
        self.assertEqual(self.data(),original)

    def testInactiveHistoricalLabelsRetained(self):
        original=self.data()
        with db.closingConnection(self.path) as c, db.transaction(c):
            c.execute("UPDATE Categories SET active=0 WHERE name='Technical'")
            c.execute("UPDATE Departments SET active=0 WHERE name='IT'")
        self.assertEqual(self.data(),original)

    def testReadOnlyNoInferenceOrDatabaseMutation(self):
        self.login()
        before=hashlib.sha256(self.path.read_bytes()).hexdigest()
        for query in ('?weeks=4','?weeks=12','?weeks=26'):
            self.assertEqual(self.page(query).status_code,200)
        self.data()
        self.assertEqual(hashlib.sha256(self.path.read_bytes()).hexdigest(),before)
        self.assertEqual(self.stub.calls,[])

    def testNoPrivateContentOrReferenceExposed(self):
        self.login()
        body=self.page().data
        for marker in (MARKER,'Secret staff analytics note marker','Synthetic prior assessment marker',
                       'PATTERN-A','DEMO-001','demoStudentOne','demoStudentTwo'):
            self.assertNotIn(marker.encode(),body)
            self.assertNotIn(marker,str(self.data()))

    def testEscapingCategoryLabels(self):
        with db.closingConnection(self.path) as c, db.transaction(c):
            c.execute("UPDATE Categories SET name=? WHERE name='Technical'",('<script>syntheticMarker()</script>',))
        self.login()
        body=self.page().data
        self.assertNotIn(b'<script>syntheticMarker()',body)
        self.assertIn(b'&lt;script&gt;syntheticMarker()',body)

    def testNoCacheAndRestrictiveContentPolicy(self):
        self.login()
        response=self.page()
        self.assertEqual(response.headers['Cache-Control'],'no-store')
        self.assertIn("default-src 'none'",response.headers['Content-Security-Policy'])
        self.assertIn(b'<meter',response.data)
        self.assertNotIn(b'<script',response.data)

    def testIntegratedApiConfirmationAndReopening(self):
        with tempfile.TemporaryDirectory(prefix='recurrenceJourney') as folder:
            path=Path(folder)/'Journey.sqlite3'
            stub=final.JourneyStub()
            journey=final.Journey(path,stub)
            journey.createOwner()
            refs=[]
            today=analytics.todayUtc()
            baseline=analytics.readAnalytics(path,3,4,today)
            for text in (final.SHORT,'Invented test complaint: projector equipment fails during teaching.'):
                response=api.send(journey.owner,text)
                self.assertEqual(response.status_code,201)
                refs.append(response.json['reference'])
            pending=analytics.readAnalytics(path,3,4,today)
            self.assertEqual(pending['summary']['unconfirmed'],baseline['summary']['unconfirmed']+2)
            self.assertEqual(pending['recurring'],[])
            for ref in refs:
                labels={task:[row['label'] for row in journey.query("""SELECT s.label FROM Suggestions s
                        JOIN InferenceRuns r USING(inferenceRunId) JOIN ModelVersions m USING(modelVersionId)
                        JOIN Complaints c USING(complaintId) WHERE c.reference=? AND m.task=? ORDER BY s.rank""",
                        (ref,task))] for task in final.TASKS}
                journey.assign(ref,labels,'accept')
            assigned=analytics.readAnalytics(path,3,4,today)
            self.assertEqual(assigned['summary']['confirmed'],2)
            self.assertEqual(assigned['recurring'][0]['total'],2)
            self.assertEqual(assigned['recurring'][0]['outstanding'],2)
            for status in ('In Progress','Resolved','Pending Review'):
                journey.transition(refs[0],status,journey.owner)
            reopened=analytics.readAnalytics(path,3,4,today)
            self.assertEqual(reopened['summary']['confirmed'],1)
            self.assertEqual(reopened['summary']['unconfirmed'],baseline['summary']['unconfirmed']+1)
            self.assertEqual(reopened['recurring'],[])
            self.assertEqual(len(stub.calls),6)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--unit-only',action='store_true',help='Synthetic regression only; no persistent report')
    args=parser.parse_args()
    if not args.unit_only:
        if OUTPUT.exists():
            raise FileExistsError('Existing recurring analytics verification must be preserved')
        final.verifyPrivacy()
        before=db.inspectDatabase()
        beforeHash=hashlib.sha256(db.DATABASE.read_bytes()).hexdigest()
        artifacts=final.verifyArtifacts()
    _,previous=final.runTests()
    apiTests=portal.runSuite(api.ApiTests)
    names=portal.runSuite(AnalyticsTests)
    print('Total automated tests passed:',previous+len(apiTests)+len(names),flush=True)
    if args.unit_only:
        return
    final.require(before==db.inspectDatabase(),'Persistent database aggregate changed')
    final.require(beforeHash==hashlib.sha256(db.DATABASE.read_bytes()).hexdigest(),'Persistent database file changed')
    final.require(artifacts==final.verifyArtifacts(),'Approved artifacts changed')
    final.verifyPrivacy()
    report=dict(PreviousRegressionTestsPassed=previous+len(apiTests),AnalyticsTestsPassed=len(names),
                TotalAutomatedTestsPassed=previous+len(apiTests)+len(names),AnalyticsTestNames=names,
                PersistentAggregateStateUnchanged=True,PersistentDatabaseFileUnchanged=True,
                ApprovedArtifactsUnchanged=True,ResearchDataAccessed=False,RealModelInferencePerformed=False,
                Scope='Synthetic HTTP and database analytics tests; no new real-model test or browser rendering evaluation. Patterns are category/department aggregates, not semantic duplicate detection.')
    OUTPUT.parent.mkdir(parents=True,exist_ok=True)
    with OUTPUT.open('x',encoding='utf-8') as handle:
        json.dump(report,handle,indent=4,allow_nan=False)
        handle.write('\n')
    print(json.dumps(report,indent=4))


if __name__=='__main__':
    main()
