"""Synthetic HTTP and transactional checks for human review and assignment."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path
import platform
import secrets
import shutil
import sqlite3
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from werkzeug.datastructures import MultiDict

from application import Accounts, ComplaintWorkflow as wf, Database as db
from application import InferenceService as ai, ModelRegistry as reg
from application import StaffDecisionService as decisions, StaffReadService as read
from application import VerifyComplaintWorkflow as workflowChecks, VerifyStaffDashboard as dashboardTests
from application import VerifyStudentPortal as portal, VerifyWebApp, WebApp

OUTPUT = db.ROOT / "results/staffDecision/StaffDecisionVerification.json"


class DecisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory(prefix="staffDecision")
        cls.addClassCleanup(cls.folder.cleanup)
        cls.base = Path(cls.folder.name) / "Base.sqlite3"
        cls.password = secrets.token_urlsafe(24)
        portal.buildFixture(cls.base, cls.password)

        def submitted(text, overrides=None, process=True):
            service = wf.ComplaintWorkflow(cls.base, workflowChecks.StubInference(overrides))
            receipt = service.createSubmission(1, text)
            if process:
                service.processSubmitted(receipt.complaintId)
            return receipt

        cls.normal = submitted("Invented assessment case: test classroom equipment.")
        cls.failed = submitted("Invented no-model case.", {task:ai.failure(task,"Unavailable",1) for task in reg.TASKS})
        cls.partial = submitted("Invented legacy pending review.", process=False)
        with db.closingConnection(cls.base) as connection, db.transaction(connection):
            connection.execute("UPDATE Complaints SET status='Pending Review' WHERE complaintId=?", (cls.partial.complaintId,))
            connection.execute("INSERT INTO Departments(name,modelSupported) VALUES ('Synthetic Support Office',0)")
            cls.manualDepartment = connection.execute("SELECT departmentId FROM Departments WHERE name='Synthetic Support Office'").fetchone()[0]
            connection.execute("INSERT INTO Departments(name,active,modelSupported) VALUES ('Inactive Synthetic Office',0,0)")
            cls.inactiveDepartment = connection.execute("SELECT departmentId FROM Departments WHERE name='Inactive Synthetic Office'").fetchone()[0]
            connection.execute("INSERT INTO Categories(name,active) VALUES ('Inactive Synthetic Category',0)")
            cls.inactiveCategory = connection.execute("SELECT categoryId FROM Categories WHERE name='Inactive Synthetic Category'").fetchone()[0]
            connection.execute("INSERT INTO Users(loginName,passwordHash,role,active) VALUES ('inactiveStaff','not-usable','staff',0)")
            cls.inactiveStaff = connection.execute("SELECT userId FROM Users WHERE loginName='inactiveStaff'").fetchone()[0]

    def setUp(self):
        self.path = Path(self.folder.name) / f"{self._testMethodName}.sqlite3"
        shutil.copyfile(self.base, self.path)
        self.stub = workflowChecks.StubInference()
        self.app = WebApp.createApp(self.path, secretKey=secrets.token_urlsafe(48), testing=True,
                                    inferenceService=self.stub)
        self.client = self.app.test_client()

    def login(self, name="demoStaff", client=None):
        c = self.client if client is None else client
        self.assertEqual(portal.signIn(c,name,self.password).status_code,200)

    def detailUrl(self, receipt=None):
        return "/staff/complaints/" + (receipt or self.normal).reference

    def assignUrl(self, receipt=None):
        return self.detailUrl(receipt)+"/assign"

    def rows(self, sql, values=()):
        with db.closingConnection(self.path, readOnly=True) as connection:
            return [dict(row) for row in connection.execute(sql, values)]

    def complaint(self, receipt=None):
        return self.rows("SELECT * FROM Complaints WHERE complaintId=?", ((receipt or self.normal).complaintId,))[0]

    def review(self, receipt=None):
        return read.readComplaint(self.path,3,(receipt or self.normal).reference)["assignment"]

    def form(self, receipt=None, client=None, **overrides):
        receipt = receipt or self.normal
        client = self.client if client is None else client
        review = self.review(receipt)
        data = {"csrf":portal.getToken(client,self.detailUrl(receipt)),
                "revision":review["revision"],
                "categoryId":str(next(item["id"] for item in review["categories"] if item["name"]=="Academic")),
                "severity":"Low",
                "departmentId":str(next(item["id"] for item in review["departments"] if item["name"]=="Canteen")),
                "assigneeId":"3","reason":"Synthetic staff assessment after reading full complaint.",
                "acknowledged":"yes"}
        data.update(overrides)
        return data

    def post(self, receipt=None, **overrides):
        return self.client.post(self.assignUrl(receipt),data=self.form(receipt,**overrides))

    def events(self, receipt=None):
        return self.rows("SELECT * FROM ComplaintEvents WHERE complaintId=? ORDER BY eventId", ((receipt or self.normal).complaintId,))

    def audit(self, receipt=None):
        events = [event for event in self.events(receipt) if event["eventType"] in ("DecisionConfirmed","DecisionOverridden")]
        self.assertEqual(len(events),1)
        return events[0],json.loads(events[0]["detailsJson"])

    def immutable(self):
        return {table:self.rows("SELECT * FROM "+table) for table in ("ModelVersions","InferenceRuns","Suggestions")}

    def direct(self, data=None, actor=3, receipt=None):
        receipt = receipt or self.normal
        data = data or self.form(receipt)
        return decisions.assign(self.path, actor, receipt.reference, data["revision"],
                                int(data["categoryId"]),data["severity"],int(data["departmentId"]),
                                int(data["assigneeId"]),data["reason"],data["acknowledged"]=="yes")

    def testPendingFormShowsActiveChoicesAndExplicitReview(self):
        self.login()
        body = self.client.get(self.detailUrl()).data
        for marker in (b"Review and assign complaint",b"Confirm and assign",b"Academic (AI suggestion)",
                       b"Canteen (AI rank 1)",b"Synthetic Support Office",b"demoStaff",b"demoAdmin"):
            self.assertIn(marker,body)
        self.assertNotIn(b"Inactive Synthetic Office",body)
        self.assertNotIn(b"Inactive Synthetic Category",body)
        self.assertNotIn(b"inactiveStaff",body)
        self.assertIn(b'name="acknowledged"',body)
        self.assertNotIn(b" checked",body)
        self.assertEqual(self.stub.calls,[])

    def testConfirmTopRecommendationsAndAssignAtomically(self):
        self.login()
        before = self.immutable()
        eventCount = len(self.events())
        response = self.post()
        self.assertEqual(response.status_code,303)
        self.assertEqual(response.location,self.detailUrl())
        row = self.complaint()
        self.assertEqual((row["status"],row["confirmedSeverity"],row["assignedStaffId"]),("Assigned","Low",3))
        event,data = self.audit()
        self.assertEqual(event["eventType"],"DecisionConfirmed")
        self.assertEqual(event["actorId"],3)
        self.assertEqual(event["previousState"],"Pending Review")
        self.assertEqual(event["newState"],"Assigned")
        self.assertEqual([d["decisionMode"] for d in data["decisions"]],["AcceptedTop"]*3)
        self.assertTrue(data["acknowledged"])
        self.assertTrue(all(d["inferenceRunId"] for d in data["decisions"]))
        self.assertEqual(len(self.events()),eventCount+2)
        self.assertEqual(self.events()[-1]["eventType"],"StatusChanged")
        self.assertEqual(self.immutable(),before)
        self.assertEqual(self.stub.calls,[])
        body = self.client.get(response.location).data
        self.assertIn(b"Assigned",body)
        self.assertIn(b"Accepted first suggestion",body)
        self.assertNotIn(b"Confirm and assign",body)

    def testOverrideAllThreeWithIndependentDepartment(self):
        self.login()
        before = self.immutable()
        category = next(x["id"] for x in self.review()["categories"] if x["name"]=="Technical")
        response = self.post(categoryId=str(category),severity="High",departmentId=str(self.manualDepartment),
                             assigneeId="4",reason="Synthetic manual alternative reviewed by staff.")
        self.assertEqual(response.status_code,303)
        event,data = self.audit()
        self.assertEqual(event["eventType"],"DecisionOverridden")
        self.assertEqual([d["decisionMode"] for d in data["decisions"]],["ManualOverride"]*3)
        self.assertEqual([d["finalLabel"] for d in data["decisions"]],["Technical","High","Synthetic Support Office"])
        self.assertEqual(data["assignedStaffId"],4)
        self.assertEqual(self.complaint()["confirmedDepartmentId"],self.manualDepartment)
        self.assertEqual(self.immutable(),before)
        result = read.readDashboard(self.path,3)
        self.assertEqual(result["summary"]["overrideEvents"],1)
        self.assertEqual({x["label"]:x["total"] for x in result["departmentCounts"]}["Synthetic Support Office"],1)

    def testLowerRankRoutingChoiceIsAnExplicitOverride(self):
        self.login()
        alternative = next(x["id"] for x in self.review()["departments"] if x["name"]=="Department Head")
        self.assertEqual(self.post(departmentId=str(alternative)).status_code,303)
        event,data = self.audit()
        self.assertEqual(event["eventType"],"DecisionOverridden")
        self.assertEqual(data["decisions"][2]["decisionMode"],"AlternativeRank")
        self.assertEqual(data["decisions"][2]["selectedRank"],2)

    def testFailedModelsCanBeManuallyReviewedWithoutInventedSuggestions(self):
        self.login()
        before = self.immutable()
        self.assertEqual(self.post(self.failed, severity="High",departmentId=str(self.manualDepartment)).status_code,303)
        event,data = self.audit(self.failed)
        self.assertEqual(event["eventType"],"DecisionConfirmed")
        self.assertEqual([x["decisionMode"] for x in data["decisions"]],["ManualNoSuggestion"]*3)
        self.assertTrue(all(x["topSuggestedLabel"] is None and x["selectedRank"] is None and x["outcome"]=="Unavailable" for x in data["decisions"]))
        self.assertEqual(before,self.immutable())
        self.assertIn(b"Manual decision",self.client.get(self.detailUrl(self.failed)).data)

    def testMissingRecommendationsAreManualDecisions(self):
        self.login()
        self.assertEqual(self.post(self.partial).status_code,303)
        _,data = self.audit(self.partial)
        self.assertTrue(all(d["inferenceRunId"] is None and d["outcome"]=="Not recorded" and d["decisionMode"]=="ManualNoSuggestion" for d in data["decisions"]))

    def testAdminCanAssign(self):
        self.login("demoAdmin")
        self.assertEqual(self.post(assigneeId="3").status_code,303)
        event,_ = self.audit()
        self.assertEqual(event["actorId"],4)

    def testAnonymousAndStudentCannotAssign(self):
        before = self.path.read_bytes()
        self.assertEqual(self.client.post(self.assignUrl(),data={}).status_code,400)
        token = portal.getToken(self.client)
        self.assertEqual(self.client.post(self.assignUrl(),data={"csrf":token}).status_code,302)
        self.login("demoStudentOne")
        token = portal.getToken(self.client,"/student")
        self.assertEqual(self.client.post(self.assignUrl(),data={"csrf":token}).status_code,403)
        self.assertEqual(self.path.read_bytes(),before)

    def testDisabledStaffRejectedInsideService(self):
        self.login()
        data = self.form()
        Accounts.provision(self.path,"demoStaff",disable=True)
        before = self.path.read_bytes()
        with self.assertRaises(read.StaffAccessDenied):
            self.direct(data)
        self.assertEqual(self.path.read_bytes(),before)

    def testDirectServiceRejectsNonStaffIdentity(self):
        self.login()
        data = self.form()
        before = self.path.read_bytes()
        for actor in (1,2,999,True,None):
            with self.assertRaises(read.StaffAccessDenied):
                self.direct(data,actor=actor)
        self.assertEqual(self.path.read_bytes(),before)

    def testCsrfMissingIncorrectAndDuplicatedRejected(self):
        self.login()
        data = self.form()
        before = self.path.read_bytes()
        missing = dict(data)
        del missing["csrf"]
        for invalid in (missing,dict(data,csrf="incorrect"),MultiDict(list(data.items())+[("csrf",data["csrf"])])):
            self.assertEqual(self.client.post(self.assignUrl(),data=invalid).status_code,400)
        self.assertEqual(self.path.read_bytes(),before)

    def testForgedActorOutcomeStatusOrScoreRejected(self):
        self.login()
        data = self.form()
        before = self.path.read_bytes()
        for field,value in (("actorId","4"),("status","Closed"),("score","1"),("reviewFlag","0"),("reference","DEMO-001"),("role","admin")):
            self.assertEqual(self.client.post(self.assignUrl(),data=dict(data,**{field:value})).status_code,400)
        self.assertEqual(self.path.read_bytes(),before)

    def testDuplicatedMissingFieldsAndMissingAcknowledgementRejected(self):
        self.login()
        data = self.form()
        before = self.path.read_bytes()
        duplicate = MultiDict(list(data.items())+[("severity","High")])
        missing = dict(data)
        del missing["acknowledged"]
        for invalid in (duplicate,missing,dict(data,acknowledged="no")):
            self.assertEqual(self.client.post(self.assignUrl(),data=invalid).status_code,400)
        self.assertEqual(self.path.read_bytes(),before)

    def testInvalidOrInactiveOptionsRejected(self):
        self.login()
        data = self.form()
        before = self.path.read_bytes()
        for field,value in (("categoryId","999"),("categoryId",str(self.inactiveCategory)),
                            ("severity","Critical"),("departmentId","999"),
                            ("departmentId",str(self.inactiveDepartment)),
                            ("assigneeId","1"),("assigneeId",str(self.inactiveStaff)),("assigneeId","999"),
                            ("departmentId","-1"),("categoryId","9223372036854775808"),("departmentId","' OR 1=1")):
            with self.subTest(field=field):
                self.assertEqual(self.client.post(self.assignUrl(),data=dict(data,**{field:value})).status_code,400)
        self.assertEqual(self.path.read_bytes(),before)

    def testInvalidReasonRejected(self):
        self.login()
        data = self.form()
        before = self.path.read_bytes()
        for reason in ("","    ","abcd","x"*1001,"abc\x00def","abc\x7fdef"):
            self.assertEqual(self.client.post(self.assignUrl(),data=dict(data,reason=reason)).status_code,400)
        self.assertEqual(self.path.read_bytes(),before)

    def testEscapedReasonAndStudentPrivacy(self):
        self.login()
        self.assertEqual(self.post(reason="Synthetic <script>privateReviewMarker()</script>").status_code,303)
        staff = self.client.get(self.detailUrl()).data
        self.assertIn(b"&lt;script&gt;privateReviewMarker()&lt;/script&gt;",staff)
        self.assertNotIn(b"<script>privateReviewMarker()",staff)
        self.client = self.app.test_client()
        self.login("demoStudentOne")
        body = self.client.get("/student/complaints/"+self.normal.reference).data
        for marker in (b"Assigned",b"Confirmed assessment",b"Academic",b"Low",b"Canteen"):
            self.assertIn(marker,body)
        for marker in (b"privateReviewMarker",b"demoStaff",b"Artifact fingerprint",b"AI rank"):
            self.assertNotIn(marker,body)
        self.client = self.app.test_client()
        self.login("demoStudentTwo")
        self.assertEqual(self.client.get("/student/complaints/"+self.normal.reference).status_code,404)

    def testSubmittedComplaintCannotBeAssigned(self):
        self.login()
        data = self.form()
        before = self.path.read_bytes()
        self.assertEqual(self.client.post("/staff/complaints/DEMO-001/assign",data=data).status_code,409)
        self.assertEqual(self.path.read_bytes(),before)
        self.assertNotIn(b"Confirm and assign",self.client.get("/staff/complaints/DEMO-001").data)

    def testUnknownReferenceRejected(self):
        self.login()
        data = self.form()
        before = self.path.read_bytes()
        self.assertEqual(self.client.post("/staff/complaints/NOT-FOUND/assign",data=data).status_code,404)
        self.assertEqual(self.path.read_bytes(),before)

    def testRevisionBoundToComplaintAndLatestRuns(self):
        self.login()
        data = self.form()
        other = self.form(self.failed)
        before = self.path.read_bytes()
        self.assertEqual(self.client.post(self.assignUrl(),data=dict(data,revision=other["revision"])).status_code,409)
        self.assertEqual(self.path.read_bytes(),before)
        with db.closingConnection(self.path) as connection, db.transaction(connection):
            wf.persistResult(connection,self.normal.complaintId,"Category",
                             ai.rankScores("Category",[.05,.8,.05,.05,.05],False,1))
        before = self.path.read_bytes()
        self.assertEqual(self.client.post(self.assignUrl(),data=data).status_code,409)
        self.assertEqual(self.path.read_bytes(),before)
        self.assertNotEqual(self.review()["revision"],data["revision"])

    def testReplayAndRefreshCannotDuplicateAuditOrAssignments(self):
        self.login()
        data = self.form()
        response = self.client.post(self.assignUrl(),data=data)
        self.assertEqual(response.status_code,303)
        before = self.path.read_bytes()
        self.assertEqual(self.client.post(self.assignUrl(),data=data).status_code,409)
        self.assertEqual(self.client.get(response.location).status_code,200)
        self.assertEqual(self.path.read_bytes(),before)
        self.audit()

    def testConcurrentReviewsHaveOneWinner(self):
        self.login()
        data = self.form()
        def attempt(actor):
            try:
                return self.direct(data,actor=actor).status
            except decisions.ReviewConflict:
                return "Conflict"
        with ThreadPoolExecutor(max_workers=2) as pool:
            outcomes = list(pool.map(attempt,(3,4)))
        self.assertCountEqual(outcomes,["Assigned","Conflict"])
        self.audit()

    def testAuditFailureRollsBackAssignment(self):
        self.login()
        data = self.form()
        before = self.path.read_bytes()
        original = wf.addEvent
        def failStatus(connection, complaintId, eventType, *args, **kwargs):
            if eventType == "StatusChanged":
                raise sqlite3.IntegrityError("INVENTED-PRIVATE-ERROR")
            return original(connection,complaintId,eventType,*args,**kwargs)
        with patch.object(wf,"addEvent",side_effect=failStatus):
            response = self.client.post(self.assignUrl(),data=data)
        self.assertEqual(response.status_code,503)
        self.assertNotIn(b"INVENTED-PRIVATE-ERROR",response.data)
        self.assertEqual(self.path.read_bytes(),before)
        self.assertEqual(self.complaint()["status"],"Pending Review")

    def testGetAssignmentEndpointDoesNotMutate(self):
        self.login()
        before = self.path.read_bytes()
        self.assertEqual(self.client.get(self.assignUrl()).status_code,405)
        self.assertEqual(self.client.get(self.detailUrl()).status_code,200)
        self.assertEqual(self.path.read_bytes(),before)
        self.assertEqual(self.stub.calls,[])

    def testAssignmentRetainsSecurityHeaders(self):
        self.login()
        response = self.post()
        self.assertEqual(response.headers["Cache-Control"],"no-store")
        self.assertEqual(response.headers["X-Frame-Options"],"DENY")
        self.assertIn("form-action 'self'",response.headers["Content-Security-Policy"])

    def testStudentSeesNoConfirmedAssessmentUntilAssignment(self):
        self.login("demoStudentOne")
        body = self.client.get("/student/complaints/"+self.normal.reference).data
        self.assertNotIn(b"Confirmed assessment",body)
        self.assertNotIn(b"Canteen",body)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--unit-only",action="store_true",help="Skip persistent database inspection and report")
    args = parser.parse_args()
    if not args.unit_only:
        if OUTPUT.exists():
            raise FileExistsError("Staff decision evidence already exists; preserve it")
        before = db.inspectDatabase()
    suites = (("AuthenticationRegression",VerifyWebApp.FoundationTests),
              ("StudentPortalRegression",portal.PortalTests),
              ("StaffDashboardRegression",dashboardTests.StaffTests),
              ("StaffDecision",DecisionTests))
    results = {}
    for name,case in suites:
        print("Running "+name+" tests...",flush=True)
        names = portal.runSuite(case)
        results[name+"TestsExecuted"] = len(names)
        results[name+"TestsPassed"] = len(names)
        results[name+"TestNames"] = names
    if args.unit_only:
        return
    if before != db.inspectDatabase():
        raise RuntimeError("Persistent aggregate database state changed")
    summary = {"Experiment":"StaffDecisionVerification","PythonVersion":platform.python_version(),
               "FlaskVersion":version("Flask"),"WerkzeugVersion":version("Werkzeug"),
               "SchemaSHA256":reg.checksum(db.SCHEMA),**results,
               "PersistentDatabaseReadOnly":True,"PersistentAggregateStateUnchanged":True,
               "SyntheticTestsOnly":True,"StubInferenceUsedForFixtures":True,"ModelInferencePerformed":False,
               "ResearchDataAccessed":False,"IndependentTestAccessed":False,"TrainingPerformed":False,
               "Limitations":"Local synthetic HTTP and service checks; no actual model inference, browser automation, production deployment, status progression after assignment or operational accuracy."}
    OUTPUT.parent.mkdir(parents=True,exist_ok=True)
    OUTPUT.write_text(json.dumps(summary,indent=4,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps(summary,indent=4,allow_nan=False))


if __name__ == "__main__":
    main()
