"""Verify staff read-only views using isolated synthetic fixtures and HTTP requests."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path
import platform
import secrets
import shutil
import tempfile
import unittest

from application import Accounts, ComplaintWorkflow as wf, Database as db
from application import InferenceService as ai, ModelRegistry as reg, StaffReadService as read
from application import VerifyComplaintWorkflow as checks, VerifyStudentPortal as portal
from application import VerifyWebApp, WebApp

OUTPUT = db.ROOT / "results/staffDashboard/StaffDashboardVerification.json"


class StaffTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory(prefix="staffDashboard")
        cls.addClassCleanup(cls.folder.cleanup)
        cls.base = Path(cls.folder.name) / "Base.sqlite3"
        cls.password = secrets.token_urlsafe(24)
        portal.buildFixture(cls.base, cls.password)

        def processed(text, owner=1, overrides=None):
            service = wf.ComplaintWorkflow(cls.base, checks.StubInference(overrides))
            receipt = service.createSubmission(owner, text)
            service.processSubmitted(receipt.complaintId)
            return receipt

        cls.normal = processed("Invented <script>dashboardMarker()</script> complaint.")
        cls.failed = processed("Invented failed routing complaint.", 2,
                               {"Routing": ai.failure("Routing", "Unavailable", 1)})
        cls.long = processed("Invented truncated input complaint.", 2,
                              {"Category": ai.rankScores("Category", [.8,.05,.05,.05,.05], True, 1),
                               "Severity": ai.rankScores("Severity", [.1,.5,.3,.1], None, 1)})
        cls.assigned = processed("Invented manually confirmed complaint.", 1,
                                  {"Severity": ai.rankScores("Severity", [.1,.5,.3,.1], None, 1)})
        with db.closingConnection(cls.base) as connection, db.transaction(connection):
            connection.execute("""UPDATE Complaints SET status='Assigned',
                confirmedCategoryId=(SELECT categoryId FROM Categories WHERE name='Technical'),
                confirmedSeverity='Medium',
                confirmedDepartmentId=(SELECT departmentId FROM Departments WHERE name='IT'),
                assignedStaffId=3 WHERE complaintId=?""", (cls.assigned.complaintId,))
            wf.addEvent(connection, cls.assigned.complaintId, "DecisionOverridden",
                        "Synthetic explanation <b>audit marker</b>.", "Pending Review", "Assigned", 3)
            for visibility, message in (("Student", "Synthetic public update"),
                                        ("Staff", "Synthetic private <b>internal marker</b>")):
                connection.execute("INSERT INTO ComplaintUpdates(complaintId,authorId,visibility,message) VALUES (?,?,?,?)",
                                   (cls.assigned.complaintId, 3, visibility, message))

    def setUp(self):
        self.path = Path(self.folder.name) / f"{self._testMethodName}.sqlite3"
        shutil.copyfile(self.base, self.path)
        self.stub = checks.StubInference()
        self.app = WebApp.createApp(self.path, secretKey=secrets.token_urlsafe(48), testing=True,
                                    inferenceService=self.stub)
        self.client = self.app.test_client()

    def login(self, name="demoStaff"):
        response = portal.signIn(self.client, name, self.password)
        self.assertEqual(response.status_code, 200)
        return response

    def detail(self, receipt):
        return self.client.get("/staff/complaints/" + receipt.reference)

    def dashboard(self, **filters):
        return read.readDashboard(self.path, 3, **filters)

    def references(self, **filters):
        return {item["reference"] for item in self.dashboard(**filters)["queue"]}

    def testAnonymousCannotRead(self):
        for path in ("/staff", "/staff/complaints/" + self.normal.reference):
            self.assertEqual(self.client.get(path).status_code, 302)

    def testStudentCannotReadOwnOrOtherStaffDetails(self):
        self.login("demoStudentOne")
        for path in ("/staff", "/staff/complaints/" + self.normal.reference,
                     "/staff/complaints/" + self.failed.reference):
            self.assertEqual(self.client.get(path).status_code, 403)

    def testStaffAndAdminCanRead(self):
        for name in ("demoStaff", "demoAdmin"):
            self.client = self.app.test_client()
            self.login(name)
            self.assertIn(b"Staff workspace", self.client.get("/staff").data)
            self.assertEqual(self.detail(self.failed).status_code, 200)

    def testDirectServiceRoleChecks(self):
        for actor in (1, 2, 999, True, None):
            with self.assertRaises(read.StaffAccessDenied):
                read.readDashboard(self.path, actor)
            with self.assertRaises(read.StaffAccessDenied):
                read.readComplaint(self.path, actor, self.normal.reference)

    def testDisabledStaffCannotRead(self):
        self.login()
        Accounts.provision(self.path, "demoStaff", disable=True)
        self.assertEqual(self.client.get("/staff").status_code, 302)
        with self.assertRaises(read.StaffAccessDenied):
            self.dashboard()

    def testGlobalCountsAndStatusBreakdown(self):
        result = self.dashboard()
        self.assertEqual(result["summary"], {"totalComplaints":7,"awaitingReview":6,
                         "incompleteComplaints":3,"flaggedComplaints":2,"failedComplaints":1,
                         "overrideEvents":1})
        self.assertEqual({item["status"]:item["total"] for item in result["statusCounts"]},
                         {"Submitted":3,"Pending Review":3,"Assigned":1,"In Progress":0,"Resolved":0,"Closed":0})

    def testConfirmedBreakdownExcludesAiSuggestions(self):
        result = self.dashboard()
        for key, label in (("categoryCounts","Technical"),("severityCounts","Medium"),("departmentCounts","IT")):
            actual = {item["label"]:item["total"] for item in result[key]}
            self.assertEqual(sum(actual.values()), 1)
            self.assertEqual(actual[label], 1)

    def testStatusAndAttentionFilters(self):
        self.assertEqual(self.references(status="Assigned"), {self.assigned.reference})
        self.assertEqual(self.references(attention="Failed"), {self.failed.reference})
        self.assertEqual(self.references(attention="Incomplete"), {"DEMO-001","DEMO-002","DEMO-003"})
        self.assertEqual(self.references(attention="Flagged"), {self.normal.reference,self.failed.reference})
        self.assertEqual(self.references(attention="Truncated"), {self.long.reference})
        self.assertEqual(self.references(status="Assigned", attention="Failed"), set())
        self.assertEqual(self.dashboard(status="Assigned")["summary"]["totalComplaints"], 7)

    def testReferenceSearchParameterizedAndCaseInsensitive(self):
        self.assertEqual(self.references(search=self.failed.reference.lower()), {self.failed.reference})
        self.assertEqual(self.references(search="' OR 1=1 --"), set())
        self.assertEqual(self.references(search="%"), set())
        self.login()
        response = self.client.get("/staff", query_string={"q":"<script>queryMarker()</script>"})
        self.assertEqual(response.status_code, 200)
        self.assertNotIn(b"<script>queryMarker()", response.data)
        self.assertIn(b"No complaints match", response.data)

    def testInvalidAndDuplicateFiltersRejected(self):
        self.login()
        for query in ("status=unknown","attention=unknown","page=0","page=-1","page=100001",
                      "page=1.5","page=abc","page=1&page=2","status=All&status=Assigned",
                      "unsupported=1", "q="+"x"*65):
            with self.subTest(query=query):
                self.assertEqual(self.client.get("/staff?"+query).status_code, 400)

    def testQueueShowsReferencesNotDescriptions(self):
        self.login()
        body = self.client.get("/staff").data
        self.assertIn(self.normal.reference.encode(), body)
        self.assertNotIn(b"dashboardMarker", body)
        self.assertIn(b"AI suggestions", body)
        self.assertIn(b"Confirmed decisions", body)
        self.assertIn(b"Not confirmed", body)

    def testLatestRunWinsWithoutDoubleCounting(self):
        with db.closingConnection(self.path) as connection, db.transaction(connection):
            wf.persistResult(connection, self.failed.complaintId, "Routing",
                             ai.rankScores("Routing", [.3,.2,.1,.1,.05,.05,.05,.05,.05,.05], False, 1))
        result = self.dashboard(search=self.failed.reference)
        row = result["queue"][0]
        self.assertEqual(row["recordedTasks"], 3)
        self.assertEqual(row["failedTasks"], 0)
        self.assertEqual(result["summary"]["failedComplaints"], 0)
        detail = read.readComplaint(self.path, 3, self.failed.reference)
        routing = detail["recommendations"][2]
        self.assertEqual(routing["outcome"], "Success")
        self.assertEqual(len(routing["suggestions"]), 3)

    def testDetailsShowRankedRecommendationsAndSeparateDecision(self):
        self.login()
        detail = read.readComplaint(self.path, 3, self.normal.reference)
        self.assertIsNone(detail["complaint"]["confirmedSeverity"])
        self.assertEqual([len(task["suggestions"]) for task in detail["recommendations"]], [1,1,3])
        routing = detail["recommendations"][2]["suggestions"]
        self.assertEqual([s["rank"] for s in routing], [1,2,3])
        self.assertEqual([s["score"] for s in routing], [.3,.2,.1])
        body = self.detail(self.normal).data
        for marker in (b"AI recommendations",b"Confirmed decisions",b"Not confirmed",
                       b"0.300",b"Model record",b"Additional review flag"):
            self.assertIn(marker, body)

    def testMissingAndFailedRecommendationsRemainUnavailable(self):
        self.login()
        missing = read.readComplaint(self.path, 3, "DEMO-001")
        self.assertTrue(all(x["outcome"]=="Not recorded" and not x["suggestions"] for x in missing["recommendations"]))
        failed = read.readComplaint(self.path, 3, self.failed.reference)["recommendations"][2]
        self.assertEqual(failed["outcome"], "Unavailable")
        self.assertEqual(failed["suggestions"], [])
        self.assertIn(b"No recommendation available", self.detail(self.failed).data)
        self.assertIn(b"Not recorded", self.client.get("/staff/complaints/DEMO-001").data)

    def testTruncationDisclosed(self):
        self.login()
        self.assertIn(b"Input truncated", self.detail(self.long).data)

    def testDetailsAuditUpdatesAndEscaping(self):
        self.login()
        body = self.detail(self.assigned).data
        for marker in (b"Technical", b"Medium", b"IT", b"demoStaff",
                       b"DecisionOverridden", b"Internal staff note", b"Student-visible update",
                       b"internal marker", b"&lt;b&gt;audit marker&lt;/b&gt;"):
            self.assertIn(marker, body)
        self.assertNotIn(b"<b>internal marker</b>", body)
        self.assertIn(b"&lt;script&gt;dashboardMarker()&lt;/script&gt;", self.detail(self.normal).data)
        self.assertNotIn(b"<script>dashboardMarker()", self.detail(self.normal).data)
        self.client = self.app.test_client()
        self.login("demoStudentOne")
        student = self.client.get("/student/complaints/"+self.assigned.reference).data
        self.assertIn(b"Synthetic public update", student)
        self.assertNotIn(b"internal marker", student)

    def testUnknownReferenceNotFound(self):
        self.login()
        self.assertEqual(self.client.get("/staff/complaints/DOES-NOT-EXIST").status_code,404)
        self.assertEqual(self.client.get("/staff/complaints/"+"x"*65).status_code,404)

    def testPaginationStableAndBounded(self):
        service = wf.ComplaintWorkflow(self.path, self.stub)
        for n in range(25):
            service.createSubmission(1, "Invented pagination fixture "+str(n))
        first = self.dashboard()
        second = self.dashboard(page=2)
        self.assertEqual((first["matching"],first["pages"],len(first["queue"]),len(second["queue"])),(32,2,20,12))
        self.assertFalse(self.references() & self.references(page=2))
        self.assertEqual(self.dashboard(page=100000)["page"],2)
        self.assertEqual(first["queue"],self.dashboard()["queue"])
        self.login()
        self.assertIn(b"Page 2 of 2", self.client.get("/staff?page=2").data)

    def testGetNeverWritesOrInvokesInference(self):
        self.login()
        before = self.path.read_bytes()
        for path in ("/staff","/staff?attention=Failed","/staff/complaints/"+self.normal.reference):
            self.assertEqual(self.client.get(path).status_code, 200)
        self.assertEqual(self.stub.calls, [])
        self.assertEqual(before, self.path.read_bytes())

    def testReadOnlyEndpointsAndSecurityHeaders(self):
        self.login()
        token = portal.getToken(self.client, "/staff")
        before = self.path.read_bytes()
        for path in ("/staff","/staff/complaints/"+self.normal.reference):
            response = self.client.get(path)
            self.assertEqual(response.headers["Cache-Control"],"no-store")
            self.assertEqual(response.headers["X-Frame-Options"],"DENY")
            self.assertEqual(self.client.post(path, data={"csrf":token}).status_code,405)
        self.assertEqual(before, self.path.read_bytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--unit-only", action="store_true", help="Skip persistent database inspection and evidence output")
    args = parser.parse_args()
    if not args.unit_only:
        if OUTPUT.exists():
            raise FileExistsError("Staff dashboard evidence already exists; preserve it")
        before = db.inspectDatabase()
    print("Running authentication regression tests...", flush=True)
    auth = portal.runSuite(VerifyWebApp.FoundationTests)
    print("Running student portal regression tests...", flush=True)
    student = portal.runSuite(portal.PortalTests)
    print("Running staff dashboard tests...", flush=True)
    staff = portal.runSuite(StaffTests)
    if args.unit_only:
        return
    if before != db.inspectDatabase():
        raise RuntimeError("Persistent aggregate database state changed")
    summary = {
        "Experiment":"StaffDashboardVerification",
        "PythonVersion":platform.python_version(),
        "FlaskVersion":version("Flask"),"WerkzeugVersion":version("Werkzeug"),
        "SchemaSHA256":reg.checksum(db.SCHEMA),
        "AuthenticationRegressionTestsExecuted":len(auth),"AuthenticationRegressionTestsPassed":len(auth),
        "StudentPortalRegressionTestsExecuted":len(student),"StudentPortalRegressionTestsPassed":len(student),
        "StaffDashboardTestsExecuted":len(staff),"StaffDashboardTestsPassed":len(staff),
        "AuthenticationTestNames":auth,"StudentPortalTestNames":student,"StaffDashboardTestNames":staff,
        "PersistentDatabaseReadOnly":True,"PersistentAggregateStateUnchanged":True,
        "SyntheticTestsOnly":True,"StubInferenceUsedForFixtures":True,"ModelInferencePerformed":False,
        "ResearchDataAccessed":False,"IndependentTestAccessed":False,"TrainingPerformed":False,
        "Limitations":"Local synthetic HTTP and read-service checks only; no real model invocation, staff write actions, browser testing, production deployment or operational accuracy."
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(summary,indent=4,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps(summary,indent=4,allow_nan=False))


if __name__ == "__main__":
    main()
