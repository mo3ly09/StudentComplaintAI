"""Test lifecycle transitions, visibility, stale actions and existing contracts."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
import json
from pathlib import Path
import platform
import secrets
import shutil
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from werkzeug.datastructures import MultiDict
from werkzeug.security import generate_password_hash

from application import Accounts, ComplaintWorkflow as wf, Database as db
from application import ModelRegistry as reg, StaffReadService as read
from application import StaffDecisionService as decision, ComplaintLifecycleService as life
from application import VerifyComplaintWorkflow as fixtures, VerifyStudentPortal as portal
from application import VerifyStaffDashboard, VerifyStaffDecision, VerifyWebApp, WebApp

OUTPUT = db.ROOT / "results/complaintLifecycle/ComplaintLifecycleVerification.json"


class LifecycleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory(prefix="complaintLifecycle")
        cls.addClassCleanup(cls.folder.cleanup)
        cls.base = Path(cls.folder.name) / "Base.sqlite3"
        cls.password = secrets.token_urlsafe(24)
        portal.buildFixture(cls.base, cls.password)
        with db.closingConnection(cls.base) as connection, db.transaction(connection):
            cls.secondStaff = connection.execute("""INSERT INTO Users(loginName,passwordHash,role,active)
                VALUES ('syntheticOtherStaff',?,'staff',1)""",
                (generate_password_hash(cls.password,method="scrypt:32768:8:1"),)).lastrowid
        service = wf.ComplaintWorkflow(cls.base,fixtures.StubInference())
        cls.assigned = service.createSubmission(1,"Synthetic equipment complaint for lifecycle tests.")
        service.processSubmitted(cls.assigned.complaintId)
        cls.pending = service.createSubmission(2,"Synthetic pending complaint.")
        service.processSubmitted(cls.pending.complaintId)
        view = read.readComplaint(cls.base,3,cls.assigned.reference)["assignment"]
        cls.initialReviewRevision = view["revision"]
        decision.assign(cls.base,3,cls.assigned.reference,view["revision"],1,"Low",1,3,
                        "Synthetic staff reviewed the complaint.",True)

    def setUp(self):
        self.path = Path(self.folder.name) / f"{self._testMethodName}.sqlite3"
        shutil.copyfile(self.base,self.path)
        self.stub = fixtures.StubInference()
        self.app = WebApp.createApp(self.path,secretKey=secrets.token_urlsafe(48),testing=True,inferenceService=self.stub)
        self.client = self.app.test_client()

    def login(self,name="demoStaff",client=None):
        c = client or self.client
        self.assertEqual(portal.signIn(c,name,self.password).status_code,200)

    def url(self,suffix="",receipt=None):
        return "/staff/complaints/"+(receipt or self.assigned).reference+suffix

    def rows(self,sql,values=()):
        with db.closingConnection(self.path,readOnly=True) as connection:
            return [dict(row) for row in connection.execute(sql,values)]

    def complaint(self):
        return self.rows("SELECT * FROM Complaints WHERE complaintId=?",(self.assigned.complaintId,))[0]

    def status(self):
        return self.complaint()["status"]

    def auditRows(self):
        return self.rows("SELECT * FROM ComplaintEvents WHERE complaintId=? ORDER BY eventId",(self.assigned.complaintId,))

    def updateRows(self):
        return self.rows("SELECT * FROM ComplaintUpdates WHERE complaintId=? ORDER BY updateId",(self.assigned.complaintId,))

    def immutable(self):
        return {table:self.rows("SELECT * FROM "+table) for table in ("ModelVersions","InferenceRuns","Suggestions")}

    def revision(self,actor=3):
        return read.readComplaint(self.path,actor,self.assigned.reference)["lifecycle"]["revision"]

    def form(self,action="transition",actor=3,client=None,**overrides):
        c = client or self.client
        result = {"csrf":portal.getToken(c,self.url()),"revision":self.revision(actor)}
        if action=="transition":
            result.update(nextStatus="In Progress",reason="Synthetic internal status reason.",
                          studentMessage="Synthetic progress update visible to student.")
        else:
            result.update(visibility="Student",message="Synthetic student-visible update.")
        result.update(overrides)
        return result

    def change(self,nextStatus,actor=3,**kw):
        response = self.client.post(self.url("/transition"),
                    data=self.form(actor=actor,nextStatus=nextStatus,**kw))
        self.assertEqual(response.status_code,303)
        self.assertEqual(response.location,self.url())
        self.assertEqual(self.status(),nextStatus)
        return response

    def note(self,visibility,message,actor=3):
        response = self.client.post(self.url("/update"),
                    data=self.form("update",actor=actor,visibility=visibility,message=message))
        self.assertEqual(response.status_code,303)
        return response

    def direct(self,actor,revision,nextStatus="In Progress"):
        return life.advance(self.path,actor,self.assigned.reference,revision,nextStatus,
                            "Synthetic internal explanation.","Synthetic public progress text.")

    def testAssignedStaffSeesOnlyValidActions(self):
        self.login()
        body = self.client.get(self.url()).data
        self.assertIn(b"Start handling",body)
        self.assertIn(b"Add update or note",body)
        self.assertNotIn(b"Resolve complaint",body)
        self.assertNotIn(b"Close complaint",body)
        self.assertNotIn(b"Reopen for fresh review",body)

    def testFullLifecycleAndEventsPreserveAssessmentAndModels(self):
        self.login()
        original = self.complaint()
        immutable = self.immutable()
        events = self.auditRows()
        for status in ("In Progress","Resolved","Closed"):
            self.change(status,studentMessage="Synthetic milestone: "+status)
            after = self.complaint()
            for key in ("confirmedCategoryId","confirmedSeverity","confirmedDepartmentId","assignedStaffId","studentId","description","reference","createdAt"):
                self.assertEqual(after[key],original[key])
        self.assertEqual(self.immutable(),immutable)
        self.assertEqual(len(self.updateRows()),3)
        self.assertEqual([r["visibility"] for r in self.updateRows()],["Student"]*3)
        new = self.auditRows()[len(events):]
        self.assertEqual([e["eventType"] for e in new],["StatusChanged","UpdateAdded"]*3)
        self.assertEqual([e["newState"] for e in new[::2]],["In Progress","Resolved","Closed"])
        self.assertTrue(all(e["actorId"]==3 for e in new))
        self.assertEqual(self.auditRows()[:len(events)],events)
        self.assertEqual(self.stub.calls,[])

    def testDashboardCountsReflectStatus(self):
        self.login()
        self.change("In Progress")
        result = read.readDashboard(self.path,3,status="In Progress")
        self.assertEqual(result["matching"],1)
        self.assertEqual(result["queue"][0]["reference"],self.assigned.reference)
        self.assertEqual({s["status"]:s["total"] for s in result["statusCounts"]}["In Progress"],1)

    def testPublicAndPrivateNotesHaveSeparateVisibility(self):
        self.login()
        self.note("Student","Synthetic <b>public marker</b>")
        self.note("Staff","Synthetic <script>privateMarker()</script>")
        self.assertEqual(self.status(),"Assigned")
        staff = self.client.get(self.url()).data
        self.assertIn(b"&lt;b&gt;public marker&lt;/b&gt;",staff)
        self.assertIn(b"&lt;script&gt;privateMarker()&lt;/script&gt;",staff)
        rows = self.updateRows()
        self.assertEqual([row["visibility"] for row in rows],["Student","Staff"])
        events = self.auditRows()[-2:]
        self.assertEqual([e["eventType"] for e in events],["UpdateAdded","UpdateAdded"])
        for update,event in zip(rows,events):
            self.assertEqual(json.loads(event["detailsJson"]),{"updateId":update["updateId"],"visibility":update["visibility"]})
            self.assertNotIn(update["message"],event["reason"])
        c = self.app.test_client()
        self.login("demoStudentOne",c)
        body = c.get("/student/complaints/"+self.assigned.reference).data
        self.assertIn(b"public marker",body)
        self.assertNotIn(b"privateMarker",body)
        self.assertNotIn(b"demoStaff",body)
        c = self.app.test_client()
        self.login("demoStudentTwo",c)
        self.assertEqual(c.get("/student/complaints/"+self.assigned.reference).status_code,404)

    def testStudentStatusAndPublicMessageOnly(self):
        self.login()
        self.change("In Progress",reason="Synthetic confidential audit marker.",
                    studentMessage="Synthetic public check: equipment inspection planned.")
        c = self.app.test_client()
        self.login("demoStudentOne",c)
        body = c.get("/student/complaints/"+self.assigned.reference).data
        self.assertIn(b"In Progress",body)
        self.assertIn(b"equipment inspection planned",body)
        self.assertNotIn(b"confidential audit marker",body)
        self.assertNotIn(b"AI recommendations",body)

    def testReopenResolvedClearsCurrentAssessmentRetainsHistory(self):
        self.login()
        self.change("In Progress")
        self.change("Resolved")
        before = self.auditRows()
        modelRows = self.immutable()
        self.change("Pending Review",reason="Synthetic issue recurred and needs re-assessment.",
                    studentMessage="Your synthetic complaint has been reopened.")
        row = self.complaint()
        for key in ("confirmedCategoryId","confirmedSeverity","confirmedDepartmentId","assignedStaffId"):
            self.assertIsNone(row[key])
        events = self.auditRows()
        self.assertEqual(events[:len(before)],before)
        self.assertEqual(events[-2]["eventType"],"Reopened")
        previous = json.loads(events[-2]["detailsJson"])["priorAssessment"]
        self.assertEqual((previous["category"],previous["severity"],previous["department"],previous["assignedStaff"]),
                         ("Academic","Low","Canteen","demoStaff"))
        self.assertEqual(self.immutable(),modelRows)
        self.assertEqual(len(self.updateRows()),3)
        body = self.client.get(self.url()).data
        self.assertIn(b"Previous confirmed assessment retained in audit",body)
        self.assertIn(b"Confirm and assign",body)
        self.assertNotIn(b"Save status change",body)

    def testReopenClosedAndReassignThroughNewReview(self):
        self.login()
        priorModels = self.immutable()
        for status in ("In Progress","Resolved","Closed","Pending Review"):
            self.change(status)
        review = read.readComplaint(self.path,3,self.assigned.reference)["assignment"]
        self.assertNotEqual(review["revision"],self.initialReviewRevision)
        data = {"csrf":portal.getToken(self.client,self.url()),"revision":review["revision"],
                "categoryId":"5","severity":"Medium","departmentId":"4","assigneeId":"3",
                "reason":"Synthetic fresh assessment following reopening.","acknowledged":"yes"}
        stale = dict(data,revision=self.initialReviewRevision)
        self.assertEqual(self.client.post(self.url("/assign"),data=stale).status_code,409)
        self.assertEqual(self.client.post(self.url("/assign"),data=data).status_code,303)
        self.assertEqual(self.status(),"Assigned")
        self.assertEqual(self.complaint()["confirmedSeverity"],"Medium")
        self.assertEqual(self.immutable(),priorModels)
        self.assertEqual(len([e for e in self.auditRows() if e["eventType"] in ("DecisionConfirmed","DecisionOverridden")]),2)

    def testReopenedStudentSeesPendingAndOldPublicUpdates(self):
        self.login()
        self.change("In Progress")
        self.change("Resolved")
        self.change("Pending Review",studentMessage="Synthetic reassessment requested.")
        c = self.app.test_client()
        self.login("demoStudentOne",c)
        body = c.get("/student/complaints/"+self.assigned.reference).data
        self.assertIn(b"Pending Review",body)
        self.assertIn(b"Synthetic reassessment requested.",body)
        self.assertNotIn(b"Confirmed assessment",body)
        self.assertNotIn(b"Previous confirmed assessment",body)

    def testUnauthorizedOtherStaffCanReadButCannotManage(self):
        self.login("syntheticOtherStaff")
        body = self.client.get(self.url()).data
        self.assertNotIn(b"Save status change",body)
        self.assertNotIn(b"Add update or note",body)
        token = portal.getToken(self.client,self.url())
        revision = self.revision(3)
        before = self.path.read_bytes()
        self.assertEqual(self.client.post(self.url("/transition"),data={
            "csrf":token,"revision":revision,"nextStatus":"In Progress",
            "reason":"Synthetic unauthorised action.","studentMessage":"Synthetic denied."}).status_code,403)
        self.assertEqual(self.client.post(self.url("/update"),data={
            "csrf":token,"revision":revision,"visibility":"Staff","message":"Synthetic denied."}).status_code,403)
        self.assertEqual(self.path.read_bytes(),before)

    def testAdminMayManageWithoutBeingAssignee(self):
        self.login("demoAdmin")
        self.change("In Progress",actor=4)
        self.note("Staff","Synthetic admin note.",actor=4)
        self.assertEqual(self.complaint()["assignedStaffId"],3)
        self.assertEqual(self.auditRows()[-1]["actorId"],4)
        self.assertEqual(self.updateRows()[-1]["authorId"],4)

    def testNonStaffAndDisabledStaffDeniedInsideService(self):
        revision = self.revision()
        for actor in (1,2,999,True,None,2**63):
            with self.assertRaises(read.StaffAccessDenied):
                self.direct(actor,revision)
        Accounts.provision(self.path,"demoStaff",disable=True)
        before = self.path.read_bytes()
        with self.assertRaises(read.StaffAccessDenied):
            self.direct(3,revision)
        self.assertEqual(self.path.read_bytes(),before)

    def testAnonymousAndStudentHttpRequestsDenied(self):
        before = self.path.read_bytes()
        token = portal.getToken(self.client)
        for suffix in ("/transition","/update"):
            self.assertEqual(self.client.post(self.url(suffix),data={"csrf":token}).status_code,302)
        self.login("demoStudentOne")
        token = portal.getToken(self.client,"/student")
        for suffix in ("/transition","/update"):
            self.assertEqual(self.client.post(self.url(suffix),data={"csrf":token}).status_code,403)
        self.assertEqual(self.path.read_bytes(),before)

    def testInvalidTransitionsFailWithoutWrites(self):
        self.login()
        data = self.form()
        before = self.path.read_bytes()
        for status,code in (("Resolved",409),("Closed",409),("Pending Review",409),("Assigned",400),("Garbage",400)):
            self.assertEqual(self.client.post(self.url("/transition"),data=dict(data,nextStatus=status)).status_code,code)
        self.assertEqual(self.path.read_bytes(),before)

    def testUnassignedAndUnknownComplaintActionsFail(self):
        self.login()
        data = self.form()
        update = self.form("update")
        before = self.path.read_bytes()
        for reference,code in ((self.pending.reference,409),("DEMO-001",409),("UNKNOWN",404)):
            for suffix,arguments in (("/transition",data),("/update",update)):
                self.assertEqual(self.client.post("/staff/complaints/"+reference+suffix,data=arguments).status_code,code)
        self.assertEqual(self.path.read_bytes(),before)

    def testClosedDoesNotAcceptStandaloneUpdates(self):
        self.login()
        for status in ("In Progress","Resolved","Closed"):
            self.change(status)
        before = self.path.read_bytes()
        self.assertNotIn(b"Add update or note",self.client.get(self.url()).data)
        self.assertEqual(self.client.post(self.url("/update"),data=self.form("update")).status_code,409)
        self.assertEqual(self.path.read_bytes(),before)

    def testInvalidMessagesAndReasonsFailWithoutWrites(self):
        self.login()
        change = self.form()
        note = self.form("update")
        before = self.path.read_bytes()
        for field,value in (("reason",""),("reason","abcd"),("reason","x"*1001),("reason","abc\x00def"),
                            ("studentMessage","  "),("studentMessage","x"*4001),("studentMessage","abc\x7fdef")):
            self.assertEqual(self.client.post(self.url("/transition"),data=dict(change,**{field:value})).status_code,400)
        for field,value in (("message",""),("message","x"*4001),("message","abc\x00def"),("visibility","admin")):
            self.assertEqual(self.client.post(self.url("/update"),data=dict(note,**{field:value})).status_code,400)
        self.assertEqual(self.path.read_bytes(),before)

    def testLongUnicodeUpdateAcceptedAndRequestSizeBounded(self):
        self.login()
        text = "🌱"*4000
        self.note("Student",text)
        self.assertEqual(self.updateRows()[-1]["message"],text)
        before = self.path.read_bytes()
        data = self.form("update",message="x"*70000)
        self.assertEqual(self.client.post(self.url("/update"),data=data).status_code,413)
        self.assertEqual(self.path.read_bytes(),before)

    def testCsrfAndDuplicateFieldsRejectedForBothRoutes(self):
        self.login()
        before = self.path.read_bytes()
        for kind in ("transition","update"):
            valid = self.form(kind)
            missing = dict(valid)
            del missing["csrf"]
            field = "nextStatus" if kind=="transition" else "visibility"
            invalids = (missing,dict(valid,csrf="incorrect"),
                        MultiDict(list(valid.items())+[("csrf",valid["csrf"])]),
                        MultiDict(list(valid.items())+[(field,valid[field])]))
            for invalid in invalids:
                self.assertEqual(self.client.post(self.url("/"+kind),data=invalid).status_code,400)
        self.assertEqual(self.path.read_bytes(),before)

    def testForgedMetadataAndUnexpectedFieldsRejected(self):
        self.login()
        before = self.path.read_bytes()
        for kind in ("transition","update"):
            data = self.form(kind)
            for field in ("actorId","authorId","role","assignedStaffId","confirmedSeverity","studentId","reviewFlag"):
                self.assertEqual(self.client.post(self.url("/"+kind),data=dict(data,**{field:"4"})).status_code,400)
        self.assertEqual(self.path.read_bytes(),before)

    def testReplayAndCrossFormStalenessRejected(self):
        self.login()
        status = self.form()
        note = self.form("update")
        self.assertEqual(self.client.post(self.url("/update"),data=note).status_code,303)
        before = self.path.read_bytes()
        self.assertEqual(self.client.post(self.url("/update"),data=note).status_code,409)
        self.assertEqual(self.client.post(self.url("/transition"),data=status).status_code,409)
        self.assertEqual(self.path.read_bytes(),before)
        status = self.form()
        self.assertEqual(self.client.post(self.url("/transition"),data=status).status_code,303)
        before = self.path.read_bytes()
        self.assertEqual(self.client.post(self.url("/transition"),data=status).status_code,409)
        self.assertEqual(self.path.read_bytes(),before)

    def testConcurrentActionsAllowOnlyOneWinner(self):
        revision = self.revision()
        def attempt(actor):
            try:
                return self.direct(actor,revision).status
            except decision.ReviewConflict:
                return "Conflict"
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(attempt,(3,4)))
        self.assertCountEqual(results,["In Progress","Conflict"])
        self.assertEqual(len(self.updateRows()),1)

    def testTransitionAuditFailureRollsBackEverything(self):
        self.login()
        data = self.form()
        original = wf.addEvent
        def failUpdate(connection,complaintId,eventType,*args,**kwargs):
            if eventType == "UpdateAdded":
                raise sqlite3.IntegrityError("SYNTHETIC PRIVATE FAILURE")
            return original(connection,complaintId,eventType,*args,**kwargs)
        before = self.path.read_bytes()
        with patch.object(wf,"addEvent",side_effect=failUpdate):
            response = self.client.post(self.url("/transition"),data=data)
        self.assertEqual(response.status_code,503)
        self.assertNotIn(b"SYNTHETIC PRIVATE FAILURE",response.data)
        self.assertEqual(self.path.read_bytes(),before)
        self.assertEqual(self.status(),"Assigned")

    def testNoteAuditFailureRollsBackUpdate(self):
        self.login()
        data = self.form("update")
        before = self.path.read_bytes()
        with patch.object(wf,"addEvent",side_effect=sqlite3.IntegrityError("INTERNAL FAILURE")):
            response = self.client.post(self.url("/update"),data=data)
        self.assertEqual(response.status_code,503)
        self.assertEqual(self.path.read_bytes(),before)
        self.assertEqual(self.updateRows(),[])

    def testReopenAuditFailurePreservesCurrentAssessment(self):
        self.login()
        self.change("In Progress")
        self.change("Resolved")
        data = self.form(nextStatus="Pending Review")
        before = self.path.read_bytes()
        with patch.object(wf,"addEvent",side_effect=sqlite3.IntegrityError("INTERNAL FAILURE")):
            response = self.client.post(self.url("/transition"),data=data)
        self.assertEqual(response.status_code,503)
        self.assertEqual(self.path.read_bytes(),before)
        self.assertEqual(self.status(),"Resolved")

    def testGetRoutesRemainReadOnly(self):
        self.login()
        before = self.path.read_bytes()
        self.assertEqual(self.client.get(self.url()).status_code,200)
        for suffix in ("/transition","/update"):
            self.assertEqual(self.client.get(self.url(suffix)).status_code,405)
        self.assertEqual(self.path.read_bytes(),before)
        self.assertEqual(self.stub.calls,[])

    def testLifecycleSecurityHeadersAndRedirect(self):
        self.login()
        response = self.client.post(self.url("/transition"),data=self.form())
        self.assertEqual(response.status_code,303)
        self.assertEqual(response.location,self.url())
        self.assertEqual(response.headers["Cache-Control"],"no-store")
        self.assertEqual(response.headers["X-Frame-Options"],"DENY")
        self.assertIn("form-action 'self'",response.headers["Content-Security-Policy"])

    def testResolvedClosedStudentMessagesAndCurrentAssessment(self):
        self.login()
        self.change("In Progress")
        c = self.app.test_client()
        self.login("demoStudentOne",c)
        for status in ("Resolved","Closed"):
            self.change(status)
            body = c.get("/student/complaints/"+self.assigned.reference).data
            self.assertIn(status.encode(),body)
            self.assertIn(b"Confirmed assessment",body)
            self.assertIn(b"Academic",body)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--unit-only",action="store_true",help="Skip persistent database inspection and report")
    args = parser.parse_args()
    if not args.unit_only:
        if OUTPUT.exists():
            raise FileExistsError("Complaint lifecycle evidence already exists; preserve it")
        before = db.inspectDatabase()
    suites = (("AuthenticationRegression",VerifyWebApp.FoundationTests),
              ("StudentPortalRegression",portal.PortalTests),
              ("StaffDashboardRegression",VerifyStaffDashboard.StaffTests),
              ("StaffDecisionRegression",VerifyStaffDecision.DecisionTests),
              ("ComplaintLifecycle",LifecycleTests))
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
    summary = {"Experiment":"ComplaintLifecycleVerification","PythonVersion":platform.python_version(),
               "FlaskVersion":version("Flask"),"WerkzeugVersion":version("Werkzeug"),
               "SchemaSHA256":reg.checksum(db.SCHEMA),**results,
               "PersistentDatabaseReadOnly":True,"PersistentAggregateStateUnchanged":True,
               "SyntheticTestsOnly":True,"StubInferenceUsedForFixtures":True,"ModelInferencePerformed":False,
               "ResearchDataAccessed":False,"IndependentTestAccessed":False,"TrainingPerformed":False,
               "Limitations":"Local synthetic HTTP and service tests only; no actual model inference, browser rendering, production deployment, operational model accuracy, or submitted-record recovery."}
    OUTPUT.parent.mkdir(parents=True,exist_ok=True)
    OUTPUT.write_text(json.dumps(summary,indent=4,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps(summary,indent=4,allow_nan=False))


if __name__ == "__main__":
    main()
