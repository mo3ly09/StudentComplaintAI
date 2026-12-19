"""Fictional-only verification of the optional detailed human taxonomy."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from application import Database as db, DetailedCategory as detail
from application import ComplaintWorkflow as wf, StaffReadService as read
from application import StaffDecisionService as decide, ComplaintLifecycleService as life
from application import ModelRegistry as reg


class DetailedCategoryTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory(prefix="detailCategory")
        self.addCleanup(self.folder.cleanup)
        self.path = Path(self.folder.name) / "Synthetic.sqlite3"
        db.initialise(self.path)
        with db.closingConnection(self.path) as connection, db.transaction(connection):
            for name, role in (("testStudent", "student"), ("testStaff", "staff"), ("testAdmin", "admin")):
                connection.execute("INSERT INTO Users(loginName,passwordHash,role,active) VALUES (?,?,?,1)",
                                   (name, "not-a-usable-password", role))
            self.complaintId = connection.execute(
                "INSERT INTO Complaints(reference,studentId,description) VALUES ('SYN-001',1,'Invented training-free test complaint.')").lastrowid
            wf.addEvent(connection, self.complaintId, "Submitted", "Synthetic submission", new="Submitted", actorId=1)
            connection.execute("UPDATE Complaints SET status='Pending Review' WHERE complaintId=?", (self.complaintId,))

    def view(self):
        return read.readComplaint(self.path, 2, "SYN-001")

    def assign(self, label=None, actor=2, revision=None):
        view = self.view()["assignment"]
        return decide.assign(self.path, actor, "SYN-001", revision or view["revision"],
                             1, "Low", 1, 2, "Synthetic staff review.", True, label)

    def advance(self, status):
        life.advance(self.path, 2, "SYN-001", self.view()["lifecycle"]["revision"],
                     status, "Synthetic lifecycle action.", "Synthetic public update.")

    def eventRows(self):
        with db.closingConnection(self.path, readOnly=True) as connection:
            return [dict(row) for row in connection.execute(
                "SELECT * FROM ComplaintEvents ORDER BY eventId")]

    def immutable(self):
        with db.closingConnection(self.path, readOnly=True) as connection:
            return {table: [tuple(row) for row in connection.execute("SELECT * FROM " + table)]
                    for table in ("ModelVersions","InferenceRuns","Suggestions")}

    def testExactTaxonomyAndIndependentBroadLabels(self):
        self.assertEqual(detail.CATEGORIES, ("Academic","Assessment","Registration","Fees","Facilities","IT","Library","Student Services"))
        self.assertEqual(reg.CATEGORIES, ("Academic","Administrative","Finance","Infrastructure","Technical"))
        self.assertEqual(tuple(self.view()["assignment"]["detailedCategories"]), detail.CATEGORIES)

    def testEachLabelIsAcceptedByValidator(self):
        for label in detail.CATEGORIES:
            self.assertEqual(detail.validate(label), label)
        self.assertIsNone(detail.validate(""))
        self.assertIsNone(detail.validate(None))

    def testManualChoiceStoredAtomicallyAndNotMapped(self):
        before = self.immutable()
        self.assertEqual(self.assign("Registration").status, "Assigned")
        self.assertEqual(self.view()["complaint"]["detailedCategory"], "Registration")
        self.assertEqual(self.view()["complaint"]["confirmedCategory"], "Academic")
        decisionEvent = next(row for row in self.eventRows() if row["eventType"] == "DecisionConfirmed")
        data = json.loads(decisionEvent["detailsJson"])
        self.assertEqual(data["detailedCategory"], {"taxonomy":"EightCategoryV1","source":"StaffConfirmed","label":"Registration"})
        self.assertEqual(len(data["decisions"]), 3)
        self.assertEqual(before, self.immutable())

    def testUnconfirmedDoesNotInferFromBroadCategory(self):
        self.assign("")
        self.assertIsNone(self.view()["complaint"]["detailedCategory"])
        dash = read.readDashboard(self.path, 2)
        self.assertEqual(dash["unconfirmedDetailCount"], 1)
        self.assertEqual(sum(row["total"] for row in dash["detailedCategoryCounts"]), 0)

    def testDashboardCurrentCountsAndQueue(self):
        self.assign("Library")
        dash = read.readDashboard(self.path, 2)
        self.assertEqual(dash["queue"][0]["detailedCategory"], "Library")
        self.assertEqual(len(dash["detailedCategoryCounts"]), 8)
        self.assertEqual({r["label"]:r["total"] for r in dash["detailedCategoryCounts"]}["Library"], 1)
        self.assertEqual(dash["unconfirmedDetailCount"], 0)
        self.assertEqual({r["label"]:r["total"] for r in dash["categoryCounts"]}["Academic"], 1)

    def testRejectedLabelsLeaveNoAuditOrStateChanges(self):
        before = self.eventRows()
        for label in ("Technical", "Unclear", "Out of scope", "Registration ", "<script>", 4, [], False):
            with self.subTest(label=label), self.assertRaises(ValueError):
                self.assign(label)
        self.assertEqual(before, self.eventRows())
        self.assertEqual(self.view()["complaint"]["status"], "Pending Review")

    def testStudentCannotConfirm(self):
        with self.assertRaises(read.StaffAccessDenied):
            self.assign("Fees", actor=1)
        self.assertEqual(self.view()["complaint"]["status"], "Pending Review")

    def testStaleRevisionRejected(self):
        with self.assertRaises(decide.ReviewConflict):
            self.assign("Fees", revision="0"*64)
        self.assertIsNone(self.view()["complaint"]["detailedCategory"])

    def testRollbackOnAuditFailure(self):
        before = self.eventRows()
        with patch.object(wf, "addEvent", side_effect=RuntimeError("Synthetic failure")):
            with self.assertRaises(RuntimeError):
                self.assign("Assessment")
        self.assertEqual(before, self.eventRows())
        self.assertEqual(self.view()["complaint"]["status"], "Pending Review")

    def testReopenClearsCurrentAndPreservesHistory(self):
        self.assign("IT")
        self.advance("In Progress")
        self.advance("Resolved")
        self.advance("Closed")
        self.assertEqual(self.view()["complaint"]["detailedCategory"], "IT")
        self.advance("Pending Review")
        self.assertIsNone(self.view()["complaint"]["detailedCategory"])
        self.assertEqual(read.readDashboard(self.path, 2)["unconfirmedDetailCount"], 1)
        self.assertTrue(any(e["detailedCategory"] == "IT" for e in self.view()["events"]))
        self.assign("Facilities")
        self.assertEqual(self.view()["complaint"]["detailedCategory"], "Facilities")
        historical = [event["detailedCategory"] for event in self.view()["events"] if event["detailedCategory"]]
        self.assertEqual(historical, ["Facilities", "IT"])

    def testLegacyReassignmentDoesNotReuseOldSelection(self):
        self.assign("IT")
        self.advance("In Progress")
        self.advance("Resolved")
        self.advance("Pending Review")
        self.assign()
        self.assertIsNone(self.view()["complaint"]["detailedCategory"])
        self.assertTrue(any(e["detailedCategory"] == "IT" for e in self.view()["events"]))


try:
    import flask
    from werkzeug.datastructures import MultiDict
except ImportError:
    flask = None


@unittest.skipIf(flask is None, "Flask/Werkzeug unavailable; run HTTP tests in project virtual environment")
class DetailedCategoryHTTPTests(unittest.TestCase):
    def setUp(self):
        import secrets
        from application import VerifyStudentPortal as portal, VerifyComplaintWorkflow as fixtures, WebApp
        self.portal = portal
        self.folder = tempfile.TemporaryDirectory(prefix="detailHTTP")
        self.addCleanup(self.folder.cleanup)
        self.path = Path(self.folder.name) / "Synthetic.sqlite3"
        self.password = secrets.token_urlsafe(24)
        portal.buildFixture(self.path, self.password)
        service = wf.ComplaintWorkflow(self.path, fixtures.StubInference())
        self.receipt = service.createSubmission(1,"Invented registration case for HTTP tests.")
        service.processSubmitted(self.receipt.complaintId)
        self.app = WebApp.createApp(self.path,secretKey=secrets.token_urlsafe(48),testing=True,inferenceService=fixtures.StubInference())
        self.client = self.app.test_client()
        self.url = "/staff/complaints/" + self.receipt.reference
        self.assertEqual(portal.signIn(self.client,"demoStaff",self.password).status_code,200)

    def form(self, detailLabel="Registration"):
        return {"csrf":self.portal.getToken(self.client,self.url),
                "revision":read.readComplaint(self.path,3,self.receipt.reference)["assignment"]["revision"],
                "categoryId":"1","severity":"Low","departmentId":"1","assigneeId":"3",
                "reason":"Synthetic reason for full text review.","acknowledged":"yes","detailedCategory":detailLabel}

    def testFormAndDashboardShowSeparateHumanChoice(self):
        response = self.client.get(self.url)
        self.assertEqual(response.status_code,200)
        self.assertIn(b'name="detailedCategory"',response.data)
        for label in detail.CATEGORIES:
            self.assertIn(("value=\"" + label + "\"").encode(),response.data)
        self.assertEqual(self.client.post(self.url+"/assign",data=self.form()).status_code,303)
        body=self.client.get(self.url).get_data(as_text=True)
        self.assertIn("Detailed category confirmed by staff",body)
        dash=self.client.get("/staff").get_data(as_text=True)
        self.assertIn("Detailed categories",dash)
        self.assertIn("Registration",dash)

    def testForgedAndDuplicateDetailRejected(self):
        data=self.form("Technical")
        self.assertEqual(self.client.post(self.url+"/assign",data=data).status_code,400)
        data=self.form()
        data["detailedCategorySource"]="AI"
        self.assertEqual(self.client.post(self.url+"/assign",data=data).status_code,400)
        data=self.form()
        duplicate=MultiDict([*data.items(),("detailedCategory","Fees")])
        self.assertEqual(self.client.post(self.url+"/assign",data=duplicate).status_code,400)
        self.assertEqual(read.readComplaint(self.path,3,self.receipt.reference)["complaint"]["status"],"Pending Review")

    def testLegacyFormWithoutOptionalField(self):
        data=self.form()
        del data["detailedCategory"]
        self.assertEqual(self.client.post(self.url+"/assign",data=data).status_code,303)
        self.assertIsNone(read.readComplaint(self.path,3,self.receipt.reference)["complaint"]["detailedCategory"])


if __name__ == "__main__":
    unittest.main()
