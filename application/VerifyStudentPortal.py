"""Test student HTTP submission/tracking with isolated synthetic databases.

Run the existing authentication suite plus student portal contract tests.
Default verification also exercises real model-backed HTTP submissions using
two invented complaints. The persistent database is inspected read-only.
"""
import argparse
from importlib.metadata import version
import json
from pathlib import Path
import platform
import re
import secrets
import shutil
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from werkzeug.datastructures import MultiDict

from application import Accounts, Database as db, WebApp
from application import ComplaintWorkflow as wf, InferenceService as ai, ModelRegistry as reg
from application import VerifyWebApp
from application import VerifyComplaintWorkflow as workflowChecks

OUTPUT = db.ROOT / "results/studentPortal/StudentPortalVerification.json"
NEW = "/student/complaints/new"
TEXT = "Invented complaint: the classroom reservation system displays an error."


def buildFixture(path, password):
    db.initialise(path)
    db.seedSynthetic(path)
    for name in ("demoStudentOne", "demoStudentTwo", "demoStaff", "demoAdmin"):
        Accounts.provision(path, name, password)


def getToken(client, path="/login"):
    response = client.get(path)
    if response.status_code != 200:
        raise AssertionError("Could not obtain synthetic form token")
    found = re.search(r'name="csrf" value="([^"]+)"', response.get_data(as_text=True))
    if not found:
        raise AssertionError("Synthetic CSRF token not rendered")
    return found.group(1)


def signIn(client, name, password):
    return client.post("/login", data={"loginName": name, "password": password, "csrf": getToken(client)},
                       follow_redirects=True)


def submit(client, text):
    return client.post(NEW, data={"csrf": getToken(client, NEW), "description": text})


class PortalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory(prefix="studentPortal")
        cls.addClassCleanup(cls.folder.cleanup)
        cls.base = Path(cls.folder.name) / "Base.sqlite3"
        cls.password = secrets.token_urlsafe(24)
        buildFixture(cls.base, cls.password)

    def setUp(self):
        self.path = Path(self.folder.name) / f"{self._testMethodName}.sqlite3"
        shutil.copyfile(self.base, self.path)
        self.stub = workflowChecks.StubInference()
        self.app = WebApp.createApp(self.path, secretKey=secrets.token_urlsafe(48), testing=True,
                                    inferenceService=self.stub)
        self.client = self.app.test_client()

    def login(self, name="demoStudentOne", client=None):
        result = signIn(self.client if client is None else client, name, self.password)
        self.assertEqual(result.status_code, 200)
        return result

    def rows(self, sql, values=()):
        with db.closingConnection(self.path, readOnly=True) as connection:
            return connection.execute(sql, values).fetchall()

    def newRows(self):
        return self.rows("SELECT * FROM Complaints WHERE reference LIKE 'SC-%' ORDER BY complaintId")

    def post(self, description=TEXT):
        return submit(self.client, description)

    def assertNoNewComplaint(self):
        self.assertEqual(self.newRows(), [])
        self.assertEqual(self.rows("SELECT count(*) FROM InferenceRuns")[0][0], 0)
        self.assertEqual(self.stub.calls, [])

    def testAnonymousCannotAccessOrSubmit(self):
        self.assertEqual(self.client.get(NEW).status_code, 302)
        self.assertEqual(self.client.post(NEW, data={"description": TEXT}).status_code, 400)
        token = getToken(self.client)
        response = self.client.post(NEW, data={"description": TEXT, "csrf": token})
        self.assertEqual(response.status_code, 302)
        self.assertTrue(response.location.endswith("/login"))
        self.assertNoNewComplaint()

    def testStaffAndAdminCannotSubmit(self):
        for name in ("demoStaff", "demoAdmin"):
            client = self.app.test_client()
            self.login(name, client)
            workspace = "/staff" if name == "demoStaff" else "/admin"
            self.assertEqual(client.get(NEW).status_code, 403)
            self.assertEqual(client.post(NEW, data={"csrf": getToken(client, workspace),
                                                   "description": TEXT}).status_code, 403)
        self.assertNoNewComplaint()

    def testStudentFormAndWorkspaceLink(self):
        workspace = self.login()
        self.assertIn(b"New complaint", workspace.data)
        self.assertIn(NEW.encode(), workspace.data)
        form = self.client.get(NEW)
        self.assertEqual(form.status_code, 200)
        self.assertIn(b'name="description"', form.data)
        self.assertIn(b'maxlength="4000"', form.data)
        self.assertIn(b"fictional demonstration complaints only", form.data)
        self.assertNoNewComplaint()

    def testSuccessfulSubmissionUsesAuthenticatedOwner(self):
        self.login()
        response = self.post()
        self.assertEqual(response.status_code, 303)
        row = self.newRows()[0]
        self.assertRegex(row["reference"], r"^SC-[0-9A-F]{32}$")
        self.assertEqual(response.location, "/student/complaints/" + row["reference"])
        self.assertEqual(row["studentId"], 1)
        self.assertEqual(row["description"], TEXT)
        self.assertEqual(row["status"], "Pending Review")
        for key in ("confirmedCategoryId", "confirmedSeverity", "confirmedDepartmentId", "assignedStaffId"):
            self.assertIsNone(row[key])
        self.assertEqual(self.stub.calls, list(reg.TASKS))
        self.assertEqual(self.rows("SELECT count(*) FROM InferenceRuns")[0][0], 3)
        self.assertEqual(self.rows("SELECT count(*) FROM Suggestions")[0][0], 5)
        detail = self.client.get(response.location)
        self.assertEqual(detail.status_code, 200)
        self.assertIn(row["reference"].encode(), detail.data)
        self.assertIn(b"Pending Review", detail.data)
        self.assertIn(TEXT.encode(), detail.data)
        self.assertIn(row["reference"].encode(), self.client.get("/student").data)

    def testRefreshDoesNotRepeatSubmission(self):
        self.login()
        response = self.post()
        for _ in range(3):
            self.assertEqual(self.client.get(response.location).status_code, 200)
        self.assertEqual(len(self.newRows()), 1)
        self.assertEqual(self.stub.calls, list(reg.TASKS))

    def testStudentCannotSubmitOtherOwnerOrDecisions(self):
        self.login()
        csrf = getToken(self.client, NEW)
        for key, value in (("studentId", "2"), ("role", "admin"), ("reference", "DEMO-002"),
                           ("confirmedSeverity", "Urgent"), ("status", "Assigned")):
            data = {"csrf": csrf, "description": TEXT, key: value}
            self.assertEqual(self.client.post(NEW, data=data).status_code, 400)
        self.assertNoNewComplaint()

    def testInvalidTextRejected(self):
        self.login()
        csrf = getToken(self.client, NEW)
        for text in ("", " \t\n ", "x" * 4001, "hello\x00suffix"):
            with self.subTest(length=len(text)):
                response = self.client.post(NEW, data={"csrf": csrf, "description": text})
                self.assertEqual(response.status_code, 400)
        self.assertNoNewComplaint()

    def testFourThousandUnicodeCodePointsAccepted(self):
        self.login()
        text = "🌱" * 4000
        response = self.post(text)
        self.assertEqual(response.status_code, 303)
        row = self.newRows()[0]
        self.assertEqual(row["description"], text)

    def testMissingWrongOrDuplicateCsrfRejected(self):
        self.login()
        csrf = getToken(self.client, NEW)
        self.assertEqual(self.client.post(NEW, data={"description": TEXT}).status_code, 400)
        self.assertEqual(self.client.post(NEW, data={"description": TEXT, "csrf": "wrong"}).status_code, 400)
        data = MultiDict([("description", TEXT), ("csrf", csrf), ("csrf", csrf)])
        self.assertEqual(self.client.post(NEW, data=data).status_code, 400)
        self.assertNoNewComplaint()

    def testDuplicateDescriptionAndMissingFieldRejected(self):
        self.login()
        csrf = getToken(self.client, NEW)
        data = MultiDict([("csrf", csrf), ("description", TEXT), ("description", "Second text")])
        self.assertEqual(self.client.post(NEW, data=data).status_code, 400)
        self.assertEqual(self.client.post(NEW, data={"csrf": csrf}).status_code, 400)
        self.assertNoNewComplaint()

    def testDisabledSessionCannotSubmit(self):
        self.login()
        csrf = getToken(self.client, NEW)
        Accounts.provision(self.path, "demoStudentOne", disable=True)
        response = self.client.post(NEW, data={"csrf": csrf, "description": TEXT})
        self.assertIn(response.status_code, (302, 400, 403))
        self.assertNoNewComplaint()

    def testOwnerIsolationForNewComplaint(self):
        self.login()
        response = self.post()
        ref = self.newRows()[0]["reference"]
        second = self.app.test_client()
        self.login("demoStudentTwo", second)
        self.assertEqual(second.get(response.location).status_code, 404)
        self.assertNotIn(ref.encode(), second.get("/student").data)

    def testEscapedComplaintAndUpdates(self):
        self.login()
        text = "<script>syntheticMarker()</script>"
        response = self.post(text)
        row = self.newRows()[0]
        with db.closingConnection(self.path) as connection, db.transaction(connection):
            for visibility, message in (("Student", "<b>approved update</b>"), ("Staff", "INTERNAL-ONLY-MARKER")):
                connection.execute("INSERT INTO ComplaintUpdates(complaintId,authorId,visibility,message) VALUES (?,?,?,?)",
                                   (row["complaintId"], 3, visibility, message))
        detail = self.client.get(response.location)
        self.assertIn(b"&lt;script&gt;syntheticMarker()&lt;/script&gt;", detail.data)
        self.assertNotIn(b"<script>syntheticMarker()</script>", detail.data)
        self.assertIn(b"&lt;b&gt;approved update&lt;/b&gt;", detail.data)
        self.assertNotIn(b"INTERNAL-ONLY-MARKER", detail.data)

    def testPrivateModelSuggestionsNotDisclosed(self):
        self.login()
        response = self.post()
        self.assertEqual(self.rows("SELECT count(*) FROM Suggestions")[0][0], 5)
        detail = self.client.get(response.location)
        for marker in (b"Academic", b"Canteen", b"artifactFingerprint", b"maximumScore", b"reviewFlag"):
            self.assertNotIn(marker, detail.data)

    def testLargeSubmissionRejected(self):
        self.login()
        csrf = getToken(self.client, NEW)
        response = self.client.post(NEW, data={"csrf": csrf, "description": "x" * 70000})
        self.assertEqual(response.status_code, 413)
        self.assertNoNewComplaint()

    def testUnavailableModelsStillYieldSavedPendingReviewReceipt(self):
        self.stub.overrides.update({task: ai.failure(task, "Unavailable", 1) for task in reg.TASKS})
        self.login()
        response = self.post()
        self.assertEqual(response.status_code, 303)
        complaint = self.newRows()[0]
        self.assertEqual(complaint["status"], "Pending Review")
        self.assertEqual(self.rows("SELECT count(*) FROM Suggestions")[0][0], 0)
        self.assertEqual(self.rows("SELECT count(*) FROM InferenceRuns WHERE outcome='Unavailable' AND reviewFlag=1")[0][0], 3)
        self.assertIn(b"Pending Review", self.client.get(response.location).data)

    def testPersistenceFailureRetainsReceiptAndSubmittedState(self):
        self.login()
        original = wf.persistResult
        def failSecond(connection, complaintId, task, result):
            if task == "Severity":
                raise sqlite3.IntegrityError("INVENTED-INTERNAL-ERROR")
            original(connection, complaintId, task, result)
        with patch.object(wf, "persistResult", side_effect=failSecond):
            response = self.post()
        self.assertEqual(response.status_code, 303)
        row = self.newRows()[0]
        self.assertEqual(row["status"], "Submitted")
        self.assertEqual(self.rows("SELECT count(*) FROM InferenceRuns")[0][0], 0)
        detail = self.client.get(response.location)
        self.assertIn(b"saved and awaiting processing", detail.data)
        self.assertIn(row["reference"].encode(), detail.data)
        self.assertNotIn(b"INVENTED-INTERNAL-ERROR", detail.data)
        # Internal recovery is possible; no student-controlled retry endpoint introduced.
        wf.ComplaintWorkflow(self.path, self.stub).processSubmitted(row["complaintId"])
        self.assertEqual(self.newRows()[0]["status"], "Pending Review")
        self.assertEqual(self.rows("SELECT count(*) FROM InferenceRuns")[0][0], 3)

    def testInitialWriteFailureIsGenericAndDoesNotCreateReceipt(self):
        self.login()
        with patch.object(wf.ComplaintWorkflow, "createSubmission", side_effect=sqlite3.OperationalError("INTERNAL-PATH")):
            response = self.post()
        self.assertEqual(response.status_code, 503)
        self.assertIn(b"saved complaint could not be confirmed", response.data)
        self.assertNotIn(b"INTERNAL-PATH", response.data)
        self.assertNoNewComplaint()

    def testNewPagesRetainSecurityHeaders(self):
        self.login()
        for response in (self.client.get(NEW), self.client.get(self.post().location)):
            self.assertEqual(response.headers["Cache-Control"], "no-store")
            self.assertEqual(response.headers["X-Frame-Options"], "DENY")
            self.assertIn("form-action 'self'", response.headers["Content-Security-Policy"])
        self.assertEqual(self.client.get("/logout").status_code, 405)

    def testGetRoutesNeverTriggerInference(self):
        self.login()
        for url in ("/student", NEW, "/student/complaints/DEMO-001"):
            self.assertEqual(self.client.get(url).status_code, 200)
        self.assertNoNewComplaint()


def runSuite(caseClass):
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(caseClass)
    names = [test._testMethodName for test in suite]
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful() or result.testsRun != len(names):
        raise RuntimeError(f"{caseClass.__name__} verification failed")
    return names


def realHttpSmoke():
    """Two invented HTTP submissions persist six actual model outcomes."""
    with tempfile.TemporaryDirectory(prefix="studentPortalRealModels") as folder:
        path = Path(folder) / "Synthetic.sqlite3"
        password = secrets.token_urlsafe(24)
        buildFixture(path, password)
        app = WebApp.createApp(path, secretKey=secrets.token_urlsafe(48), testing=True)
        before = db.inspectDatabase(path)
        cases = [
            ("Short", "demoStudentOne", TEXT, False),
            ("Long", "demoStudentTwo", "Invented example: the classroom display has a problem. "
             + "projector display issue " * 100, True),
        ]
        clients, locations, records = [], [], []
        for case, name, text, expectedTruncation in cases:
            client = app.test_client()
            if signIn(client, name, password).status_code != 200:
                raise RuntimeError("Synthetic login failed")
            response = submit(client, text)
            if response.status_code != 303:
                raise RuntimeError("Synthetic HTTP submission did not redirect to receipt")
            detail = client.get(response.location)
            if (detail.status_code != 200 or b"Pending Review" not in detail.data
                    or b"artifactFingerprint" in detail.data or b"maximumScore" in detail.data):
                raise RuntimeError("Synthetic receipt or visibility check failed")
            reference = response.location.rsplit("/", 1)[-1]
            with db.closingConnection(path, readOnly=True) as connection:
                complaint = connection.execute("SELECT c.*,u.loginName FROM Complaints c JOIN Users u ON u.userId=c.studentId WHERE reference=?",
                                               (reference,)).fetchone()
                if (complaint is None or complaint["loginName"] != name or complaint["description"] != text
                        or complaint["status"] != "Pending Review" or any(complaint[key] is not None
                        for key in ("confirmedCategoryId", "confirmedSeverity", "confirmedDepartmentId", "assignedStaffId"))):
                    raise RuntimeError("Synthetic complaint state or owner mismatch")
                runs = connection.execute("""SELECT r.*,m.task,m.artifactFingerprint FROM InferenceRuns r
                        JOIN ModelVersions m ON m.modelVersionId=r.modelVersionId
                        WHERE complaintId=? ORDER BY inferenceRunId""", (complaint["complaintId"],)).fetchall()
                if [r["task"] for r in runs] != list(reg.TASKS):
                    raise RuntimeError("Synthetic HTTP complaint task count mismatch")
                for run in runs:
                    task = run["task"]
                    spec = reg.SPECS[task]
                    suggestions = connection.execute("SELECT rank,label,score FROM Suggestions WHERE inferenceRunId=? ORDER BY rank",
                                                     (run["inferenceRunId"],)).fetchall()
                    truncated = None if run["truncated"] is None else bool(run["truncated"])
                    result = ai.InferenceResult(task, run["outcome"], run["threshold"], run["maximumScore"],
                                                bool(run["reviewFlag"]), truncated, run["latencyMs"],
                                                tuple(ai.Suggestion(s["rank"], s["label"], s["score"]) for s in suggestions))
                    wf.validateResult(task, result)
                    if (run["outcome"] != "Success" or run["artifactFingerprint"] != wf.EXPECTED_FINGERPRINTS[task]
                            or truncated != (expectedTruncation if spec.maximumTokens else None)):
                        raise RuntimeError(f"Synthetic HTTP model persistence failed: {case} {task}")
                    records.append({"Case": case, "Task": task, "Persisted": True,
                                    "SuggestionCount": len(suggestions), "Truncated": truncated})
            clients.append(client)
            locations.append(response.location)
        # Ownership and GET refresh checks against actual persisted submissions.
        for index, client in enumerate(clients):
            if client.get(locations[1-index]).status_code != 404:
                raise RuntimeError("Other-student access not blocked")
            if client.get(locations[index]).status_code != 200:
                raise RuntimeError("Own complaint retrieval failed")
        after = db.inspectDatabase(path)
        delta = {table: after["TableCounts"][table] - before["TableCounts"][table] for table in db.TABLES}
        expected = {"Users": 0, "Categories": 0, "Departments": 0, "Complaints": 2, "ModelVersions": 3,
                    "InferenceRuns": 6, "Suggestions": 10, "ComplaintEvents": 10, "ComplaintUpdates": 0, "AccountEvents": 0}
        if delta != expected:
            raise RuntimeError("Synthetic HTTP persistence aggregate counts differ")
        return records, delta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--unit-only", action="store_true", help="Skip real model-backed smoke tests and persistent database inspection")
    args = parser.parse_args()
    if not args.unit_only:
        if OUTPUT.exists():
            raise FileExistsError("Student portal evidence already exists; preserve it")
        workflowChecks.verifyCommittedEvidence()
        before = db.inspectDatabase()
    print("Running existing authentication regression tests...", flush=True)
    authNames = runSuite(VerifyWebApp.FoundationTests)
    print("Running student portal contract tests...", flush=True)
    portalNames = runSuite(PortalTests)
    if args.unit_only:
        return
    print("Running isolated real-model student HTTP verification...", flush=True)
    records, delta = realHttpSmoke()
    if before != db.inspectDatabase():
        raise RuntimeError("Persistent aggregate database state changed")
    summary = {"Experiment": "StudentPortalVerification", "PythonVersion": platform.python_version(),
               "FlaskVersion": version("Flask"), "WerkzeugVersion": version("Werkzeug"),
               "SchemaSHA256": reg.checksum(db.SCHEMA), "ArtifactFingerprints": wf.EXPECTED_FINGERPRINTS,
               "AuthenticationRegressionTestsExecuted": len(authNames), "AuthenticationRegressionTestsPassed": len(authNames),
               "StudentPortalTestsExecuted": len(portalNames), "StudentPortalTestsPassed": len(portalNames),
               "AuthenticationTestNames": authNames, "StudentPortalTestNames": portalNames,
               "SyntheticHttpSubmissions": 2, "RealModelInvocations": len(records),
               "PersistedRealModelInvocations": len(records), "SyntheticResults": records,
               "SyntheticDatabaseRowIncreases": delta, "OtherStudentAccessDenied": True,
               "PersistentDatabaseReadOnly": True, "PersistentAggregateStateUnchanged": True,
               "ResearchDataAccessed": False, "IndependentTestAccessed": False, "TrainingPerformed": False,
               "StaffConfirmationRequired": True,
               "Limitations": "Local synthetic Flask test-client integration; not browser automation, staff review actions, production deployment or operational accuracy."}
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(summary, indent=4, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=4, allow_nan=False))


if __name__ == "__main__":
    main()
