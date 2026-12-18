"""Verify the complaint workflow with synthetic fixtures and temporary databases.

Default: run the isolated workflow tests and two real-model synthetic smoke
submissions. The persistent application database is inspected read-only,
before and after; no real complaints or research inputs are accessed.
--unit-only runs isolated database/adapter contract tests without ML packages.
"""
import argparse
import json
from pathlib import Path
import sqlite3
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from application import Database as db
from application import InferenceService as ai
from application import ModelRegistry as reg
from application import ComplaintWorkflow as wf

OUTPUT = db.ROOT / "results/complaintWorkflowFoundation/WorkflowVerification.json"
TEXT = "Invented example: the study room reservation page displays an error."


def makeFixture(path):
    db.initialise(path)
    with db.closingConnection(path) as connection, db.transaction(connection):
        for name, role, active in (("studentOne", "student", 1), ("studentTwo", "student", 1),
                                   ("staffOne", "staff", 1), ("adminOne", "admin", 1),
                                   ("disabledStudent", "student", 0)):
            connection.execute("INSERT INTO Users(loginName,passwordHash,role,active) VALUES (?,?,?,?)",
                               (name, "not-a-usable-password-hash", role, active))


class StubInference:
    def __init__(self, overrides=None):
        self.overrides = overrides or {}
        self.calls = []

    def run(self, task, text):
        self.calls.append(task)
        if task in self.overrides:
            value = self.overrides[task]
            if isinstance(value, Exception):
                raise value
            return value(task, text) if callable(value) else value
        if task == "Category":
            return ai.rankScores(task, [.8, .05, .05, .05, .05], False, 1.0)
        if task == "Severity":
            return ai.rankScores(task, [.39, .21, .2, .2], None, 1.0)
        return ai.rankScores(task, [.3, .2, .1, .1, .05, .05, .05, .05, .05, .05], False, 1.0)


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory(prefix="complaintWorkflow")
        self.addCleanup(self.folder.cleanup)
        self.path = Path(self.folder.name) / "Synthetic.sqlite3"
        makeFixture(self.path)
        self.stub = StubInference()
        self.service = wf.ComplaintWorkflow(self.path, self.stub)

    def rows(self, sql, values=()):
        with db.closingConnection(self.path, readOnly=True) as connection:
            return connection.execute(sql, values).fetchall()

    def count(self, table):
        # Only constant table identifiers from these tests.
        return self.rows("SELECT count(*) FROM " + table)[0][0]

    def submit(self, studentId=1, text=TEXT):
        return self.service.createSubmission(studentId, text)

    def runRows(self, complaintId):
        return self.rows("""SELECT m.task, r.*, m.artifactFingerprint FROM InferenceRuns r
                            JOIN ModelVersions m ON m.modelVersionId=r.modelVersionId
                            WHERE r.complaintId=? ORDER BY r.inferenceRunId""", (complaintId,))

    def assertPendingWithoutDecisions(self, complaintId):
        row = self.rows("SELECT * FROM Complaints WHERE complaintId=?", (complaintId,))[0]
        self.assertEqual(row["status"], "Pending Review")
        for key in ("confirmedCategoryId", "confirmedSeverity", "confirmedDepartmentId", "assignedStaffId"):
            self.assertIsNone(row[key])

    def testSubmissionCommittedBeforeInference(self):
        submitted = self.submit(text="  " + TEXT + "  ")
        self.assertEqual(submitted.status, "Submitted")
        self.assertRegex(submitted.reference, r"^SC-[0-9A-F]{32}$")
        row = self.rows("SELECT * FROM Complaints")[0]
        self.assertEqual((row["studentId"], row["description"]), (1, "  " + TEXT + "  "))
        self.assertEqual(self.stub.calls, [])
        self.assertEqual(self.count("InferenceRuns"), 0)
        event = self.rows("SELECT * FROM ComplaintEvents")[0]
        self.assertEqual((event["actorId"], event["eventType"], event["newState"]), (1, "Submitted", "Submitted"))

    def testInactiveStaffAdminAndMissingUsersDenied(self):
        for userId in (3, 4, 5, 999):
            with self.subTest(userId=userId), self.assertRaises(wf.SubmissionDenied):
                self.submit(studentId=userId)
        self.assertEqual(self.count("Complaints"), 0)
        self.assertEqual(self.count("ComplaintEvents"), 0)

    def testInvalidIdentifiersAndDescriptionRejected(self):
        for bad in (True, 0, -1, "1", None):
            with self.subTest(identifier=bad), self.assertRaises(ValueError):
                self.submit(studentId=bad)
        for bad in ("", "   ", "\t\n", "a" * 4001, None, 42):
            with self.subTest(descriptionType=type(bad).__name__), self.assertRaises(ValueError):
                self.submit(text=bad)
        self.assertEqual(self.count("Complaints"), 0)

    def testReferenceCollisionRetriesWithoutOrphanEvent(self):
        with patch.object(wf.secrets, "token_hex", side_effect=["a" * 32, "a" * 32, "b" * 32]):
            first = self.submit()
            second = self.submit(studentId=2)
        self.assertNotEqual(first.reference, second.reference)
        self.assertEqual(self.count("Complaints"), 2)
        self.assertEqual(self.count("ComplaintEvents"), 2)

    def testSubmissionEventFailureRollsBack(self):
        with patch.object(wf, "addEvent", side_effect=sqlite3.IntegrityError("synthetic event failure")):
            with self.assertRaises(sqlite3.IntegrityError):
                self.submit()
        self.assertEqual(self.count("Complaints"), 0)
        self.assertEqual(self.count("ComplaintEvents"), 0)

    def testSuccessPersistsFiveRankedSuggestionsAndThreeVersions(self):
        submitted = self.submit()
        final = self.service.processSubmitted(submitted.complaintId)
        self.assertEqual((final.reference, final.status), (submitted.reference, "Pending Review"))
        self.assertPendingWithoutDecisions(submitted.complaintId)
        self.assertEqual(self.count("ModelVersions"), 3)
        self.assertEqual(self.count("InferenceRuns"), 3)
        self.assertEqual(self.count("Suggestions"), 5)
        self.assertEqual(self.stub.calls, list(reg.TASKS))
        for run in self.runRows(submitted.complaintId):
            self.assertEqual(run["outcome"], "Success")
            self.assertEqual(run["artifactFingerprint"], wf.EXPECTED_FINGERPRINTS[run["task"]])
            ranks = self.rows("SELECT rank,score FROM Suggestions WHERE inferenceRunId=? ORDER BY rank",
                              (run["inferenceRunId"],))
            self.assertEqual([row["rank"] for row in ranks], list(range(1, reg.SPECS[run["task"]].ranks + 1)))
            self.assertEqual(ranks[0]["score"], run["maximumScore"])

    def testReviewFlagsThresholdsAndTruncationPersist(self):
        custom = {"Category": ai.rankScores("Category", [.8,.05,.05,.05,.05], True, 1),
                  "Routing": ai.rankScores("Routing", [.1] * 10, True, 1)}
        self.service.inference = StubInference(custom)
        complaint = self.submit()
        self.service.processSubmitted(complaint.complaintId)
        category, severity, routing = self.runRows(complaint.complaintId)
        self.assertEqual((category["threshold"], category["reviewFlag"], category["truncated"]), (None, 0, 1))
        self.assertEqual((severity["threshold"], severity["reviewFlag"], severity["truncated"]), (.4, 1, None))
        self.assertEqual((routing["threshold"], routing["reviewFlag"], routing["truncated"]), (.2, 1, 1))

    def testAuditEventsLinkEachRunAndQueueTransition(self):
        complaint = self.submit()
        self.service.processSubmitted(complaint.complaintId)
        events = self.rows("SELECT * FROM ComplaintEvents WHERE complaintId=? ORDER BY eventId", (complaint.complaintId,))
        self.assertEqual([e["eventType"] for e in events],
                         ["Submitted", "InferenceRecorded", "InferenceRecorded", "InferenceRecorded", "StatusChanged"])
        runIds = [r["inferenceRunId"] for r in self.runRows(complaint.complaintId)]
        for event, task, runId in zip(events[1:4], reg.TASKS, runIds, strict=True):
            details = json.loads(event["detailsJson"])
            self.assertIsNone(event["actorId"])
            self.assertEqual((details["task"], details["inferenceRunId"]), (task, runId))
            self.assertTrue(details["staffConfirmationRequired"])
        self.assertEqual((events[-1]["previousState"], events[-1]["newState"]), ("Submitted", "Pending Review"))
        self.assertTrue(json.loads(events[-1]["detailsJson"])["staffConfirmationRequired"])

    def testUnavailableModelPreservesOtherRecommendations(self):
        self.service.inference = StubInference({"Routing": ai.failure("Routing", "Unavailable", 1)})
        complaint = self.submit()
        self.service.processSubmitted(complaint.complaintId)
        runs = self.runRows(complaint.complaintId)
        self.assertEqual([r["outcome"] for r in runs], ["Success", "Success", "Unavailable"])
        self.assertEqual((runs[-1]["reviewFlag"], runs[-1]["maximumScore"]), (1, None))
        self.assertEqual(self.count("Suggestions"), 2)
        self.assertPendingWithoutDecisions(complaint.complaintId)

    def testAllUnavailableStillQueuesForReview(self):
        self.service.inference = StubInference({task: ai.failure(task, "Unavailable", 1) for task in reg.TASKS})
        complaint = self.submit()
        self.service.processSubmitted(complaint.complaintId)
        self.assertEqual(self.count("InferenceRuns"), 3)
        self.assertEqual(self.count("Suggestions"), 0)
        self.assertEqual(self.count("ModelVersions"), 3)
        self.assertTrue(all(r["outcome"] == "Unavailable" and r["reviewFlag"] == 1 for r in self.runRows(complaint.complaintId)))
        self.assertPendingWithoutDecisions(complaint.complaintId)

    def testUnexpectedExceptionFailsClosedWithoutLeakingText(self):
        marker = "PRIVATE-SYNTHETIC-ERROR-MARKER"
        self.service.inference = StubInference({"Severity": RuntimeError(marker)})
        complaint = self.submit(text=TEXT + marker)
        self.service.processSubmitted(complaint.complaintId)
        category, severity, routing = self.runRows(complaint.complaintId)
        self.assertEqual([r["outcome"] for r in (category, severity, routing)], ["Success", "Failed", "Success"])
        self.assertEqual(self.count("Suggestions"), 4)
        for event in self.rows("SELECT reason,detailsJson FROM ComplaintEvents"):
            self.assertNotIn(marker, event["reason"] + event["detailsJson"])

    def testMalformedAdapterResultCannotManufactureRecommendation(self):
        incorrect = ai.InferenceResult("Category", "Success", None, .9, False, False, 1,
                                       (ai.Suggestion(1, "Invented unsupported label", .9),))
        self.service.inference = StubInference({"Category": incorrect})
        complaint = self.submit()
        self.service.processSubmitted(complaint.complaintId)
        self.assertEqual(self.runRows(complaint.complaintId)[0]["outcome"], "Failed")
        self.assertEqual(self.count("Suggestions"), 4)
        self.assertPendingWithoutDecisions(complaint.complaintId)

    def testInvalidFlagAndRankValidation(self):
        invalidFlag = ai.InferenceResult("Severity", "Success", .4, .39, False, None, 1,
                                         (ai.Suggestion(1, "Low", .39),))
        invalidRank = ai.InferenceResult("Routing", "Success", .2, .3, False, False, 1,
                                         (ai.Suggestion(1, "IT", .3), ai.Suggestion(2, "IT", .2),
                                          ai.Suggestion(3, "Library", .1)))
        for task, result in (("Severity", invalidFlag), ("Routing", invalidRank)):
            with self.assertRaises(ValueError):
                wf.validateResult(task, result)

    def testNoWriteLockDuringInference(self):
        complaint = self.submit()
        def verifyUnlocked(task, text):
            with db.closingConnection(self.path) as connection, db.transaction(connection):
                stored = connection.execute("SELECT status FROM Complaints WHERE complaintId=?",
                                            (complaint.complaintId,)).fetchone()
                self.assertEqual(stored["status"], "Submitted")
                self.assertEqual(connection.execute("SELECT count(*) FROM InferenceRuns").fetchone()[0], 0)
            return ai.rankScores(task, [.8,.05,.05,.05,.05], False, 1)
        self.service.inference = StubInference({"Category": verifyUnlocked})
        self.service.processSubmitted(complaint.complaintId)
        self.assertEqual(self.runRows(complaint.complaintId)[0]["outcome"], "Success")

    def testInferencePersistenceFailureRollsBackAndAllowsRetry(self):
        complaint = self.submit()
        original = wf.persistResult
        def failSecond(connection, complaintId, task, result):
            if task == "Severity":
                raise sqlite3.IntegrityError("invented persistence failure")
            original(connection, complaintId, task, result)
        with patch.object(wf, "persistResult", side_effect=failSecond):
            with self.assertRaises(sqlite3.IntegrityError):
                self.service.processSubmitted(complaint.complaintId)
        self.assertEqual(self.rows("SELECT status FROM Complaints")[0]["status"], "Submitted")
        self.assertEqual(self.count("InferenceRuns"), 0)
        self.assertEqual(self.count("Suggestions"), 0)
        self.assertEqual(self.count("ModelVersions"), 0)
        self.assertEqual(self.count("ComplaintEvents"), 1)
        self.service.processSubmitted(complaint.complaintId)
        self.assertPendingWithoutDecisions(complaint.complaintId)
        self.assertEqual(self.count("InferenceRuns"), 3)

    def testRepeatedProcessingDoesNotDuplicatePersistedRuns(self):
        complaint = self.submit()
        first = self.service.processSubmitted(complaint.complaintId)
        second = self.service.processSubmitted(complaint.complaintId)
        self.assertEqual(first, second)
        self.assertEqual(self.count("InferenceRuns"), 3)
        self.assertEqual(self.count("ComplaintEvents"), 5)
        self.assertEqual(self.stub.calls, list(reg.TASKS))

    def testOverlappingWorkersPersistOnlyOneOutcomeSet(self):
        complaint = self.submit()
        other = wf.ComplaintWorkflow(self.path, StubInference())
        def interleave(task, text):
            other.processSubmitted(complaint.complaintId)
            return ai.rankScores(task, [.8,.05,.05,.05,.05], False, 1)
        self.service.inference = StubInference({"Category": interleave})
        self.service.processSubmitted(complaint.complaintId)
        self.assertEqual(self.count("InferenceRuns"), 3)
        self.assertEqual(self.count("Suggestions"), 5)
        self.assertEqual(self.count("ComplaintEvents"), 5)

    def testVersionRecordsReusedAcrossComplaints(self):
        for student in (1, 2):
            complaint = self.submit(studentId=student)
            self.service.processSubmitted(complaint.complaintId)
        self.assertEqual(self.count("ModelVersions"), 3)
        self.assertEqual(self.count("InferenceRuns"), 6)
        self.assertEqual(self.count("Suggestions"), 10)
        self.assertEqual(self.count("ComplaintEvents"), 10)

    def testUnknownComplaintAndDatabaseRefused(self):
        with self.assertRaises(wf.ComplaintNotFound):
            self.service.processSubmitted(999)
        with self.assertRaises(ValueError):
            self.service.processSubmitted(True)
        nonexistent = Path(self.folder.name) / "Missing.sqlite3"
        with self.assertRaises(FileNotFoundError):
            wf.ComplaintWorkflow(nonexistent, self.stub)
        self.assertFalse(nonexistent.exists())

    def testVersionMismatchPreventsLoading(self):
        class WrongRegistry:
            def entry(self, task):
                return {"artifactFingerprint": "0" * 64, "configuration": reg.SPECS[task].configuration()}
            def verify(self, task):
                raise AssertionError("Unapproved artifacts must not be loaded")
        approved = wf.ApprovedRegistry()
        approved.registry = WrongRegistry()
        with self.assertRaises(reg.ModelUnavailable):
            approved.verify("Category")
        service = ai.InferenceService(modelRegistry=approved)
        self.assertEqual(service.run("Category", TEXT).outcome, "Unavailable")

    def testMissingManifestCannotPreventDurableSubmission(self):
        approved = wf.ApprovedRegistry(Path(self.folder.name))
        self.service.inference = ai.InferenceService(modelRegistry=approved)
        complaint = self.submit()
        self.service.processSubmitted(complaint.complaintId)
        self.assertPendingWithoutDecisions(complaint.complaintId)
        self.assertEqual(self.count("InferenceRuns"), 3)
        self.assertEqual(self.count("Suggestions"), 0)
        self.assertTrue(all(r["outcome"] == "Unavailable" for r in self.runRows(complaint.complaintId)))

    def testDatabaseIntegrityAfterWorkflow(self):
        complaint = self.submit()
        self.service.processSubmitted(complaint.complaintId)
        counts = db.inspectDatabase(self.path)
        self.assertEqual(counts["IntegrityCheck"], "ok")
        self.assertEqual(counts["ForeignKeyViolations"], 0)
        self.assertEqual(counts["TableCounts"]["Complaints"], 1)


def runTests():
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(WorkflowTests)
    names = [test._testMethodName for test in suite]
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise RuntimeError("Complaint workflow contract tests failed")
    return names


def verifyCommittedEvidence():
    for filename in ("ModelPreparation.json", "InferenceVerification.json"):
        evidence = json.loads((db.ROOT / "results/modelIntegrationFoundation" / filename).read_text(encoding="utf-8"))
        if evidence["ArtifactFingerprints"] != wf.EXPECTED_FINGERPRINTS or evidence["IndependentTestAccessed"]:
            raise RuntimeError("Model version evidence differs from approved preparation")
    protected = subprocess.check_output(["git", "ls-files", "--", "models", "data/raw",
                                          "data/processed", "data/review", "data/application"],
                                         cwd=db.ROOT, text=True)
    if protected.strip():
        raise RuntimeError("Protected model or data paths are tracked")
    db.verifyPrivatePath()
    for path in (reg.MANIFEST, reg.SEVERITY_FILE):
        if subprocess.run(["git", "check-ignore", "-q", "--", str(path)], cwd=db.ROOT).returncode:
            raise RuntimeError("Private model artifacts are not excluded by Git")


def realModelSmoke():
    """Persist six actual model outcomes, only in an isolated synthetic DB."""
    with tempfile.TemporaryDirectory(prefix="realComplaintWorkflow") as folder:
        path = Path(folder) / "Synthetic.sqlite3"
        makeFixture(path)
        workflow = wf.ComplaintWorkflow(path)
        cases = [("Short", TEXT, False),
                 ("Long", "Invented example: the classroom projector has a display problem. "
                  + "projector display issue " * 100, True)]
        checked = []
        for index, (case, text, expectedTruncation) in enumerate(cases, 1):
            submitted = workflow.createSubmission(index, text)
            final = workflow.processSubmitted(submitted.complaintId)
            if final.status != "Pending Review":
                raise RuntimeError("Synthetic complaint was not queued")
            with db.closingConnection(path, readOnly=True) as connection:
                row = connection.execute("SELECT * FROM Complaints WHERE complaintId=?", (submitted.complaintId,)).fetchone()
                if row["studentId"] != index or row["description"] != text or any(
                        row[k] is not None for k in ("confirmedCategoryId", "confirmedSeverity", "confirmedDepartmentId", "assignedStaffId")):
                    raise RuntimeError("Synthetic complaint ownership or confirmation state incorrect")
                runs = connection.execute("""SELECT m.task,m.artifactFingerprint,r.* FROM InferenceRuns r
                        JOIN ModelVersions m ON r.modelVersionId=m.modelVersionId WHERE r.complaintId=?
                        ORDER BY r.inferenceRunId""", (submitted.complaintId,)).fetchall()
                if [r["task"] for r in runs] != list(reg.TASKS):
                    raise RuntimeError("Synthetic complaint task order or count mismatch")
                for run in runs:
                    task = run["task"]
                    spec = reg.SPECS[task]
                    suggestions = connection.execute("SELECT rank,label,score FROM Suggestions WHERE inferenceRunId=? ORDER BY rank",
                                                     (run["inferenceRunId"],)).fetchall()
                    nativeTruncated = None if run["truncated"] is None else bool(run["truncated"])
                    result = ai.InferenceResult(task, run["outcome"], run["threshold"], run["maximumScore"],
                                                bool(run["reviewFlag"]), nativeTruncated, run["latencyMs"],
                                                tuple(ai.Suggestion(s["rank"], s["label"], s["score"]) for s in suggestions))
                    wf.validateResult(task, result)
                    if (run["outcome"] != "Success" or run["artifactFingerprint"] != wf.EXPECTED_FINGERPRINTS[task]
                            or nativeTruncated != (expectedTruncation if spec.maximumTokens else None)):
                        raise RuntimeError(f"Real-model synthetic persistence failed: {case} {task}")
                    checked.append({"Case": case, "Task": task, "Persisted": True,
                                    "SuggestionCount": len(suggestions), "Truncated": nativeTruncated,
                                    "ReviewFlagRuleVerified": True})
            # Reprocessing must not change the audit or model run counts.
            if workflow.processSubmitted(submitted.complaintId) != final:
                raise RuntimeError("Synthetic repeat processing differs")
        finalState = db.inspectDatabase(path)
        expected = {"Users": 5, "Categories": 5, "Departments": 10, "Complaints": 2, "ModelVersions": 3,
                    "InferenceRuns": 6, "Suggestions": 10, "ComplaintEvents": 10, "ComplaintUpdates": 0, "AccountEvents": 0}
        if finalState["TableCounts"] != expected:
            raise RuntimeError("Synthetic integration table counts differ")
        return checked, finalState


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--unit-only", action="store_true")
    args = parser.parse_args()
    if args.unit_only:
        runTests()
        return
    if OUTPUT.exists():
        raise FileExistsError("Workflow verification evidence already exists; preserve it")
    verifyCommittedEvidence()
    before = db.inspectDatabase()
    names = runTests()
    print("Running isolated real-model workflow verification...", flush=True)
    checked, syntheticState = realModelSmoke()
    after = db.inspectDatabase()
    if before != after:
        raise RuntimeError("Persistent database aggregate state changed; investigate")
    summary = {"Experiment": "ComplaintWorkflowFoundationVerification",
               "SchemaSHA256": reg.checksum(db.SCHEMA),
               "ModelVersionEvidenceCommit": wf.VERSION_EVIDENCE_COMMIT,
               "ArtifactFingerprints": wf.EXPECTED_FINGERPRINTS,
               "WorkflowTestsExecuted": len(names), "WorkflowTestsPassed": len(names), "TestNames": names,
               "SyntheticComplaints": 2, "RealModelInvocations": len(checked),
               "PersistedRealModelInvocations": len(checked), "SyntheticResults": checked,
               "SyntheticDatabase": syntheticState, "PersistentDatabaseReadOnly": True,
               "PersistentAggregateStateUnchanged": True, "ResearchDataAccessed": False,
               "IndependentTestAccessed": False, "TrainingPerformed": False,
               "StaffConfirmationRequired": True, "NoAutomaticConfirmation": True,
               "Limitations": "Service-level tests using stub and actual AI on invented complaints. HTTP submission, staff actions, deployment and operational accuracy not tested."}
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(summary, indent=4, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=4, allow_nan=False))


if __name__ == "__main__":
    main()
