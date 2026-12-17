"""Durable local complaint submission and AI recommendation workflow.

The service is not an HTTP endpoint. Its caller must authenticate requests
and enforce ownership; student submission additionally checks the active
student role inside the database transaction. Model inference runs outside
SQLite write transactions. All persisted recommendations require staff
confirmation and never set confirmed decisions.
"""
from dataclasses import dataclass
import math
from pathlib import Path
import secrets
import time

from application import Database as db
from application import InferenceService as ai
from application import ModelRegistry as reg


# Approved versions from the committed, successful local preparation and
# synthetic inference reports. A missing/changed file does not erase its
# previously verified identity: it yields an Unavailable run against this
# expected version. Never register a fabricated artifact fingerprint.
VERSION_EVIDENCE_COMMIT = "9e7c42e3d9ee0acb064ab1465f099a1a1d624b73"
EXPECTED_FINGERPRINTS = {
    "Category": "040cc7e2259a417a674692a078f8a13df24a4d3723c2d3d3c53055364127888b",
    "Severity": "db70562b58f176d87f0035047b5bec5bf0a8d1b201a860d801b964dae86befc3",
    "Routing": "3441b335fab98ada63119f427237a50a3b3313a5eefc7d76356a2f9ba5c2d235",
}


class SubmissionDenied(PermissionError):
    """Only an active student can create a complaint."""


class ComplaintNotFound(LookupError):
    """The internal complaint identifier does not exist."""


@dataclass(frozen=True)
class SubmissionReceipt:
    complaintId: int
    reference: str
    status: str


class ApprovedRegistry:
    """Bind the already-verified local artifacts to their approved versions.

    Lazily inspect the private manifest. If it is absent, malformed or has a
    different fingerprint, InferenceService will return Unavailable rather
    than load an unapproved candidate. InferenceService caches loaded models.
    """
    def __init__(self, root=reg.ROOT):
        self.root = root
        self.registry = None

    def verify(self, task):
        if self.registry is None:
            self.registry = reg.Registry(self.root)
        entry = self.registry.entry(task)
        if (entry["artifactFingerprint"] != EXPECTED_FINGERPRINTS[task]
                or entry["configuration"] != reg.SPECS[task].configuration()):
            raise reg.ModelUnavailable("Prepared model version has not been approved")
        return self.registry.verify(task)


def positiveIdentifier(value):
    if type(value) is not int or value < 1:
        raise ValueError("A positive integer identifier is required")
    return value


def receipt(row):
    return SubmissionReceipt(int(row["complaintId"]), row["reference"], row["status"])


def findComplaint(connection, complaintId):
    row = connection.execute(
        "SELECT complaintId,reference,description,status FROM Complaints WHERE complaintId=?",
        (complaintId,)).fetchone()
    if row is None:
        raise ComplaintNotFound("Complaint not found")
    return row


def addEvent(connection, complaintId, eventType, reason, previous=None, new=None,
             actorId=None, details=None):
    connection.execute(
        """INSERT INTO ComplaintEvents(complaintId,actorId,eventType,previousState,newState,reason,detailsJson)
           VALUES (?,?,?,?,?,?,?)""",
        (complaintId, actorId, eventType, previous, new, reason, reg.canonical(details or {})))


def validNumber(value, minimum, maximum=None):
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value) and value >= minimum
            and (maximum is None or value <= maximum))


def validateResult(task, result):
    """Defensively validate the complete adapter contract before persistence."""
    spec = reg.SPECS[task]
    if not isinstance(result, ai.InferenceResult) or result.task != task:
        raise ValueError("Inference task mismatch")
    if result.threshold != spec.threshold or result.staffConfirmationRequired is not True:
        raise ValueError("Unapproved inference policy")
    if type(result.reviewFlag) is not bool or not validNumber(result.latencyMs, 0):
        raise ValueError("Invalid inference status metadata")
    if not isinstance(result.suggestions, tuple):
        raise ValueError("Invalid suggestion collection")
    if result.outcome in ("Failed", "Unavailable"):
        if (result.suggestions or result.maximumScore is not None
                or result.truncated is not None or not result.reviewFlag):
            raise ValueError("Unsuccessful inference cannot contain suggestions")
        return result
    if result.outcome != "Success":
        raise ValueError("Invalid inference outcome")
    if (spec.maximumTokens is None and result.truncated is not None
            or spec.maximumTokens is not None and type(result.truncated) is not bool):
        raise ValueError("Invalid truncation indicator")
    if len(result.suggestions) != spec.ranks or not validNumber(result.maximumScore, 0, 1):
        raise ValueError("Invalid recommendation count or maximum score")
    labels = set()
    previous = 1.0
    for rank, item in enumerate(result.suggestions, start=1):
        if (not isinstance(item, ai.Suggestion) or type(item.rank) is not int or item.rank != rank
                or item.label not in spec.labels or item.label in labels
                or not validNumber(item.score, 0, 1) or item.score > previous):
            raise ValueError("Invalid ranked suggestion")
        labels.add(item.label)
        previous = item.score
    if (result.maximumScore != result.suggestions[0].score
            or sum(item.score for item in result.suggestions) > 1.0 + 1e-6
            or result.reviewFlag != (spec.threshold is not None and result.maximumScore < spec.threshold)):
        raise ValueError("Inconsistent maximum score or review flag")
    return result


def expectedModelVersion(connection, task):
    spec = reg.SPECS[task]
    config = spec.configuration()
    config.update(versionEvidenceCommit=VERSION_EVIDENCE_COMMIT,
                  fingerprintScope="VerifiedLocalArtifactInventory")
    identity = (task, spec.name, EXPECTED_FINGERPRINTS[task], reg.canonical(config))
    connection.execute(
        """INSERT INTO ModelVersions(task,name,artifactFingerprint,configurationJson)
           VALUES (?,?,?,?)
           ON CONFLICT(task,name,artifactFingerprint,configurationJson) DO NOTHING""", identity)
    row = connection.execute(
        """SELECT modelVersionId FROM ModelVersions
           WHERE task=? AND name=? AND artifactFingerprint=? AND configurationJson=?""", identity).fetchone()
    if row is None:
        raise RuntimeError("Failed to resolve model version")
    return row["modelVersionId"]


def persistResult(connection, complaintId, task, result):
    result = validateResult(task, result)
    modelVersionId = expectedModelVersion(connection, task)
    runId = connection.execute(
        """INSERT INTO InferenceRuns(complaintId,modelVersionId,outcome,threshold,maximumScore,
           reviewFlag,truncated,latencyMs) VALUES (?,?,?,?,?,?,?,?)""",
        (complaintId, modelVersionId, result.outcome, result.threshold, result.maximumScore,
         int(result.reviewFlag), None if result.truncated is None else int(result.truncated),
         float(result.latencyMs))).lastrowid
    for item in result.suggestions:
        connection.execute(
            "INSERT INTO Suggestions(inferenceRunId,rank,label,score) VALUES (?,?,?,?)",
            (runId, item.rank, item.label, item.score))
    addEvent(connection, complaintId, "InferenceRecorded",
             "AI task outcome recorded for staff review.", previous="Submitted", new="Submitted",
             details={"task": task, "inferenceRunId": runId, "outcome": result.outcome,
                      "reviewFlag": result.reviewFlag, "staffConfirmationRequired": True})


class ComplaintWorkflow:
    """Two-phase submission and inference orchestration for an existing database.

    createSubmission commits the receipt first. processSubmitted is an internal
    worker operation that takes only a server-derived complaint identifier.
    If the process or a persistence transaction fails, the Submitted record
    remains recoverable. Repeating processing cannot duplicate persisted runs
    because status is checked again inside the final write transaction.
    """
    def __init__(self, databasePath=db.DATABASE, inferenceService=None):
        self.path = Path(databasePath).resolve()
        if not self.path.is_file():
            raise FileNotFoundError("Initialise the complaint database first")
        with db.closingConnection(self.path, readOnly=True) as connection:
            db.verifySchema(connection)
        self.inference = (ai.InferenceService(modelRegistry=ApprovedRegistry())
                          if inferenceService is None else inferenceService)

    def createSubmission(self, studentId, description):
        positiveIdentifier(studentId)
        description = ai.validateDescription(description)
        with db.closingConnection(self.path) as connection:
            db.verifySchema(connection)
            with db.transaction(connection):
                owner = connection.execute("SELECT role,active FROM Users WHERE userId=?", (studentId,)).fetchone()
                if owner is None or owner["role"] != "student" or not owner["active"]:
                    raise SubmissionDenied("An active student account is required")
                # A random, non-sequential 128-bit reference. Retry only the
                # specific reference conflict; all other integrity errors abort.
                for _ in range(5):
                    reference = "SC-" + secrets.token_hex(16).upper()
                    cursor = connection.execute(
                        """INSERT INTO Complaints(reference,studentId,description)
                           VALUES (?,?,?) ON CONFLICT(reference) DO NOTHING""",
                        (reference, studentId, description))
                    if cursor.rowcount == 1:
                        complaintId = cursor.lastrowid
                        break
                else:
                    raise RuntimeError("Could not allocate a unique complaint reference")
                addEvent(connection, complaintId, "Submitted", "Complaint submitted by student.",
                         new="Submitted", actorId=studentId)
                return SubmissionReceipt(complaintId, reference, "Submitted")

    def _safeRun(self, task, description):
        start = time.perf_counter()
        try:
            result = self.inference.run(task, description)
            return validateResult(task, result)
        except Exception:
            # Do not expose exception messages or persist fabricated model
            # scores. Other model tasks still run.
            return ai.failure(task, "Failed", (time.perf_counter() - start) * 1000)

    def processSubmitted(self, complaintId):
        positiveIdentifier(complaintId)
        with db.closingConnection(self.path, readOnly=True) as connection:
            db.verifySchema(connection)
            original = findComplaint(connection, complaintId)
        if original["status"] != "Submitted":
            return receipt(original)
        # No SQLite connection or write transaction remains open during AI.
        outcomes = {task: self._safeRun(task, original["description"]) for task in reg.TASKS}
        with db.closingConnection(self.path) as connection:
            db.verifySchema(connection)
            with db.transaction(connection):
                current = findComplaint(connection, complaintId)
                if current["status"] != "Submitted":
                    # Another worker already processed this submission.
                    return receipt(current)
                for task in reg.TASKS:
                    persistResult(connection, complaintId, task, outcomes[task])
                changed = connection.execute(
                    """UPDATE Complaints SET status='Pending Review',
                       updatedAt=strftime('%Y-%m-%dT%H:%M:%fZ','now')
                       WHERE complaintId=? AND status='Submitted'""", (complaintId,)).rowcount
                if changed != 1:
                    raise RuntimeError("Complaint state transition failed")
                addEvent(connection, complaintId, "StatusChanged",
                         "Queued for authorised staff assessment; no decisions confirmed.",
                         previous="Submitted", new="Pending Review",
                         details={"staffConfirmationRequired": True,
                                  "successfulTasks": sum(r.outcome == "Success" for r in outcomes.values()),
                                  "flaggedTasks": sum(r.reviewFlag for r in outcomes.values())})
                return SubmissionReceipt(complaintId, current["reference"], "Pending Review")
