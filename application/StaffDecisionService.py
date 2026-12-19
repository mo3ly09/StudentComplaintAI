"""Authorised, atomic human assessment and assignment of pending complaints.

AI recommendations stay immutable. A review records the decision for every
task, the evidence run, reason, actor and assignment in the same transaction.
"""
import hmac
from pathlib import Path
import re

from application import ComplaintWorkflow as wf, Database as db
from application import ModelRegistry as reg, StaffReadService as read, DetailedCategory as detail


class ReviewConflict(RuntimeError):
    """The request no longer matches the pending complaint review."""


class ComplaintNotFound(LookupError):
    """No complaint matches the reference."""


def identifier(value):
    if type(value) is not int or not 1 <= value <= 2**63-1:
        raise ValueError("Invalid identifier")
    return value


def validateReason(reason):
    if not isinstance(reason, str) or len(reason) > 1000:
        raise ValueError("Enter a review reason of 5 to 1,000 characters")
    reason = reason.strip()
    if len(reason) < 5 or any(ord(c) < 32 and c not in "\t\r\n" or ord(c) == 127 for c in reason):
        raise ValueError("Enter a valid review reason of 5 to 1,000 characters")
    return reason


def assign(databasePath, actorId, reference, revision, categoryId, severity,
           departmentId, assigneeId, reason, acknowledged, detailedCategory=None):
    """Review and assign a complaint once; reject stale/invalid requests.

    The database's active reference lists and authenticated staff identity
    determine valid decisions. Nothing from the browser is trusted as AI
    evidence, the actor identity, an outcome or the next status.
    """
    for value in (categoryId, departmentId, assigneeId):
        identifier(value)
    if severity not in reg.SEVERITIES or acknowledged is not True:
        raise ValueError("Select a severity and explicitly acknowledge the review")
    if not isinstance(revision, str) or re.fullmatch(r"[0-9a-f]{64}", revision) is None:
        raise ValueError("Invalid review revision")
    reason = validateReason(reason)
    detailedCategory = detail.validate(detailedCategory)
    path = Path(databasePath).resolve()
    if not path.is_file():
        raise FileNotFoundError("Application database unavailable")
    with db.closingConnection(path) as connection:
        db.verifySchema(connection)
        with db.transaction(connection):
            read.requireStaff(connection, actorId)
            if not isinstance(reference, str) or not 1 <= len(reference) <= 64:
                raise ComplaintNotFound("Complaint not found")
            complaint = connection.execute("SELECT * FROM Complaints WHERE reference=?", (reference,)).fetchone()
            if complaint is None:
                raise ComplaintNotFound("Complaint not found")
            if complaint["status"] != "Pending Review":
                raise ReviewConflict("Only pending complaints can be reviewed and assigned")
            complaintId = complaint["complaintId"]
            runs = {row["task"]: dict(row) for row in connection.execute(read.LATEST + """
                SELECT task,inferenceRunId,outcome,reviewFlag,truncated FROM LatestRuns
                WHERE complaintId=?""", (complaintId,))}
            if not hmac.compare_digest(revision, read.reviewRevision(connection, complaint, runs)):
                raise ReviewConflict("Review changed; reload before submitting")

            category = connection.execute("SELECT name FROM Categories WHERE categoryId=? AND active=1", (categoryId,)).fetchone()
            department = connection.execute("SELECT name FROM Departments WHERE departmentId=? AND active=1", (departmentId,)).fetchone()
            assignee = connection.execute("SELECT loginName FROM Users WHERE userId=? AND role IN ('staff','admin') AND active=1", (assigneeId,)).fetchone()
            if category is None or department is None or assignee is None:
                raise ValueError("Select active category, department and staff options")

            selected = {"Category": category["name"], "Severity": severity, "Routing": department["name"]}
            decisions = []
            for task in reg.TASKS:
                run = runs.get(task)
                suggestions = []
                if run is not None and run["outcome"] == "Success":
                    suggestions = [dict(row) for row in connection.execute("""
                        SELECT rank,label FROM Suggestions WHERE inferenceRunId=? ORDER BY rank
                        """, (run["inferenceRunId"],))]
                top = suggestions[0]["label"] if suggestions and suggestions[0]["rank"] == 1 else None
                selectedRank = next((s["rank"] for s in suggestions if s["label"] == selected[task]), None)
                if top is None:
                    mode = "ManualNoSuggestion"
                elif selected[task] == top:
                    mode = "AcceptedTop"
                elif selectedRank is not None:
                    mode = "AlternativeRank"
                else:
                    mode = "ManualOverride"
                decisions.append({"task":task, "finalLabel":selected[task], "topSuggestedLabel":top,
                                  "selectedRank":selectedRank, "decisionMode":mode,
                                  "inferenceRunId":run["inferenceRunId"] if run else None,
                                  "outcome":run["outcome"] if run else "Not recorded",
                                  "reviewFlag":bool(run["reviewFlag"]) if run else None,
                                  "truncated":run["truncated"] if run else None})
            override = any(d["decisionMode"] in ("AlternativeRank","ManualOverride") for d in decisions)
            changed = connection.execute("""UPDATE Complaints
                SET confirmedCategoryId=?,confirmedSeverity=?,confirmedDepartmentId=?,assignedStaffId=?,
                    status='Assigned',updatedAt=strftime('%Y-%m-%dT%H:%M:%fZ','now')
                WHERE complaintId=? AND status='Pending Review'""",
                (categoryId,severity,departmentId,assigneeId,complaintId)).rowcount
            if changed != 1:
                raise ReviewConflict("Complaint no longer pending")
            wf.addEvent(connection, complaintId, "DecisionOverridden" if override else "DecisionConfirmed",
                        reason, previous="Pending Review", new="Assigned", actorId=actorId,
                        details={"decisions":decisions,"assignedStaffId":assigneeId,
                                 "assignedStaffName":assignee["loginName"],"acknowledged":True,
                                 "reviewRevision":revision, "detailedCategory":detail.eventData(detailedCategory)})
            wf.addEvent(connection, complaintId, "StatusChanged", "Staff review completed and complaint assigned.",
                        previous="Pending Review", new="Assigned", actorId=actorId)
            return wf.SubmissionReceipt(complaintId, reference, "Assigned")
