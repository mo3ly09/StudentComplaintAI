"""Transactional staff progress, notes and reopening for the synthetic portal.

Only the assigned active staff member or an active administrator can manage
a reviewed complaint. All writes are associated with the authenticated actor.
No AI inference, model records or original submissions are changed.
"""
import hmac
from pathlib import Path
import re

from application import ComplaintWorkflow as wf, Database as db, StaffReadService as read
from application.StaffDecisionService import ComplaintNotFound, ReviewConflict, validateReason


def validateMessage(message):
    if not isinstance(message, str) or len(message) > 4000:
        raise ValueError("Enter a message of 1 to 4,000 characters")
    message = message.strip()
    if not message or any((ord(c) < 32 and c not in "\t\r\n") or ord(c) == 127 for c in message):
        raise ValueError("Enter a valid message of 1 to 4,000 characters")
    return message


def verifiedComplaint(connection, actorId, reference, revision):
    role = read.requireStaff(connection, actorId)
    if not isinstance(reference, str) or not 1 <= len(reference) <= 64:
        raise ComplaintNotFound("Complaint not found")
    complaint = connection.execute("SELECT * FROM Complaints WHERE reference=?", (reference,)).fetchone()
    if complaint is None:
        raise ComplaintNotFound("Complaint not found")
    if complaint["status"] not in read.TRANSITIONS:
        raise ReviewConflict("Complaint is not in the assigned lifecycle")
    if not read.canManage(role, actorId, complaint):
        raise read.StaffAccessDenied("Only assigned staff or administrators may manage this complaint")
    if not isinstance(revision, str) or re.fullmatch(r"[0-9a-f]{64}", revision) is None:
        raise ValueError("Invalid lifecycle revision")
    if not hmac.compare_digest(revision, read.lifecycleRevision(connection, complaint)):
        raise ReviewConflict("Complaint changed; reload before submitting")
    return complaint


def appendUpdate(connection, complaintId, actorId, state, visibility, message):
    updateId = connection.execute("""INSERT INTO ComplaintUpdates(complaintId,authorId,visibility,message)
                 VALUES (?,?,?,?)""", (complaintId, actorId, visibility, message)).lastrowid
    wf.addEvent(connection, complaintId, "UpdateAdded",
                "Student-visible update added." if visibility == "Student" else "Internal staff note added.",
                previous=state, new=state, actorId=actorId, details={"updateId":updateId,"visibility":visibility})
    return updateId


def existingPath(databasePath):
    path = Path(databasePath).resolve()
    if not path.is_file():
        raise FileNotFoundError("Application database unavailable")
    return path


def addUpdate(databasePath, actorId, reference, revision, visibility, message):
    """Append one explicitly classified update and an audit event atomically."""
    if visibility not in ("Student", "Staff"):
        raise ValueError("Select a valid update visibility")
    message = validateMessage(message)
    with db.closingConnection(existingPath(databasePath)) as connection:
        db.verifySchema(connection)
        with db.transaction(connection):
            complaint = verifiedComplaint(connection, actorId, reference, revision)
            status = complaint["status"]
            if status not in read.UPDATE_STATES:
                raise ReviewConflict("Updates are not accepted in this state")
            complaintId = complaint["complaintId"]
            appendUpdate(connection, complaintId, actorId, status, visibility, message)
            connection.execute("UPDATE Complaints SET updatedAt=strftime('%Y-%m-%dT%H:%M:%fZ','now') WHERE complaintId=?", (complaintId,))
            return wf.SubmissionReceipt(complaintId, reference, status)


def advance(databasePath, actorId, reference, revision, nextStatus, reason, studentMessage):
    """Perform a permitted transition, internal explanation and public update."""
    if nextStatus not in ("In Progress", "Resolved", "Closed", "Pending Review"):
        raise ValueError("Invalid next status")
    reason = validateReason(reason)
    studentMessage = validateMessage(studentMessage)
    with db.closingConnection(existingPath(databasePath)) as connection:
        db.verifySchema(connection)
        with db.transaction(connection):
            complaint = verifiedComplaint(connection, actorId, reference, revision)
            current = complaint["status"]
            if nextStatus not in read.TRANSITIONS[current]:
                raise ReviewConflict("Invalid status transition")
            complaintId = complaint["complaintId"]
            details = {}
            if nextStatus == "Pending Review":
                # Reopening requires a fresh human assessment. Preserve the old
                # assessment and assignee in the immutable event, clear current
                # fields, keep all previous updates and model records.
                category = connection.execute("SELECT name FROM Categories WHERE categoryId=?", (complaint["confirmedCategoryId"],)).fetchone()
                department = connection.execute("SELECT name FROM Departments WHERE departmentId=?", (complaint["confirmedDepartmentId"],)).fetchone()
                assignee = connection.execute("SELECT loginName FROM Users WHERE userId=?", (complaint["assignedStaffId"],)).fetchone()
                details["priorAssessment"] = {"categoryId":complaint["confirmedCategoryId"],"category":category["name"],
                    "severity":complaint["confirmedSeverity"], "departmentId":complaint["confirmedDepartmentId"],
                    "department":department["name"],"assignedStaffId":complaint["assignedStaffId"],"assignedStaff":assignee["loginName"]}
                changed = connection.execute("""UPDATE Complaints SET status=?,confirmedCategoryId=NULL,
                    confirmedSeverity=NULL,confirmedDepartmentId=NULL,assignedStaffId=NULL,
                    updatedAt=strftime('%Y-%m-%dT%H:%M:%fZ','now') WHERE complaintId=? AND status=?""",
                    (nextStatus,complaintId,current)).rowcount
            else:
                changed = connection.execute("""UPDATE Complaints SET status=?,updatedAt=strftime('%Y-%m-%dT%H:%M:%fZ','now')
                    WHERE complaintId=? AND status=?""", (nextStatus,complaintId,current)).rowcount
            if changed != 1:
                raise ReviewConflict("Complaint changed")
            wf.addEvent(connection, complaintId, "Reopened" if nextStatus == "Pending Review" else "StatusChanged",
                        reason, previous=current, new=nextStatus, actorId=actorId, details=details)
            appendUpdate(connection, complaintId, actorId, nextStatus, "Student", studentMessage)
            return wf.SubmissionReceipt(complaintId, reference, nextStatus)
