"""Read-only staff workspace queries against the existing SQLite schema.

Only active staff/admin accounts may inspect the prototype-wide queue.
Model suggestions, score flags and confirmed decisions remain distinct.
Read operations do not run inference or change any database records.
"""
from pathlib import Path

from application import Database as db
from application import ModelRegistry as reg

STATUSES = ("Submitted", "Pending Review", "Assigned", "In Progress", "Resolved", "Closed")
ATTENTION = ("All", "Flagged", "Failed", "Incomplete", "Truncated")
PAGE_SIZE = 20


class StaffAccessDenied(PermissionError):
    """An active staff or admin identity is required."""


# The most recent immutable run per complaint and task constitutes the
# current recommendation view; older runs remain in the audit trail.
LATEST = """
WITH RankedRuns AS (
    SELECT r.*, m.task, m.name AS modelName, m.artifactFingerprint,
           ROW_NUMBER() OVER (
               PARTITION BY r.complaintId, m.task ORDER BY r.inferenceRunId DESC
           ) AS rowNumber
    FROM InferenceRuns r JOIN ModelVersions m ON m.modelVersionId=r.modelVersionId
), LatestRuns AS (
    SELECT * FROM RankedRuns WHERE rowNumber=1
)
"""
OVERVIEW = LATEST + """,
RunOverview AS (
    SELECT r.complaintId, COUNT(*) AS recordedTasks,
           SUM(r.reviewFlag) AS flaggedTasks,
           SUM(CASE WHEN r.outcome <> 'Success' THEN 1 ELSE 0 END) AS failedTasks,
           SUM(CASE WHEN r.truncated=1 THEN 1 ELSE 0 END) AS truncatedTasks,
           MAX(CASE WHEN r.task='Category' AND r.outcome='Success' THEN s.label END) AS aiCategory,
           MAX(CASE WHEN r.task='Severity' AND r.outcome='Success' THEN s.label END) AS aiSeverity,
           MAX(CASE WHEN r.task='Routing' AND r.outcome='Success' THEN s.label END) AS aiDepartment
    FROM LatestRuns r LEFT JOIN Suggestions s ON s.inferenceRunId=r.inferenceRunId AND s.rank=1
    GROUP BY r.complaintId
), Overview AS (
    SELECT c.complaintId,c.reference,c.status,c.createdAt,
           cat.name AS confirmedCategory,c.confirmedSeverity,
           dep.name AS confirmedDepartment,
           COALESCE(r.recordedTasks,0) AS recordedTasks,
           COALESCE(r.flaggedTasks,0) AS flaggedTasks,
           COALESCE(r.failedTasks,0) AS failedTasks,
           COALESCE(r.truncatedTasks,0) AS truncatedTasks,
           r.aiCategory,r.aiSeverity,r.aiDepartment
    FROM Complaints c
    LEFT JOIN Categories cat ON cat.categoryId=c.confirmedCategoryId
    LEFT JOIN Departments dep ON dep.departmentId=c.confirmedDepartmentId
    LEFT JOIN RunOverview r ON r.complaintId=c.complaintId
)
"""


def requireStaff(connection, actorId):
    if type(actorId) is not int or actorId < 1:
        raise StaffAccessDenied("Active staff identity required")
    actor = connection.execute("SELECT role,active FROM Users WHERE userId=?", (actorId,)).fetchone()
    if actor is None or actor["role"] not in ("staff", "admin") or not actor["active"]:
        raise StaffAccessDenied("Active staff identity required")


def validateFilters(status, attention, search, page):
    if (status not in ("All", *STATUSES) or attention not in ATTENTION
            or not isinstance(search, str) or len(search) > 64
            or any(ord(character) < 32 for character in search)
            or type(page) is not int or not 1 <= page <= 100000):
        raise ValueError("Invalid dashboard filters")
    return search.strip()


def readDashboard(databasePath, actorId, status="All", attention="All", search="", page=1):
    search = validateFilters(status, attention, search, page)
    with db.closingConnection(Path(databasePath), readOnly=True) as connection:
        db.verifySchema(connection)
        connection.execute("BEGIN")  # Read snapshot, not a write transaction.
        requireStaff(connection, actorId)
        summary = dict(connection.execute(OVERVIEW + """
            SELECT COUNT(*) AS totalComplaints,
                COALESCE(SUM(CASE WHEN status IN ('Submitted','Pending Review') THEN 1 ELSE 0 END),0) AS awaitingReview,
                COALESCE(SUM(CASE WHEN recordedTasks < 3 THEN 1 ELSE 0 END),0) AS incompleteComplaints,
                COALESCE(SUM(CASE WHEN flaggedTasks > 0 THEN 1 ELSE 0 END),0) AS flaggedComplaints,
                COALESCE(SUM(CASE WHEN failedTasks > 0 THEN 1 ELSE 0 END),0) AS failedComplaints
            FROM Overview""").fetchone())
        summary["overrideEvents"] = connection.execute(
            "SELECT COUNT(*) FROM ComplaintEvents WHERE eventType='DecisionOverridden'").fetchone()[0]
        totals = {row["status"]: row["total"] for row in connection.execute(
            "SELECT status,COUNT(*) AS total FROM Complaints GROUP BY status")}
        statusCounts = [{"status": name, "total": totals.get(name, 0)} for name in STATUSES]

        conditions, values = [], []
        if status != "All":
            conditions.append("status=?")
            values.append(status)
        filters = {"Flagged": "flaggedTasks>0", "Failed": "failedTasks>0",
                   "Incomplete": "recordedTasks<3", "Truncated": "truncatedTasks>0"}
        if attention != "All":
            conditions.append(filters[attention])
        if search:
            conditions.append("instr(upper(reference),upper(?))>0")
            values.append(search)
        where = " WHERE " + " AND ".join(conditions) if conditions else ""
        matching = connection.execute(OVERVIEW + "SELECT COUNT(*) FROM Overview" + where, values).fetchone()[0]
        pages = max(1, (matching + PAGE_SIZE - 1) // PAGE_SIZE)
        page = min(page, pages)
        queue = [dict(row) for row in connection.execute(OVERVIEW + "SELECT * FROM Overview" + where + """
            ORDER BY CASE status WHEN 'Submitted' THEN 0 WHEN 'Pending Review' THEN 1
                WHEN 'Assigned' THEN 2 WHEN 'In Progress' THEN 3 WHEN 'Resolved' THEN 4 ELSE 5 END,
                createdAt, complaintId
            LIMIT ? OFFSET ?""", (*values, PAGE_SIZE, (page - 1) * PAGE_SIZE))]

        severities = {row["confirmedSeverity"]: row["total"] for row in connection.execute("""
            SELECT confirmedSeverity,COUNT(*) AS total FROM Complaints
            WHERE confirmedSeverity IS NOT NULL GROUP BY confirmedSeverity""")}
        severityCounts = [{"label": name, "total": severities.get(name, 0)} for name in reg.SEVERITIES]
        categoryCounts = [dict(row) for row in connection.execute("""
            SELECT cat.name AS label,COUNT(c.complaintId) AS total
            FROM Categories cat LEFT JOIN Complaints c ON c.confirmedCategoryId=cat.categoryId
            GROUP BY cat.categoryId,cat.name ORDER BY cat.name""")]
        departmentCounts = [dict(row) for row in connection.execute("""
            SELECT dep.name AS label,COUNT(c.complaintId) AS total
            FROM Departments dep LEFT JOIN Complaints c ON c.confirmedDepartmentId=dep.departmentId
            GROUP BY dep.departmentId,dep.name ORDER BY total DESC,dep.name""")]
        connection.commit()
    return dict(summary=summary,statusCounts=statusCounts,queue=queue,matching=matching,
                page=page,pages=pages,pageSize=PAGE_SIZE,status=status,attention=attention,search=search,
                statuses=STATUSES,attentionOptions=ATTENTION,severityCounts=severityCounts,
                categoryCounts=categoryCounts,departmentCounts=departmentCounts)


def readComplaint(databasePath, actorId, reference):
    with db.closingConnection(Path(databasePath), readOnly=True) as connection:
        db.verifySchema(connection)
        connection.execute("BEGIN")
        requireStaff(connection, actorId)
        if not isinstance(reference, str) or not 1 <= len(reference) <= 64:
            return None
        row = connection.execute("""
            SELECT c.complaintId,c.reference,c.description,c.status,c.createdAt,c.updatedAt,
                   u.loginName AS studentName,cat.name AS confirmedCategory,
                   c.confirmedSeverity,dep.name AS confirmedDepartment,staff.loginName AS assignedStaff
            FROM Complaints c JOIN Users u ON u.userId=c.studentId
            LEFT JOIN Categories cat ON cat.categoryId=c.confirmedCategoryId
            LEFT JOIN Departments dep ON dep.departmentId=c.confirmedDepartmentId
            LEFT JOIN Users staff ON staff.userId=c.assignedStaffId WHERE c.reference=?""", (reference,)).fetchone()
        if row is None:
            return None
        complaint = dict(row)
        complaintId = complaint["complaintId"]
        runs = {row["task"]: dict(row) for row in connection.execute(LATEST + """
            SELECT inferenceRunId,task,modelName,artifactFingerprint,outcome,threshold,
                maximumScore,reviewFlag,truncated,latencyMs,createdAt
            FROM LatestRuns WHERE complaintId=?""", (complaintId,))}
        recommendations = []
        for task in reg.TASKS:
            entry = runs.get(task)
            if entry is None:
                recommendations.append({"task": task, "outcome": "Not recorded", "suggestions": []})
                continue
            entry["suggestions"] = [dict(s) for s in connection.execute("""
                SELECT rank,label,score FROM Suggestions
                WHERE inferenceRunId=? ORDER BY rank""", (entry["inferenceRunId"],))]
            recommendations.append(entry)
        events = [dict(row) for row in connection.execute("""
            SELECT e.eventType,e.previousState,e.newState,e.reason,e.createdAt,u.loginName AS actorName
            FROM ComplaintEvents e LEFT JOIN Users u ON u.userId=e.actorId
            WHERE e.complaintId=? ORDER BY e.eventId DESC""", (complaintId,))]
        updates = [dict(row) for row in connection.execute("""
            SELECT n.visibility,n.message,n.createdAt,u.loginName AS authorName
            FROM ComplaintUpdates n JOIN Users u ON u.userId=n.authorId
            WHERE n.complaintId=? ORDER BY n.updateId DESC""", (complaintId,))]
        connection.commit()
    return {"complaint": complaint, "recommendations": recommendations, "events": events, "updates": updates}
