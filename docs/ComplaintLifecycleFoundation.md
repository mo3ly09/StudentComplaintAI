# Complaint lifecycle foundation

## Scope

This milestone extends the existing verified student portal, staff dashboard and staff decision/assignment system. The database schema and approved inference artifacts are unchanged. It keeps the graphite and antique gold visual identity.

### Workflow and access

| Current state | Allowed next state |
| --- | --- |
| Assigned | In Progress |
| In Progress | Resolved |
| Resolved | Closed or Pending Review (reopen) |
| Closed | Pending Review (reopen) |

Only the assigned active staff account or an active administrator may progress, resolve, close or reopen an assigned complaint. Other active staff may still read the prototype-wide queue. A status transition requires a deliberate selection, an internal reason (5–1,000 characters) and a student-visible message (1–4,000 characters). All text is validated server-side and rendered escaped.

Reopening is available from Resolved or Closed, but not from other states. It clears the *current* confirmed assessment and assignee, returns the complaint to Pending Review, retains the previous assessment and assignee in the immutable Reopened audit event, and leaves the existing model records, complaint description, messages and older events intact. The pending complaint can then be assessed and assigned again by the existing staff decision workflow. No inference is triggered automatically.

### Updates and notes

An authorised handler may append messages in Assigned, In Progress and Resolved:

- Student-visible update: appears in the student owner's updates list.
- Internal staff note: visible only in the staff workspace.

Visibility must be selected explicitly. Closed complaints cannot receive standalone notes or updates until reopened and reassigned. No message editing or deletion endpoint exists. The application stores a linked UpdateAdded audit event with the update ID and visibility, without copying internal text into student-facing data.

### Persistence and replay protection

The new POST-only routes are:

- `/staff/complaints/<reference>/transition`
- `/staff/complaints/<reference>/update`

Each validates session CSRF, exact and nonduplicated fields, server-side actor permissions, allowable state, content length and a revision of the current complaint. The revision includes monotonic audit/update identifiers, avoiding stale requests even if a complaint returns to a previous state. The review revision used for assignment also incorporates these identifiers. This does not replace authentication or CSRF.

An immediate SQLite transaction makes state changes, messages and corresponding audit rows atomic. Failures roll back every write. Concurrent competing actions and replayed forms return conflict rather than creating duplicate updates. The student detail page reads the current assessment and public updates in a consistent read transaction. Original inference rows and suggestions are never changed.

## Run verification

After completing and committing the Staff Decision Foundation, stop Flask and extract this ZIP into the existing StudentComplaintAI repository root; replace the supplied files. From the activated virtual environment:

```powershell
python -m application.VerifyComplaintLifecycle
git status --short
```

The suite runs all 85 previous authentication, student, dashboard and decision checks plus the lifecycle tests. It exercises transitions, public/private visibility, read-only unassigned staff, administrator handling, revision conflicts, reassigning after reopening, atomic rollback, malformed requests, Unicode, CSRF and ownership. It uses isolated synthetic fixtures and stub inference. The persistent database is inspected read-only before and after; only aggregate integrity/count information is read. The report `results/complaintLifecycle/ComplaintLifecycleVerification.json` is created only after every test passes and the aggregate persistent state is unchanged. No model or application database file is included in this package, and no actual test results from the target machine are fabricated. Use `--unit-only` for testing without persistent database inspection or report generation.

## Manual demonstration

With the existing synthetic projector complaint in Assigned, start the local Flask app and sign in as demoStaff. Open its review page. Under Manage complaint status choose Start handling, enter an internal reason and a separate student-visible progress update, and save. Confirm In Progress and both audit events. Add a student-visible note and then an internal note; verify the other synthetic student's account cannot see the complaint and that the original student sees only student-facing messages. Resolve the complaint with a synthetic outcome message, then close it. Reopen it only if testing the fresh-review path; this deliberately clears the live assessment and requires reassignment. Preserve screenshots as evidence.

The previous decision and inference records remain accessible to authorised staff. Use factual invented demonstration messages rather than claiming that a real institutional incident was addressed.

## Limitations

This remains a single-machine synthetic research prototype. It uses global staff queue read access and assigned-staff/admin lifecycle write access, not real departmental membership or institutional authorisation. Browser rendering and production deployment are not tested by the automated suite. Administrative account management, reassignment outside a fresh reopened review, and recovery of unprocessed Submitted complaints are not in this milestone. Tests use stub fixtures and do not establish operational model accuracy, research conclusions or production suitability.

## Baseline sources

- StudentComplaintAI repository: https://github.com/AAlyZeroDay404/StudentComplaintAI
- Version 1 schema: https://github.com/AAlyZeroDay404/StudentComplaintAI/blob/80a75f7/application/Schema.sql
- Previously verified Staff Dashboard and Staff Decision Foundation packages and their test reports.
