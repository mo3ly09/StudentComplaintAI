# Student portal — Step 33

StudentComplaintAI | 6500CSQR | Local research prototype

## Scope

This milestone connects authenticated student HTTP submission to the verified complaint workflow, adds the submission form, enhances the student complaint history and receipt/detail page, and retains the existing graphite and antique-gold style. It does not change the database schema, models, frozen evidence, login credentials, staff decision workflow, or authorised deployment scope.

## Student-facing functionality

| Route | Method | Access and purpose |
|---|---|---|
| /student | GET | Active authenticated student; own complaints only |
| /student/complaints/new | GET | Active authenticated student; synthetic demonstration form |
| /student/complaints/new | POST | Active authenticated student, valid CSRF token and validated description; durable complaint creation and AI processing |
| /student/complaints/<reference> | GET | Active authenticated student; own complaint, current status, reference, original description and student-visible updates only |

The submission form warns that the local research prototype accepts fictional examples only, not real personal/confidential information. It accepts one non-blank description of 1–4,000 characters, and rejects duplicate/unexpected fields, unexpected files, and disallowed control characters. A student cannot submit an owner ID, confirmed decision, reference, or status: the owner ID originates from the database-derived authenticated session identity and is checked again inside the workflow transaction. All other state-changing routes continue to use the existing CSRF protection. The submission route alone has a 64 KiB request and form-memory ceiling to allow URL-encoded Unicode descriptions; the original 16 KiB limits on authentication remain unchanged.

The durable workflow stores the complaint and Submitted event first. The AI service executes the three frozen tasks, then records task-specific outcomes, ranked suggestions and audit events in a separate transaction and transitions to Pending Review. All AI output is reserved for staff assessment, not displayed to students. No automatic assignment or severity confirmation is performed.

After a successful initial submission, the HTTP handler returns 303 to the student's existing, ownership-checked complaint detail route. If AI is unavailable, the workflow records flagged unavailable outcomes and queues Pending Review. If an unexpected processing/persistence error interrupts the second phase, the student is still redirected to the committed reference and can see the Submitted state and a clear instruction not to resubmit. The application logs a generic warning only; it does not expose internal exceptions or complaint content. An initial database write error returns a generic 503 and directs the student to check their complaint history before trying again.

Post/Redirect/Get prevents a receipt refresh from creating another complaint. It is not a durable duplicate-submission detector for separately sent POST requests or concurrent clicks. The next staff milestone will provide an authorised way to resume interrupted Submitted records. There is no student-controlled recovery endpoint or background scheduler.

## Visual changes

- Student workspace: prominent New complaint navigation, reference links, status labels and UTC submission date.
- Submission page: accessible labelled textarea, validation message, explicit prototype/privacy instruction, submit and cancel controls.
- Complaint details: receipt reference, status, submission date, original text and timestamped student-visible updates.
- New CSS rules reuse the existing warm graphite/gold palette, responsive layout, focus visibility and existing CSP-compatible external stylesheet. No JavaScript or external UI resources are required.
- Existing login, staff and admin templates are unchanged.

## Verification

From the repository root in the existing environment:

    python -m application.VerifyStudentPortal

It runs the 20 existing authentication regression tests and 20 new student portal contract tests on temporary synthetic databases. New checks cover anonymous/staff/admin denial, disabled sessions, CSRF and duplicate fields, server-derived ownership, input validation, 4,000 Unicode code points, request size, escaped output, internal note and model visibility, receipt refresh, error handling, unavailable models, recovery state and security headers.

After all contract tests, the verifier creates a separate temporary synthetic database, signs in as two test students, and submits two invented complaints through the actual HTTP route (short and long). It verifies six actual model-backed outcomes, ranks, stored fingerprints, review flags and truncation, Pending Review, no confirmed decisions, own-complaint retrieval and cross-student denial. Expected row increases are two complaints, three model versions, six inference runs, ten suggestions and ten audit events. The persistent database is inspected read-only before and after, and its aggregate state must be unchanged. No research data or held-out file is accessed and no training occurs.

Successful verification writes only aggregate evidence to `results/studentPortal/StudentPortalVerification.json`. Use `--unit-only` for the contract suites without actual ML artifacts or persistent DB inspection. Preserve an existing report instead of overwriting. Do not commit the local model registry, trained models, research files, database, application secrets, credentials or personal data.

## Manual demonstration (after verification)

Stop any older Flask process (the local app intentionally disables the auto-reloader). Start a fresh server with a randomly generated secret in the same PowerShell terminal:

    $env:STUDENTCOMPLAINTSECRET = python -c "import secrets; print(secrets.token_urlsafe(48))"
    python -m application.WebApp

Open http://127.0.0.1:5000/ and sign in with an already provisioned test student account. Select New complaint, submit an invented issue, retain the reference, and verify the receipt and complaint history. Starting a new secret invalidates previous sessions; do not share the secret or passwords. Manual demonstrations against the persistent synthetic prototype database will add synthetic complaint records, unlike the automated verifier.

## Known limitations

The verifier uses Flask's local test client; it is not production security certification, a browser compatibility study, audited human decision-making or a real-world accuracy evaluation. HTTP processing is presently synchronous. No real-world data collection is authorised. The staff queue currently has aggregate counts only; detailed review and assignment remain next milestones. The frozen model label sets, thresholds and staff-confirmation requirement are unchanged. The existing same-source evaluation does not establish external generalisation.

## Internal references

- application/WebApp.py and application/VerifyWebApp.py, original authentication and role foundation.
- application/ComplaintWorkflow.py and results/complaintWorkflowFoundation/WorkflowVerification.json, verified service workflow at commit a54eacd30f30b99f789e351121df1f1dba57f79f.
- docs/ApplicationArchitectureDraft.md and docs/ModelIntegrationFoundation.md.
