# Staff decision and complaint assignment foundation

## Scope

This milestone adds the first authorised write action to the staff workspace. It builds on the Student Portal Foundation (commit `80a75f7`) and the Staff Dashboard Foundation. No schema migration, model preparation, training, research data or held-out evaluation is required. The existing graphite and antique gold theme is preserved.

For a complaint in `Pending Review`, an active staff or administrator account may explicitly select:

- confirmed category and severity;
- any active responsible department, independently of model-supported labels or ranked suggestions;
- any active staff or administrator account;
- a required internal review reason of 5–1,000 characters and an explicit human-review acknowledgement.

The form deliberately does not preselect any decision. It identifies the first AI suggestion and alternative routing ranks to support informed review. A complaint still in `Submitted` must first be processed by the existing workflow; recovery actions are not part of this milestone. Only one initial assignment is allowed. Subsequent workflow transitions and reassignment are separate milestones.

## Persistence and audit

The POST endpoint `/staff/complaints/<reference>/assign` verifies the existing session-bound CSRF token, exact form fields, staff role, active database reference options, reason and acknowledgement. Actor ID, final status and decision evidence originate on the server. A review revision binds the decision to the displayed complaint state and latest immutable run IDs. Outdated or duplicate submissions return HTTP 409. All three confirmed decisions, assignee, status transition to `Assigned`, actor and two audit events are written in one immediate SQLite transaction, or all changes roll back. No AI runs or suggestions are changed or created by the review.

For each task, the audit event records the final label, first suggested label, selected rank where available, latest inference run ID and recorded outcome/flags, using the following decision modes:

| Mode | Meaning |
| --- | --- |
| AcceptedTop | Staff selects the first stored AI suggestion. |
| AlternativeRank | Staff selects a lower-ranked stored recommendation. |
| ManualOverride | Staff selects a different available label from the first recommendation, outside the ranked list. |
| ManualNoSuggestion | No usable recommendation exists; staff selects manually. |

The overall decision event is `DecisionOverridden` if any task differs from a first suggested label, including a lower-ranked alternative; otherwise it is `DecisionConfirmed`. This definition is an operational record of disagreement with the top suggestion, not proof that an AI prediction was erroneous. Missing or failed suggestions are manual decisions, not fabricated overrides. The separate StatusChanged event captures the assignment transition.

The audit reason and decision modes remain staff-only. Students may see the confirmed category, severity and responsible department for their own complaint after assignment, but not the reviewer, assignee username, score, model metadata or audit reason.

## Verification

Stop the Flask server. Extract the package directly into the existing StudentComplaintAI repository, replacing the included files. Ensure the previous Staff Dashboard Foundation is already installed and committed. With the existing virtual environment:

```powershell
python -m application.VerifyStaffDecision
git status --short
```

The verifier runs the existing authentication, student portal and staff dashboard regressions, then tests the new review service and HTTP route using isolated synthetic databases. It tests accepting first suggestions, selecting lower-ranked suggestions, independent non-model-supported routing, missing/failed AI outcomes, active role/reference checks, CSRF, duplicate and forged fields, escaped audit notes, student isolation, stale revisions, concurrent submissions, replay and transaction rollback. The persistent database is inspected read-only using aggregate integrity and count checks. The verifier creates `results/staffDecision/StaffDecisionVerification.json` only on a successful run; no complaint descriptions, credentials or example predictions are exported. The saved evidence must be generated on the target machine. Use `--unit-only` to run tests without persistent inspection or evidence creation.

## Manual verification

Sign in with the existing synthetic demo staff account. Open the previously submitted synthetic projector complaint in Pending Review. Review the full description and saved model recommendations. Select Infrastructure, Medium, IT and demoStaff if these are appropriate for this invented example. Enter a meaningful reason, check the review acknowledgement and choose Confirm and assign. Inspect Assigned status, confirmed fields and staff audit history. Sign in as the original synthetic student to check the confirmed assessment. The original AI scores and suggestions must remain unchanged. Assignment is a deliberate persistent change to the synthetic demonstration database; do not repeat it to demonstrate a second override. Submit a separate invented complaint to test a different decision.

## Limits

The prototype currently uses global staff/admin access and does not model a staff-to-department membership directory. Assignment selects an active staff or administrator account without verifying department membership. This is an explicit local synthetic-prototype policy, not real institutional authorisation. The service does not support request reassignment, status progression after Assigned, staff update creation, reopening, submitted recovery, production deployment, real-model invocation or operational model accuracy. The test suite uses Flask's test client and service tests rather than a browser renderer; inspect the layout on the target laptop.

## Source baseline

- Student Portal Foundation: https://github.com/AAlyZeroDay404/StudentComplaintAI/tree/80a75f7/application
- Database constraints: https://github.com/AAlyZeroDay404/StudentComplaintAI/blob/80a75f7/application/Schema.sql
- Staff Dashboard Foundation package and its verification report.
