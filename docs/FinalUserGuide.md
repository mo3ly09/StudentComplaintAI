# Final demonstration user guide

StudentComplaintAI uses invented complaints and local demo accounts only. Start the website following the [installation guide](FinalInstallationGuide.md). The three roles have distinct workspaces.

## 1. Student — submit and track

1. Sign in as `demoStudentOne` using its locally provisioned password.
2. Select **New complaint**.
3. Enter an invented complaint description, for example:

   > The classroom projector no longer displays lecture slides, making it difficult to follow the lesson. Please arrange an inspection.

   Do not enter real student names, personal identifiers, medical details or confidential information. The form accepts a single non-blank description up to 4,000 characters.
4. Submit once and wait. First-use model loading may add delay.
5. Record the new complaint reference. A normal successful submission enters **Pending Review**. The student sees the status and original description, not unconfirmed AI recommendations.
6. Open **Your complaints** to revisit your own complaint. Once assigned, the confirmed classification, severity and department appear. Only student-visible updates are shown.

A receipt with **Submitted** rather than Pending Review may mean that inference persistence was interrupted. Do not resubmit immediately. Older DEMO-001–003 examples were seeded without model runs and also remain Submitted. Use a new invented complaint for the live demonstration. No student-controlled recovery action is exposed.

## 2. Staff — review and assign

1. Sign out and sign in as `demoStaff`.
2. Open the **Staff workspace**, locate the newly submitted reference, and select it. Use status, AI-attention and reference filters if needed.
3. Read the original complaint and the three recommendation blocks. Category and severity supply one suggestion each, while department routing supplies up to three ranked suggestions on success.
4. Review the score, flag, model provenance and truncation information. The score is a model output, not a verified probability of correctness. Lack of a flag does not mean an automatic decision is safe.
5. Select the confirmed category, severity, responsible department and active assignee yourself. Enter a reason (5–1,000 characters) and acknowledge human review. Accept or override the AI as appropriate. Select the locally available active staff account for assignment.
6. Save the assessment. The status changes to **Assigned**, and the confirmed decisions and audit history show what was accepted or overridden.

When a model is failed or unavailable, its recommendation is absent and an additional review flag is shown. A staff member can independently make the required assessment of a Pending Review complaint. No fabricated score or label is inserted.

## 3. Staff — manage the complaint

The normal sequence after review is:

```text
Submitted → Pending Review → Assigned → In Progress → Resolved → Closed
```

Only the assigned active staff member or an active administrator can progress, resolve, close or reopen an assigned complaint.

- Under **Manage complaint status**, select the allowed next action.
- Provide an internal reason and a separate student-visible update.
- Example start message: “The IT team is inspecting the classroom projector.”
- Example resolution message: “In this demonstration, the projector issue has been resolved.”
- Close only after resolving.

Under the update controls, select **Student-visible** or **Internal staff** deliberately. A public update appears for the owner; internal notes stay in the staff workspace. Standalone notes can be added in Assigned, In Progress or Resolved, but not once Closed.

A Resolved or Closed complaint can be reopened to Pending Review. This clears the current confirmed labels and assignment for fresh human assessment, preserves prior decisions in the audit history, and does not automatically rerun the AI. For a short demo, reopening is optional.

Sign back in as the original student and confirm the final status, staff-confirmed labels and public updates.

## 4. Administrator — manage demonstration accounts

1. Sign in as `demoAdmin`.
2. Review aggregate account counts, counts by role, and complaint workflow status totals.
3. Open **Manage accounts** to search/filter the accounts or create an invented account.
4. Create a disposable demo student account with a unique login name (3–50 permitted ASCII letters, digits, dots or hyphens; first character a letter) and a locally chosen password of 12–128 characters.
5. Open an existing account to reset the password, disable the account after confirmation, or re-enable a disabled account with a new password.
6. Open **Account audit** to view the successful action, actor/source, timestamp and target status. Search by the new account name.

Do not display or record any password. Disabling and credential changes invalidate old sessions while preserving linked records. The browser prevents self-disable/reset and disabling an account with open assignments. Roles are fixed after creation; there is no account deletion feature. Audit events start at the schema v2 migration and earlier account activities are not reconstructed.

Administrators can enter the staff workspace through its link. Normal students cannot see other students' complaints or the staff/administrator pages. Active staff can view the entire prototype complaint queue, not just real departmental records.

## 5. Suggested demonstration checklist

| Evidence to capture | What it demonstrates |
| --- | --- |
| Sign-in and student portal | Role-specific access |
| New fictional complaint and receipt | Durable submission and tracking |
| Pending review in staff queue | Recommendations require staff assessment |
| Three AI blocks, including rank/score and model record | Integrated advisory inference |
| Assigned complaint and decision audit | Human confirmation/override |
| Progress, public update, resolution and closure | Full workflow |
| Student's closed complaint and public update | Tracking and visibility |
| Admin workspace and account audit | Controlled account actions and traceability |
| Final JSON verification summary | Reproducible functional test evidence |

Use screenshots of synthetic records only, without passwords, session data, full terminal secrets or private dataset paths/content. Keep raw demonstration evidence private unless your academic submission specifically permits inclusion.

Implementation details and limits are in the [technical overview](FinalTechnicalOverview.md). The original milestone procedures are in [student portal](StudentPortalFoundation.md), [staff dashboard](StaffDashboardFoundation.md), [staff decisions](StaffDecisionFoundation.md), [complaint lifecycle](ComplaintLifecycleFoundation.md), [administrator management](AdminManagementFoundation.md) and [account audit](AccountAuditFoundation.md).
