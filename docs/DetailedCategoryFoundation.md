# Step 64 — Optional eight-category staff confirmation

## Scope and research interpretation

The original five-category model (Academic, Administrative, Finance, Infrastructure, Technical), severity and department models, frozen experimental reports, and database schema version 2 are unchanged. The requested eight-category taxonomy is provided as an independent, **optional, human-confirmed staff field**, not a trained classifier, mapping, pseudo-label or new independent performance result. This is a provisional functional extension; it does not establish that a change in final research scope has been approved. The eight-category development audit still has insufficient distinct Assessment and Registration complaint groups. Do not use synthetic questions or unsupported labels to claim coverage.

Staff can select exactly one of Academic, Assessment, Registration, Fees, Facilities, IT, Library and Student Services when reviewing and assigning a pending complaint. Definitions match the review protocol. If the primary issue cannot be determined, leave the field unconfirmed. No category is preselected. The existing broad-category, severity, department and staff decisions continue to require explicit acknowledgement, and the original AI recommendation and override evidence remain intact. No model prediction is treated as a detailed human decision.

The explicit label is recorded in the immutable existing assignment audit event as an optional structured field with taxonomy EightCategoryV1 and source StaffConfirmed. A blank or legacy submission is genuinely unconfirmed. A complaint's current detailed decision is derived from the latest relevant assignment or reopening event. Reopening clears the current selection while retaining previous assignment events; a new assignment requires a new selection, if one can be made. The staff queue, detail, and separate detailed-category breakdown reflect current choices, including closed complaints, not historical totals. The student-facing view, API, existing broad-category analytics, routing and severity remain unchanged. Detailed labels are staff-only in this extension. Existing authorised staff/admin access controls and status transition rules apply.

## Installation (Windows, existing project)

Stop the web server (Ctrl+C). Commit or privately back up any unrelated work before replacing source files. Do not delete or reinitialise the application database. This ZIP contains complete replacements for five existing application files, two new Python modules, and this document. Extract **the contents** into the existing StudentComplaintAI project root, so there is still only one application folder.

Existing replacements were prepared against the following verified Git content (blob hashes):
- application/WebApp.py: 61b17c7cf8ad75eeaadb92fe4b054bf0f59675f5
- application/StaffReadService.py: 55965737bdbd7c3aaf2f0e820367c838698fc09c
- application/StaffDecisionService.py: 9d2f97df8d273f34c638ecdcd1d0660ba00787a9
- application/templates/StaffComplaint.html: 6821c07d97b3002632ec955f0030074a9c93dbac
- application/templates/Staff.html: 4a755d042c171148a325287675ac6ca243966ae6

No schema migration, dataset processing, additional model weights, package installation or research-data access is necessary.

## Verification

In the project's active virtual environment:
```powershell
python -m unittest application.VerifyDetailedCategory -v
```
Expected in the Flask-enabled local environment: 14 tests, all successful, with no skipped HTTP tests.

Then check existing contracts:
```powershell
python -m unittest application.VerifyStaffDecision application.VerifyStaffDashboard application.VerifyComplaintLifecycle application.VerifyRecurringAnalytics application.VerifyComplaintApi -q
```

Development verification on the packaging environment: 73 test cases executed by the test runner, 70 passed (11 detailed-category service tests plus 59 existing database, inference and workflow tests); 3 detailed-category HTTP tests were skipped because Flask/Werkzeug were not installed. Existing HTTP-dependent regression suites could not be run there. Run the above on the actual project before committing; do not report skipped/not-run checks as successful.

When those tests pass, manually create an **invented** complaint using your local student portal, sign in as staff, review and assign it, and select the detailed category based on its text. Verify the selected broad category and human detailed category remain distinct on the staff detail/queue, the separate breakdown increments exactly once, and the audit records the detailed label. Test reopening on an invented record if needed. Do not modify or share research records. No actual model evaluation is performed by these checks.

## Traceability

Original experimental evidence: results/comparison/BaselineComparison.json, results/benchmarkFinal/FinalBenchmarkSummary.json and results/independentTest/IndependentTestSummary.json. Eight-category evidence: results/eightCategoryReview/EightCategoryReadiness.json and results/secondaryDatasetAudit/SecondaryTargetReview.json. No report or experimental artifact is replaced by this package.

Only stage the eight source/documentation paths in this ZIP. Never stage the local database, models, review decisions, downloaded datasets or private evidence. The final dissertation must clearly distinguish the original five-class trained model and provisional eight-class staff workflow, including zero observed Administrative recall and insufficient category diversity, rather than claiming eight-category predictive accuracy.
