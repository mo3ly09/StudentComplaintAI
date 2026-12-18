# Recurring complaint analytics

## Purpose and access

The supervisor's dashboard requirement includes identification of recurring issues. The staff and administrator workspaces now link to a read-only analytics view at `/staff/analytics`. Staff and administrators must have an active account; students and anonymous sessions cannot access the view. The existing staff queue and API remain unchanged.

## Reporting method

- Select the current and preceding 4, 12 or 26 calendar weeks (default 12). Weeks begin on Monday in UTC. The current week ends at today's UTC date and may be partial. Complaints dated beyond the reporting window are excluded.
- Submissions are counted once, by their original submission date. Weekly totals comprise current confirmed and unconfirmed complaints. A zero-count week remains visible.
- A recurring pattern is at least two distinct complaints with the same current staff-confirmed category and department in the selected window. The table shows the number of complaints, number of different submission weeks, number outstanding (not resolved or closed), and the latest submission date. Sort by complaint count, then number of weeks, then label.
- Repeated categories and departments are also marked in their respective breakdowns. A current confirmed assessment in Assigned, In Progress, Resolved or Closed status qualifies; a reopened complaint undergoing fresh assessment does not. Historical inactive labels remain visible when attached to a qualifying assessment.
- An AI suggestion alone never creates a confirmed pattern. Repeated inference runs and routing suggestions cannot inflate complaint counts. The report queries grouped counts and label names, not descriptions, students, private notes or model scores.

The results indicate potentially recurring service issues at the category/department level. They are not semantic clustering, evidence of a shared physical incident, or a validated measure of service quality. The 12-week default and two-complaint threshold are explicit prototype design choices. Reports reflect current assessments of the submission cohort and may change following confirmation or reopening; they are not an historical as-of snapshot of all prior decisions.

## Local validation

Stop the running server first and use the project's existing Python environment. Extract the supplied files into the project root, preserving all relative paths.

```powershell
python -m application.VerifyRecurringAnalytics
```

The verifier runs the previous 251 synthetic regression/API tests and the 25 analytics tests, including an end-to-end synthetic API submission, confirmation and reopening journey. Expected total: **276**. It checks the existing database aggregate and file hash, approved model fingerprints, and Git exclusions before and after. It creates `results/recurringAnalytics/RecurringAnalyticsVerification.json` only when the full verification succeeds, and does not overwrite existing reports. No model inference using trained artifacts, model training or research input reading is performed by this verifier. The prior actual model verification remains separate evidence. Use `--unit-only` for diagnostic synthetic tests without accessing the persistent database or model artifacts.

## Browser demonstration

1. Start the existing local Flask app using the documented secret configuration and `python -m application.WebApp`.
2. Sign in as demoStaff and select **Recurring issues**. Compare the 4, 12 and 26-week views. Verify weekly totals, confirmation counts, zero-count weeks and the empty-pattern message if applicable.
3. To demonstrate a populated pattern, use two fictional complaints that genuinely belong to the same supported category and department. Submit each through the student portal and review through the staff portal. Record the actual category, severity and department choices and explain any override. Existing fictional records can be used if they belong to the same category/department and date range.
4. Return to Recurring issues. The matching category/department should show at least two confirmed complaints. Pending, unconfirmed submissions should not increase that pattern. Resolved/closed complaints remain in the total, but are not outstanding.
5. Check demoAdmin can open the same report from Administration. Sign in as a student and verify direct access to `/staff/analytics` is denied.
6. Retain screenshots as evidence, but do not expose session tokens or real student information.

The dashboard uses native HTML meter elements and numerical table values; it needs no client-side chart library or external service. The local synthetic tests validate rendered HTML and service behaviour, not visual rendering on the user's browser.
