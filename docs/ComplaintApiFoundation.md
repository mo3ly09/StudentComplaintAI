# Complaint submission JSON API

This extension implements the proposal's API integration requirement for the local research prototype. It extends the verified baseline rather than changing the approved model artifacts, research inputs, database schema or historic reports.

## API contract

| Method | Path | Successful response |
| --- | --- | --- |
| GET | /api/v1/session | 200; session-bound CSRF token for signed-in student |
| POST | /api/v1/complaints | 201; complaint reference, current status, API Location and browser detail URL |
| GET | /api/v1/complaints/{reference} | 200; owner's complaint details and student-visible updates |

POST requires the same-origin authenticated student session, the `X-CSRF-Token` header and content type `application/json`. The body must contain exactly one field: `{"description":"Fictional complaint text"}`. Text must satisfy the existing 1–4,000 character requirement; the request is bounded to 64 KiB. Invalid input, unsupported media, non-student access, expired sessions and missing or other-owner complaints receive HTTP error responses. No caller may choose the owner, status, labels, score or staff assignment. The read endpoint does not expose raw AI suggestions or staff-only notes.

NewComplaint.html uses a local JavaScript fetch request to the API, then navigates to the returned browser detail on success. The original HTML POST/redirect flow remains available if JavaScript is disabled. A network interruption or uncertain failure is not retried automatically; students should check their complaint history before attempting another submission.

The API invokes the existing category, severity and routing inference workflow during submission. A persisted complaint is retained if a later processing step fails. Predictions remain advisory; staff still confirm decisions. The API is intended for the local authenticated application, not a public cross-origin service.

## Verification

Stop the local web server before replacing files. From the project root with the original virtual environment active:

```powershell
python -m application.VerifyComplaintApi
```

The verifier first runs the 228 historical regression tests and 23 new API tests using isolated synthetic databases. It then submits two invented complaints through the actual API with the approved local model artifacts, checks all six inference runs and ten suggestions, and compares fingerprints and aggregate database state before and after. Only a successful full run creates `results/complaintApi/ComplaintApiVerification.json`. A previous successful report is not overwritten. `--unit-only` is available for diagnostic testing without model artifacts; it does not generate a real-inference report.

## Browser check

1. Start the application using the existing documented startup procedure. Sign in as a demonstration student.
2. Open New complaint. Open browser developer tools (F12), Network, then Fetch/XHR.
3. Enter an invented complaint and click Submit complaint once. Wait for the model execution.
4. Confirm the Network entry is POST /api/v1/complaints with status 201. The page should navigate to the existing complaint details view, with a new reference and its current state. Keep screenshot evidence without exposing session cookies or CSRF tokens.
5. Sign in as authorised staff and search for that reference; inspect the three model task results. Check that confirmed decisions remain unassigned until reviewed.

Local HTTP test-client tests and JavaScript syntax checks do not establish browser execution, production readiness, operational performance improvement or model accuracy. Complete the above manual browser check on the actual laptop. This extension does not replace the separately planned label-taxonomy and recurring-issue analytics work.
