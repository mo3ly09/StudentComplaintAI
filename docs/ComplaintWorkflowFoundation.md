# Complaint workflow foundation — Step 32.38

StudentComplaintAI | 6500CSQR | Local research prototype

## Purpose

This milestone connects the verified model adapters to the existing SQLite schema 1 without changing the schema, frozen research evidence, authentication routes or graphite/gold theme. It introduces a service that persists a submitted complaint before AI inference, records independent task outcomes and places the complaint into Pending Review. It does not introduce an HTTP submission endpoint or staff confirmation/assignment actions.

## Approved local models

Model versions are bound to the artifact inventory fingerprints from the successful model preparation and verification reports committed at `9e7c42e3d9ee0acb064ab1465f099a1a1d624b73`. The application must not silently load a different locally prepared artifact version. The approved registry checks the fingerprint, configuration and current on-disk artifact hashes before a task is loaded. Failed/unavailable runs reference the *expected, previously verified model version*, not a claim that its artifacts were successfully loaded. If the private manifest or checkpoint is missing, the submission still proceeds to manual review.

The model settings remain identical to the prior integration milestone: category CPU dynamic INT8 (one suggestion, no validated category threshold); severity weighted TF-IDF logistic regression (one suggestion; 0.40 threshold); routing CUDA FP16 fixed 128-token inputs (up to three ranked suggestions; 0.20 threshold). Threshold comparisons use the original strict below-threshold policy. Truncation is recorded separately and is null for severity. All scores remain uncalibrated model-estimated scores. All complaints require staff review regardless of flags.

## Submission and processing contract

1. An authenticated server caller supplies the database-derived student user ID and complaint description to `ComplaintWorkflow.createSubmission`. Do not accept a browser-supplied owner ID. The service additionally validates the active student role within the write transaction. A description must contain non-whitespace text and be at most 4,000 characters. Original text is retained, including legitimate leading or trailing whitespace.
2. A random 128-bit public reference is generated with an `SC-` prefix. Creation and the Submitted audit event commit together. The function returns a receipt; no model loading or inference is required for a durable submission.
3. The server may pass the receipt's internal complaint ID to `processSubmitted`. This is a server-side workflow operation, not an exposed endpoint accepting arbitrary IDs. Only Submitted complaints are processed. The three tasks run independently outside a SQLite write transaction.
4. The final transaction verifies that the complaint is still Submitted, resolves/reuses immutable ModelVersions, writes InferenceRuns and ranked Suggestions, adds one InferenceRecorded event per task, transitions the complaint to Pending Review and adds the StatusChanged event. All writes in this second transaction commit together.
5. Model errors or unavailable versions yield flagged outcomes with no suggestion or maximum score. Other tasks still run. All model outcomes, including all failures, queue the complaint for staff assessment. AI never sets confirmed category, confirmed severity, confirmed department or assigned staff.
6. If interrupted before the second transaction, the original Submitted complaint is still durable. A failure in that transaction rolls back all intermediate model/audit rows and the state transition. An internal worker can retry a Submitted record. Reprocessing a non-Submitted record returns its existing receipt without adding more model runs. Overlapping requests may execute duplicate inference work, but the state check under the final write lock prevents duplicate persisted results. There is not yet a background worker, timeout mechanism or automatic recovery scheduler.

The persistent application database must exist and have the verified schema. The service is intended for the local synthetic research prototype. Real student-data collection is not authorised by this milestone.

## Verification

From the repository root and the existing virtual environment:

    python -m application.VerifyComplaintWorkflow

The verifier checks committed model-version evidence and Git exclusion of private files. It only inspects the persistent database in read-only mode and compares aggregate state before/after. All test writes use temporary databases. It executes 22 isolated tests, including:

- Role/active-account checks, text validation, random reference collision recovery and atomic initial submission.
- Model version reuse, ranked score persistence, flags, truncation and run-linked audit events.
- Missing/changed model artifacts, failed inference, malformed scores/ranks, failure isolation and no automatic decisions.
- No SQLite write lock during inference, rollback and retry, idempotency and overlapping-worker protection.
- Database integrity and foreign key enforcement.

It then performs two invented complaint submissions with the actual prepared models: short and long. Six real-model invocations must persist successfully, with 3 model versions, 6 inference runs, 10 ranked suggestions and 10 complaint events (2 submitted, 6 inference, 2 queue transitions). The temporary database must pass integrity and foreign key checks. It does not assess model accuracy on these invented examples.

For dependency-free tests only:

    python -m application.VerifyComplaintWorkflow --unit-only

Successful default verification writes aggregate evidence to `results/complaintWorkflowFoundation/WorkflowVerification.json`. No actual complaint descriptions, credentials, per-complaint predictions or scores, research data, model binaries or local pipeline files are exported. Preserve an existing report rather than overwriting it automatically.

## Remaining steps and limitations

- Connect authenticated CSRF-protected student submission routes and the existing theme to this service. A database error after submission must not misrepresent the committed receipt; expose a safe recoverable status, not raw exception text.
- Add authorised staff queue, inspection, confirm/override, assignment and status actions, with ownership and role checks and separate internal/student-visible updates.
- Provide a supervised way to resume interrupted Submitted complaints. A non-Submitted complaint is never automatically reprocessed in this milestone.
- End-to-end HTTP, operational safety, deployment, performance under concurrent use, production security and real-world generalisation are not established.
- The fixed model evidence is same-source; no independent test is accessed, no threshold is tuned, and no training is performed in this stage.

## Internal references

- application/Schema.sql and application/Database.py (existing schema and transaction helpers).
- docs/ApplicationArchitectureDraft.md (approved direction for the local prototype).
- docs/ModelIntegrationFoundation.md and results/modelIntegrationFoundation/ModelPreparation.json.
- results/modelIntegrationFoundation/InferenceVerification.json.
- application/InferenceService.py and application/ModelRegistry.py.
