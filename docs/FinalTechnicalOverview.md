# Final technical overview and verification evidence

**StudentComplaintAI — 6500CSQR**  
**Functional verification baseline:** commit `e87ce04`, 18 December 2026.

## 1. Architecture and responsibilities

The application combines a Flask/Jinja web interface, SQLite persistence, role-controlled services and offline local machine-learning adapters. Frontend CSS provides a graphite and antique-gold theme with responsive layouts and focus styles; it does not depend on external UI resources. The database records the original submission separately from AI output and authorised staff decisions.

| Component | Responsibilities |
| --- | --- |
| `application/WebApp.py` | Flask routes, session/CSRF checks, login, safe input handling and rendering |
| `application/ComplaintWorkflow.py` | Durable submission, task-specific inference persistence, human-review queue |
| `application/ModelRegistry.py` and `InferenceService.py` | Local artifact verification, lazy loading, cached inference, ranking, failure and threshold contracts |
| `application/StaffReadService.py` | Queue filters, aggregate counts, recommendation provenance, complaint details |
| `application/StaffDecisionService.py` | Human assessment, assignment, explicit override audit, stale-form checks |
| `application/ComplaintLifecycleService.py` | Allowed transitions, reopening, visible/private updates |
| `application/AdminService.py` and `Accounts.py` | Admin account controls and deliberately limited local demo provisioning |
| `application/Database.py`, `Schema.sql`, `AccountAuditMigration.sql` | Schema v2, controlled migrations, transactions and private database inspection |
| `application/templates/` and `static/Foundation.css` | Role-based server-rendered forms, dashboards and details |
| `application/VerifyFinalSystem.py` | Combined regression and synthetic integrated verification |

### Data model

Ten tables are present in schema version 2:

- Users, Categories and Departments: account identity and reference directories.
- Complaints: owner, immutable original description, current confirmed decisions, assignee and workflow state.
- ModelVersions, InferenceRuns and Suggestions: approved model identity, per-task outcome, rank/score and flags.
- ComplaintEvents and ComplaintUpdates: workflow decisions, transitions, timestamps and visible/private notes.
- AccountEvents: successful account changes with source, actor where available, target, role and before/after active states. Passwords, hashes and tokens are excluded from these audit events.

Normal schema constraints and triggers protect the historical inference/application audit records; SQLite write transactions prevent partial successful changes. A locally privileged operator with access to the filesystem and schema is outside that protection boundary.

## 2. AI layer and development evaluation

Actual model-supported labels:

- Category: Academic, Administrative, Finance, Infrastructure, Technical.
- Severity: Low, Medium, High, Urgent.
- Routing: Canteen, Department Head, Finance, IT, Library, Maintenance, Proctorial, Registrar, Student Welfare, Transport & Parking.

| Task | Runtime | Fixed development validation result (54 records) |
| --- | --- | --- |
| Category | Weighted DistilBERT, CPU dynamic INT8, 128 tokens, 38 quantised linear layers | 48/54 correct (88.89%); macro F1 0.7427; Administrative recall 0.00 |
| Severity | Weighted TF-IDF logistic regression, CPU, 214 original training records, threshold 0.40 | 33/54 correct (61.11%); 16/54 retained above/equal threshold, 16/16 correct among retained; 38 deferred |
| Routing | Weighted DistilBERT, CUDA FP16 autocast, fixed 128 tokens, threshold 0.20 | 43/54 top-1 (79.63%); top-2 83.33%; top-3 90.74%; 36/40 correct among retained; 14 deferred |

Source: [ModelPreparation.json](../results/modelIntegrationFoundation/ModelPreparation.json), reproducing the frozen development validation results. Related research evidence: [matched benchmark](../results/benchmarkFinal/FinalBenchmarkSummary.json), [severity selection](../results/severitySelection/SeveritySelection.json), [routing selection](../results/routingSelection/RoutingSelection.json).

These are development validation results used during selection/preparation, not a fresh independent test or generalisation estimate. In particular, the category model's zero observed Administrative recall warrants caution despite its aggregate accuracy. The severity threshold retains only a minority of validation examples; its observed retained accuracy is not guaranteed outside this sample. Routing top-3 is not top-1 accuracy. All recommendations require human assessment, regardless of the threshold. No automatically selected department, priority decision or emergency action is executed.

The final verification did not retrain models, retune thresholds, reread independent test data, or change frozen artifact fingerprints. Model failures return unsuccessful outcomes with review flags and no suggestions. Truncation is disclosed for both transformer tasks; the severity task has no corresponding fixed transformer-token limit.

## 3. Integrated verification results

The committed [FinalSystemVerification.json](../results/finalSystem/FinalSystemVerification.json) was read from the repository after the successful Step 47 push.

| Suite | Passed | Executed |
| --- | ---: | ---: |
| Inference contracts | 16 | 16 |
| Database | 21 | 21 |
| Complaint workflow | 22 | 22 |
| Authentication | 20 | 20 |
| Student portal | 20 | 20 |
| Staff dashboard | 20 | 20 |
| Staff decisions | 25 | 25 |
| Complaint lifecycle | 27 | 27 |
| Administrator management | 27 | 27 |
| Schema migration | 8 | 8 |
| Account audit | 20 | 20 |
| Integrated synthetic workflows | 2 | 2 |
| **Total** | **228** | **228** |

Separate from those automated tests, two invented complaints were processed by actual approved model adapters in a temporary SQLite database using the Flask HTTP test client:

- Six successful model invocations, giving ten suggestions in total.
- Both cases reached Closed.
- First case accepted each top suggestion; second exercised a manual category override and alternative-ranked department selection.
- Reopening and reassessment, stale form rejection, cross-student isolation, private-note visibility, open-assignment disable restriction, session revocation after disable/reset, and four web account audit events were verified.
- Transformer truncation was recorded for the long complaint.
- SQLite integrity was OK, approved model fingerprints remained unchanged, the persistent database was inspected read-only with unchanged aggregate state, and no private files were tracked in the checked paths.

The observed short first submission was 25.307 seconds and the subsequent long submission was 0.128 seconds in this particular real-model journey. This is a descriptive observation (first-use model loading versus cached use), not a controlled latency benchmark or conclusion that longer inputs are inherently faster.

## 4. Manual visual review, 18 December 2026

The supplied live-desktop screenshots show all three role workspaces. The staff totals and the admin workflow totals are consistent: four complaints, three Submitted and one Closed. The confirmed decision breakdown counts only the one staff-confirmed record. The student portal shows the owner's closed complaint and two older examples. The admin screenshot shows five active accounts, three students, one staff member and one admin.

The supplied responsive Chrome DevTools screenshot demonstrates the administrator workspace at a **489 × 845 CSS-pixel** viewport, with a two-column metric grid, stacked controls, readable role table and no visible horizontal clipping in the captured area. It is a visual smoke check of this page at one viewport, not a full mobile browser or accessibility test. The DevTools error/issue counters are visible but their contents and source were not inspected; do not claim a clean console based on the image. A full narrow-screen review of the staff and student routes and manual keyboard-only accessibility testing remain unverified by the supplied screenshots.

## 5. Limitations and responsible handling

- Local single-machine demonstration, not deployment or evidence of live institutional adoption.
- Synthetic test data only; no real-user usability study, user satisfaction study, or production workload measurement.
- AI scores are uncalibrated and staff decisions, not predictions alone, drive the complaint workflow.
- The three old seed complaints have no AI runs. There is no general browser action or background worker to recover interrupted Submitted records. A new invented complaint exercises the implemented integrated journey. The underlying service has controlled processing logic; operational recovery remains a future feature.
- No account deletion or role editing. Staff queue reading is prototype-wide; lifecycle writes are restricted to the assigned active staff member or an active administrator. Real departmental/tenant authorisation is not implemented.
- Cookie and login controls are designed for local HTTP. A production system needs HTTPS, centralised authentication/session and rate limiting, role segmentation, operational security testing, incident handling, data retention and institution-approved procedures.
- Functional regression evidence is not model predictive accuracy, comprehensive security certification, full browser accessibility or proof of ethical approval.
- A fresh Git clone alone cannot serve all model tasks: the matching private model artifacts, trusted runtime and local data setup are required. Preserve the original research reports and privately backed-up approved files.

## 6. Traceability

Primary implementation sources: [WebApp](../application/WebApp.py), [Database](../application/Database.py), [model registry](../application/ModelRegistry.py), [complaint workflow](../application/ComplaintWorkflow.py), [final verification script](../application/VerifyFinalSystem.py).

Read alongside the [account audit foundation](AccountAuditFoundation.md), [model integration foundation](ModelIntegrationFoundation.md), [final verification procedure](FinalSystemVerification.md), and committed JSON reports linked above. The initial research-plan README has been updated to reflect the implemented system; its original version remains available in Git history. No experimental report, runtime logic, model artifact or application database is altered by this documentation.
