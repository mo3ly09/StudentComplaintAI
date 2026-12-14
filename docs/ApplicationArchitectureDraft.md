# StudentComplaintAI — Application Architecture and Database Design

**Project:** An AI-Based System for Automated Classification and Prioritisation of Student Complaints  
**Module:** 6500CSQR — Final Year Project  
**Milestone:** Step 32.1 — Proposed prototype architecture  
**Status:** Design draft; subject to supervisor review. No production deployment or live student-data collection is authorised by this document.

## 1. Scope and design rationale

The prototype provides a student complaint submission and tracking interface, an AI-assisted staff review queue, a staff dashboard, departmental assignment and status tracking. It uses the three evaluated model candidates as separate components rather than retraining them during application development. The initial model covers five broad complaint categories, four severity levels and ten department output labels. The eight categories originally proposed remain a documented research and requirements gap; no unsupported category mapping is presented as an evaluated eight-class classifier.

The proposed stack is Python 3.11, Flask, server-rendered HTML, CSS and JavaScript, with SQLite for the local research prototype. Model inference remains in Python using the existing PyTorch, Transformers and scikit-learn environment. This is a proposed local architecture, not a production hosting or database decision. Use synthetic complaints and test accounts for application testing; do not import research complaint records into the application database or collect new personal student information without approval.

## 2. Logical architecture

```mermaid
flowchart TD
    Student[Student interface] --> Web[Flask application]
    Staff[Authorised staff interface] --> Web
    Web --> Auth[Authentication and access control]
    Web --> Service[Complaint workflow service]
    Service --> DB[(Local SQLite database)]
    Service --> AI[AI inference service]
    AI --> Category[Weighted DistilBERT category INT8]
    AI --> Severity[Weighted TF-IDF severity]
    AI --> Routing[Weighted DistilBERT routing]
    AI --> Service
    Service --> Review[Staff review and confirmation]
    Review --> DB
    DB --> Dashboard[Aggregate staff dashboard]
```

The diagram is logical: the components may initially run within one Flask process. The inference interface must be independent of HTTP handling so that model loading and future deployment changes do not alter complaint workflow logic. An inference failure must not lose a submitted complaint or manufacture a model recommendation. Store the submission first; record the inference outcome separately and make manual assessment available on failure.

## 3. AI integration contract

| Task | Frozen research candidate | Application output | Initial inference configuration |
|---|---|---|---|
| Category | Class-weighted DistilBERT with dynamic INT8 quantisation | Five-category recommendation and score | Matched CPU INT8 procedure from category evaluation |
| Severity | Weighted TF-IDF logistic regression, trained on original 214-record training split | Low, Medium, High or Urgent suggestion and score; flag if score < 0.40 | CPU; reproduce frozen training and validation before persisting a local pipeline |
| Routing | Saved class-weighted DistilBERT fixed-split checkpoint | Three ranked department suggestions and scores; flag if top score < 0.20 | Matched CUDA FP16 evaluation, maximum 128 tokens; verify saved checkpoint |

All scores are uncalibrated model scores, not verified probabilities of correctness. All recommendations, including those above a threshold, require authorised staff confirmation. The category model has no separately validated referral threshold. Display low-confidence flags as additional review indicators, not as a replacement for staff judgement. Never infer an emergency determination or automatically downgrade a complaint. A score threshold cannot identify every unknown department.

Each model invocation records its model version, applicable threshold, input truncation indicator, outcome, timestamp and latency. The recorded result must distinguish successful suggestions, additional review flags and failed or unavailable inference. Model artifact paths and hashes are maintained locally; model files and private data remain excluded from Git.

## 4. Complaint lifecycle

1. A student submits a complaint using a test account. Validate the input on the server, store the complaint with a generated reference and set its state to Submitted.
2. Run category, severity and routing inference. Store each result separately; preserve any successful recommendations if another model fails. Mark the complaint Pending Review, including on inference failure.
3. Staff review the text, suggestions, scores and any warnings. They explicitly confirm or override category, severity and routing. A manual department option must be available through an approved directory, independent of the model vocabulary. No final assignment is performed by AI alone.
4. Staff record an assignment and update status to Assigned, In Progress or Resolved as appropriate. Any override and status transition must record the actor, time and reason.
5. The student may view the reference, status and approved student-facing updates for their own complaint only. Staff-only inference diagnostics and internal notes are not displayed to students.

Suggested state transitions: Submitted → Pending Review → Assigned → In Progress → Resolved → Closed. A staff-authorised reopening returns a complaint to Pending Review. Inference state is tracked independently from workflow state. Final severity and department remain unset until confirmed. All new submissions enter the staff review queue; the confidence flags identify additional uncertainty rather than the entire staff workload.

## 5. Proposed relational database

Logical schema for the local SQLite prototype. Exact field types, check constraints and migrations will be implemented and tested in Step 32.2 onwards. PK denotes primary key; FK denotes foreign key.

| Table | Primary fields | Purpose and relationships |
|---|---|---|
| Users | userId (PK), loginName (unique), passwordHash, role, active, createdAt | Synthetic test identities; roles student, staff and admin. No plaintext passwords. |
| Categories | categoryId (PK), name (unique), active | Five supported AI category labels; staff taxonomy changes require documented approval. |
| Departments | departmentId (PK), name (unique), active, modelSupported | Staff directory independent of model output vocabulary. Initially use demonstrative labels; additional destinations need verified approval. |
| Complaints | complaintId (PK), reference (unique), studentId (FK), description, status, confirmedCategoryId (nullable FK), confirmedSeverity (nullable), confirmedDepartmentId (nullable FK), assignedStaffId (nullable FK), createdAt, updatedAt | One complaint per submission. Keep staff-confirmed decisions distinct from model output. |
| ModelVersions | modelVersionId (PK), task, name, artifactFingerprint, configurationJson, createdAt | Traceable registered versions of the three model artifacts. |
| InferenceRuns | inferenceRunId (PK), complaintId (FK), modelVersionId (FK), outcome, threshold (nullable), maximumScore (nullable), reviewFlag, truncated, latencyMs, createdAt | One result per task and execution. Repeated attempts create new records, not overwritten history. |
| Suggestions | suggestionId (PK), inferenceRunId (FK), rank, label, score | Ranked suggestions; unique pair (inferenceRunId, rank). Category and severity normally rank 1; routing ranks 1–3. Preserve original label and score. |
| ComplaintEvents | eventId (PK), complaintId (FK), actorId (nullable FK), eventType, previousState, newState, reason, createdAt | Append-only workflow and decision audit in application logic. Include structured decision changes and model event references as appropriate. |
| ComplaintUpdates | updateId (PK), complaintId (FK), authorId (FK), visibility, message, createdAt | Separate student-visible updates from staff-only notes. |

```mermaid
erDiagram
    Users ||--o{ Complaints : submits
    Categories o|--o{ Complaints : confirms
    Departments o|--o{ Complaints : assignedTo
    Complaints ||--o{ InferenceRuns : has
    ModelVersions ||--o{ InferenceRuns : identifies
    InferenceRuns ||--o{ Suggestions : produces
    Complaints ||--o{ ComplaintEvents : records
    Complaints ||--o{ ComplaintUpdates : contains
    Users o|--o{ ComplaintEvents : acts
    Users ||--o{ ComplaintUpdates : authors
```

Use foreign-key enforcement on each connection, parameterised SQL, unique references and transactional writes for confirmation and audit events. Validate score ranges [0, 1], severity values and allowed workflow transitions. Index the student reference, queue status, timestamps and confirmed department for lookup and reporting. Avoid putting raw complaint text, passwords or session tokens in logs. Store the local database outside tracked source directories and ensure it is excluded from Git before any data is created.

## 6. Proposed interface and security boundaries

Student features: sign in, submit, receive a reference, view own complaint status and approved updates. Staff features: authenticated review queue, filters, model suggestions, manual assignment, status history, override reasons and aggregate dashboard. Admin features: manage authorised test accounts and permitted department directory entries. Apply server-side role and record ownership checks on every protected action; do not rely on hidden frontend controls. State-changing requests require CSRF protection, server-side validation and a transaction where necessary. Use secure password hashing, session protection and configuration secrets outside version control. Prototype security verification does not establish production security approval.

Dashboard metrics: complaint count by status, confirmed category, confirmed severity, confirmed department, flagged uncertainty, inference failures, pending review and override counts. Separate AI suggestions from staff-confirmed labels; do not present confidence-based accepted coverage as autonomous routing or measured staff time saved. Recurring-issue reporting initially uses aggregate confirmed category/department and time-window counts; it does not claim semantic duplicate detection without separate implementation and evaluation.

## 7. Implementation and acceptance plan

| Step | Implementation output | Acceptance evidence |
|---|---|---|
| 32.2 | SQLite schema, migrations and synthetic seed data | Constraints, foreign keys, rollback, private database ignored by Git |
| 32.3 | Flask application skeleton and role/access control | Login, ownership, denied unauthorised actions, session and CSRF checks |
| 32.4 | Model registry and inference adapters | Artifact/version verification, fixed-validation reproduction where applicable, input truncation and failure handling |
| 33 | Student portal | Submit, retrieve own reference and track status; invalid input and other-user access tests |
| 34 | Staff dashboard | Review flags, ranked suggestions, explicit confirmation, manual override, audit and aggregate reporting |
| 35 | Integration, security and performance tests | End-to-end synthetic scenarios, error handling, access controls, model integration latency and reproducibility evidence |

No threshold or model change may be justified by improving the already-scored held-out dataset. If an alternative runtime is introduced (for example, CPU routing), validate inference parity on development evidence and document changes without tuning on held-out labels. Application integration tests should use synthetic complaints and explicitly documented fixtures. A new external or revised evaluation set would be needed to support claims of broader generalisation.

## 8. Evidence and limitations

- The category candidate recognises five broad labels; the originally proposed eight categories are not verified by the current dataset.
- The severity held-out policy retained 24 of 59 predictions; 23 were correct. All four original significant under-prioritisation errors were referred, but one Low complaint was incorrectly suggested as High. Six of eleven Urgent complaints were deferred. No staff correction outcomes were observed.
- The routing held-out evaluation retained all 59 records in the denominator. Eight records belonged to one unseen department. All were below the frozen threshold in this sample, but the three accepted Student Welfare records were incorrectly suggested as Transport & Parking. The model cannot guarantee out-of-vocabulary detection. All routes require manual confirmation.
- The routing evaluation recovery was documented after the label-vocabulary guard failed, before held-out inference. The original failed attempt and original frozen protocol remain intact.
- The held-out records are same-source and previously evaluated for other targets. The results do not establish external validity, operational safety, a validated staff workload reduction or approval for deployment.
- The 85% routing selection target was retrospective on development results, not a university requirement. The local technology stack, database schema and permissions in this draft are proposed implementation choices.

### Internal references

- `README.md` and `docs/ExperimentalPlan.md` (project objectives, ethics and supervisor review).
- `docs/IndependentEvaluationProtocol.md` (category model evaluation).
- `results/severitySelection/SeveritySelection.json` and `results/severityIndependent/SeverityIndependentSummary.json` (frozen severity policy and results).
- `results/routingSelection/RoutingSelection.json`, `results/routingIndependent/EvaluationAttempt.json`, and `results/routingIndependentRecovery/RoutingIndependentSummary.json` (frozen routing policy and documented recovery).
