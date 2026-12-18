# Final system verification

## Purpose and scope

This milestone verifies the integrated local research prototype without
changing the approved model selection, thresholds, application code or
existing complaints/accounts. It is a functional verification, not a
new model-accuracy experiment, independent held-out evaluation or
production-readiness assessment.

## Prerequisites and operation

Use the project root, the existing Windows Python virtual environment,
the migrated schema-version-2 database and the previously prepared and
verified model artifacts. Stop the Flask development server before
running this check, and avoid concurrent writes to the demonstration
database during verification.

From the project root:

```powershell
python -m application.VerifyFinalSystem
```

No secret environment variable is needed for this verification: each
temporary Flask application receives a new randomly generated secret and
each test journey creates temporary demonstration passwords.

Do not run model preparation again or change the frozen checkpoints,
thresholds, package versions, dataset or database to make the check
pass. The actual routing adapter requires the previously verified CUDA
environment. The category adapter uses the approved CPU INT8
configuration; severity uses the prepared weighted TF-IDF logistic
pipeline. If an assertion, integrity check or adapter fails, preserve
the output and investigate the reported failure.

The optional command below runs only the regression and stub-driven
integrated tests; it does not inspect the persistent database, access the
real model files or produce final evidence:

```powershell
python -m application.VerifyFinalSystem --unit-only
```

## Verification matrix

| Suite | Expected automated test count |
|---|---:|
| Inference contract | 16 |
| Database | 21 |
| Complaint workflow | 22 |
| Authentication and roles | 20 |
| Student portal | 20 |
| Staff dashboard | 20 |
| Staff decisions | 25 |
| Complaint lifecycle | 27 |
| Administrator account management | 27 |
| Account audit schema migration | 8 |
| Account audit | 20 |
| Integrated synthetic HTTP workflows | 2 |
| **Total** | **228** |

Two additional invented complaints exercise the real models in a
temporary isolated SQLite database, separately from the 228 automated
tests. Both are submitted via the actual Flask HTTP routes. The
expected six successful real model invocations persist ten suggestions:
one category, one severity and three ranked department suggestions per
complaint. The longer input deliberately exercises transformer token
truncation; the severity model does not use the same fixed token limit.

The integrated success scenario verifies:

- Account creation, sign-in and role restrictions.
- Submission, tracking and student-to-student complaint isolation.
- AI recommendations with their approved fingerprints, scores, ranks,
  truncation indicators and additional review flags.
- Staff confirmation, acceptance of top suggestions, an independently
  selected category and second-ranked department, decision audit
  logging, and rejection of a stale review.
- Assignment, in-progress, resolution, closure and reopening for a new
  assessment without modifying earlier model records.
- Student-visible updates and staff-only notes, plus privacy of the
  staff assessment explanation.
- Blocking the disabling of staff with an open assignment.
- Account disabling, re-enabling and resetting passwords, revoking
  old sessions, preserving complaint records and recording the actor,
  target and four corresponding account audit events.
- SQLite integrity and foreign-key checks, and unchanged model evidence.

The second stub-driven journey verifies that a complaint with all three
AI tasks unavailable can still proceed through manual staff review and
closure without fabricated recommendations. Staff confirmation remains
mandatory in every case, regardless of review flags.

## Evidence and preservation

The normal command writes `results/finalSystem/FinalSystemVerification.json`
only after the verification succeeds. The report records each suite and
its actual count, the actual model invocation outcomes and suggestion
counts, selected workflow checks, schema and model fingerprints,
integrity and privacy checks. It contains no persistent complaint text,
password, password hash or session secret. Existing evidence is not
silently overwritten; if a final report already exists, archive it
before a deliberate rerun.

The persistent demonstration database is opened read-only for
schema/integrity and aggregate-state checks before and after; the test
mutations occur entirely in automatically removed temporary databases.
The registry and actual approved model artifact contents are verified
before and after the real-model journey. The Git privacy check covers
the `models`, `data/processed` and `data/application` paths. No training
or independent test comparison is performed.

Observed latencies are descriptive single-run measurements, potentially
including first-use model loading, and not a controlled operational
performance benchmark. A successful local Flask test-client check does
not independently validate browser rendering, accessibility,
concurrency in production, generalisation, security against every
attack or suitability for handling real university complaints. Real
model results must be produced on the machine with the approved
artifacts and compatible runtime. Do not substitute stub results for
real-model evidence.
