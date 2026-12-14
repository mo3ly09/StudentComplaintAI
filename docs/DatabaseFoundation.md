# StudentComplaintAI — Database Foundation (Step 32.2)

This implements migration 1 of the nine-table schema proposed in `ApplicationArchitectureDraft.md`. It is a local research prototype, not a production system or an approved institutional complaint-handling directory. Only synthetic fixtures are used. The existing AI models, datasets and held-out results are not accessed or modified.

## Files and operation

- `application/Schema.sql`: transactional initial migration, reference labels, constraints, indexes and triggers.
- `application/Database.py`: version check, per-connection foreign-key enforcement, explicit transactions, local database initialization and optional synthetic fixture creation.
- `application/VerifyDatabase.py`: isolated temporary-database tests and read-only aggregate inspection of the persistent database.
- `data/application/StudentComplaintAI.sqlite3`: local-only database, excluded by the existing `data/*` Git rule, including SQLite sidecars.

Run from the project root in the existing Python environment. SQLite 3.38+ is required (STRICT tables and built-in JSON support); no new Python dependency is required.

```powershell
python -m application.Database --seed
python -m application.VerifyDatabase
```

Initialization is nondestructive for a recognized schema. `--seed` is explicitly opt-in and refuses a second insertion into a populated database. The four synthetic accounts are disabled, with salted hashes of randomly generated, discarded passwords. No login credentials exist until a separate controlled provisioning step. The three complaint examples are invented and contain no actual student records. No dummy model versions or simulated inference results are inserted in the persistent database. The test suite uses its own temporary database and fictional model identifiers.

## Design constraints

- Five category labels and ten model-supported departments are initial research reference labels. The department directory is independent of the model vocabulary and can accommodate approved manual destinations later. Additional labels are not automatically mapped or asserted to represent a real institution.
- All submissions begin unconfirmed and must move through Pending Review before assignment. Assignment requires confirmed category, severity, department and staff ID. Reopening from Resolved or Closed returns to Pending Review and retains prior decisions for staff reassessment; the application must distinguish historical decisions from renewed confirmation.
- Successful inference and ranked suggestions are separate from confirmed decisions. Failed/unavailable inference must be flagged, with no suggestions. Scores are bounded, and below-threshold results require an additional review flag. Model versions, inference runs, suggestions and audit events are immutable at this schema level. Inference runs and their suggestions must be inserted in one service transaction; the schema does not by itself enforce completeness of a successful run's suggestion list at commit.
- Staff-facing and student-facing updates have separate visibility values. The schema's role constraints are not an authentication boundary. The later web layer must check active account status, ownership, actor authorization, active reference entries, CSRF and permitted transitions on every protected operation, and write decision changes with audit events in a single transaction. The database does not automatically attach actor/reason metadata to every raw SQL update or guarantee tamper resistance against direct database administrators.
- Timestamps are UTC defaults; the application must update `updatedAt` as part of each change. A 4,000-character prototype input limit and SQLite's ASCII NOCASE login uniqueness are design choices; web-layer normalization/validation and retention policies remain to be specified.

## Acceptance evidence

The verifier writes `results/databaseFoundation/DatabaseVerification.json` only after all tests pass. It includes the schema fingerprint, versions, aggregate table counts, test names and integrity outcomes; it exports no complaint descriptions, credentials or private model data. It refuses to overwrite existing evidence. It does not validate HTTP security, concurrent production load, staff review effectiveness or AI integration. Future migrations require explicit versioned migration scripts; version 1 refuses unknown or unversioned nonempty databases rather than resetting them.
