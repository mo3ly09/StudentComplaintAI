# Staff dashboard foundation

## Scope

This milestone extends the verified Student Portal Foundation (commit `80a75f7`) with a read-only staff and administrator workspace. It retains the existing graphite and antique gold visual identity, authentication, student ownership checks, existing model adapters and SQLite schema version 1.

- `GET /staff`: overall status and AI-attention totals, a paginated queue (20 records per page), status/attention/reference filters, and confirmed category, severity and department distributions.
- `GET /staff/complaints/<reference>`: original complaint, confirmed decisions, ranked stored AI suggestions, score thresholds, extra review flags, truncation, model provenance, update visibility and audit history.
- Counts use the latest recorded inference run per complaint/task (highest run ID). Earlier runs and audit events remain immutable. Attention totals count complaints, not tasks, and may overlap. Missing tasks and unsuccessful outcomes are distinct. The decision breakdown uses confirmed fields only; overrides count recorded events.
- Reference search is a bounded parameterised substring query, not a search over complaint descriptions. Queue pagination uses stable status, creation timestamp and ID ordering. Filters affect the queue, not the overall totals.
- Active staff and admins are authorised for the prototype-wide queue; students cannot inspect the staff workspace, even for their own complaints. The service independently checks the actor against the database, and uses read-only connections and a consistent read snapshot. Existing student views remain unchanged.

## Human oversight

Category and severity have one suggestion; department routing has up to three. Raw scores are shown to three decimal places for interpretation, not as calibrated probabilities of correctness. Successful results without extra flags still require staff confirmation. No suggestion is manufactured for missing or unsuccessful tasks. Displaying a recommendation does not confirm it, assign it or trigger model inference. This milestone intentionally exposes no write actions.

## Install and verify

Stop the local Flask server before copying the package. Extract into the existing StudentComplaintAI repository root, replacing the supplied files. Activate the existing virtual environment. Run:

```powershell
python -m application.VerifyStaffDashboard
git status --short
```

The verification runs existing authentication and student portal HTTP contract suites plus staff dashboard tests using isolated synthetic databases with stub inference. It reads only aggregate integrity information from the persistent database before and after and writes the report `results/staffDashboard/StaffDashboardVerification.json` only after all tests pass. This report is intentionally not bundled; generate it on the target machine. It records counts and test names, not complaint text, credentials or prediction examples. Use `--unit-only` for testing without persistent database inspection and without writing the report.

For a manual browser inspection, run the existing local Flask startup procedure, sign in using an already provisioned demo staff account, navigate to `http://127.0.0.1:5000/staff` and open the synthetic projector complaint. Verify that saved AI suggestions appear separately from confirmed decisions and that the complaint remains Pending Review. No additional account creation or credentials are supplied.

## Limitations and next milestone

This is a local synthetic research prototype; it is not a production complaint service. It does not test operational model accuracy, production authorisation boundaries or execute model inference. Automated checks use Flask's test client, not a browser renderer; manually inspect layout on the target machine. Staff approval/override, independent department selection, assignment, status progression, updates and recovery actions must be implemented and verified separately. No research data, independent test split, model weights or persistent complaint database are included in this package.

## Source baseline

- Student portal and web routes: https://github.com/AAlyZeroDay404/StudentComplaintAI/tree/80a75f7/application
- Database constraints: https://github.com/AAlyZeroDay404/StudentComplaintAI/blob/80a75f7/application/Schema.sql
- Model configuration: https://github.com/AAlyZeroDay404/StudentComplaintAI/blob/80a75f7/application/ModelRegistry.py
