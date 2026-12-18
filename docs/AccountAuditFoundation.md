# Account audit foundation (schema version 2)

## Scope

Administrator account creation, password reset, deactivation and reactivation
now write a separate append-only account audit event in the **same SQLite
transaction** as the successful account change. The original demo-account
provisioning CLI also records successful changes. The WebAdministrator source
identifies the authenticated administrator using their database user ID and
login name. LocalProvisioning identifies the CLI path, but does not assert
that an application user operated the terminal. A rotation of credentials
for an already disabled demo account has its own event type.

The audit contains the event ID, UTC timestamp, source, event type, actor
identity where available, target ID and login name, target role, prior
active state and resulting active state. It does **not** contain passwords,
password hashes, session identifiers, tokens, complaint text or model data.
Existing complaint history, research artifacts and recommendation evidence
are not changed. Pre-migration activity is not backfilled.

The /admin/audit route requires an active administrator. It supports event
and source filtering, literal account/administrator login name search
and pagination. Account detail pages link to a filtered search. Audit
events cannot be updated, deleted or replaced through normal database
connections while the schema protections are installed. Successful
changes are rolled back if the corresponding audit insert fails. Rejected
or invalid requests do not create success events.

## Migration and verification

This is a forward-only migration, not a database reset. The original
Schema.sql is unchanged; AccountAuditMigration.sql adds the new table,
indexes and protection triggers, and sets user_version to 2.

1. Verify the preceding administration milestone has been committed.
2. Stop the local web server and close any other process writing the database.
3. Extract the package directly into the existing StudentComplaintAI directory.
4. Run `python -m application.Database --migrate`.
   The command requires the existing database, verifies Git privacy protection,
   creates a separate uniquely named version-1 SQLite backup in data/application,
   verifies the backup's schema and integrity, and applies migration 2 in a
   transaction. The original database is never reseeded. The backup and its
   potential sidecars must be Git-ignored or migration is refused. The backup
   contains private local application records and credentials hashes and must
   remain local. A successful migration prints the backup path, schema version,
   table counts and integrity result. A failed migration retains a verified
   backup if already created; it never automatically restores or deletes the
   existing database. Repeating the CLI when already at version 2 performs no
   further migration.
5. Run `python -m application.VerifyAccountAudit`. The script runs all
   covered previous database, workflow, authentication, portal, staff decision,
   lifecycle and administration suites, plus migration and account audit tests.
   It uses isolated synthetic fixtures and stub model adapters. The persistent
   database is inspected read-only for aggregate state and integrity.
   No actual inference, research input or independent test set is accessed.
   results/accountAudit/AccountAuditVerification.json is exported only after
   all tests succeed. Use --unit-only for repeat test runs without report or
   persistent inspection. Retain historical verification reports.
6. Confirm `git ls-files -- models data/processed data/application` shows no
   tracked private files. Do not stage any SQLite database or backup.

Existing version-1 databases are deliberately refused by current application
startup until explicitly migrated. Newly created empty databases initialise
both schema versions. The CLI is still only for the four seeded identities
and is a local recovery/provisioning mechanism; unlike the web administration
interface, it is not subject to the web self-disable/assignment safeguards.

## Manual demonstration

Start the website using the existing environment secret. Log in as demoAdmin,
open Account audit, then manage an invented, disposable student account.
Disable and re-enable it (with a new password), and confirm that the audit
page shows the new event, the acting demoAdmin, the target, the transition
and timestamp. Filter by the target's username. Never screenshot or share
passwords. Existing pre-migration transactions are not displayed as audit
events; this is expected.

## Limitations

This is scoped local application auditing, not a tamper-evident or
cryptographically chained log. Direct database maintenance and initial
synthetic seeding are outside its automatic coverage. A person with
filesystem/database-owner access can bypass database protections.
Authentication failures and uncommitted/denied mutations are not success
events in this log. No production deployment, real model inference or
browser-rendering tests form part of the automated verification. The
migration is tested on temporary synthetic legacy databases; the included
code has not been run against the user's actual persistent database.
