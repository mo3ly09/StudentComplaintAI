# Administration dashboard and account management

## Purpose

The local research prototype now provides an administrator workspace and a
paginated account directory. The graphite and antique-gold design is
retained. The existing staff complaint workspace is accessible to
administrators through an explicit link. The dashboard contains account
totals and complaint workflow totals; it does not reinterpret model scores.

## Routes and controls

| Method | Route | Purpose |
|---|---|---|
| GET | /admin | Account and complaint aggregates |
| GET | /admin/users | Search, filter and paginate account summaries |
| GET | /admin/users/new | Create-account form |
| POST | /admin/users/new | Create an active student, staff or administrator |
| GET | /admin/users/&lt;userId&gt; | Account details |
| POST | /admin/users/&lt;userId&gt;/password | Reset active account password or enable disabled account with a new password |
| POST | /admin/users/&lt;userId&gt;/disable | Disable an active account after confirmation |

All routes are administrator-only. Role and session identity are derived
from the database and signed session. Mutation forms require the existing
session-bound CSRF token and exact, single-valued fields. The administrator
role, active flag and session stamp are rechecked inside each write
transaction. Account revisions are server-keyed HMACs incorporating account
state and open assignment counts. A changed revision rejects stale or
replayed changes; SQLite serialises writes.

New login names use 3–50 ASCII letters, digits, dots or hyphens, starting
with a letter; uniqueness is case-insensitive. Passwords must match and
contain 12–128 characters, not be blank or contain ASCII control characters.
The existing scrypt password-hash scheme is used, with random salts.
Password fields are never echoed back. The disable action discards a random
password and replaces the stored hash. Reset and enable also rotate the
hash, invalidating old sessions. Account lists and detail templates never
receive stored password hashes. The admin cannot disable or reset their
own account through the web interface, and disabling any account with
Assigned, In Progress or Resolved complaints is refused. The remaining
active administrator cannot be disabled through these routes. Other
administrators can be created and managed by an active administrator.
There is no registration, role editing, or deletion. Accounts, complaints,
AI evidence and complaint audit events remain linked and intact.

Schema version 1 is unchanged. The original seeded-account CLI remains
restricted to the four demo logins and is an independent local recovery
mechanism, not a web administration route. It does not enforce the new
web account lockout/assignment safeguards. Use it only deliberately.
A separate append-only **account-action** audit is not yet implemented;
existing complaint audit history is unchanged.

## Verification

From the project root in the existing Python virtual environment:

    python -m application.VerifyAdminManagement

This runs the 112 existing authentication, student portal, staff dashboard,
staff decision and lifecycle checks plus 27 administrator tests. It creates
temporary synthetic databases, uses a stub inference adapter for fixtures,
never accesses the research datasets or actual model artifacts, and
inspects the persistent database read-only using aggregate counts. The
result report is written only after all tests succeed:

    results/adminManagement/AdminManagementVerification.json

The verifier refuses to overwrite an existing evidence report. Use
`--unit-only` for subsequent test-only runs without persistent inspection
or an evidence file. The report records the actual software versions and
schema checksum in the environment where it was generated.

## Manual demonstration

Stop the previous server using Ctrl+C and launch it with the existing
environment secret using `python -m application.WebApp`. Sign in at
http://127.0.0.1:5000/login with the already configured demoAdmin username
and your local password. Do not share or screenshot credentials. Open
Manage accounts, inspect the current users, then create a synthetic
student account. Test disable/enable and password reset using only that
new synthetic account. Do not disable real or original demo identities.
The dashboard counts should reflect the operation; the complaint queue
and previously closed complaint must stay intact.

This is a synthetic local prototype, not a production deployment.
Administrator actions have no separate audit trail in this schema.
No real AI invocation, production security certification or browser
rendering assessment is performed by the automated verification.
