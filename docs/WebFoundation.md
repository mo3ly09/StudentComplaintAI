# Web and authentication foundation

## Scope

StudentComplaintAI is a local research prototype using the existing schema version 1. This milestone creates a Flask application factory, read-only role-specific workspaces, ownership-protected student complaint pages, and a local synthetic account provisioning command. It does not load research datasets or models, create complaints, assign departments or change complaint status. The later student and staff portal milestones will implement those features.

## Setup

From the project root in the activated virtual environment:

```powershell
python -m pip install -r application/RequirementsWeb.txt
python -m pip check
python -m application.VerifyWebApp
```

Use the existing seeded database; do not repeat `--seed`. Tests use independent copies of a temporary synthetic database and inspect only aggregate persistent database metadata read-only. Test output is written to `results/webFoundation/WebVerification.json` only on success.

After successful verification, provision test accounts interactively, one at a time:

```powershell
python -m application.Accounts demoStudentOne
python -m application.Accounts demoStudentTwo
python -m application.Accounts demoStaff
python -m application.Accounts demoAdmin
```

Use unique synthetic passwords of 12–128 characters; do not share them or reuse real account passwords. Input is hidden by the terminal and only hashes are persisted. The command cannot create accounts or change their roles. To disable a fixture use `python -m application.Accounts demoStudentOne --disable`.

Start the local application in the same PowerShell terminal:

```powershell
$env:STUDENTCOMPLAINTSECRET = python -c "import secrets; print(secrets.token_urlsafe(48))"
python -m application.WebApp
```

Open `http://127.0.0.1:5000/`. The secret is process-local; never print or commit it. A restart with a different key invalidates existing browser sessions. Stop the server with Ctrl+C. Use only loopback, with synthetic content.

## Security boundaries

- Scrypt password hashes; parameterised database queries and generic invalid-credential responses. Provisioning restricted to the four original demonstration accounts. No public registration or browser role modification.
- Signed Flask cookie session, no plaintext credentials or complaint text stored in the session. Database-derived identity, active status and password-hash stamp rechecked on every request. Session cleared and CSRF token rotated on login; logout via POST. Password reset and disabling invalidate older sessions.
- Session-bound CSRF token required for state-changing requests, including login/logout. HTTP-only SameSite=Lax cookie, 30-minute signed session lifetime. Secure cookie flag is intentionally disabled for local HTTP; HTTPS and Secure cookies are mandatory before any network deployment.
- Only loopback hosts trusted; built-in development server binds to 127.0.0.1, debug/reloader off. CSP, clickjacking protection, no-store and content-type protections, request size limit, process-wide login throttling (10 attempts/minute). The throttle is global to this process and not production-grade.
- Student pages query both reference and authenticated owner; another student's complaint returns 404. Only Student-visible updates are exposed. Staff can access aggregate counts, administrators can access staff and administrator workspaces. No role is trusted from request input.

## Acceptance and limitations

Automated Flask test-client checks cover anonymous access, role boundaries, ownership, internal note filtering, login and logout, password reset/disable, CSRF, headers, untrusted Host, request size, throttling, and fixture provisioning. Verify actual execution before reporting tests as passed. These checks do not establish production security: signed cookie logout does not centrally revoke a copied cookie; rate limiting is not distributed; TLS, MFA, a production WSGI server, real identity management and external security review are not implemented. No real student data should be entered. Human staff confirmation and the frozen model policies are unchanged.

References: Flask security documentation (https://flask.palletsprojects.com/en/stable/web-security/), Flask configuration documentation (https://flask.palletsprojects.com/en/stable/config/), and the existing database foundation schema.
