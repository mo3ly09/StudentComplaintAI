"""StudentComplaintAI — local database foundation.

Initialise the versioned SQLite schema and optionally insert explicitly
synthetic fixtures. No research records or trained models are read. This
module provides connection and transaction helpers for the later web layer.
"""
from contextlib import contextmanager
from pathlib import Path
import argparse
import hashlib
import json
import secrets
import sqlite3
import string
import subprocess

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = Path(__file__).with_name('Schema.sql')
DATABASE = ROOT / 'data' / 'application' / 'StudentComplaintAI.sqlite3'
VERSION = 1
TABLES = ('Users', 'Categories', 'Departments', 'Complaints', 'ModelVersions',
          'InferenceRuns', 'Suggestions', 'ComplaintEvents', 'ComplaintUpdates')


def verifyPrivatePath():
    """Require Git exclusion before creating any persistent database file."""
    relative = DATABASE.relative_to(ROOT).as_posix()
    for suffix in ('', '-journal', '-wal', '-shm'):
        name = relative + suffix
        result = subprocess.run(['git', 'check-ignore', '-q', '--', name], cwd=ROOT)
        if result.returncode != 0:
            raise RuntimeError(f'Local database path is not ignored: {name}')
    tracked = subprocess.check_output(['git', 'ls-files', '--', 'data/application'], cwd=ROOT, text=True)
    if tracked.strip():
        raise RuntimeError('Database directory contains tracked files; investigate before continuing')


def connect(path=DATABASE, readOnly=False):
    """Open a connection with foreign-key checks and explicit transactions."""
    if sqlite3.sqlite_version_info < (3, 38, 0):
        raise RuntimeError('SQLite 3.38 or later is required for STRICT tables and JSON functions')
    path = Path(path).resolve()
    # Never accidentally create a database during a read-only check.
    location = path.as_uri() + '?mode=ro' if readOnly else str(path)
    connection = sqlite3.connect(location, uri=readOnly, isolation_level=None, timeout=5)
    try:
        connection.row_factory = sqlite3.Row
        connection.execute('PRAGMA foreign_keys=ON')
        if connection.execute('PRAGMA foreign_keys').fetchone()[0] != 1:
            raise RuntimeError('Foreign-key enforcement could not be enabled')
        return connection
    except Exception:
        connection.close()
        raise


@contextmanager
def transaction(connection):
    """Commit a complete operation, or roll back every change on failure."""
    connection.execute('BEGIN IMMEDIATE')
    try:
        yield connection
        connection.commit()
    except BaseException:
        connection.rollback()
        raise


def verifySchema(connection):
    """Refuse unknown migration versions or incomplete schemas."""
    version = connection.execute('PRAGMA user_version').fetchone()[0]
    tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")}
    if version != VERSION or tables != set(TABLES):
        raise RuntimeError('Database schema is missing, incomplete or has an unsupported version')
    return version


def initialise(path=DATABASE):
    """Apply migration 1 only to an empty database; never reset existing data."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with closingConnection(path) as connection:
        version = connection.execute('PRAGMA user_version').fetchone()[0]
        if version == 0:
            objects = connection.execute("SELECT count(*) FROM sqlite_master WHERE name NOT LIKE 'sqlite_%'").fetchone()[0]
            if objects:
                raise RuntimeError('Unversioned nonempty database; automatic migration refused')
            try:
                connection.executescript(SCHEMA.read_text(encoding='utf-8'))
            except BaseException:
                connection.rollback()
                raise
        verifySchema(connection)


@contextmanager
def closingConnection(path=DATABASE, readOnly=False):
    """Close connections deterministically, including after an exception."""
    connection = connect(path, readOnly)
    try:
        yield connection
    finally:
        connection.close()


def disabledPasswordHash():
    """Create a hash of a random, discarded password for a disabled fixture.

    The format is compatible with Werkzeug's PBKDF2 hash convention. These
    are not usable login credentials; provisioning belongs to the auth step.
    """
    salt = ''.join(secrets.choice(string.ascii_letters + string.digits) for _ in range(24))
    password = secrets.token_bytes(32)
    digest = hashlib.pbkdf2_hmac('sha256', password, salt.encode(), 600000).hex()
    return f'pbkdf2:sha256:600000${salt}${digest}'


def seedSynthetic(path=DATABASE):
    """Insert four disabled test identities and three invented submissions once."""
    with closingConnection(path) as connection:
        verifySchema(connection)
        with transaction(connection):
            if any(connection.execute(f'SELECT count(*) FROM {table}').fetchone()[0]
                   for table in ('Users', 'Complaints', 'ModelVersions', 'InferenceRuns', 'Suggestions', 'ComplaintEvents', 'ComplaintUpdates')):
                raise RuntimeError('Synthetic seed refused: database already contains application records')
            for name, role in [('demoStudentOne','student'), ('demoStudentTwo','student'), ('demoStaff','staff'), ('demoAdmin','admin')]:
                connection.execute('INSERT INTO Users(loginName,passwordHash,role,active) VALUES (?,?,?,0)', (name, disabledPasswordHash(), role))
            studentIds = {row['loginName']: row['userId'] for row in connection.execute('SELECT loginName,userId FROM Users')}
            fixtures = [('DEMO-001','demoStudentOne','Synthetic example: a classroom projector does not display slides.'),
                        ('DEMO-002','demoStudentTwo','Synthetic example: a test portal page fails to load.'),
                        ('DEMO-003','demoStudentOne','Synthetic example: a fictional fee statement needs clarification.')]
            for reference, login, description in fixtures:
                studentId = studentIds[login]
                complaintId = connection.execute('INSERT INTO Complaints(reference,studentId,description) VALUES (?,?,?)',
                    (reference,studentId,description)).lastrowid
                connection.execute('INSERT INTO ComplaintEvents(complaintId,actorId,eventType,newState,reason) VALUES (?,?,?,?,?)',
                    (complaintId,studentId,'Submitted','Submitted','Synthetic fixture created'))


def inspectDatabase(path=DATABASE):
    """Read only aggregate counts and SQLite integrity checks, never complaint text."""
    with closingConnection(path, readOnly=True) as connection:
        version = verifySchema(connection)
        integrity = [row[0] for row in connection.execute('PRAGMA integrity_check')]
        foreignKeyViolations = len(connection.execute('PRAGMA foreign_key_check').fetchall())
        if integrity != ['ok'] or foreignKeyViolations:
            raise RuntimeError('SQLite integrity checks failed')
        counts = {table: connection.execute(f'SELECT count(*) FROM {table}').fetchone()[0] for table in TABLES}
        return dict(SchemaVersion=version, SQLiteVersion=sqlite3.sqlite_version, IntegrityCheck='ok',
                    ForeignKeyViolations=foreignKeyViolations, TableCounts=counts,
                    DisabledUsers=connection.execute('SELECT count(*) FROM Users WHERE active=0').fetchone()[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', action='store_true', help='Explicitly insert synthetic disabled accounts and complaints once')
    args = parser.parse_args()
    verifyPrivatePath()
    initialise()
    if args.seed:
        seedSynthetic()
    print(json.dumps(inspectDatabase(), indent=4, allow_nan=False))


if __name__ == '__main__':
    main()
