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
AUDIT_MIGRATION = Path(__file__).with_name('AccountAuditMigration.sql')
VERSION = 2
LEGACY_TABLES = ('Users', 'Categories', 'Departments', 'Complaints', 'ModelVersions',
          'InferenceRuns', 'Suggestions', 'ComplaintEvents', 'ComplaintUpdates')
TABLES = (*LEGACY_TABLES, 'AccountEvents')
AUDIT_TRIGGERS = {'AccountEventsGuard','AccountEventsNoUpdate','AccountEventsNoDelete'}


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
        connection.execute('PRAGMA recursive_triggers=ON')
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


def verifySchema(connection, expectedVersion=VERSION):
    """Refuse unknown migration versions or incomplete schemas."""
    version = connection.execute('PRAGMA user_version').fetchone()[0]
    tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")}
    expected = LEGACY_TABLES if expectedVersion==1 else TABLES
    if expectedVersion not in (1,VERSION) or version != expectedVersion or tables != set(expected):
        raise RuntimeError('Database schema is missing, incomplete or has an unsupported version')
    if version==VERSION:
        triggers = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='trigger' AND tbl_name='AccountEvents'")}
        if triggers!=AUDIT_TRIGGERS:
            raise RuntimeError('Account audit schema protection is incomplete')
    return version


def checkIntegrity(connection):
    if [row[0] for row in connection.execute('PRAGMA integrity_check')]!=['ok'] or connection.execute('PRAGMA foreign_key_check').fetchone():
        raise RuntimeError('SQLite integrity checks failed')


def applyAuditMigration(connection):
    """Execute statement by statement; executescript would implicitly commit."""
    verifySchema(connection,1)
    statement=''
    for line in AUDIT_MIGRATION.read_text(encoding='utf-8').splitlines(keepends=True):
        statement+=line
        if sqlite3.complete_statement(statement):
            connection.execute(statement)
            statement=''
    if statement.strip():
        raise RuntimeError('Incomplete migration statement')
    verifySchema(connection)
    checkIntegrity(connection)


def migrateAccountAudit(path, backupPath):
    """Upgrade v1 with a verified private backup while blocking other writers."""
    path=Path(path).resolve()
    backupPath=Path(backupPath).resolve()
    if not path.is_file() or path==backupPath:
        raise RuntimeError('Existing database and a separate backup path are required')
    with closingConnection(path) as connection, transaction(connection):
        verifySchema(connection,1)
        checkIntegrity(connection)
        # A second read-only connection can take a consistent SQLite backup
        # while this connection holds the RESERVED writer lock.
        backupPath.parent.mkdir(parents=True,exist_ok=True)
        with backupPath.open('xb'):
            pass
        try:
            with closingConnection(path,readOnly=True) as source, closingConnection(backupPath) as backup:
                source.backup(backup)
                verifySchema(backup,1)
                checkIntegrity(backup)
        except BaseException:
            backupPath.unlink(missing_ok=True)
            raise
        applyAuditMigration(connection)


def initialise(path=DATABASE):
    """Create current schema for an empty database; existing v1 needs explicit migration."""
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
                with transaction(connection):
                    applyAuditMigration(connection)
            except BaseException:
                connection.rollback()
                raise
        elif version==1:
            raise RuntimeError('Existing version 1 database: run python -m application.Database --migrate')
        verifySchema(connection)


def recordAccountEvent(connection, actorId, targetId, eventType, oldActive, source):
    """Persist only non-secret metadata inside the caller's write transaction."""
    if not connection.in_transaction:
        raise RuntimeError('Account event requires a transaction')
    target = connection.execute('SELECT loginName,role,active FROM Users WHERE userId=?',(targetId,)).fetchone()
    actor = connection.execute('SELECT loginName FROM Users WHERE userId=?',(actorId,)).fetchone() if actorId is not None else None
    if not target or (actorId is not None and not actor):
        raise RuntimeError('Account event identity not found')
    connection.execute("""INSERT INTO AccountEvents(actorId,actorLoginName,targetId,targetLoginName,targetRole,
        source,eventType,oldActive,newActive) VALUES (?,?,?,?,?,?,?,?,?)""",
        (actorId,actor['loginName'] if actor else None,targetId,target['loginName'],target['role'],
         source,eventType,oldActive,target['active']))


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
                   for table in ('Users', 'Complaints', 'ModelVersions', 'InferenceRuns', 'Suggestions', 'ComplaintEvents', 'ComplaintUpdates', 'AccountEvents')):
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
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--seed', action='store_true', help='Explicitly insert synthetic disabled accounts and complaints once')
    group.add_argument('--migrate', action='store_true', help='Upgrade an existing v1 database with a private backup')
    args = parser.parse_args()
    verifyPrivatePath()
    if args.migrate:
        if not DATABASE.is_file():
            raise RuntimeError('No existing database to migrate')
        with closingConnection(DATABASE,readOnly=True) as connection:
            current=connection.execute('PRAGMA user_version').fetchone()[0]
        if current==VERSION:
            print('Database is already schema version 2; no migration performed.')
        else:
            backup=DATABASE.with_name('StudentComplaintAI.before-v2-'+secrets.token_hex(8)+'.sqlite3')
            for suffix in ('','-journal','-wal','-shm'):
                relative=backup.relative_to(ROOT).as_posix()+suffix
                if subprocess.run(['git','check-ignore','-q','--',relative],cwd=ROOT).returncode:
                    raise RuntimeError('Migration refused: backup path or sidecar is not Git-ignored')
            migrateAccountAudit(DATABASE,backup)
            print('Verified private backup:',backup.relative_to(ROOT).as_posix())
    else:
        initialise()
    if args.seed:
        seedSynthetic()
    print(json.dumps(inspectDatabase(), indent=4, allow_nan=False))


if __name__ == '__main__':
    main()
