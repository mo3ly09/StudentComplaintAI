"""Read and manage synthetic local accounts using the existing schema.

All mutations recheck the authenticated administrator inside a write
transaction. Account revisions are keyed and cannot expose password hashes.
"""
import hashlib
import hmac
import json
import re

from werkzeug.security import generate_password_hash
from application import Database as db

ROLES = ('student', 'staff', 'admin')
STATES = ('All', 'Active', 'Disabled')
STATUSES = ('Submitted', 'Pending Review', 'Assigned', 'In Progress', 'Resolved', 'Closed')
PAGE_SIZE = 20
AUDIT_EVENTS = ('Created','Enabled','Disabled','PasswordReset','DisabledCredentialRotated')
AUDIT_SOURCES = ('WebAdministrator','LocalProvisioning')
SELECT_USER = """SELECT u.userId,u.loginName,u.role,u.active,u.createdAt,
    (SELECT count(*) FROM Complaints c WHERE c.assignedStaffId=u.userId
     AND c.status IN ('Assigned','In Progress','Resolved')) AS openAssignments
    FROM Users u"""


class AccessDenied(Exception):
    pass


class NotFound(Exception):
    pass


class Conflict(Exception):
    pass


def requireAdmin(connection, actorId, stamp, key):
    actor = connection.execute('SELECT role,active,passwordHash FROM Users WHERE userId=?', (actorId,)).fetchone()
    if (not actor or actor['role'] != 'admin' or not actor['active']
            or not isinstance(stamp, str)
            or not hmac.compare_digest(stamp, hmac.new(key.encode(), actor['passwordHash'].encode(), hashlib.sha256).hexdigest())):
        raise AccessDenied()


def revision(row, key):
    encoded = json.dumps([row['userId'], row['loginName'], row['role'], row['active'],
                          row['passwordHash'], row['openAssignments']], ensure_ascii=False).encode()
    return hmac.new(key.encode(), b'admin-account-revision:' + encoded, hashlib.sha256).hexdigest()


def target(connection, userId):
    if type(userId) is not int or not 1 <= userId <= 2**63-1:
        raise NotFound()
    row = connection.execute(SELECT_USER.replace('u.createdAt,', 'u.createdAt,u.passwordHash,') +
                             ' WHERE u.userId=?', (userId,)).fetchone()
    if not row:
        raise NotFound()
    return row


def checkRevision(row, supplied, key):
    if not isinstance(supplied, str) or not re.fullmatch(r'[0-9a-f]{64}', supplied):
        raise ValueError('Invalid account revision')
    if not hmac.compare_digest(revision(row, key), supplied):
        raise Conflict('Account state changed. Reload the account before trying again.')


def passwordHash(password, confirmation):
    if (not isinstance(password, str) or not 12 <= len(password) <= 128
            or not password.strip() or any(ord(c) < 32 or ord(c) == 127 for c in password)
            or password != confirmation):
        raise ValueError('Enter matching passwords containing 12 to 128 characters without control characters.')
    return generate_password_hash(password, method='scrypt:32768:8:1')


def dashboard(path, actorId, stamp, key):
    with db.closingConnection(path, readOnly=True) as connection:
        connection.execute('BEGIN')
        requireAdmin(connection, actorId, stamp, key)
        grouped = {(r['role'], r['active']): r['total'] for r in connection.execute(
            'SELECT role,active,count(*) AS total FROM Users GROUP BY role,active')}
        counts = [{'role': role, 'active': grouped.get((role,1),0), 'disabled': grouped.get((role,0),0)}
                  for role in ROLES]
        complaintCounts = {r['status']: r['total'] for r in connection.execute(
            'SELECT status,count(*) AS total FROM Complaints GROUP BY status')}
        connection.commit()
    active = sum(r['active'] for r in counts)
    disabled = sum(r['disabled'] for r in counts)
    return dict(totalUsers=active+disabled, activeUsers=active, disabledUsers=disabled,
                roleCounts=counts, totalComplaints=sum(complaintCounts.values()),
                statusCounts=[{'status': s, 'total': complaintCounts.get(s,0)} for s in STATUSES])


def users(path, actorId, stamp, key, role='All', state='All', search='', page=1):
    if (role not in ('All', *ROLES) or state not in STATES or not isinstance(search,str)
            or len(search)>100 or any(ord(c)<32 or ord(c)==127 for c in search)
            or type(page) is not int or not 1<=page<=999999):
        raise ValueError('Invalid filters')
    search = search.strip()
    where = ' WHERE 1=1'
    values = []
    if role != 'All':
        where += ' AND u.role=?'
        values.append(role)
    if state != 'All':
        where += ' AND u.active=?'
        values.append(int(state=='Active'))
    if search:
        where += ' AND instr(lower(u.loginName),lower(?))>0'
        values.append(search)
    with db.closingConnection(path, readOnly=True) as connection:
        connection.execute('BEGIN')
        requireAdmin(connection, actorId, stamp, key)
        total = connection.execute('SELECT count(*) FROM Users u'+where, values).fetchone()[0]
        pages = max(1, (total+PAGE_SIZE-1)//PAGE_SIZE)
        if page > pages:
            raise ValueError('Page exceeds available results')
        rows = connection.execute(SELECT_USER+where+' ORDER BY u.loginName COLLATE NOCASE,u.userId LIMIT ? OFFSET ?',
                                  [*values,PAGE_SIZE,(page-1)*PAGE_SIZE]).fetchall()
        connection.commit()
    return dict(accounts=rows, matching=total, page=page, pages=pages, role=role,
                state=state, search=search, roles=ROLES, states=STATES)


def account(path, actorId, stamp, key, userId):
    with db.closingConnection(path, readOnly=True) as connection:
        connection.execute('BEGIN')
        requireAdmin(connection, actorId, stamp, key)
        row = target(connection, userId)
        token = revision(row,key)
        connection.commit()
    data = {column:row[column] for column in row.keys() if column!='passwordHash'}
    return dict(account=data, revision=token, ownAccount=userId==actorId)


def create(path, actorId, stamp, key, loginName, role, password, confirmation):
    if not isinstance(loginName,str) or not re.fullmatch(r'[A-Za-z][A-Za-z0-9.-]{2,49}',loginName):
        raise ValueError('Login name must start with a letter and contain 3 to 50 letters, digits, dots or hyphens.')
    if role not in ROLES:
        raise ValueError('Choose a valid role.')
    with db.closingConnection(path) as connection, db.transaction(connection):
        requireAdmin(connection, actorId, stamp, key)
        if connection.execute('SELECT 1 FROM Users WHERE loginName=?',(loginName,)).fetchone():
            raise Conflict('That login name is already in use.')
        value = passwordHash(password,confirmation)
        userId = connection.execute('INSERT INTO Users(loginName,role,passwordHash,active) VALUES (?,?,?,1)',
                                  (loginName,role,value)).lastrowid
        db.recordAccountEvent(connection,actorId,userId,'Created',None,'WebAdministrator')
        return userId


def disable(path, actorId, stamp, key, userId, supplied):
    with db.closingConnection(path) as connection, db.transaction(connection):
        requireAdmin(connection, actorId, stamp, key)
        row = target(connection,userId)
        checkRevision(row,supplied,key)
        if userId == actorId:
            raise Conflict('You cannot disable your own administrator account.')
        if not row['active']:
            raise Conflict('This account is already disabled.')
        if row['role']=='admin' and connection.execute("SELECT count(*) FROM Users WHERE role='admin' AND active=1").fetchone()[0]<=1:
            raise Conflict('At least one administrator must remain active.')
        if row['openAssignments']:
            raise Conflict('This account has complaints awaiting completion. Finish or reopen those complaints before disabling it.')
        connection.execute('UPDATE Users SET active=0,passwordHash=? WHERE userId=?',
                           (db.disabledPasswordHash(),userId))
        db.recordAccountEvent(connection,actorId,userId,'Disabled',row['active'],'WebAdministrator')


def setPassword(path, actorId, stamp, key, userId, supplied, action, password, confirmation):
    if action not in ('reset','enable'):
        raise ValueError('Invalid password action')
    with db.closingConnection(path) as connection, db.transaction(connection):
        requireAdmin(connection,actorId,stamp,key)
        row = target(connection,userId)
        checkRevision(row,supplied,key)
        if userId==actorId:
            raise Conflict('Use another administrator or the local demo provisioning utility for your own password.')
        if bool(row['active']) != (action=='reset'):
            raise Conflict('Account state does not permit this action.')
        value = passwordHash(password,confirmation)
        connection.execute('UPDATE Users SET active=1,passwordHash=? WHERE userId=?',(value,userId))
        db.recordAccountEvent(connection,actorId,userId,'PasswordReset' if action=='reset' else 'Enabled',row['active'],'WebAdministrator')


def audit(path, actorId, stamp, key, event='All', source='All', search='', page=1):
    """Read a bounded, filtered page of account history; do not access hashes."""
    if (event not in ('All',*AUDIT_EVENTS) or source not in ('All',*AUDIT_SOURCES)
            or not isinstance(search,str) or len(search)>100
            or any(ord(c)<32 or ord(c)==127 for c in search)
            or type(page) is not int or not 1<=page<=999999):
        raise ValueError('Invalid audit filters')
    search=search.strip()
    where=' WHERE 1=1'
    values=[]
    if event!='All':
        where+=' AND eventType=?'
        values.append(event)
    if source!='All':
        where+=' AND source=?'
        values.append(source)
    if search:
        where+=" AND (instr(lower(targetLoginName),lower(?))>0 OR instr(lower(coalesce(actorLoginName,'')),lower(?))>0)"
        values.extend((search,search))
    with db.closingConnection(path,readOnly=True) as connection:
        connection.execute('BEGIN')
        requireAdmin(connection,actorId,stamp,key)
        total=connection.execute('SELECT count(*) FROM AccountEvents'+where,values).fetchone()[0]
        pages=max(1,(total+PAGE_SIZE-1)//PAGE_SIZE)
        if page>pages:
            raise ValueError('Page exceeds available results')
        events=connection.execute("""SELECT accountEventId,actorLoginName,targetId,targetLoginName,targetRole,
            eventType,source,oldActive,newActive,createdAt FROM AccountEvents"""+where+
            ' ORDER BY accountEventId DESC LIMIT ? OFFSET ?',[*values,PAGE_SIZE,(page-1)*PAGE_SIZE]).fetchall()
        connection.commit()
    return dict(events=events,matching=total,page=page,pages=pages,event=event,source=source,search=search,
                eventOptions=AUDIT_EVENTS,sourceOptions=AUDIT_SOURCES)
