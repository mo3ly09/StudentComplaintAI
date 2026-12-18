"""Verify version-2 migration and account audit using only synthetic fixtures."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path
import platform
import re
import secrets
import shutil
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from werkzeug.datastructures import MultiDict

from application import Accounts, AdminService, Database as db, ModelRegistry as reg, WebApp
from application import VerifyAdminManagement, VerifyDatabase, VerifyComplaintWorkflow as workflow
from application import VerifyWebApp, VerifyStudentPortal as portal, VerifyStaffDashboard
from application import VerifyStaffDecision, VerifyComplaintLifecycle

OUTPUT=db.ROOT/'results/accountAudit/AccountAuditVerification.json'
AUDIT='/admin/audit'
NEW='/admin/users/new'


def rows(path,sql,args=()):
    with db.closingConnection(path,readOnly=True) as connection:
        return [dict(row) for row in connection.execute(sql,args)]


def legacySnapshot(path):
    return {table:rows(path,'SELECT * FROM '+table+' ORDER BY rowid') for table in db.LEGACY_TABLES}


class MigrationTests(unittest.TestCase):
    def setUp(self):
        self.folder=tempfile.TemporaryDirectory(prefix='accountAuditMigration')
        self.addCleanup(self.folder.cleanup)
        self.path=Path(self.folder.name)/'Legacy.sqlite3'
        self.backup=Path(self.folder.name)/'Backup.sqlite3'
        with db.closingConnection(self.path) as connection:
            connection.executescript(db.SCHEMA.read_text(encoding='utf-8'))
            with db.transaction(connection):
                for name,role in (('fictionalStudent','student'),('fictionalStaff','staff'),('fictionalAdmin','admin')):
                    connection.execute('INSERT INTO Users(loginName,role,passwordHash,active) VALUES (?,?,?,1)',
                                       (name,role,'synthetic-not-usable'))
                connection.execute("INSERT INTO Complaints(reference,studentId,description) VALUES ('AUDIT-FIXTURE',1,'Invented legacy complaint')")
                connection.execute("INSERT INTO ComplaintEvents(complaintId,actorId,eventType,reason) VALUES (1,1,'Submitted','Synthetic fixture')")
                connection.execute("UPDATE Complaints SET status='Pending Review' WHERE complaintId=1")
                connection.execute("UPDATE Complaints SET status='Assigned',confirmedCategoryId=1,confirmedSeverity='Low',confirmedDepartmentId=1,assignedStaffId=2 WHERE complaintId=1")
                connection.execute("INSERT INTO ComplaintUpdates(complaintId,authorId,visibility,message) VALUES (1,2,'Student','Synthetic update')")
                connection.execute("INSERT INTO ModelVersions(task,name,artifactFingerprint,configurationJson) VALUES ('Category','Synthetic model',?,'{}')",('a'*64,))
                connection.execute("INSERT INTO InferenceRuns(complaintId,modelVersionId,outcome,maximumScore,reviewFlag,latencyMs) VALUES (1,1,'Success',.8,0,1)")
                connection.execute("INSERT INTO Suggestions(inferenceRunId,rank,label,score) VALUES (1,1,'Academic',.8)")

    def testMigrationPreservesEveryLegacyTableAndCreatesBackup(self):
        before=legacySnapshot(self.path)
        db.migrateAccountAudit(self.path,self.backup)
        self.assertEqual(before,legacySnapshot(self.path))
        self.assertEqual(before,legacySnapshot(self.backup))
        with db.closingConnection(self.backup,readOnly=True) as connection:
            self.assertEqual(db.verifySchema(connection,1),1)
            db.checkIntegrity(connection)
        self.assertEqual(db.inspectDatabase(self.path)['SchemaVersion'],2)
        self.assertEqual(db.inspectDatabase(self.path)['TableCounts']['AccountEvents'],0)

    def testNoImplicitUpgrade(self):
        with self.assertRaises(RuntimeError):
            db.initialise(self.path)
        with db.closingConnection(self.path,readOnly=True) as connection:
            self.assertEqual(db.verifySchema(connection,1),1)

    def testBackupCannotOverwrite(self):
        self.backup.write_bytes(b'existing synthetic backup')
        before=legacySnapshot(self.path)
        with self.assertRaises(FileExistsError):
            db.migrateAccountAudit(self.path,self.backup)
        self.assertEqual(self.backup.read_bytes(),b'existing synthetic backup')
        self.assertEqual(legacySnapshot(self.path),before)

    def testMigrationFailureRollsBackAndPreservesBackup(self):
        bad=Path(self.folder.name)/'Broken.sql'
        bad.write_text('CREATE TABLE AccountEvents(bad TEXT);\nTHIS IS INVALID;\n',encoding='utf-8')
        before=legacySnapshot(self.path)
        with patch.object(db,'AUDIT_MIGRATION',bad),self.assertRaises(sqlite3.Error):
            db.migrateAccountAudit(self.path,self.backup)
        with db.closingConnection(self.path,readOnly=True) as connection:
            self.assertEqual(db.verifySchema(connection,1),1)
        self.assertEqual(legacySnapshot(self.path),before)
        self.assertEqual(legacySnapshot(self.backup),before)

    def testSecondMigrationRefusedWithoutNewBackup(self):
        db.migrateAccountAudit(self.path,self.backup)
        another=self.backup.with_name('Another.sqlite3')
        with self.assertRaises(RuntimeError):
            db.migrateAccountAudit(self.path,another)
        self.assertFalse(another.exists())

    def testUnknownVersionRejected(self):
        with db.closingConnection(self.path) as connection:
            connection.execute('PRAGMA user_version=99')
        with self.assertRaises(RuntimeError):
            db.migrateAccountAudit(self.path,self.backup)
        self.assertFalse(self.backup.exists())

    def testFreshSchemaAndIdempotentInitialisation(self):
        fresh=self.backup
        db.initialise(fresh)
        db.initialise(fresh)
        info=db.inspectDatabase(fresh)
        self.assertEqual(info['SchemaVersion'],2)
        self.assertEqual(info['TableCounts']['AccountEvents'],0)

    def testMissingAuditProtectionRefused(self):
        db.migrateAccountAudit(self.path,self.backup)
        with db.closingConnection(self.path) as connection:
            connection.execute('DROP TRIGGER AccountEventsNoDelete')
            with self.assertRaises(RuntimeError):
                db.verifySchema(connection)


class AuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder=tempfile.TemporaryDirectory(prefix='accountAudit')
        cls.addClassCleanup(cls.folder.cleanup)
        cls.base=Path(cls.folder.name)/'Base.sqlite3'
        cls.password=secrets.token_urlsafe(24)
        portal.buildFixture(cls.base,cls.password)

    def setUp(self):
        self.path=Path(self.folder.name)/f'{self._testMethodName}.sqlite3'
        shutil.copyfile(self.base,self.path)
        self.key=secrets.token_urlsafe(48)
        self.newPassword=secrets.token_urlsafe(24)
        self.stub=workflow.StubInference()
        self.app=WebApp.createApp(self.path,secretKey=self.key,testing=True,inferenceService=self.stub)
        self.client=self.app.test_client()

    def login(self,name='demoAdmin',client=None):
        self.assertEqual(portal.signIn(client or self.client,name,self.password).status_code,200)

    def events(self):
        return rows(self.path,'SELECT * FROM AccountEvents ORDER BY accountEventId')

    def webEvents(self):
        return [event for event in self.events() if event['source']=='WebAdministrator']

    def createForm(self,**overrides):
        data=dict(csrf=portal.getToken(self.client,NEW),loginName='syntheticAuditStudent',role='student',
                  newPassword=self.newPassword,confirmPassword=self.newPassword)
        data.update(overrides)
        return data

    def create(self):
        response=self.client.post(NEW,data=self.createForm())
        self.assertEqual(response.status_code,303)
        return int(response.headers['Location'].rsplit('/',1)[-1])

    def form(self,userId,operation,**overrides):
        url=f'/admin/users/{userId}'
        response=self.client.get(url)
        revision=re.search(r'name="revision" value="([0-9a-f]{64})"',response.get_data(as_text=True)).group(1)
        data=dict(csrf=portal.getToken(self.client,url),revision=revision)
        if operation=='disable':
            data['acknowledged']='yes'
        else:
            data.update(action=operation,newPassword=self.newPassword,confirmPassword=self.newPassword)
        data.update(overrides)
        return url+('/disable' if operation=='disable' else '/password'),data

    def action(self,userId,operation,**overrides):
        url,data=self.form(userId,operation,**overrides)
        return self.client.post(url,data=data)

    def testAllSuccessfulWebActionsRecorded(self):
        self.login()
        userId=self.create()
        for operation in ('reset','disable','enable'):
            self.assertEqual(self.action(userId,operation).status_code,303)
        events=self.webEvents()
        self.assertEqual([event['eventType'] for event in events],['Created','PasswordReset','Disabled','Enabled'])
        self.assertEqual([(event['oldActive'],event['newActive']) for event in events],[(None,1),(1,1),(1,0),(0,1)])
        for event in events:
            self.assertEqual((event['actorId'],event['actorLoginName'],event['targetId'],event['targetLoginName'],event['targetRole']),
                             (4,'demoAdmin',userId,'syntheticAuditStudent','student'))

    def testLocalProvisioningProvenance(self):
        Accounts.provision(self.path,'demoStudentOne',disable=True)
        Accounts.provision(self.path,'demoStudentOne',disable=True)
        Accounts.provision(self.path,'demoStudentOne',self.newPassword)
        Accounts.provision(self.path,'demoStudentOne',self.password)
        events=self.events()[-4:]
        self.assertEqual([e['eventType'] for e in events],['Disabled','DisabledCredentialRotated','Enabled','PasswordReset'])
        self.assertTrue(all(e['source']=='LocalProvisioning' and e['actorId'] is None and e['actorLoginName'] is None for e in events))

    def testAdminCanReadSearchAndFilter(self):
        self.login()
        self.create()
        response=self.client.get(AUDIT+'?event=Created&source=WebAdministrator&q=syntheticaudit')
        self.assertEqual(response.status_code,200)
        self.assertIn(b'1 matching event',response.data)
        self.assertIn(b'syntheticAuditStudent',response.data)
        self.assertIn(b'demoAdmin',response.data)
        self.assertIn(b'Account created',response.data)
        self.assertIn(b'No account events match',self.client.get(AUDIT+'?q=%25').data)
        self.assertEqual(response.headers['Cache-Control'],'no-store')

    def testAnonymousAndNonAdminDenied(self):
        self.assertEqual(self.client.get(AUDIT).status_code,302)
        for name in ('demoStudentOne','demoStaff'):
            client=self.app.test_client()
            self.login(name,client)
            self.assertEqual(client.get(AUDIT).status_code,403)

    def testAuditGetOnly(self):
        self.login()
        self.assertEqual(self.client.post(AUDIT,data={'csrf':portal.getToken(self.client,'/admin')}).status_code,405)

    def testInvalidFiltersRejected(self):
        self.login()
        for query in ('event=Fake','source=Fake','page=0','page=999999','page=abc','q=x&q=y','extra=x','q=%00'):
            self.assertEqual(self.client.get(AUDIT+'?'+query).status_code,400)

    def testAuditPagination(self):
        self.login()
        with db.closingConnection(self.path) as connection,db.transaction(connection):
            for _ in range(22):
                db.recordAccountEvent(connection,None,1,'PasswordReset',1,'LocalProvisioning')
        first=self.client.get(AUDIT)
        second=self.client.get(AUDIT+'?page=2')
        self.assertIn(b'Page 1 of 2',first.data)
        self.assertIn(b'Page 2 of 2',second.data)
        self.assertIn(b'Event 26',first.data)
        self.assertNotIn(b'Event 26',second.data)

    def testNoCredentialsInAuditTableOrHtml(self):
        self.login()
        self.create()
        hashes=[r['passwordHash'] for r in rows(self.path,'SELECT passwordHash FROM Users')]
        serialized=json.dumps(self.events())
        data=self.client.get(AUDIT).get_data(as_text=True)
        for secret in (*hashes,self.password,self.newPassword,self.key):
            self.assertNotIn(secret,serialized)
            self.assertNotIn(secret,data)
        for column in self.events()[0]:
            self.assertNotIn('passwordhash',column.lower())

    def testFailedCreateNoEvent(self):
        self.login()
        self.create()
        before=self.events()
        self.assertEqual(self.client.post(NEW,data=self.createForm()).status_code,409)
        self.assertEqual(self.client.post(NEW,data=self.createForm(loginName='!')).status_code,400)
        self.assertEqual(self.events(),before)

    def testCsrfAndDuplicateFieldsNoEvent(self):
        self.login()
        before=self.events()
        self.assertEqual(self.client.post(NEW,data=self.createForm(csrf='bad')).status_code,400)
        form=self.createForm()
        self.assertEqual(self.client.post(NEW,data=MultiDict([*form.items(),('role','admin')])).status_code,400)
        self.assertEqual(before,self.events())

    def testStaleFormCannotCreateDuplicateEvent(self):
        self.login()
        url,data=self.form(1,'reset')
        self.assertEqual(self.client.post(url,data=data).status_code,303)
        self.assertEqual(self.client.post(url,data=data).status_code,409)
        self.assertEqual(len(self.webEvents()),1)

    def testRejectedPasswordChangeNoEvent(self):
        self.login()
        before=self.events()
        self.assertEqual(self.action(1,'reset',newPassword='short',confirmPassword='short').status_code,400)
        self.assertEqual(before,self.events())

    def testCreateRollsBackWhenAuditFails(self):
        self.login()
        before=rows(self.path,'SELECT * FROM Users')
        with patch.object(db,'recordAccountEvent',side_effect=RuntimeError('Synthetic failure')):
            self.assertEqual(self.client.post(NEW,data=self.createForm()).status_code,503)
        self.assertEqual(before,rows(self.path,'SELECT * FROM Users'))
        self.assertEqual(self.webEvents(),[])

    def testDisableAndResetRollBackWhenAuditFails(self):
        self.login()
        before=rows(self.path,'SELECT * FROM Users')
        for operation in ('reset','disable'):
            with patch.object(db,'recordAccountEvent',side_effect=RuntimeError('Synthetic failure')):
                self.assertEqual(self.action(1,operation).status_code,503)
            self.assertEqual(before,rows(self.path,'SELECT * FROM Users'))
            self.assertEqual(self.webEvents(),[])

    def testLocalProvisioningRollsBackWhenAuditFails(self):
        before=rows(self.path,'SELECT * FROM Users')
        events=self.events()
        with patch.object(db,'recordAccountEvent',side_effect=RuntimeError('Synthetic failure')),self.assertRaises(RuntimeError):
            Accounts.provision(self.path,'demoStudentOne',disable=True)
        self.assertEqual(before,rows(self.path,'SELECT * FROM Users'))
        self.assertEqual(events,self.events())

    def testUpdateDeleteAndReplaceRejected(self):
        before=self.events()
        with db.closingConnection(self.path) as connection:
            for sql in ("UPDATE AccountEvents SET targetRole='admin'","DELETE FROM AccountEvents",
                        "INSERT OR REPLACE INTO AccountEvents SELECT * FROM AccountEvents WHERE accountEventId=1"):
                with self.assertRaises(sqlite3.IntegrityError):
                    connection.execute(sql)
        self.assertEqual(before,self.events())

    def testForgedActorAndTargetRejected(self):
        before=self.events()
        with db.closingConnection(self.path) as connection:
            for actorId,actorName,targetName in ((1,'demoStudentOne','demoStudentTwo'),(4,'wrong','demoStudentTwo'),(4,'demoAdmin','wrong')):
                with self.assertRaises(sqlite3.IntegrityError):
                    connection.execute("""INSERT INTO AccountEvents(actorId,actorLoginName,targetId,targetLoginName,targetRole,source,eventType,oldActive,newActive)
                        VALUES (?,?,2,?,'student','WebAdministrator','PasswordReset',1,1)""",(actorId,actorName,targetName))
        self.assertEqual(before,self.events())

    def testInvalidEventTransitionRejected(self):
        with db.closingConnection(self.path) as connection:
            with self.assertRaises(sqlite3.IntegrityError):
                connection.execute("""INSERT INTO AccountEvents(actorId,actorLoginName,targetId,targetLoginName,targetRole,source,eventType,oldActive,newActive)
                    VALUES (4,'demoAdmin',2,'demoStudentTwo','student','WebAdministrator','Disabled',NULL,1)""")

    def testAuditRequiresTransaction(self):
        with db.closingConnection(self.path) as connection:
            with self.assertRaises(RuntimeError):
                db.recordAccountEvent(connection,None,1,'PasswordReset',1,'LocalProvisioning')

    def testComplaintAndModelRowsUnchanged(self):
        self.login()
        before={table:rows(self.path,'SELECT * FROM '+table) for table in db.LEGACY_TABLES if table!='Users'}
        userId=self.create()
        self.assertEqual(self.action(userId,'disable').status_code,303)
        self.assertEqual(before,{table:rows(self.path,'SELECT * FROM '+table) for table in before})
        self.assertEqual(self.stub.calls,[])
        self.assertEqual(db.inspectDatabase(self.path)['ForeignKeyViolations'],0)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--unit-only',action='store_true',help='Run tests without persistent DB inspection or evidence report')
    args=parser.parse_args()
    if not args.unit_only:
        if OUTPUT.exists():
            raise FileExistsError('Account audit verification evidence already exists')
        db.verifyPrivatePath()
        before=db.inspectDatabase()
    suites=(('DatabaseRegression',VerifyDatabase.DatabaseTests),('ComplaintWorkflowRegression',workflow.WorkflowTests),
            ('AuthenticationRegression',VerifyWebApp.FoundationTests),('StudentPortalRegression',portal.PortalTests),
            ('StaffDashboardRegression',VerifyStaffDashboard.StaffTests),('StaffDecisionRegression',VerifyStaffDecision.DecisionTests),
            ('ComplaintLifecycleRegression',VerifyComplaintLifecycle.LifecycleTests),('AdminManagementRegression',VerifyAdminManagement.AdminTests),
            ('Migration',MigrationTests),('AccountAudit',AuditTests))
    result={}
    for name,case in suites:
        print('Running '+name+' tests...',flush=True)
        names=portal.runSuite(case)
        result[name+'TestsExecuted']=len(names)
        result[name+'TestsPassed']=len(names)
        result[name+'TestNames']=names
    total=sum(result[name+'TestsPassed'] for name,_ in suites)
    print('Total tests passed:',total,flush=True)
    if args.unit_only:
        return
    if before!=db.inspectDatabase():
        raise RuntimeError('Persistent aggregate state changed during verification')
    summary=dict(Experiment='AccountAuditVerification',PythonVersion=platform.python_version(),FlaskVersion=version('Flask'),
        WerkzeugVersion=version('Werkzeug'),SchemaVersion=db.VERSION,SchemaSHA256=reg.checksum(db.SCHEMA),
        AccountAuditMigrationSHA256=reg.checksum(db.AUDIT_MIGRATION),**result,TotalTestsPassed=total,
        PersistentDatabaseReadOnly=True,PersistentAggregateStateUnchanged=True,
        SyntheticTestsOnly=True,ResearchDataAccessed=False,IndependentTestAccessed=False,ModelInferencePerformed=False,
        TrainingPerformed=False,HistoricalAccountEventsBackfilled=False,
        Limitations='Scoped local account-operation audit for supported application and provisioning paths; not a tamper-proof or production audit. No actual model inference or browser rendering.')
    OUTPUT.parent.mkdir(parents=True,exist_ok=True)
    with OUTPUT.open('x',encoding='utf-8') as output:
        json.dump(summary,output,indent=4,allow_nan=False)
        output.write('\n')
    print(json.dumps(summary,indent=4,allow_nan=False))


if __name__=='__main__':
    main()
