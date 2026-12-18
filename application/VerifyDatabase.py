"""Verify the local database foundation using isolated synthetic fixtures.

The persistent prototype database is opened read-only. All destructive or
negative tests run in temporary databases; no research inputs are accessed.
Export an aggregate test report only after all checks pass.
"""
from pathlib import Path
import hashlib
import json
import sys
import tempfile
import unittest

from application import Database as db
import sqlite3

OUTPUT = db.ROOT / 'results' / 'databaseFoundation' / 'DatabaseVerification.json'


class DatabaseTests(unittest.TestCase):
    """Check structural constraints, not HTTP authentication or authorisation."""
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory(prefix='complaintDatabase')
        self.addCleanup(self.folder.cleanup)
        self.path = Path(self.folder.name) / 'Test.sqlite3'
        db.initialise(self.path)
        self.connection = db.connect(self.path)
        self.addCleanup(self.connection.close)
        # Disabled synthetic identities for structural tests; no authentication is attempted.
        for login, role in [('studentOne','student'), ('studentTwo','student'), ('staffOne','staff')]:
            self.connection.execute('INSERT INTO Users(loginName,passwordHash,role) VALUES (?,?,?)',
                (login, 'disabled-test-fixture', role))
        self.connection.execute("INSERT INTO Complaints(reference,studentId,description) VALUES ('TEST-1',1,'Synthetic complaint')")

    def reject(self, sql, values=()):
        """Require a real SQLite constraint/trigger rejection."""
        with self.assertRaises(sqlite3.IntegrityError):
            self.connection.execute(sql, values)

    def model(self, task='Routing'):
        return self.connection.execute('INSERT INTO ModelVersions(task,name,artifactFingerprint,configurationJson) VALUES (?,?,?,?)',
            (task,'Synthetic fixture only','a'*64,'{}')).lastrowid

    def runFixture(self, modelId, outcome='Success', threshold=.2, maximum=.7, review=0):
        return self.connection.execute('INSERT INTO InferenceRuns(complaintId,modelVersionId,outcome,threshold,maximumScore,reviewFlag,truncated,latencyMs) VALUES (1,?,?,?,?,?,0,5)',
            (modelId,outcome,threshold,maximum,review)).lastrowid

    def pending(self):
        self.connection.execute("UPDATE Complaints SET status='Pending Review' WHERE complaintId=1")

    def assign(self):
        self.pending()
        self.connection.execute("UPDATE Complaints SET status='Assigned',confirmedCategoryId=1,confirmedSeverity='Medium',confirmedDepartmentId=1,assignedStaffId=3 WHERE complaintId=1")

    def testMigrationAndReferenceLabels(self):
        self.assertEqual(db.verifySchema(self.connection),db.VERSION)
        self.assertEqual(self.connection.execute('SELECT count(*) FROM Categories').fetchone()[0],5)
        self.assertEqual(self.connection.execute('SELECT count(*) FROM Departments WHERE modelSupported=1').fetchone()[0],10)
        db.initialise(self.path)
        self.assertEqual(self.connection.execute('SELECT count(*) FROM Complaints').fetchone()[0],1)

    def testUnknownVersionRefused(self):
        self.connection.execute('PRAGMA user_version=99')
        with self.assertRaises(RuntimeError):
            db.initialise(self.path)

    def testUnversionedNonemptyRefused(self):
        path = Path(self.folder.name) / 'Legacy.sqlite3'
        with db.closingConnection(path) as connection:
            connection.execute('CREATE TABLE Legacy(value TEXT)')
        with self.assertRaises(RuntimeError):
            db.initialise(path)

    def testForeignKeyEnforcement(self):
        self.assertEqual(self.connection.execute('PRAGMA foreign_keys').fetchone()[0],1)
        self.reject("INSERT INTO ComplaintEvents(complaintId,eventType,reason) VALUES (999,'Submitted','Test')")
        self.reject("UPDATE Complaints SET confirmedDepartmentId=999 WHERE complaintId=1")

    def testUniqueLoginAndReference(self):
        self.reject("INSERT INTO Users(loginName,passwordHash,role) VALUES ('STUDENTONE','fixture','student')")
        self.reject("INSERT INTO Complaints(reference,studentId,description) VALUES ('TEST-1',1,'Other')")

    def testInvalidRoleAndFlags(self):
        self.reject("INSERT INTO Users(loginName,passwordHash,role) VALUES ('bad','fixture','guest')")
        self.reject('UPDATE Users SET active=2 WHERE userId=1')
        self.reject("UPDATE Users SET role='staff' WHERE userId=1")

    def testStudentOwnershipAndImmutableSubmission(self):
        self.reject("INSERT INTO Complaints(reference,studentId,description) VALUES ('BAD',3,'Test')")
        self.reject('UPDATE Complaints SET studentId=2 WHERE complaintId=1')
        self.reject("UPDATE Complaints SET description='Changed' WHERE complaintId=1")

    def testDescriptionAndSeverityValidation(self):
        self.reject("INSERT INTO Complaints(reference,studentId,description) VALUES ('BAD',1,'   ')")
        self.reject("INSERT INTO Complaints(reference,studentId,description) VALUES ('BAD',1,?)",('x'*4001,))
        self.reject("UPDATE Complaints SET confirmedSeverity='Critical' WHERE complaintId=1")

    def testInitialStateAndNoPrematureDecision(self):
        self.reject("INSERT INTO Complaints(reference,studentId,description,status) VALUES ('BAD',1,'Test','Pending Review')")
        self.reject("INSERT INTO Complaints(reference,studentId,description,confirmedSeverity) VALUES ('BAD',1,'Test','High')")
        self.assertIsNone(self.connection.execute('SELECT confirmedSeverity FROM Complaints').fetchone()[0])

    def testWorkflowAndReopening(self):
        self.assign()
        for status in ('In Progress','Resolved','Closed','Pending Review'):
            self.connection.execute('UPDATE Complaints SET status=? WHERE complaintId=1',(status,))
        self.assertEqual(self.connection.execute('SELECT status FROM Complaints').fetchone()[0],'Pending Review')

    def testInvalidTransitionsAndAssignment(self):
        self.reject("UPDATE Complaints SET status='Closed' WHERE complaintId=1")
        self.pending()
        self.reject("UPDATE Complaints SET status='Assigned' WHERE complaintId=1")
        self.reject("UPDATE Complaints SET assignedStaffId=2 WHERE complaintId=1")

    def testIndependentManualDepartment(self):
        self.connection.execute("INSERT INTO Departments(name,modelSupported) VALUES ('Synthetic Manual Destination',0)")
        manualId = self.connection.execute("SELECT departmentId FROM Departments WHERE modelSupported=0").fetchone()[0]
        self.pending()
        self.connection.execute("UPDATE Complaints SET status='Assigned',confirmedCategoryId=1,confirmedSeverity='Low',confirmedDepartmentId=?,assignedStaffId=3 WHERE complaintId=1",(manualId,))
        self.assertEqual(self.connection.execute('SELECT confirmedDepartmentId FROM Complaints').fetchone()[0],manualId)

    def testInferenceFlagsAndScoreBounds(self):
        model = self.model()
        self.reject("INSERT INTO InferenceRuns(complaintId,modelVersionId,outcome,maximumScore,reviewFlag,latencyMs) VALUES (1,?,'Success',1.1,0,5)",(model,))
        with self.assertRaises(sqlite3.IntegrityError):
            self.runFixture(model, maximum=.1)
        run = self.runFixture(model, maximum=.1, review=1)
        self.assertEqual(self.connection.execute('SELECT reviewFlag FROM InferenceRuns WHERE inferenceRunId=?',(run,)).fetchone()[0],1)

    def testFailureCannotManufactureSuggestion(self):
        model = self.model()
        with self.assertRaises(sqlite3.IntegrityError):
            self.runFixture(model, outcome='Failed', maximum=None, review=0)
        run = self.runFixture(model, outcome='Failed', maximum=None, review=1)
        self.reject('INSERT INTO Suggestions(inferenceRunId,rank,label,score) VALUES (?,1,?,.7)',(run,'IT'))
        self.assertEqual(self.connection.execute('SELECT count(*) FROM Complaints').fetchone()[0],1)

    def testRankedSuggestionsAndUniqueness(self):
        run = self.runFixture(self.model())
        self.reject('INSERT INTO Suggestions(inferenceRunId,rank,label,score) VALUES (?,2,?,.2)',(run,'IT'))
        self.reject('INSERT INTO Suggestions(inferenceRunId,rank,label,score) VALUES (?,1,?,.6)',(run,'IT'))
        for rank,label,score in [(1,'IT',.7),(2,'Maintenance',.2),(3,'Finance',.1)]:
            self.connection.execute('INSERT INTO Suggestions(inferenceRunId,rank,label,score) VALUES (?,?,?,?)',(run,rank,label,score))
        self.reject('INSERT INTO Suggestions(inferenceRunId,rank,label,score) VALUES (?,3,?,.1)',(run,'Other'))
        self.reject('INSERT INTO Suggestions(inferenceRunId,rank,label,score) VALUES (?,4,?,.1)',(run,'Other'))
        self.assertEqual(self.connection.execute('SELECT count(*) FROM Suggestions').fetchone()[0],3)
        self.assertIsNone(self.connection.execute('SELECT confirmedDepartmentId FROM Complaints').fetchone()[0])

    def testCategorySingleSuggestion(self):
        run = self.runFixture(self.model('Category'),threshold=None)
        self.connection.execute('INSERT INTO Suggestions(inferenceRunId,rank,label,score) VALUES (?,1,?,.7)',(run,'Academic'))
        self.reject('INSERT INTO Suggestions(inferenceRunId,rank,label,score) VALUES (?,2,?,.2)',(run,'Finance'))

    def testStaffEventAndNoteRoles(self):
        self.reject("INSERT INTO ComplaintEvents(complaintId,actorId,eventType,reason) VALUES (1,1,'DecisionConfirmed','Test')")
        self.reject("INSERT INTO ComplaintUpdates(complaintId,authorId,visibility,message) VALUES (1,1,'Staff','Test')")
        self.connection.execute("INSERT INTO ComplaintUpdates(complaintId,authorId,visibility,message) VALUES (1,3,'Staff','Internal synthetic note')")
        self.connection.execute("INSERT INTO ComplaintUpdates(complaintId,authorId,visibility,message) VALUES (1,3,'Student','Synthetic update')")
        self.assertEqual(self.connection.execute("SELECT count(*) FROM ComplaintUpdates WHERE visibility='Student'").fetchone()[0],1)

    def testAuditAndInferenceImmutable(self):
        self.connection.execute("INSERT INTO ComplaintEvents(complaintId,actorId,eventType,reason) VALUES (1,3,'DecisionConfirmed','Test')")
        self.reject("UPDATE ComplaintEvents SET reason='Changed'")
        self.reject('DELETE FROM ComplaintEvents')
        model = self.model()
        run = self.runFixture(model)
        self.connection.execute('INSERT INTO Suggestions(inferenceRunId,rank,label,score) VALUES (?,1,?,.7)',(run,'IT'))
        self.reject('UPDATE Suggestions SET score=.5')
        self.reject('DELETE FROM Suggestions')
        self.reject('UPDATE InferenceRuns SET maximumScore=.8')
        self.reject('DELETE FROM InferenceRuns')
        self.reject("UPDATE ModelVersions SET name='Changed'")
        self.reject('DELETE FROM ModelVersions')

    def testTransactionRollbackAndCommit(self):
        self.pending()
        with self.assertRaises(sqlite3.IntegrityError):
            with db.transaction(self.connection):
                self.connection.execute("UPDATE Complaints SET status='Assigned',confirmedCategoryId=1,confirmedSeverity='High',confirmedDepartmentId=1,assignedStaffId=3 WHERE complaintId=1")
                self.connection.execute("INSERT INTO ComplaintEvents(complaintId,actorId,eventType,reason) VALUES (1,3,'DecisionConfirmed','')")
        self.assertEqual(self.connection.execute('SELECT status FROM Complaints').fetchone()[0],'Pending Review')
        self.assertIsNone(self.connection.execute('SELECT confirmedSeverity FROM Complaints').fetchone()[0])
        with db.transaction(self.connection):
            self.connection.execute("UPDATE Complaints SET status='Assigned',confirmedCategoryId=1,confirmedSeverity='High',confirmedDepartmentId=1,assignedStaffId=3 WHERE complaintId=1")
            self.connection.execute("INSERT INTO ComplaintEvents(complaintId,actorId,eventType,reason) VALUES (1,3,'DecisionConfirmed','Synthetic confirmation')")
        self.assertEqual(self.connection.execute('SELECT status FROM Complaints').fetchone()[0],'Assigned')
        self.assertEqual(self.connection.execute('SELECT count(*) FROM ComplaintEvents').fetchone()[0],1)

    def testReadOnlyConnection(self):
        with db.closingConnection(self.path, readOnly=True) as connection:
            with self.assertRaises(sqlite3.OperationalError):
                connection.execute("DELETE FROM Complaints")
        self.assertEqual(db.inspectDatabase(self.path)['IntegrityCheck'],'ok')

    def testSeedOnceAndNoUsableCredentials(self):
        path = Path(self.folder.name) / 'Seed.sqlite3'
        db.initialise(path)
        db.seedSynthetic(path)
        snapshot = db.inspectDatabase(path)
        self.assertEqual(snapshot['TableCounts']['Users'],4)
        self.assertEqual(snapshot['DisabledUsers'],4)
        self.assertEqual(snapshot['TableCounts']['Complaints'],3)
        self.assertEqual(snapshot['TableCounts']['ComplaintEvents'],3)
        with db.closingConnection(path,readOnly=True) as connection:
            hashes = [row[0] for row in connection.execute('SELECT passwordHash FROM Users')]
            self.assertEqual(len(set(hashes)),4)
            self.assertTrue(all(h.startswith('pbkdf2:sha256:600000$') for h in hashes))
        with self.assertRaises(RuntimeError):
            db.seedSynthetic(path)
        self.assertEqual(db.inspectDatabase(path),snapshot)


def main():
    if OUTPUT.exists():
        raise FileExistsError('Verification evidence already exists; preserve it before a new run')
    db.verifyPrivatePath()
    snapshot = db.inspectDatabase()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(DatabaseTests)
    names = [test.id().rsplit('.',1)[-1] for test in suite]
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful() or result.skipped or result.expectedFailures or result.testsRun != len(names):
        raise SystemExit(1)
    after = db.inspectDatabase()
    if snapshot != after:
        raise RuntimeError('Persistent database aggregate snapshot changed during tests')
    report = dict(Experiment='DatabaseFoundationVerification', PythonVersion=sys.version.split()[0],
        SchemaSHA256=hashlib.sha256(db.SCHEMA.read_bytes()).hexdigest(),
        AccountAuditMigrationSHA256=hashlib.sha256(db.AUDIT_MIGRATION.read_bytes()).hexdigest(), PersistentDatabase=snapshot,
        PersistentDatabaseReadOnly=True, TestsExecuted=result.testsRun, TestsPassed=result.testsRun,
        TestNames=names, Failures=0, Errors=0, GitDatabaseAndSidecarsIgnored=True,
        ResearchDataAccessed=False, ModelInferencePerformed=False, SyntheticTestsOnly=True,
        Limitations='Database-level tests only; HTTP authentication, authorisation, CSRF and model integration not implemented or tested.')
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open('x',encoding='utf-8') as file:
        json.dump(report,file,indent=4,allow_nan=False)
    print(json.dumps(report,indent=4,allow_nan=False))


if __name__ == '__main__':
    main()
