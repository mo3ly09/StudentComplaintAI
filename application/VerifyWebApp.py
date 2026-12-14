"""Exercise the authentication foundation with isolated synthetic databases.

No actual login credentials, complaint text, session values or model data are
exported. The persistent database is inspected read-only before and after the
suite; each test operates on its own copy of an invented demonstration database.
"""
from pathlib import Path
from importlib.metadata import version
import hashlib
import json
import platform
import re
import secrets
import shutil
import tempfile
import unittest

from application import Accounts, Database, WebApp


class FoundationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.workspace = tempfile.TemporaryDirectory(prefix='studentComplaintAuth')
        cls.addClassCleanup(cls.workspace.cleanup)
        cls.basePath = Path(cls.workspace.name) / 'fixtures.sqlite3'
        Database.initialise(cls.basePath)
        Database.seedSynthetic(cls.basePath)
        cls.password = secrets.token_urlsafe(24)
        for name in ('demoStudentOne','demoStudentTwo','demoStaff','demoAdmin'):
            Accounts.provision(cls.basePath, name, cls.password)
        with Database.closingConnection(cls.basePath) as connection:
            with Database.transaction(connection):
                complaintId = connection.execute("SELECT complaintId FROM Complaints WHERE reference='DEMO-001'").fetchone()[0]
                authorId = connection.execute("SELECT userId FROM Users WHERE loginName='demoStaff'").fetchone()[0]
                for visibility, message in [('Student','Public synthetic update'),('Staff','Private synthetic note')]:
                    connection.execute('INSERT INTO ComplaintUpdates(complaintId,authorId,visibility,message) VALUES (?,?,?,?)', (complaintId,authorId,visibility,message))

    def setUp(self):
        self.path = Path(self.workspace.name) / f'{self._testMethodName}.sqlite3'
        shutil.copyfile(self.basePath, self.path)
        self.app = WebApp.createApp(self.path, secretKey=secrets.token_urlsafe(48), testing=True)
        self.client = self.app.test_client()

    def token(self, page='/login'):
        response = self.client.get(page)
        self.assertEqual(response.status_code, 200)
        match = re.search(r'name="csrf" value="([^"]+)"', response.get_data(as_text=True))
        self.assertIsNotNone(match)
        return match.group(1)

    def login(self, name='demoStudentOne', password=None, follow=True, **extra):
        data = dict(loginName=name,password=self.password if password is None else password,csrf=self.token())
        data.update(extra)
        return self.client.post('/login',data=data,follow_redirects=follow)

    def testAnonymousAccessDenied(self):
        for page in ('/student','/staff','/admin','/student/complaints/DEMO-001'):
            response = self.client.get(page)
            self.assertEqual(response.status_code,302)
            self.assertTrue(response.location.endswith('/login'))

    def testStudentLoginAndOwnership(self):
        result = self.login()
        self.assertEqual(result.status_code,200)
        self.assertIn(b'DEMO-001',result.data)
        self.assertIn(b'DEMO-003',result.data)
        self.assertNotIn(b'DEMO-002',result.data)
        self.assertEqual(self.client.get('/student/complaints/DEMO-002').status_code,404)

    def testSecondStudentOwnership(self):
        result = self.login('demoStudentTwo')
        self.assertIn(b'DEMO-002',result.data)
        self.assertNotIn(b'DEMO-001',result.data)
        self.assertEqual(self.client.get('/student/complaints/DEMO-001').status_code,404)

    def testStaffOnlyNotesHidden(self):
        self.login()
        result = self.client.get('/student/complaints/DEMO-001')
        self.assertIn(b'Public synthetic update',result.data)
        self.assertNotIn(b'Private synthetic note',result.data)

    def testStudentCannotElevateRole(self):
        self.login(role='admin',userId='4')
        self.assertEqual(self.client.get('/staff').status_code,403)
        self.assertEqual(self.client.get('/admin').status_code,403)

    def testStaffAccess(self):
        response = self.login('demoStaff')
        self.assertIn(b'Staff workspace',response.data)
        self.assertEqual(self.client.get('/staff').status_code,200)
        self.assertEqual(self.client.get('/admin').status_code,403)
        self.assertEqual(self.client.get('/student').status_code,403)

    def testAdminAccess(self):
        response = self.login('demoAdmin')
        self.assertIn(b'Administrator workspace',response.data)
        self.assertEqual(self.client.get('/staff').status_code,200)
        self.assertEqual(self.client.get('/student').status_code,403)

    def testInvalidCredentialsGeneric(self):
        for name in ('demoStudentOne','nonexistent'):
            response = self.login(name,password='wrong-password')
            self.assertEqual(response.status_code,401)
            self.assertIn(b'Invalid login name or password.',response.data)

    def testDisabledAccountDenied(self):
        Accounts.provision(self.path,'demoStudentOne',disable=True)
        self.assertEqual(self.login().status_code,401)

    def testParameterizedLogin(self):
        self.assertEqual(self.login("' OR 1=1 --").status_code,401)
        self.assertEqual(self.client.get('/staff').status_code,302)

    def testMissingAndInvalidCsrf(self):
        self.token()
        for data in ({},{'csrf':'wrong'},{'csrf':'\u00e9'}):
            self.assertEqual(self.client.post('/login',data=data).status_code,400)

    def testLoginRotatesCsrf(self):
        previous = self.token()
        response = self.client.post('/login',data=dict(loginName='demoStudentOne',password=self.password,csrf=previous))
        self.assertEqual(response.status_code,303)
        new = self.token('/student')
        self.assertNotEqual(previous,new)
        self.assertEqual(self.client.post('/logout',data={'csrf':previous}).status_code,400)

    def testLogoutRequiresPostAndCsrf(self):
        self.login()
        self.assertEqual(self.client.get('/logout').status_code,405)
        self.assertEqual(self.client.post('/logout').status_code,400)
        response = self.client.post('/logout',data={'csrf':self.token('/student')})
        self.assertEqual(response.status_code,303)
        self.assertEqual(self.client.get('/student').status_code,302)

    def testPasswordResetInvalidatesSession(self):
        self.login()
        Accounts.provision(self.path,'demoStudentOne',secrets.token_urlsafe(24))
        self.assertEqual(self.client.get('/student').status_code,302)

    def testAccountDisableInvalidatesSession(self):
        self.login()
        Accounts.provision(self.path,'demoStudentOne',disable=True)
        self.assertEqual(self.client.get('/student').status_code,302)

    def testCookieAndSecurityHeaders(self):
        response = self.login(follow=False)
        cookie = response.headers['Set-Cookie']
        self.assertIn('HttpOnly',cookie)
        self.assertIn('SameSite=Lax',cookie)
        self.assertEqual(response.headers['Cache-Control'],'no-store')
        self.assertEqual(response.headers['X-Frame-Options'],'DENY')
        self.assertEqual(response.headers['X-Content-Type-Options'],'nosniff')
        self.assertIn("frame-ancestors 'none'",response.headers['Content-Security-Policy'])

    def testUntrustedHost(self):
        self.assertEqual(self.client.get('/login',headers={'Host':'example.invalid'}).status_code,400)

    def testRequestSizeLimit(self):
        self.token()
        self.assertEqual(self.client.post('/login',data={'loginName':'x'*20000}).status_code,413)

    def testLoginThrottling(self):
        token = self.token()
        for _ in range(10):
            self.assertEqual(self.client.post('/login',data={'csrf':token}).status_code,401)
        response = self.client.post('/login',data={'csrf':token})
        self.assertEqual(response.status_code,429)
        self.assertEqual(response.headers['Retry-After'],'60')

    def testProvisioningRestricted(self):
        for name,password in [('notADemoUser',self.password),('demoStudentOne','short')]:
            with self.assertRaises(ValueError):
                Accounts.provision(self.path,name,password)
        with Database.closingConnection(self.path,readOnly=True) as connection:
            row = connection.execute("SELECT passwordHash,role,active FROM Users WHERE loginName='demoStudentOne'").fetchone()
            self.assertTrue(row['passwordHash'].startswith('scrypt:'))
            self.assertNotIn(self.password,row['passwordHash'])
            self.assertEqual(row['role'],'student')
            self.assertEqual(row['active'],1)


def main():
    Database.verifyPrivatePath()
    before = Database.inspectDatabase()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(FoundationTests)
    names = [test._testMethodName for test in suite]
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful() or result.testsRun != len(names):
        raise SystemExit('Web verification failed; no success evidence exported')
    after = Database.inspectDatabase()
    if before != after:
        raise RuntimeError('Persistent aggregate database state changed during verification')
    evidence = dict(Experiment='WebAuthenticationFoundation', PythonVersion=platform.python_version(),
        FlaskVersion=version('Flask'), WerkzeugVersion=version('Werkzeug'),
        SchemaSHA256=hashlib.sha256(Database.SCHEMA.read_bytes()).hexdigest(),
        PersistentDatabaseReadOnly=True, PersistentAggregateStateUnchanged=True,
        TestsExecuted=result.testsRun, TestsPassed=result.testsRun, TestNames=names,
        Failures=len(result.failures), Errors=len(result.errors),
        SyntheticTestsOnly=True, ResearchDataAccessed=False, ModelInferencePerformed=False,
        Limitations='Local HTTP loopback only; no production deployment, distributed throttling, server-side session revocation or integrated AI workflow tested.')
    folder = Database.ROOT / 'results' / 'webFoundation'
    folder.mkdir(parents=True,exist_ok=True)
    (folder/'WebVerification.json').write_text(json.dumps(evidence,indent=4,allow_nan=False),encoding='utf-8')
    print(json.dumps(evidence,indent=4))


if __name__ == '__main__':
    main()
