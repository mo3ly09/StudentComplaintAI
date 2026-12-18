"""Exercise administrator accounts in isolated synthetic databases."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
import json
from pathlib import Path
import platform
import re
import secrets
import shutil
import tempfile
import unittest

from werkzeug.datastructures import MultiDict
from werkzeug.security import check_password_hash

from application import Accounts, AdminService, Database as db, ModelRegistry as reg
from application import ComplaintWorkflow as wf, StaffReadService as read, StaffDecisionService as decision
from application import VerifyStudentPortal as portal, VerifyComplaintWorkflow as fixtures
from application import VerifyWebApp, VerifyStaffDashboard, VerifyStaffDecision, VerifyComplaintLifecycle, WebApp

OUTPUT = db.ROOT / 'results/adminManagement/AdminManagementVerification.json'
DIRECTORY = '/admin/users'
NEW = DIRECTORY+'/new'


class AdminTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory(prefix='adminManagement')
        cls.addClassCleanup(cls.folder.cleanup)
        cls.base = Path(cls.folder.name)/'Base.sqlite3'
        cls.password = secrets.token_urlsafe(24)
        portal.buildFixture(cls.base,cls.password)
        # A real complaint workflow with deterministic synthetic recommendations.
        service = wf.ComplaintWorkflow(cls.base, fixtures.StubInference())
        submitted = service.createSubmission(1,'Synthetic account management assignment.')
        service.processSubmitted(submitted.complaintId)
        view = read.readComplaint(cls.base,3,submitted.reference)['assignment']
        decision.assign(cls.base,3,submitted.reference,view['revision'],1,'Low',1,3,'Synthetic staff assignment.',True)

    def setUp(self):
        self.path = Path(self.folder.name)/f'{self._testMethodName}.sqlite3'
        shutil.copyfile(self.base,self.path)
        self.key = secrets.token_urlsafe(48)
        self.stub = fixtures.StubInference()
        self.app = WebApp.createApp(self.path,secretKey=self.key,testing=True,inferenceService=self.stub)
        self.client = self.app.test_client()
        self.newPassword = secrets.token_urlsafe(24)

    def rows(self,sql,args=()):
        with db.closingConnection(self.path,readOnly=True) as connection:
            return [dict(r) for r in connection.execute(sql,args)]

    def user(self,userId):
        return self.rows('SELECT * FROM Users WHERE userId=?',(userId,))[0]

    def login(self,name='demoAdmin',client=None,password=None):
        response = portal.signIn(client or self.client,name,password or self.password)
        self.assertEqual(response.status_code,200)
        return response

    def createForm(self,client=None,**overrides):
        c = client or self.client
        data = dict(csrf=portal.getToken(c,NEW),loginName='syntheticNewStudent',role='student',
                    newPassword=self.newPassword,confirmPassword=self.newPassword)
        data.update(overrides)
        return data

    def revision(self,userId,client=None):
        response = (client or self.client).get(f'{DIRECTORY}/{userId}')
        self.assertEqual(response.status_code,200)
        token = re.search(r'name="revision" value="([0-9a-f]{64})"',response.get_data(as_text=True))
        if token:
            return token.group(1)
        # Protected/blocked accounts intentionally render no mutation form;
        # obtain the revision through the authenticated read service to test
        # that a crafted POST still cannot bypass the server checks.
        with (client or self.client).session_transaction() as session:
            return AdminService.account(self.path,session['userId'],session['stamp'],self.key,userId)['revision']

    def action(self,userId,operation,client=None,**overrides):
        c = client or self.client
        url = f'{DIRECTORY}/{userId}'
        data = dict(csrf=portal.getToken(c,url),revision=self.revision(userId,c))
        if operation=='disable':
            data['acknowledged']='yes'
        else:
            data.update(action=operation,newPassword=self.newPassword,confirmPassword=self.newPassword)
        data.update(overrides)
        return c.post(url+('/disable' if operation=='disable' else '/password'),data=data)

    def createAccount(self,role='student',name='syntheticNewStudent'):
        response = self.client.post(NEW,data=self.createForm(role=role,loginName=name))
        self.assertEqual(response.status_code,303)
        return int(response.headers['Location'].rsplit('/',1)[-1])

    def testAnonymousRoutes(self):
        for url in ('/admin',DIRECTORY,NEW,DIRECTORY+'/1'):
            self.assertEqual(self.client.get(url).status_code,302)
        self.assertEqual(self.client.post(NEW,data={'csrf':portal.getToken(self.client)}).status_code,302)

    def testStudentCannotManage(self):
        self.login('demoStudentOne')
        for url in ('/admin',DIRECTORY,NEW,DIRECTORY+'/1'):
            self.assertEqual(self.client.get(url).status_code,403)
        csrf = portal.getToken(self.client,'/student')
        for url in (NEW,DIRECTORY+'/1/disable',DIRECTORY+'/1/password'):
            self.assertEqual(self.client.post(url,data={'csrf':csrf}).status_code,403)

    def testStaffCannotManage(self):
        self.login('demoStaff')
        for url in ('/admin',DIRECTORY,NEW,DIRECTORY+'/1'):
            self.assertEqual(self.client.get(url).status_code,403)
        csrf = portal.getToken(self.client,'/staff')
        for url in (NEW,DIRECTORY+'/1/disable',DIRECTORY+'/1/password'):
            self.assertEqual(self.client.post(url,data={'csrf':csrf}).status_code,403)

    def testDashboardAndCounts(self):
        response = self.login()
        self.assertIn(b'Administrator workspace',response.data)
        self.assertIn(b'Accounts by role',response.data)
        with self.client.session_transaction() as session:
            data = AdminService.dashboard(self.path,session['userId'],session['stamp'],self.key)
        self.assertEqual((data['totalUsers'],data['activeUsers'],data['disabledUsers'],data['totalComplaints']),(4,4,0,4))
        self.assertEqual(self.client.get('/staff').status_code,200)

    def testDirectoryFilters(self):
        self.login()
        response = self.client.get(DIRECTORY+'?role=student&state=Active&q=demostudent')
        self.assertIn(b'demoStudentOne',response.data)
        self.assertIn(b'demoStudentTwo',response.data)
        self.assertNotIn(b'demoStaff',response.data)
        self.assertIn(b'2 matching accounts',response.data)
        self.assertIn(b'No accounts match',self.client.get(DIRECTORY+'?state=Disabled').data)

    def testInvalidQueries(self):
        self.login()
        for query in ('role=owner','state=invalid','page=0','page=2','page=1000000','q=a&q=b','extra=x','q=%00'):
            self.assertEqual(self.client.get(DIRECTORY+'?'+query).status_code,400)

    def testLiteralSearch(self):
        self.login()
        self.assertIn(b'No accounts match',self.client.get(DIRECTORY+'?q=%25').data)
        self.assertIn(b'No accounts match',self.client.get(DIRECTORY+'?q=%27%20OR%201%3D1').data)

    def testPagination(self):
        self.login()
        with db.closingConnection(self.path) as connection,db.transaction(connection):
            connection.executemany("INSERT INTO Users(loginName,passwordHash,role,active) VALUES (?,?,'student',0)",
                                   [(f'syntheticPage{i:02}',self.user(1)['passwordHash']) for i in range(22)])
        first = self.client.get(DIRECTORY)
        second = self.client.get(DIRECTORY+'?page=2')
        self.assertIn(b'Page 1 of 2',first.data)
        self.assertIn(b'Page 2 of 2',second.data)
        self.assertNotIn(b'syntheticPage21',first.data)
        self.assertIn(b'syntheticPage21',second.data)

    def testNoHashesOrPasswordsInResponses(self):
        self.login()
        for url in ('/admin',DIRECTORY,NEW,DIRECTORY+'/1',DIRECTORY+'/4'):
            response = self.client.get(url)
            self.assertEqual(response.status_code,200)
            self.assertNotIn(self.user(1)['passwordHash'].encode(),response.data)
            self.assertNotIn(self.password.encode(),response.data)
            self.assertEqual(response.headers['Cache-Control'],'no-store')

    def testCreateStudentAndLogin(self):
        self.login()
        userId = self.createAccount()
        row = self.user(userId)
        self.assertEqual((row['role'],row['active']),('student',1))
        self.assertNotEqual(row['passwordHash'],self.newPassword)
        self.assertTrue(check_password_hash(row['passwordHash'],self.newPassword))
        client = self.app.test_client()
        self.login(row['loginName'],client,self.newPassword)
        self.assertEqual(client.get('/student').status_code,200)
        self.assertEqual(client.get('/admin').status_code,403)

    def testCreateStaffAndAdmin(self):
        self.login()
        for role in ('staff','admin'):
            name='syntheticNew'+role.capitalize()
            self.createAccount(role,name)
            client=self.app.test_client()
            self.login(name,client,self.newPassword)
            self.assertEqual(client.get('/staff').status_code,200)
            self.assertEqual(client.get('/admin').status_code,200 if role=='admin' else 403)

    def testDuplicateLoginCaseInsensitive(self):
        self.login()
        before=self.rows('SELECT * FROM Users')
        response=self.client.post(NEW,data=self.createForm(loginName='DEMOSTUDENTONE'))
        self.assertEqual(response.status_code,409)
        self.assertEqual(before,self.rows('SELECT * FROM Users'))

    def testInvalidCreation(self):
        self.login()
        before=self.rows('SELECT * FROM Users')
        for values in (dict(loginName='ab'),dict(loginName='name_with_space'),dict(loginName=' fake'),
                       dict(role='owner'),dict(newPassword='short',confirmPassword='short'),
                       dict(newPassword=' '*12,confirmPassword=' '*12),
                       dict(newPassword='a'*129,confirmPassword='a'*129),
                       dict(newPassword='a'*12+'\n',confirmPassword='a'*12+'\n'),
                       dict(confirmPassword='not the same')):
            self.assertEqual(self.client.post(NEW,data=self.createForm(**values)).status_code,400)
        self.assertEqual(before,self.rows('SELECT * FROM Users'))

    def testCreateCsrfAndExtraFields(self):
        self.login()
        before=self.rows('SELECT * FROM Users')
        for values in (dict(csrf='wrong'),dict(active='0'),dict(userId='4'),dict(passwordHash='injected')):
            self.assertEqual(self.client.post(NEW,data=self.createForm(**values)).status_code,400)
        data=self.createForm()
        self.assertEqual(self.client.post(NEW,data=MultiDict([*data.items(),('role','admin')])).status_code,400)
        data.pop('csrf')
        self.assertEqual(self.client.post(NEW,data=data).status_code,400)
        self.assertEqual(before,self.rows('SELECT * FROM Users'))

    def testDisableAndRevokeSession(self):
        self.login()
        student=self.app.test_client()
        self.login('demoStudentOne',student)
        old=self.user(1)['passwordHash']
        self.assertEqual(self.action(1,'disable').status_code,303)
        self.assertEqual(self.user(1)['active'],0)
        self.assertNotEqual(self.user(1)['passwordHash'],old)
        self.assertEqual(student.get('/student').status_code,302)
        self.assertEqual(portal.signIn(student,'demoStudentOne',self.password).status_code,401)

    def testDisableRequiresAcknowledgement(self):
        self.login()
        self.assertEqual(self.action(1,'disable',acknowledged='no').status_code,400)
        self.assertEqual(self.user(1)['active'],1)

    def testOwnAccountProtected(self):
        self.login()
        before=self.user(4)
        self.assertEqual(self.action(4,'disable').status_code,409)
        self.assertEqual(self.action(4,'reset').status_code,409)
        self.assertEqual(self.user(4),before)

    def testOtherAdministratorManagement(self):
        self.login()
        otherId=self.createAccount('admin','syntheticOtherAdmin')
        other=self.app.test_client()
        self.login('syntheticOtherAdmin',other,self.newPassword)
        self.assertEqual(self.action(otherId,'disable').status_code,303)
        self.assertEqual(other.get('/admin').status_code,302)
        self.assertEqual(self.rows("SELECT count(*) AS n FROM Users WHERE role='admin' AND active=1")[0]['n'],1)

    def testOpenAssignmentsPreventDisable(self):
        self.login()
        before=self.user(3)
        self.assertIn(b'open assignment',self.client.get(DIRECTORY+'/3').data)
        self.assertEqual(self.action(3,'disable').status_code,409)
        self.assertEqual(before,self.user(3))

    def testResetInvalidatesSession(self):
        self.login()
        student=self.app.test_client()
        self.login('demoStudentOne',student)
        before=self.user(1)
        self.assertEqual(self.action(1,'reset').status_code,303)
        self.assertNotEqual(self.user(1)['passwordHash'],before['passwordHash'])
        self.assertEqual(student.get('/student').status_code,302)
        self.assertEqual(portal.signIn(student,'demoStudentOne',self.password).status_code,401)
        self.login('demoStudentOne',student,self.newPassword)

    def testEnableRequiresNewPassword(self):
        self.login()
        self.assertEqual(self.action(1,'disable').status_code,303)
        disabled=self.user(1)
        self.assertEqual(self.action(1,'reset').status_code,409)
        self.assertEqual(self.action(1,'enable',newPassword='short',confirmPassword='short').status_code,400)
        self.assertEqual(self.user(1),disabled)
        self.assertEqual(self.action(1,'enable').status_code,303)
        self.assertEqual(self.user(1)['active'],1)
        self.assertTrue(check_password_hash(self.user(1)['passwordHash'],self.newPassword))
        self.login('demoStudentOne',self.app.test_client(),self.newPassword)

    def testInvalidAndStaleRevision(self):
        self.login()
        old=self.revision(1)
        self.assertEqual(self.action(1,'reset').status_code,303)
        before=self.user(1)
        self.assertEqual(self.action(1,'disable',revision=old).status_code,409)
        self.assertEqual(self.action(1,'disable',revision='0'*64).status_code,409)
        self.assertEqual(self.action(1,'disable',revision='wrong').status_code,400)
        self.assertEqual(before,self.user(1))

    def testWrongActionAndExtraFields(self):
        self.login()
        before=self.user(1)
        self.assertEqual(self.action(1,'enable').status_code,409)
        self.assertEqual(self.action(1,'reset',action='invalid').status_code,400)
        self.assertEqual(self.action(1,'reset',role='admin').status_code,400)
        self.assertEqual(self.action(1,'reset',csrf='forged').status_code,400)
        self.assertEqual(before,self.user(1))

    def testUnknownAccountAndMethods(self):
        self.login()
        for userId in (0,99999,2**63):
            url=DIRECTORY+'/'+str(userId)
            self.assertEqual(self.client.get(url).status_code,404)
            self.assertEqual(self.client.post(url+'/disable',data=dict(csrf=portal.getToken(self.client,'/admin'),revision='0'*64,acknowledged='yes')).status_code,404)
        self.assertEqual(self.client.get(DIRECTORY+'/1/disable').status_code,405)
        self.assertEqual(self.client.get(DIRECTORY+'/1/password').status_code,405)

    def testConcurrentResetOnlyOneWinner(self):
        self.login()
        token=self.revision(1)
        with self.client.session_transaction() as session:
            stamp=session['stamp']
        def run():
            try:
                AdminService.setPassword(self.path,4,stamp,self.key,1,token,'reset',self.newPassword,self.newPassword)
                return 'success'
            except AdminService.Conflict:
                return 'conflict'
        with ThreadPoolExecutor(max_workers=2) as executor:
            outcomes=list(executor.map(lambda _:run(),range(2)))
        self.assertCountEqual(outcomes,['success','conflict'])

    def testRevokedActorDeniedInsideService(self):
        self.login()
        token=self.revision(1)
        with self.client.session_transaction() as session:
            stamp=session['stamp']
        Accounts.provision(self.path,'demoAdmin',self.newPassword)
        with self.assertRaises(AdminService.AccessDenied):
            AdminService.disable(self.path,4,stamp,self.key,1,token)
        self.assertEqual(self.user(1)['active'],1)

    def testComplaintsAndAuditRemainUnchanged(self):
        self.login()
        before={table:self.rows('SELECT * FROM '+table) for table in db.TABLES if table not in ('Users','AccountEvents')}
        auditBefore=len(self.rows('SELECT * FROM AccountEvents'))
        self.createAccount()
        self.assertEqual(self.action(1,'disable').status_code,303)
        self.assertEqual(self.action(1,'enable').status_code,303)
        self.assertEqual(len(self.rows('SELECT * FROM AccountEvents')),auditBefore+3)
        self.assertEqual(before,{table:self.rows('SELECT * FROM '+table) for table in before})
        self.assertEqual(db.inspectDatabase(self.path)['ForeignKeyViolations'],0)
        self.assertEqual(self.stub.calls,[])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--unit-only',action='store_true',help='Skip persistent read-only inspection and evidence report')
    args=parser.parse_args()
    if not args.unit_only:
        if OUTPUT.exists():
            raise FileExistsError('Administration evidence already exists; preserve it')
        before=db.inspectDatabase()
    suites=(('AuthenticationRegression',VerifyWebApp.FoundationTests),
            ('StudentPortalRegression',portal.PortalTests),
            ('StaffDashboardRegression',VerifyStaffDashboard.StaffTests),
            ('StaffDecisionRegression',VerifyStaffDecision.DecisionTests),
            ('ComplaintLifecycleRegression',VerifyComplaintLifecycle.LifecycleTests),
            ('AdminManagement',AdminTests))
    result={}
    for name,case in suites:
        print('Running '+name+' tests...',flush=True)
        names=portal.runSuite(case)
        result[name+'TestsExecuted']=len(names)
        result[name+'TestsPassed']=len(names)
        result[name+'TestNames']=names
    if args.unit_only:
        return
    if before!=db.inspectDatabase():
        raise RuntimeError('Persistent aggregate database state changed')
    total=sum(result[name+'TestsPassed'] for name,_ in suites)
    summary=dict(Experiment='AdminManagementVerification',PythonVersion=platform.python_version(),
                 FlaskVersion=version('Flask'),WerkzeugVersion=version('Werkzeug'),
                 SchemaSHA256=reg.checksum(db.SCHEMA),**result,TotalTestsPassed=total,
                 PersistentDatabaseReadOnly=True,PersistentAggregateStateUnchanged=True,
                 SyntheticTestsOnly=True,ModelInferencePerformed=False,ResearchDataAccessed=False,
                 IndependentTestAccessed=False,TrainingPerformed=False,AccountAuditImplemented=True,AccountAuditMigrationSHA256=reg.checksum(db.AUDIT_MIGRATION),
                 Limitations='Local synthetic service and Flask HTTP tests only; no production deployment, browser rendering, independent account-audit verification, or real AI inference.')
    OUTPUT.parent.mkdir(parents=True,exist_ok=True)
    OUTPUT.write_text(json.dumps(summary,indent=4,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps(summary,indent=4,allow_nan=False))


if __name__=='__main__':
    main()
