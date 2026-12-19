"""Local Flask application for StudentComplaintAI.

Authenticated students may submit and track their own complaints via the
durable workflow. AI recommendations are stored for staff review but are
not disclosed on student pages. Authorised staff can review, assign and manage the complaint lifecycle.
Administrators can manage local synthetic accounts.
No research inputs or held-out data are accessed by the HTTP application.
"""
from collections import deque
from datetime import timedelta
from functools import wraps
from pathlib import Path
import hashlib
import hmac
import json
import os
import secrets
import sqlite3
import threading
import time

from flask import (Flask, abort, g, jsonify, redirect, render_template, request,
                   session, url_for)
from werkzeug.security import check_password_hash, generate_password_hash

from application import Database, ComplaintWorkflow, StaffReadService, StaffDecisionService, ComplaintLifecycleService, AdminService, RecurringAnalyticsService


def createApp(databasePath=Database.DATABASE, secretKey=None, testing=False, inferenceService=None):
    """Construct a local app; test callers can inject temporary DB and inference."""
    if inferenceService is not None and not testing:
        raise ValueError('Inference injection is restricted to test applications')
    key = secretKey if testing else os.environ.get('STUDENTCOMPLAINTSECRET')
    if not isinstance(key, str) or len(key) < 43:
        raise RuntimeError('Set STUDENTCOMPLAINTSECRET to a randomly generated secret first')
    path = Path(databasePath).resolve()
    with Database.closingConnection(path, readOnly=True) as connection:
        Database.verifySchema(connection)
    workflow = ComplaintWorkflow.ComplaintWorkflow(path, inferenceService=inferenceService)
    app = Flask(__name__)
    app.config.update(SECRET_KEY=key, TESTING=testing, DEBUG=False,
        TRUSTED_HOSTS=['127.0.0.1', 'localhost'],
        SESSION_COOKIE_NAME='studentcomplaintsession', SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE='Lax', SESSION_COOKIE_SECURE=False,
        PERMANENT_SESSION_LIFETIME=timedelta(minutes=30), SESSION_REFRESH_EACH_REQUEST=False,
        MAX_CONTENT_LENGTH=16384, MAX_FORM_MEMORY_SIZE=16384, MAX_FORM_PARTS=20)
    # Local HTTP only. A deployed HTTPS service must use Secure cookies and
    # centrally managed sessions, rate limiting and a production WSGI server.
    dummyHash = generate_password_hash(secrets.token_urlsafe(32), method='scrypt:32768:8:1')
    attempts = deque()
    attemptLock = threading.Lock()

    def stamp(passwordHash):
        return hmac.new(key.encode(), passwordHash.encode(), hashlib.sha256).hexdigest()

    def csrfToken():
        if 'csrf' not in session:
            session['csrf'] = secrets.token_urlsafe(32)
        return session['csrf']

    app.jinja_env.globals['csrfToken'] = csrfToken

    @app.before_request
    def loadIdentity():
        # Keep the original authentication request ceiling. The description
        # route permits up to 4,000 Unicode code points; URL encoding can
        # expand them to 48 KiB; only text-entry routes use a 64 KiB ceiling.
        if request.endpoint in ('studentNewComplaint', 'apiSubmitComplaint', 'staffTransition', 'staffUpdate') and request.method == 'POST':
            request.max_content_length = 65536
            request.max_form_memory_size = 65536
        g.user = None
        userId = session.get('userId')
        if type(userId) is int:
            with Database.closingConnection(path, readOnly=True) as connection:
                user = connection.execute('SELECT userId,loginName,passwordHash,role,active FROM Users WHERE userId=?', (userId,)).fetchone()
            if user and user['active'] and hmac.compare_digest(str(session.get('stamp','')), stamp(user['passwordHash'])):
                g.user = {field: user[field] for field in ('userId','loginName','role')}
            else:
                session.clear()
        # Every state-changing browser request requires a session-bound token.
        if request.method not in ('GET', 'HEAD', 'OPTIONS'):
            expected = session.get('csrf')
            if request.endpoint == 'apiSubmitComplaint':
                if g.user is None:
                    return apiError(401, 'Sign in before submitting a complaint.')
                if g.user['role'] != 'student':
                    return apiError(403, 'Access denied.')
                supplied = request.headers.get('X-CSRF-Token', '')
            else:
                supplied = request.form.get('csrf','')
            if not isinstance(expected, str) or not hmac.compare_digest(expected.encode(), supplied.encode()):
                abort(400)

    @app.after_request
    def securityHeaders(response):
        response.headers['Cache-Control'] = 'no-store'
        response.headers['X-Content-Type-Options'] = 'nosniff'
        response.headers['X-Frame-Options'] = 'DENY'
        response.headers['Referrer-Policy'] = 'no-referrer'
        response.headers['Content-Security-Policy'] = "default-src 'none'; style-src 'self'; img-src 'self'; form-action 'self'; base-uri 'none'; frame-ancestors 'none'"
        if request.endpoint == 'studentNewComplaint':
            response.headers['Content-Security-Policy'] += "; script-src 'self'; connect-src 'self'"
        return response

    def apiError(code, message):
        return jsonify(error=message), code

    def apiStudent(view):
        @wraps(view)
        def protected(*args, **kwargs):
            if g.user is None:
                return apiError(401, 'Sign in before accessing this resource.')
            if g.user['role'] != 'student':
                return apiError(403, 'Access denied.')
            return view(*args, **kwargs)
        return protected

    def roles(*allowed):
        """Always check the database-derived role, not a browser-supplied role."""
        def decorate(view):
            @wraps(view)
            def protected(*args, **kwargs):
                if g.user is None:
                    return redirect(url_for('login'))
                if g.user['role'] not in allowed:
                    abort(403)
                return view(*args, **kwargs)
            return protected
        return decorate

    @app.get('/')
    def home():
        if g.user is None:
            return redirect(url_for('login'))
        return redirect(url_for({'student':'studentHome','staff':'staffHome','admin':'adminHome'}[g.user['role']]))

    @app.route('/login', methods=['GET','POST'])
    def login():
        if g.user is not None:
            return redirect(url_for('home'))
        if request.method == 'GET':
            return render_template('Login.html', error=None)
        # Bound attempts for this single-process loopback prototype. This is
        # deliberately not claimed to be distributed or production throttling.
        with attemptLock:
            now = time.monotonic()
            while attempts and now - attempts[0] >= 60:
                attempts.popleft()
            if len(attempts) >= 10:
                return render_template('Login.html', error='Too many attempts. Try again shortly.'), 429, {'Retry-After':'60'}
            attempts.append(now)
        name = request.form.get('loginName','').strip()
        password = request.form.get('password','')
        user = None
        if 1 <= len(name) <= 100 and 1 <= len(password) <= 128:
            with Database.closingConnection(path, readOnly=True) as connection:
                user = connection.execute('SELECT userId,passwordHash,active FROM Users WHERE loginName=?', (name,)).fetchone()
            matched = check_password_hash(user['passwordHash'] if user and user['active'] else dummyHash, password)
            if user and user['active'] and matched:
                session.clear()
                session.permanent = True
                session['userId'] = user['userId']
                session['stamp'] = stamp(user['passwordHash'])
                csrfToken()
                return redirect(url_for('home'), code=303)
        return render_template('Login.html', error='Invalid login name or password.'), 401

    @app.post('/logout')
    @roles('student','staff','admin')
    def logout():
        session.clear()
        return redirect(url_for('login'), code=303)

    @app.get('/student')
    @roles('student')
    def studentHome():
        with Database.closingConnection(path, readOnly=True) as connection:
            complaints = connection.execute('SELECT reference,status,createdAt FROM Complaints WHERE studentId=? ORDER BY complaintId DESC', (g.user['userId'],)).fetchall()
        return render_template('Student.html', complaints=complaints)

    @app.route('/student/complaints/new', methods=['GET','POST'])
    @roles('student')
    def studentNewComplaint():
        if request.method == 'GET':
            return render_template('NewComplaint.html', description='', error=None)
        # A browser cannot choose owner, reference, status, labels, flags or
        # staff assignment. Reject ambiguous/extra fields instead of trusting them.
        if (set(request.form) != {'csrf','description'} or request.files
                or len(request.form.getlist('csrf')) != 1
                or len(request.form.getlist('description')) != 1):
            abort(400)
        description = request.form['description']
        if invalidDescription(description):
            return render_template('NewComplaint.html', description='',
                                   error='Please remove invalid control characters.'), 400
        try:
            submitted = createAndProcess(description)
        except ComplaintWorkflow.SubmissionDenied:
            abort(403)
        except ValueError:
            return render_template('NewComplaint.html', description=description,
                                   error='Enter a complaint containing 1 to 4,000 characters.'), 400
        except (sqlite3.Error, RuntimeError):
            return render_template('NewComplaint.html', description=description,
                                   error='A saved complaint could not be confirmed. Check your complaints before trying again.'), 503
        # No-JavaScript fallback: POST/Redirect/GET avoids a repeat on reload.
        return redirect(url_for('studentComplaint', reference=submitted.reference), code=303)

    def invalidDescription(description):
        return (not isinstance(description, str) or
                any((ord(character) < 32 and character not in '\t\n\r')
                    or 0xD800 <= ord(character) <= 0xDFFF for character in description))

    def createAndProcess(description):
        # Only the authenticated server-derived owner can create the receipt.
        submitted = workflow.createSubmission(g.user['userId'], description)
        try:
            return workflow.processSubmitted(submitted.complaintId)
        except Exception:
            # Submission already committed. Do not create another on failure.
            app.logger.warning('A saved complaint is awaiting processing.')
            return submitted

    def studentDetail(reference):
        with Database.closingConnection(path, readOnly=True) as connection:
            connection.execute("BEGIN")
            complaint = connection.execute("""SELECT c.complaintId,c.reference,c.description,c.status,c.createdAt,
                cat.name AS confirmedCategory,c.confirmedSeverity,dep.name AS confirmedDepartment
                FROM Complaints c LEFT JOIN Categories cat ON cat.categoryId=c.confirmedCategoryId
                LEFT JOIN Departments dep ON dep.departmentId=c.confirmedDepartmentId
                WHERE c.reference=? AND c.studentId=?""", (reference,g.user['userId'])).fetchone()
            if complaint is None:
                abort(404)
            updates = connection.execute("SELECT message,createdAt FROM ComplaintUpdates WHERE complaintId=? AND visibility='Student' ORDER BY updateId", (complaint['complaintId'],)).fetchall()
            connection.commit()
        return complaint, updates

    @app.get('/student/complaints/<reference>')
    @roles('student')
    def studentComplaint(reference):
        complaint, updates = studentDetail(reference)
        return render_template('Complaint.html', complaint=complaint, updates=updates)

    @app.get('/api/v1/session')
    @apiStudent
    def apiSession():
        # No credentials or identifiers beyond the current role/token.
        return jsonify(role='student', csrfToken=csrfToken())

    @app.post('/api/v1/complaints')
    @apiStudent
    def apiSubmitComplaint():
        if request.mimetype != 'application/json':
            return apiError(415, 'Use application/json.')
        def uniqueFields(pairs):
            result = {}
            for field, value in pairs:
                if field in result:
                    raise ValueError('Duplicate JSON field')
                result[field] = value
            return result
        try:
            body = json.loads(request.get_data().decode('utf-8'), object_pairs_hook=uniqueFields)
        except (ValueError, RecursionError):
            return apiError(400, 'Invalid JSON request.')
        if (not isinstance(body, dict) or set(body) != {'description'}
                or invalidDescription(body['description'])):
            return apiError(400, 'Provide only a valid complaint description.')
        try:
            submitted = createAndProcess(body['description'])
        except ComplaintWorkflow.SubmissionDenied:
            return apiError(403, 'Access denied.')
        except ValueError:
            return apiError(400, 'Enter a complaint containing 1 to 4,000 characters.')
        except (sqlite3.Error, RuntimeError):
            return apiError(503, 'A saved complaint could not be confirmed. Check your complaints before trying again.')
        # The resource exists even if inference persistence stopped in Submitted.
        detail = url_for('apiComplaint', reference=submitted.reference)
        webDetail = url_for('studentComplaint', reference=submitted.reference)
        response = jsonify(reference=submitted.reference, status=submitted.status,
                           apiUrl=detail, detailUrl=webDetail)
        response.headers['Location'] = detail
        return response, 201

    @app.get('/api/v1/complaints/<reference>')
    @apiStudent
    def apiComplaint(reference):
        complaint, updates = studentDetail(reference)
        fields = ('reference', 'description', 'status', 'createdAt', 'confirmedCategory',
                  'confirmedSeverity', 'confirmedDepartment')
        return jsonify(complaint={field: complaint[field] for field in fields},
                       updates=[dict(row) for row in updates])

    @app.get('/staff')
    @roles('staff','admin')
    def staffHome():
        if (set(request.args) - {'status','attention','q','page'}
                or any(len(request.args.getlist(key)) != 1 for key in request.args)):
            abort(400)
        pageText = request.args.get('page','1')
        if not 1 <= len(pageText) <= 6 or not pageText.isascii() or not pageText.isdecimal():
            abort(400)
        try:
            dashboard = StaffReadService.readDashboard(
                path, g.user['userId'], request.args.get('status','All'),
                request.args.get('attention','All'), request.args.get('q',''), int(pageText))
        except ValueError:
            abort(400)
        except StaffReadService.StaffAccessDenied:
            abort(403)
        return render_template('Staff.html', **dashboard)

    @app.get('/staff/analytics')
    @roles('staff','admin')
    def staffAnalytics():
        if (set(request.args) - {'weeks'}
                or any(len(request.args.getlist(key)) != 1 for key in request.args)):
            abort(400)
        period = request.args.get('weeks', str(RecurringAnalyticsService.DEFAULT_WEEKS))
        if period not in {str(weeks) for weeks in RecurringAnalyticsService.WEEK_OPTIONS}:
            abort(400)
        try:
            analytics = RecurringAnalyticsService.readAnalytics(path, g.user['userId'], int(period))
        except StaffReadService.StaffAccessDenied:
            abort(403)
        return render_template('RecurringAnalytics.html', **analytics)

    @app.get('/staff/complaints/<reference>')
    @roles('staff','admin')
    def staffComplaint(reference):
        try:
            details = StaffReadService.readComplaint(path, g.user['userId'], reference)
        except StaffReadService.StaffAccessDenied:
            abort(403)
        if details is None:
            abort(404)
        return render_template('StaffComplaint.html', **details)

    @app.post('/staff/complaints/<reference>/assign')
    @roles('staff','admin')
    def staffAssign(reference):
        fields = {'csrf','revision','categoryId','severity','departmentId','assigneeId','reason','acknowledged'}
        # Allow legacy forms without the optional field; still reject duplicates
        # and every unrecognised field, including client-provided provenance.
        supplied = set(request.form)
        if (not fields <= supplied <= fields | {'detailedCategory'} or request.files
                or any(len(request.form.getlist(field)) != 1 for field in supplied)):
            abort(400)
        def selectedId(field):
            value = request.form[field]
            if not 1 <= len(value) <= 19 or not value.isascii() or not value.isdecimal():
                raise ValueError('Invalid selected identifier')
            return int(value)
        try:
            StaffDecisionService.assign(path, g.user['userId'], reference,
                request.form['revision'], selectedId('categoryId'), request.form['severity'],
                selectedId('departmentId'), selectedId('assigneeId'), request.form['reason'],
                request.form['acknowledged'] == 'yes', request.form.get('detailedCategory'))
        except StaffReadService.StaffAccessDenied:
            abort(403)
        except StaffDecisionService.ComplaintNotFound:
            abort(404)
        except StaffDecisionService.ReviewConflict:
            return render_template('Error.html', message='The complaint review has changed or is no longer pending. Return to the staff workspace and reopen the complaint.'), 409
        except ValueError:
            return render_template('Error.html', message='Invalid review. Reopen the complaint, choose active options, enter a reason and confirm the review.'), 400
        except (sqlite3.Error, RuntimeError):
            return render_template('Error.html', message='The assignment could not be confirmed. Reopen the complaint and check its status before trying again.'), 503
        return redirect(url_for('staffComplaint', reference=reference), code=303)

    def lifecycleWrite(reference, fields, operation):
        if (set(request.form) != fields or request.files
                or any(len(request.form.getlist(field)) != 1 for field in fields)):
            abort(400)
        try:
            operation()
        except StaffReadService.StaffAccessDenied:
            abort(403)
        except StaffDecisionService.ComplaintNotFound:
            abort(404)
        except StaffDecisionService.ReviewConflict:
            return render_template('Error.html', message='This action is no longer available. Return to the staff workspace and reload the complaint.'), 409
        except ValueError:
            return render_template('Error.html', message='Invalid complaint update. Reopen the complaint and check all required fields.'), 400
        except (sqlite3.Error, RuntimeError):
            return render_template('Error.html', message='The complaint action could not be confirmed. Reload the complaint before trying again.'), 503
        return redirect(url_for('staffComplaint', reference=reference), code=303)

    @app.post('/staff/complaints/<reference>/transition')
    @roles('staff','admin')
    def staffTransition(reference):
        return lifecycleWrite(reference, {'csrf','revision','nextStatus','reason','studentMessage'},
            lambda: ComplaintLifecycleService.advance(path, g.user['userId'], reference,
                request.form['revision'], request.form['nextStatus'], request.form['reason'], request.form['studentMessage']))

    @app.post('/staff/complaints/<reference>/update')
    @roles('staff','admin')
    def staffUpdate(reference):
        return lifecycleWrite(reference, {'csrf','revision','visibility','message'},
            lambda: ComplaintLifecycleService.addUpdate(path, g.user['userId'], reference,
                request.form['revision'], request.form['visibility'], request.form['message']))

    @app.get('/admin')
    @roles('admin')
    def adminHome():
        return adminRead('Admin.html', AdminService.dashboard)

    def adminRead(template, operation, *args):
        try:
            data = operation(path, g.user['userId'], session.get('stamp'), key, *args)
        except AdminService.AccessDenied:
            abort(403)
        except AdminService.NotFound:
            abort(404)
        except ValueError:
            abort(400)
        except (sqlite3.Error, RuntimeError):
            return render_template('Error.html', message='Account information is temporarily unavailable.'), 503
        return render_template(template, **data)

    @app.get('/admin/users')
    @roles('admin')
    def adminUsers():
        if (set(request.args) - {'role','state','q','page'}
                or any(len(request.args.getlist(field)) != 1 for field in request.args)):
            abort(400)
        page = request.args.get('page','1')
        if not 1 <= len(page) <= 6 or not page.isascii() or not page.isdecimal():
            abort(400)
        return adminRead('AdminUsers.html', AdminService.users, request.args.get('role','All'),
                         request.args.get('state','All'),request.args.get('q',''),int(page))

    @app.get('/admin/audit')
    @roles('admin')
    def adminAudit():
        if (set(request.args)-{'event','source','q','page'}
                or any(len(request.args.getlist(field))!=1 for field in request.args)):
            abort(400)
        page=request.args.get('page','1')
        if not 1<=len(page)<=6 or not page.isascii() or not page.isdecimal():
            abort(400)
        return adminRead('AdminAudit.html',AdminService.audit,request.args.get('event','All'),
                         request.args.get('source','All'),request.args.get('q',''),int(page))

    @app.get('/admin/users/<int:userId>')
    @roles('admin')
    def adminAccount(userId):
        return adminRead('AdminAccount.html', AdminService.account, userId)

    def adminWrite(fields, operation, *args):
        if (set(request.form) != fields or request.files
                or any(len(request.form.getlist(field)) != 1 for field in fields)):
            abort(400)
        try:
            result = operation(path,g.user['userId'],session.get('stamp'),key,*args)
        except AdminService.AccessDenied:
            abort(403)
        except AdminService.NotFound:
            abort(404)
        except AdminService.Conflict as error:
            return render_template('Error.html', message=str(error)), 409
        except ValueError as error:
            return render_template('Error.html', message=str(error)), 400
        except (sqlite3.Error, RuntimeError):
            return render_template('Error.html', message='The account change could not be confirmed. Return to administration and refresh the account.'), 503
        return redirect(url_for('adminAccount',userId=result if result is not None else args[0]),code=303)

    @app.route('/admin/users/new',methods=['GET','POST'])
    @roles('admin')
    def adminNewAccount():
        if request.method == 'GET':
            return render_template('AdminNewAccount.html',roles=AdminService.ROLES)
        fields = {'csrf','loginName','role','newPassword','confirmPassword'}
        return adminWrite(fields,AdminService.create,request.form.get('loginName'),request.form.get('role'),
                          request.form.get('newPassword'),request.form.get('confirmPassword'))

    @app.post('/admin/users/<int:userId>/disable')
    @roles('admin')
    def adminDisableAccount(userId):
        if request.form.get('acknowledged') != 'yes':
            abort(400)
        return adminWrite({'csrf','revision','acknowledged'},AdminService.disable,userId,request.form.get('revision'))

    @app.post('/admin/users/<int:userId>/password')
    @roles('admin')
    def adminPassword(userId):
        return adminWrite({'csrf','revision','action','newPassword','confirmPassword'},AdminService.setPassword,
                          userId,request.form.get('revision'),request.form.get('action'),
                          request.form.get('newPassword'),request.form.get('confirmPassword'))

    @app.errorhandler(400)
    @app.errorhandler(403)
    @app.errorhandler(404)
    @app.errorhandler(413)
    @app.errorhandler(405)
    def errorPage(error):
        messages = {400:'Invalid request or expired form.',403:'Access denied.',404:'Page not found.',413:'Request too large.',405:'Method not allowed.'}
        if request.path.startswith('/api/v1/'):
            return apiError(error.code, messages[error.code])
        # Host validation may fail before a URL adapter is available. Avoid
        # template URL generation for bad requests, including untrusted hosts.
        if error.code == 400:
            return messages[400], 400
        return render_template('Error.html', message=messages[error.code]), error.code

    return app


def main():
    Database.verifyPrivatePath()
    app = createApp()
    app.run(host='127.0.0.1', port=5000, debug=False, use_reloader=False)


if __name__ == '__main__':
    main()
