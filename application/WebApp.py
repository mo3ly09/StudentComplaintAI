"""Local Flask foundation for StudentComplaintAI.

This milestone provides authentication, read-only role-specific pages, and
student ownership checks. Complaint creation and staff decisions belong to
later milestones. It does not load research data or any model artifacts.
"""
from collections import deque
from datetime import timedelta
from functools import wraps
from pathlib import Path
import hashlib
import hmac
import os
import secrets
import threading
import time

from flask import (Flask, abort, g, redirect, render_template, request,
                   session, url_for)
from werkzeug.security import check_password_hash, generate_password_hash

from application import Database


def createApp(databasePath=Database.DATABASE, secretKey=None, testing=False):
    """Construct an isolated app; test callers can inject a temporary database."""
    key = secretKey if testing else os.environ.get('STUDENTCOMPLAINTSECRET')
    if not isinstance(key, str) or len(key) < 43:
        raise RuntimeError('Set STUDENTCOMPLAINTSECRET to a randomly generated secret first')
    path = Path(databasePath).resolve()
    with Database.closingConnection(path, readOnly=True) as connection:
        Database.verifySchema(connection)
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
        return response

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

    @app.get('/student/complaints/<reference>')
    @roles('student')
    def studentComplaint(reference):
        with Database.closingConnection(path, readOnly=True) as connection:
            complaint = connection.execute('SELECT complaintId,reference,description,status,createdAt FROM Complaints WHERE reference=? AND studentId=?', (reference,g.user['userId'])).fetchone()
            if complaint is None:
                abort(404)  # Do not disclose another student's complaint exists.
            updates = connection.execute("SELECT message,createdAt FROM ComplaintUpdates WHERE complaintId=? AND visibility='Student' ORDER BY updateId", (complaint['complaintId'],)).fetchall()
        return render_template('Complaint.html', complaint=complaint, updates=updates)

    @app.get('/staff')
    @roles('staff','admin')
    def staffHome():
        with Database.closingConnection(path, readOnly=True) as connection:
            counts = connection.execute('SELECT status,count(*) AS total FROM Complaints GROUP BY status ORDER BY status').fetchall()
        return render_template('Staff.html', counts=counts)

    @app.get('/admin')
    @roles('admin')
    def adminHome():
        return render_template('Admin.html')

    @app.errorhandler(400)
    @app.errorhandler(403)
    @app.errorhandler(404)
    @app.errorhandler(413)
    @app.errorhandler(405)
    def errorPage(error):
        messages = {400:'Invalid request or expired form.',403:'Access denied.',404:'Page not found.',413:'Request too large.',405:'Method not allowed.'}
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
