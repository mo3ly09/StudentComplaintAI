"""Provision existing synthetic accounts locally, without storing plaintext.

The separate browser administration interface is not part of this CLI.
Only the four seeded identities may be enabled or disabled using this CLI.
"""
import argparse
import getpass
import sys

from werkzeug.security import generate_password_hash
from application import Database

DEMO = {'demoStudentOne':'student','demoStudentTwo':'student','demoStaff':'staff','demoAdmin':'admin'}


def provision(path, name, password=None, disable=False):
    if name not in DEMO:
        raise ValueError('Only existing synthetic fixture accounts are supported')
    if not disable and (not isinstance(password,str) or not 12 <= len(password) <= 128 or not password.strip()):
        raise ValueError('Password must contain 12 to 128 characters and not be blank')
    value = generate_password_hash(password, method='scrypt:32768:8:1') if not disable else None
    with Database.closingConnection(path) as connection:
        Database.verifySchema(connection)
        with Database.transaction(connection):
            row = connection.execute('SELECT userId,role,active FROM Users WHERE loginName=?', (name,)).fetchone()
            if not row or row['role'] != DEMO[name]:
                raise RuntimeError('Expected synthetic fixture account not found')
            if disable:
                # Rotate the stored hash so old sessions stay invalid after reactivation.
                connection.execute('UPDATE Users SET active=0,passwordHash=? WHERE userId=?', (Database.disabledPasswordHash(),row['userId']))
            else:
                connection.execute('UPDATE Users SET active=1,passwordHash=? WHERE userId=?', (value,row['userId']))
            event = ('Disabled' if row['active'] else 'DisabledCredentialRotated') if disable else ('PasswordReset' if row['active'] else 'Enabled')
            Database.recordAccountEvent(connection,None,row['userId'],event,row['active'],'LocalProvisioning')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name', choices=DEMO)
    parser.add_argument('--disable', action='store_true')
    args = parser.parse_args()
    Database.verifyPrivatePath()
    if not Database.DATABASE.is_file():
        raise RuntimeError('Initialise the database before provisioning')
    password = None
    if not args.disable:
        if not sys.stdin.isatty():
            raise RuntimeError('Use an interactive terminal for hidden password entry')
        password = getpass.getpass('New demo password (12–128 characters): ')
        if password != getpass.getpass('Confirm demo password: '):
            raise ValueError('Passwords do not match; no changes made')
    provision(Database.DATABASE, args.name, password, args.disable)
    print(f'{args.name}: {"disabled" if args.disable else "enabled"}. No credentials exported.')


if __name__ == '__main__':
    main()
