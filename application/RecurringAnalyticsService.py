"""Read-only recurring issue analytics for authorised staff and administrators.

Count current staff-confirmed assessments of complaints submitted in a
bounded UTC period; never read complaint descriptions, owners, AI suggestions
or notes. A pattern is a category or category/department combination, not
proof of the same underlying incident.
"""
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from application import Database as db, StaffReadService as staff

WEEK_OPTIONS = (4, 12, 26)
DEFAULT_WEEKS = 12


def todayUtc():
    return datetime.now(timezone.utc).date()


def readAnalytics(databasePath, actorId, weeks=DEFAULT_WEEKS, today=None):
    if type(weeks) is not int or weeks not in WEEK_OPTIONS:
        raise ValueError('Invalid analysis period')
    today = todayUtc() if today is None else today
    if type(today) is not date:
        raise ValueError('Invalid analysis date')
    monday = today - timedelta(days=today.weekday())
    start = monday - timedelta(weeks=weeks - 1)
    # Query aggregates only. SQL dates interpret the stored UTC timestamps.
    # Status is included so a reopened, unconfirmed complaint is not counted
    # against a historical category, nor can suggestions inflate totals.
    with db.closingConnection(Path(databasePath), readOnly=True) as connection:
        db.verifySchema(connection)
        connection.execute('BEGIN')
        staff.requireStaff(connection, actorId)
        records = connection.execute("""
            WITH InWindow AS (
                SELECT date(c.createdAt, 'weekday 0', '-6 days') AS weekStart,
                       date(c.createdAt) AS submittedOn,
                       CASE WHEN c.status IN ('Assigned','In Progress','Resolved','Closed')
                                 AND c.confirmedCategoryId IS NOT NULL
                                 AND c.confirmedDepartmentId IS NOT NULL
                                 AND c.confirmedSeverity IS NOT NULL
                                 AND c.assignedStaffId IS NOT NULL
                            THEN 1 ELSE 0 END AS confirmed,
                       cat.name AS category, dep.name AS department,
                       CASE WHEN c.status IN ('Resolved','Closed') THEN 0 ELSE 1 END AS outstanding
                FROM Complaints c
                LEFT JOIN Categories cat ON cat.categoryId=c.confirmedCategoryId
                LEFT JOIN Departments dep ON dep.departmentId=c.confirmedDepartmentId
                WHERE date(c.createdAt) BETWEEN ? AND ?
            )
            SELECT weekStart, confirmed,
                   CASE WHEN confirmed=1 THEN category END AS category,
                   CASE WHEN confirmed=1 THEN department END AS department,
                   COUNT(*) AS total, SUM(outstanding) AS outstanding,
                   MAX(submittedOn) AS latest
            FROM InWindow
            GROUP BY weekStart, confirmed,
                     CASE WHEN confirmed=1 THEN category END,
                     CASE WHEN confirmed=1 THEN department END
        """, (start.isoformat(), today.isoformat())).fetchall()
        connection.commit()

    weekly = {}
    for offset in range(weeks):
        week = start + timedelta(weeks=offset)
        weekly[week.isoformat()] = {
            'start': week.isoformat(),
            'end': min(week + timedelta(days=6), today).isoformat(),
            'total': 0, 'confirmed': 0, 'unconfirmed': 0,
            'partial': week + timedelta(days=6) > today,
        }
    categories = Counter()
    departments = Counter()
    pairs = defaultdict(lambda: {'total': 0, 'outstanding': 0, 'weeks': set(), 'latest': ''})
    for record in records:
        week = weekly[record['weekStart']]
        total = record['total']
        week['total'] += total
        if not record['confirmed']:
            week['unconfirmed'] += total
            continue
        week['confirmed'] += total
        category = record['category']
        department = record['department']
        categories[category] += total
        departments[department] += total
        pair = pairs[(category, department)]
        pair['total'] += total
        pair['outstanding'] += record['outstanding']
        pair['weeks'].add(record['weekStart'])
        pair['latest'] = max(pair['latest'], record['latest'])

    recurring = [
        {'category': key[0], 'department': key[1], 'total': value['total'],
         'outstanding': value['outstanding'], 'weeks': len(value['weeks']),
         'latest': value['latest']}
        for key, value in pairs.items() if value['total'] >= 2
    ]
    recurring.sort(key=lambda row: (-row['total'], -row['weeks'],
                                    row['category'].casefold(), row['department'].casefold()))

    def breakdown(counts):
        return [{'label': label, 'total': total, 'repeated': total >= 2}
                for label, total in sorted(counts.items(), key=lambda item: (-item[1], item[0].casefold()))]

    weeklyRows = list(weekly.values())
    summary = {
        'total': sum(row['total'] for row in weeklyRows),
        'confirmed': sum(row['confirmed'] for row in weeklyRows),
        'unconfirmed': sum(row['unconfirmed'] for row in weeklyRows),
        'recurringPatterns': len(recurring),
    }
    return {
        'weeks': weeks, 'weekOptions': WEEK_OPTIONS, 'start': start.isoformat(),
        'end': today.isoformat(), 'summary': summary, 'weekly': weeklyRows,
        'peak': max(1, max(row['total'] for row in weeklyRows)),
        'categories': breakdown(categories), 'departments': breakdown(departments),
        'recurring': recurring,
    }
