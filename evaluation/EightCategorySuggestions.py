"""Deterministic local keyword/phrase assistance for provisional annotations.

Only complaint text is considered. These handcrafted rules are not a trained
classifier, independently verified labels, or calibrated confidence estimates.
No filesystem, network, or model dependencies.
"""
import re
import unicodedata

VERSION = 'LocalPhraseRules1'

# Each (description, weight, pattern) is counted at most once; overlapping
# generic terms alone may not be enough to justify a suggestion.
RULES = {
    'Academic': [
        ('Teaching delivery', 4, r'\b(?:classes? (?:are |is )?(?:cancelled|canceled|ended|end|start late)|lecture(?:s)? (?:cancelled|canceled)|teaching quality|unprepared lecturer|class duration|class timings?|course delivery|lecture duration|allocated time)\b'),
        ('Teaching and curriculum', 3, r'\b(?:teach(?:ing|er|ers)|lecturer|lecturers|instructor|instructors|curriculum|syllabus|course content|lecture notes|class schedule|course materials|group projects?)\b'),
        ('Learning support', 3, r'\b(?:tutorials?|academic advising|academic support|learning support|lab instruction|study guidance)\b'),
    ],
    'Assessment': [
        ('Exams and marking', 4, r'\b(?:exams?|examinations?|marks?|grades?|grading|remarking|regrading|marking|assessment feedback|assessment deadlines?|test results?|resits?|assessment appeal|answer scripts?)\b'),
        ('Coursework submission', 3, r'\b(?:assignment deadlines?|coursework deadlines?|assignment submission|coursework submission|assessment submission|marked assignments?|assessment criteria|group project assessment|exam timetable|exam schedule)\b'),
        ('Assessment terminology', 2, r'\b(?:assessments?|quizzes|rubrics?|coursework|assignments?)\b'),
    ],
    'Registration': [
        ('Registration transaction', 4, r'\b(?:registration|registrar|enrolment|enrollment|enrol|enroll|enrolled|admissions?|admit(?:ted)?|add/drop|add drop|module selection|course selection|module registration|registration records?|registration form|student registration|student record)\b'),
        ('Registration changes', 3, r'\b(?:add(?:ing)? (?:a |the )?(?:module|course)|drop(?:ping)? (?:a |the )?(?:module|course)|change(?:ing)? (?:my |a )?(?:module|course)|registered courses?)\b'),
    ],
    'Fees': [
        ('Fees and charges', 4, r'\b(?:fees?|tuition|charges?|invoices?|refunds?|overcharg(?:e|ed|ing)|payments?|paying|payment verification|fee statements?|fee waiver|financial charges?|dues)\b'),
        ('Amounts and cost concern', 2, r'\b(?:costs?|price|prices|expensive|taka|tk|qar|money|receipts?|afford|paid)\b'),
    ],
    'Facilities': [
        ('Physical premises and fixtures', 4, r'\b(?:washrooms?|restrooms?|bathrooms?|toilets?|hand wash|handwash|hand dryers?|air conditioning|air conditioners?|ac units?|water taps?|water coolers?|water dispensers?|drinking water|water supply|lifts?|elevators?|staircases?|stairs|ceilings?|windows?|ventilation|ceiling fans?|fans?|lights?|lighting|furniture|chairs?|desks?|benches?|charging ports?|power sockets?|electrical outlets?|prayer rooms?|common rooms?)\b'),
        ('Physical maintenance', 3, r'\b(?:cleanliness|cleaning|dirty|unclean|sanitation|hygiene|garbage|waste bins?|dustbins?|leaks?|leaking|broken doors?|building maintenance|accessibility|ramps?|shade|covered parking|overcrowded|crowded parking|parking capacity|insufficient space|study room spaces?|study spaces?)\b'),
        ('Physical space context', 1, r'\b(?:parking areas?|parking|classrooms?|campus buildings?|floors?|study rooms?|rooms?|seating|seats|space|physical facilities)\b'),
    ],
    'IT': [
        ('Network and computing', 5, r'\b(?:wi[ -]?fi|internet|routers?|network connectivity|network signal|network access|software|computers?|computer labs?|laptops?|desktop computers?|projectors?|microphones?|headset microphones?|surveillance cameras?|cctv|digital systems?|online portals?|websites?|student portals?|logins?|log in|sign in|passwords?|servers?)\b'),
        ('Digital fault', 3, r'\b(?:system errors?|technical faults?|system crashes?|loading errors?|connection problems?|connectivity|signal strength|network speed|frozen screens?|freez(?:e|es|ing)|electronic equipment|online access)\b'),
    ],
    'Library': [
        ('Library-specific services', 4, r'\b(?:library loans?|library borrowing|borrow(?:ing|ed)? (?:a |the )?(?:textbooks?|books?)|book loans?|loan periods?|library fines?|library policies|library hours|library opening hours|library services?|library bookings?|book renewals?|library collections?|library resources?|library staff|library catalogue|library catalog|library membership|librarian|book reservations?)\b'),
        ('Resources and lending', 2, r'\b(?:textbooks?|books?|lending|loan policies|book borrowing|catalogue|catalog|journals?|reading materials?|resource access)\b'),
        ('Library context', 1, r'\b(?:library|libraries|reading rooms?)\b'),
    ],
    'Student Services': [
        ('Welfare and services', 4, r'\b(?:student welfare|student services?|student support|student affairs|counsell?ing|mental health support|co-curricular|extracurricular|bullying|harassment|canteens?|cafeterias?|catering|food quality|bus services?|shuttle services?|transport(?:ation)? services?|bus schedules?|bus routes?|student clubs?|administrative support|studentship certificates?|student certificates?)\b'),
        ('Support and transport', 2, r'\b(?:welfare|support offices?|support staff|financial aid|scholarships?|transport(?:ation)?|buses|bus|shuttle|food|meals?|cafes?|tea|parking permits?|parking management|student activities|office services?)\b'),
    ],
}
COMPILED = {label: tuple((reason, weight, re.compile(pattern)) for reason, weight, pattern in entries)
            for label, entries in RULES.items()}


def suggestCategory(text):
    """Return a provisional suggestion, or abstain when signals are unclear."""
    if not isinstance(text, str):
        raise TypeError('Complaint text must be a string')
    clean = ' '.join(unicodedata.normalize('NFKC', text).casefold().split())
    clean = re.sub(r'[\u2010-\u2015\u2212]', '-', clean)
    candidates = []
    for label, entries in COMPILED.items():
        hits = [(reason, weight) for reason, weight, pattern in entries if pattern.search(clean)]
        if hits:
            candidates.append((label, sum(weight for _, weight in hits), [reason for reason, _ in hits]))
    candidates.sort(key=lambda item: (-item[1], item[0]))
    if not candidates or candidates[0][1] < 3:
        return {'label': None, 'message': 'No strong category cue. Select the category yourself.', 'signals': [], 'alternatives': []}
    first = candidates[0]
    # Close competing cues are kept for human judgement, not resolved by order.
    if len(candidates) > 1 and candidates[1][1] >= 3 and first[1] - candidates[1][1] <= 1:
        return {'label': None, 'message': 'Competing category cues. Review the primary issue.',
                'signals': first[2], 'alternatives': [item[0] for item in candidates if first[1] - item[1] <= 1]}
    return {'label': first[0], 'message': 'Suggested category (not a saved decision).',
            'signals': first[2], 'alternatives': [item[0] for item in candidates[1:] if item[1] >= 3]}
