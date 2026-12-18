"""Private, bounded secondary development annotation.

Selection cues and heuristic groups are not labels. A reviewer must verify
privacy, primary issue and duplicate-group boundaries before further use.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import re
import secrets
import subprocess

from evaluation import SecondaryDatasetAudit as audit
from evaluation import SecondaryTargetScreen as screening

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / 'data/review/SecondaryTargetReview/ReviewDecisions.json'
REPORT = ROOT / 'results/secondaryDatasetAudit/SecondaryTargetReview.json'
VERSION = 'SecondaryBoundedReview1'
SEED = 42
CAPS = {'Registration': 24, 'Library': 12, 'Assessment': 12}
ORDER = ('Registration', 'Library', 'Assessment')
# Intentionally broad: course availability and records are candidates to
# inspect, not automatically Registration. The original taxonomy is unchanged.
BROAD_REGISTRATION = re.compile(
    r'\b(?:sign(?:ed|ing)? up|registr(?:ation|ar|ant)|register(?:ed|ing)?|enrol(?:l?ed|l?ing|l?ment)?|'
    r'admission[s]?|admitted|application forms?|academic records?|student records?|transcripts?|'
    r'course availability|available courses?|courses? available|lack of (?:available )?courses?|'
    r'limited (?:course|class|module) (?:availability|options|selection)|'
    r'(?:courses?|classes?|modules?) (?:are |is )?(?:full|unavailable|not offered)|'
    r'(?:available|open) (?:slots?|sections?)|waiting lists?|waitlists?|'
    r'course (?:requirements?|prerequisites?|selection)|module (?:selection|prerequisites?)|'
    r'add(?:ing)? (?:a |the |my )?(?:courses?|classes?|modules?)|'
    r'drop(?:ping)? (?:a |the |my )?(?:courses?|classes?|modules?)|'
    r'change(?:s|d)? (?:my |a |the )?(?:major|program(?:me)?|section)|'
    r'transfer credits?|credit transfer|transfer students?|'
    r'graduat(?:e|ion) requirements?|degree requirements?|'
    r'fulfil(?:l)? (?:my |the )?degree requirements?|'
    r'take (?:the |my |these )?(?:courses?|classes?|electives?))\b', re.I
)


def chooseCandidates(primaryRecords, secondary):
    groups = screening.groupTexts(primaryRecords, secondary)
    split = len(primaryRecords)
    pRoots = set(groups[:split])
    sRoots = groups[split:]
    privacyRoots = {g for t, g in zip(secondary, sRoots) if screening.PRIVACY.search(t)}
    # Root => [(stable input order, text)]; keep one representative from every
    # selected group. The complete source remains untouched.
    candidates = {key: defaultdict(list) for key in CAPS}
    directRegistration = set()
    broaderRegistration = set()
    for i, (text, group) in enumerate(zip(secondary, sRoots)):
        if group in pRoots or group in privacyRoots:
            continue
        direct = bool(screening.TARGETS['Registration'].search(text))
        broad = bool(BROAD_REGISTRATION.search(text))
        if direct:
            directRegistration.add(group)
        elif broad:
            broaderRegistration.add(group)
        if direct or broad:
            candidates['Registration'][group].append((i, text, int(direct)))
        for label in ('Library', 'Assessment'):
            if screening.TARGETS[label].search(text):
                candidates[label][group].append((i, text, 0))
    rng = random.Random(SEED)
    selected = []
    used = set()
    selectionCounts = {}
    for label in ORDER:
        roots = sorted(candidates[label])
        rng.shuffle(roots)
        # Prioritise all of the existing direct Registration cue groups.
        if label == 'Registration':
            roots.sort(key=lambda g: g not in directRegistration)
        chosen = 0
        for group in roots:
            if group in used:
                continue
            members = candidates[label][group]
            # Choose a direct match first where available; otherwise use the
            # stable first matching text. No label is saved from this choice.
            i, text, _ = min(members, key=lambda x: (-x[2], x[0]))
            selected.append({'sourceIndex': i, 'text': text, 'group': f'SG{group:04d}', 'stratum': label})
            used.add(group)
            chosen += 1
            if chosen == CAPS[label]:
                break
        selectionCounts[label] = chosen
    rng.shuffle(selected)
    rows = [dict(row, id=f'SCR{index:03d}') for index, row in enumerate(selected, 1)]
    metadata = {
        'SelectionVersion': VERSION,
        'SelectionSeed': SEED,
        'MaxReviewRecords': sum(CAPS.values()),
        'PotentialDirectRegistrationGroups': len(directRegistration),
        'PotentialAdditionalBroadRegistrationGroups': len(broaderRegistration - directRegistration),
        'EligibleCueGroupsBeforeStratumReservation': {label: len(candidates[label]) for label in CAPS},
        'SelectedByCueStratum': selectionCounts,
        'SelectedReviewRecords': len(rows),
        'OneRepresentativePerHeuristicGroup': len({r['group'] for r in rows}) == len(rows),
    }
    return rows, metadata, groups[:split]


def reviewDigest(rows, archiveDigest, primaryDigest, primaryGroups):
    payload = {'version': VERSION, 'archive': archiveDigest, 'primary': primaryDigest,
               'primaryGroups': primaryGroups,
               'rows': [{**r, 'text': hashlib.sha256(r['text'].encode('utf-8')).hexdigest()} for r in rows]}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=True).encode('utf-8')).hexdigest()


def qualified(decision):
    return bool(decision and decision.get('label') not in ('Unclear', 'Out of scope') and decision.get('confidence') in ('High', 'Medium'))


def coverage(primaryRows, primaryDecisions, primaryRoots, secondaryRows, decisions, categories):
    pCounts, sCounts = Counter(), Counter()
    pGroups, sGroups = defaultdict(set), defaultdict(set)
    groupLabels = defaultdict(set)
    for row, root in zip(primaryRows, primaryRoots):
        entry = primaryDecisions.get(row['id'])
        if qualified(entry):
            label = entry['label']
            pCounts[label] += 1
            group = f'SG{root:04d}'
            pGroups[label].add(group)
            groupLabels[group].add(label)
    for row in secondaryRows:
        entry = decisions.get(row['id'])
        if qualified(entry):
            label = entry['label']
            sCounts[label] += 1
            sGroups[label].add(row['group'])
            groupLabels[row['group']].add(label)
    table = [
        {'Category': label, 'PrimaryQualifiedRecords': pCounts[label], 'SecondaryQualifiedRecords': sCounts[label],
         'PrimaryHeuristicGroups': len(pGroups[label]), 'SecondaryHeuristicGroups': len(sGroups[label]),
         'CombinedHeuristicGroups': len(pGroups[label] | sGroups[label]),
         'MeetsProvisionalFiveGroupScreen': len(pGroups[label] | sGroups[label]) >= 5}
        for label in categories
    ]
    return table, sum(len(labels) > 1 for labels in groupLabels.values())


def safeStatePath():
    if not STATE.resolve().is_relative_to((ROOT/'data/review').resolve()):
        raise RuntimeError('Secondary review must be local and private')
    relative = STATE.relative_to(ROOT).as_posix()
    if subprocess.run(['git', 'check-ignore', '-q', '--', relative], cwd=ROOT).returncode != 0:
        raise RuntimeError('Secondary review file must be Git ignored')
    if subprocess.check_output(['git', 'ls-files', '--', 'data/review/SecondaryTargetReview'], cwd=ROOT, text=True).strip():
        raise RuntimeError('Secondary review contains tracked files')


def main():
    from evaluation import EightCategoryReview as primary
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'serve', 'assess', 'record'))
    parser.add_argument('--archive', required=True, type=Path)
    args = parser.parse_args()
    try:
        primary.verifyPrivatePaths()
        safeStatePath()
        auditReport = json.loads(audit.REPORT.read_text(encoding='utf-8'))
        screenReport = json.loads(screening.REPORT.read_text(encoding='utf-8'))
        if screenReport.get('ArchiveSHA256') != auditReport.get('ArchiveSHA256'):
            raise ValueError('Target screen and dataset audit do not match')
        secondary = screening.loadSecondary(args.archive, auditReport)
        primaryRows, _ = primary.loadDevelopment()
        primaryState = primary.readState(primary.REVIEW, primaryRows)
        rows, selection, pGroups = chooseCandidates(primaryRows, secondary)
        if not rows:
            raise ValueError('No review candidates detected')
        digest = reviewDigest(rows, auditReport['ArchiveSHA256'], primary.SOURCE_SHA, pGroups)
        if args.action == 'prepare':
            if STATE.exists():
                raise FileExistsError('Existing secondary decisions preserved')
            STATE.parent.mkdir(parents=True, exist_ok=True)
            primary.writeState(STATE, primary.freshState('human-assisted', digest), initial=True)
            print(json.dumps({**selection, 'SavedDecisions': 0, 'AnnotationMethodSelfReported': 'human-assisted',
                              'PublisherGenresUsed': False, 'IndependentTestAccessed': False,
                              'EightCategoryLabelsEstablished': False, 'TrainingPerformed': False}, indent=2))
            return
        state = primary.readState(STATE, rows, digest)
        if args.action == 'serve':
            from jinja2 import ChoiceLoader, DictLoader
            app = primary.createReviewApp(rows, STATE, secrets.token_urlsafe(48), digest)
            template = (Path(__file__).parent/'templates/SecondaryTargetReview.html').read_text(encoding='utf-8')
            app.jinja_env.loader = ChoiceLoader([DictLoader({'EightCategoryReview.html': template}), app.jinja_env.loader])
            print('Private secondary review at http://127.0.0.1:5002 — never share record text.')
            app.run(host='127.0.0.1', port=5002, debug=False, threaded=False, use_reloader=False)
            return
        decisions = state['decisions']
        table, conflicts = coverage(primaryRows, primaryState['decisions'], pGroups, rows, decisions, primary.CATEGORIES)
        counts = Counter(v['label'] if qualified(v) else 'UnresolvedOrExcluded' for v in decisions.values())
        result = {
            **selection, 'ArchiveSHA256': auditReport['ArchiveSHA256'],
            'DataUseConfirmationMethod': auditReport.get('DataUseConfirmationMethod'),
            'DataUsePermissionsIndependentlyVerified': False,
            'AnnotationMethodSelfReported': state['annotationMethod'],
            'SavedDecisions': len(decisions), 'UnreviewedRecords': len(rows)-len(decisions),
            'UnresolvedOrExcludedSecondaryRecords': counts['UnresolvedOrExcluded'],
            'CandidateLabelledSecondaryRecords': len(decisions)-counts['UnresolvedOrExcluded'],
            'CombinedCandidateCoverage': table,
            'GroupsWithMultipleNewLabels': conflicts,
            'AllCategoriesMeetProvisionalFiveGroupScreen': all(r['MeetsProvisionalFiveGroupScreen'] for r in table),
            'PublisherGenresUsed': False, 'DemographicsUsedAsFeatures': False,
            'PrivacyIndependentlyVerified': False, 'GoldLabelsIndependentlyVerified': False,
            'IndependentTestAccessed': False, 'TrainingPerformed': False,
            'EligibleForTraining': False,
            'Interpretation': 'Provisional reviewed candidates only. Uncertain/excluded decisions are not candidate labels; the primary review and all exclusions are retained. Grouping and privacy review require verification. Target-selected material cannot provide unbiased independent validation.'
        }
        if args.action == 'record':
            REPORT.parent.mkdir(parents=True, exist_ok=True)
            primary.writeState(REPORT, result, initial=True)
        print(json.dumps(result, indent=2, ensure_ascii=False))
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, subprocess.CalledProcessError):
        parser.exit(2, 'Secondary review stopped. Check the saved audits, original private review, archive and existing secondary state. No complaint text printed.\n')


if __name__ == '__main__':
    main()
