"""Local, aggregate-only screening of secondary development candidates.

No genre-based relabelling, model training, or held-out test reads. The cue and
similarity rules are heuristic triage, not ground truth or validation.
"""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import zipfile

from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np

from evaluation import SecondaryDatasetAudit as audit

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / 'results/secondaryDatasetAudit/SecondaryTargetScreen.json'
THRESHOLD = 0.82
TARGETS = {
    'Assessment': re.compile(r'\b(?:grades?|grading|graded|marks?|marking|exams?|examinations?|assessment[s]?|quiz(?:zes)?|rubrics?|resits?|coursework|assignment[s]?|extra credit|test scores?|feedback on (?:my |our )?(?:work|assignments?))\b', re.I),
    'Registration': re.compile(r'\b(?:registr(?:ation|ar)|register(?:ed|ing)?|enrol(?:l?ment|l?ed|l?ing)?|admissions?|admitted|add[ /-]drop|add(?:ing)? (?:a |the )?(?:course|module)|drop(?:ping)? (?:a |the )?(?:course|module)|course selection|module selection|transcripts?|registration record[s]?|student records?)\b', re.I),
    'Library': re.compile(r'\b(?:library|libraries|librarians?|borrow(?:s|ed|ing)?|lending|library loans?|book loans?|catalogue[s]?|catalog[s]?|loan policies|book reservations?|book renewals?)\b', re.I),
}
PRIVACY = re.compile(
    r'\b[A-Za-z0-9.+_-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b'
    r'|https?://|\b(?:\d[ .()+-]?){7,}\d\b'
    r'|\b(?:my name is|student id|student number|passport number|phone number|home address|social security number)\b'
    r'|\b(?:diagnos(?:ed|is)|medical records?|prescribed medication|sexual assault|self.harm|suicide)\b',
    re.I,
)


def loadSecondary(archive, report):
    """Return normalised-key deduplicated text after validating prior audit."""
    if not report.get('ResearcherConfirmsEthicsScope') or not report.get('ResearcherConfirmsReusePermission'):
        raise ValueError('Prior data-use confirmation not recorded')
    if report.get('EligibleForTraining') is not False or report.get('TrainingPerformed') is not False:
        raise ValueError('Unexpected prior audit state')
    archive = Path(archive)
    if archive.stat().st_size > audit.MAX_BYTES:
        raise ValueError('Archive exceeds size limit')
    raw = archive.read_bytes()
    if hashlib.sha256(raw).hexdigest() != report.get('ArchiveSHA256'):
        raise ValueError('Archive does not match recorded audit')
    unique = {}
    count = 0
    nonempty = 0
    with zipfile.ZipFile(io.BytesIO(raw)) as package:
        members = package.infolist()
        if len(members) != 1 or members[0].filename != audit.MEMBER or members[0].file_size > audit.MAX_BYTES:
            raise ValueError('Unexpected archive contents')
        with package.open(audit.MEMBER) as binary:
            with io.TextIOWrapper(binary, encoding='utf-8-sig', newline='') as source:
                reader = csv.DictReader(source, strict=True)
                if not reader.fieldnames or set(reader.fieldnames) != audit.COLUMNS or len(reader.fieldnames) != len(audit.COLUMNS):
                    raise ValueError('Unexpected schema')
                for row in reader:
                    if None in row or any(v is None for v in row.values()):
                        raise ValueError('Malformed row')
                    count += 1
                    key = audit.normalise(row['Reports'])
                    if key:
                        nonempty += 1
                        unique.setdefault(key, row['Reports'])
    if count != report.get('Rows') or len(unique) != report.get('UniqueNonemptyNormalisedComplaintTexts') or count - nonempty != report.get('MissingComplaintText'):
        raise ValueError('Archive counts do not match recorded audit')
    return list(unique.values())


def groupTexts(primaryRecords, secondary, threshold=THRESHOLD):
    """Build connected components; existing primary group IDs remain linked."""
    texts = [r['text'] for r in primaryRecords] + list(secondary)
    n = len(texts)
    if not n or not 0 < threshold <= 1:
        raise ValueError('Invalid grouping input')
    parents = list(range(n))
    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i
    def union(i, j):
        a, b = find(i), find(j)
        if a != b:
            parents[max(a, b)] = min(a, b)
    existing = {}
    for i, row in enumerate(primaryRecords):
        union(existing.setdefault(row['group'], i), i)
    normal = [audit.normalise(t) for t in texts]
    exact = {}
    for i, key in enumerate(normal):
        union(exact.setdefault(key, i), i)
    vector = TfidfVectorizer(analyzer='char', ngram_range=(3, 5), dtype=np.float64)
    matrix = vector.fit_transform(normal)
    similarity = (matrix @ matrix.T).tocoo()
    for i, j, value in zip(similarity.row, similarity.col, similarity.data):
        if i < j and value >= threshold:
            union(int(i), int(j))
    return [find(i) for i in range(n)]


def screen(primaryRecords, secondary):
    roots = groupTexts(primaryRecords, secondary)
    p = len(primaryRecords)
    primaryRoots = set(roots[:p])
    secondaryRoots = roots[p:]
    privateRoots = {root for text, root in zip(secondary, secondaryRoots) if PRIVACY.search(text)}
    counts = {name: {'CueMatchingRows': 0, 'CueMatchingGroups': set(), 'GroupsWithoutDetectedDevelopmentOverlapOrPrivacyCue': set()} for name in TARGETS}
    for text, root in zip(secondary, secondaryRoots):
        for name, cue in TARGETS.items():
            if cue.search(text):
                counts[name]['CueMatchingRows'] += 1
                counts[name]['CueMatchingGroups'].add(root)
                if root not in primaryRoots and root not in privateRoots:
                    counts[name]['GroupsWithoutDetectedDevelopmentOverlapOrPrivacyCue'].add(root)
    output = []
    for name, values in counts.items():
        output.append({'TargetCategory': name, **{k: len(v) if isinstance(v, set) else v for k, v in values.items()}})
    return {
        'PrimaryDevelopmentRows': p,
        'SecondaryNormalisedUniqueRows': len(secondary),
        'SimilarityMethod': 'TF-IDF character 3–5 grams; cosine threshold; connected components; primary group links retained',
        'SimilarityThreshold': THRESHOLD,
        'SecondaryHeuristicGroups': len(set(secondaryRoots)),
        'SecondaryRowsInGroupsTouchingPrimaryDevelopment': sum(r in primaryRoots for r in secondaryRoots),
        'SecondaryGroupsTouchingPrimaryDevelopment': len(set(secondaryRoots) & primaryRoots),
        'SecondaryRowsInGroupsWithPrivacyCue': sum(r in privateRoots for r in secondaryRoots),
        'SecondaryGroupsWithPrivacyCue': len(privateRoots),
        'Targets': output,
        'PublisherGenresUsedForScreening': False,
        'DemographicsUsedAsFeatures': False,
        'ComplaintTextsExported': False,
        'IndependentTestAccessed': False,
        'TrainingPerformed': False,
        'EightCategoryLabelsEstablished': False,
        'EligibleForTraining': False,
        'Interpretation': 'Target cue matches are not labels. Groups are heuristic, can over- or under-group near duplicates, and require manual checking. Privacy cue detection is incomplete; human privacy review is needed. Target-selected development candidates are not an independent or representative validation set. Counts do not establish performance.'
    }


def main():
    from evaluation import EightCategoryReview as primary
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', required=True, type=Path)
    parser.add_argument('--record', action='store_true')
    args = parser.parse_args()
    try:
        primary.verifyPrivatePaths()
        baseline = json.loads(audit.REPORT.read_text(encoding='utf-8'))
        secondary = loadSecondary(args.archive, baseline)
        records, _ = primary.loadDevelopment()
        result = screen(records, secondary)
        result['ArchiveSHA256'] = baseline['ArchiveSHA256']
        result['DataUseConfirmationMethod'] = baseline.get('DataUseConfirmationMethod', 'Unspecified')
        result['DataUsePermissionsIndependentlyVerified'] = False
        if args.record:
            REPORT.parent.mkdir(parents=True, exist_ok=True)
            with REPORT.open('x', encoding='utf-8') as out:
                json.dump(result, out, indent=2, ensure_ascii=False)
                out.write('\n')
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, csv.Error, zipfile.BadZipFile):
        parser.exit(2, 'Target screen stopped. Check the saved audit, local Git privacy checks, unchanged development pool, archive and existing report. No complaint text printed.\n')
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
