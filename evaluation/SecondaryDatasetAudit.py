"""Local aggregate-only screening of the secondary complaint archive.

Run with actual data only after confirming permitted dataset reuse and
institutional ethics scope. This script cannot authenticate permissions.
"""
import argparse
import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path
import re
import unicodedata
import zipfile

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / 'results/secondaryDatasetAudit/SecondaryDatasetAudit.json'
MEMBER = 'Datasetprojpowerbi.csv'
COLUMNS = {'Genre', 'Reports', 'Age', 'Gpa', 'Year', 'Count', 'Gender', 'Nationality'}
MAX_BYTES = 5_000_000


def requireEvidence(scope, reuse, archive, confirmScope=False, confirmReuse=False):
    if confirmScope or confirmReuse:
        if not (confirmScope and confirmReuse) or scope is not None or reuse is not None:
            raise ValueError('Use both explicit confirmations or both documentary evidence paths.')
        return 'ResearcherSelfReported'
    if scope is None or reuse is None:
        raise ValueError('Both documentary permission evidence paths are required.')
    for path in (Path(scope), Path(reuse)):
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError('Both nonempty local permission evidence files are required.')
        if path.resolve() == Path(archive).resolve():
            raise ValueError('The dataset itself is not permission evidence.')
    return 'ResearcherSuppliedEvidenceFilesPresent'


def normalise(text):
    return re.sub(r'\s+', ' ', unicodedata.normalize('NFKC', text).strip().casefold())


def assess(archive, scope=None, reuse=None, confirmScope=False, confirmReuse=False):
    permissionMethod = requireEvidence(scope, reuse, archive, confirmScope, confirmReuse)
    archive = Path(archive)
    if archive.stat().st_size > MAX_BYTES:
        raise ValueError('Archive exceeds the local audit size limit.')
    with zipfile.ZipFile(archive) as package:
        members = package.infolist()
        if len(members) != 1 or members[0].filename != MEMBER or members[0].file_size > MAX_BYTES:
            raise ValueError('Unexpected archive contents; no records processed.')
        with package.open(MEMBER) as raw:
            with io.TextIOWrapper(raw, encoding='utf-8-sig', newline='') as stream:
                reader = csv.DictReader(stream, strict=True)
                if reader.fieldnames is None or set(reader.fieldnames) != COLUMNS or len(reader.fieldnames) != len(COLUMNS):
                    raise ValueError('Unexpected CSV schema; no records processed.')
                totals = 0
                emptyText = 0
                emptyGenre = 0
                texts = set()
                normalised = set()
                genres = Counter()
                for row in reader:
                    if None in row or any(value is None for value in row.values()):
                        raise ValueError('Malformed CSV row; audit stopped.')
                    totals += 1
                    report, genre = row['Reports'], row['Genre'].strip()
                    key = normalise(report)
                    if key:
                        texts.add(report)
                        normalised.add(key)
                    else:
                        emptyText += 1
                    if genre:
                        genres[genre] += 1
                    else:
                        emptyGenre += 1
    return {
        'Source': 'Omar Sobhy — University Students Complaints and Reports (Kaggle)',
        'ArchiveSHA256': hashlib.sha256(archive.read_bytes()).hexdigest(),
        'DataUseConfirmationMethod': permissionMethod,
        'ResearcherConfirmsEthicsScope': True,
        'ResearcherConfirmsReusePermission': True,
        'DataUseEvidenceFilesPresent': permissionMethod == 'ResearcherSuppliedEvidenceFilesPresent',
        'DataUsePermissionsIndependentlyVerified': False,
        'Rows': totals,
        'MissingComplaintText': emptyText,
        'MissingPublisherGenre': emptyGenre,
        'UniqueNonemptyExactComplaintTexts': len(texts),
        'UniqueNonemptyNormalisedComplaintTexts': len(normalised),
        'RepeatedNormalisedTexts': totals - emptyText - len(normalised),
        'NumberOfPublisherGenres': len(genres),
        'PublisherGenreCountsDescending': sorted(genres.values(), reverse=True),
        'DemographicsUsedAsFeatures': False,
        'ComplaintTextsExported': False,
        'PublisherGenresExported': False,
        'CrossSourceOverlapChecked': False,
        'EightCategoryLabelsEstablished': False,
        'IndependentTestAccessed': False,
        'TrainingPerformed': False,
        'EligibleForTraining': False,
        'Interpretation': 'Aggregate-only screening. Researcher confirmations and file presence do not independently establish permission. Normalised duplicates are not distinct complaint groups. Publisher genres are not eight-category ground truth.'
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', required=True, type=Path)
    parser.add_argument('--scope-confirmation', type=Path, help='Actual institutional confirmation file')
    parser.add_argument('--reuse-confirmation', type=Path, help='Actual dataset reuse permission file')
    parser.add_argument('--confirm-ethics-scope', action='store_true', help='Researcher attests that the intended use is within confirmed institutional ethics scope')
    parser.add_argument('--confirm-reuse-permission', action='store_true', help='Researcher attests that the intended dataset reuse has been permitted')
    parser.add_argument('--record', action='store_true', help='Save aggregate evidence without overwriting')
    args = parser.parse_args()
    try:
        result = assess(args.archive, args.scope_confirmation, args.reuse_confirmation,
                        args.confirm_ethics_scope, args.confirm_reuse_permission)
    except (OSError, ValueError, UnicodeError, csv.Error, zipfile.BadZipFile):
        parser.exit(2, 'Audit stopped: check both permission confirmations (or evidence files), archive and expected schema. No complaint text was printed.\n')
    if args.record:
        REPORT.parent.mkdir(parents=True, exist_ok=True)
        try:
            with REPORT.open('x', encoding='utf-8') as stream:
                json.dump(result, stream, indent=2, ensure_ascii=False)
                stream.write('\n')
        except FileExistsError:
            parser.exit(2, 'Existing assessment preserved. Do not overwrite it.\n')
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
