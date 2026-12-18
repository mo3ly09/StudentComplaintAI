"""Fictional-only tests. Never open actual complaint datasets."""
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

from evaluation.SecondaryDatasetAudit import assess, MEMBER

FIELDS = ['Genre', 'Reports', 'Age', 'Gpa', 'Year', 'Count', 'Gender', 'Nationality']


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.scope = self.root / 'fictionalScope.txt'
        self.reuse = self.root / 'fictionalReuse.txt'
        self.scope.write_text('Fictional test only. Not actual approval.')
        self.reuse.write_text('Fictional test only. Not actual approval.')
        self.archive = self.root / 'fictional.zip'

    def makeArchive(self, rows, fields=FIELDS, member=MEMBER):
        buffer = io.StringIO(newline='')
        writer = csv.writer(buffer)
        writer.writerow(fields)
        writer.writerows(rows)
        with zipfile.ZipFile(self.archive, 'w') as z:
            z.writestr(member, buffer.getvalue())

    def testCountsAndPrivacy(self):
        self.makeArchive([
            ['FICTIONAL_GENRE_A', 'Fictional report one', 16, 3.2, 1, 1, 'X', 'TestCountry'],
            ['FICTIONAL_GENRE_A', '  fictional  REPORT ONE ', 18, 2, 2, 1, 'Y', 'OtherCountry'],
            ['FICTIONAL_GENRE_B', 'Fictional report two', 21, 3, 2, 1, 'X', 'TestCountry'],
            ['', ' ', 19, 2, 1, 1, 'Y', 'TestCountry'],
        ])
        result = assess(self.archive, self.scope, self.reuse)
        self.assertEqual(result['Rows'], 4)
        self.assertEqual(result['UniqueNonemptyExactComplaintTexts'], 3)
        self.assertEqual(result['UniqueNonemptyNormalisedComplaintTexts'], 2)
        self.assertEqual(result['RepeatedNormalisedTexts'], 1)
        self.assertEqual(result['MissingComplaintText'], 1)
        self.assertEqual(result['MissingPublisherGenre'], 1)
        self.assertEqual(result['PublisherGenreCountsDescending'], [2, 1])
        for private in ['FICTIONAL_GENRE_A', 'Fictional report', 'TestCountry', 'OtherCountry']:
            self.assertNotIn(private, json.dumps(result))
        self.assertFalse(result['EligibleForTraining'])
        self.assertFalse(result['DataUsePermissionsIndependentlyVerified'])

    def testMissingEvidenceStopsFirst(self):
        self.scope.unlink()
        with self.assertRaises(ValueError):
            assess(self.archive, self.scope, self.reuse)

    def testWrongSchema(self):
        self.makeArchive([], FIELDS[:-1])
        with self.assertRaises(ValueError):
            assess(self.archive, self.scope, self.reuse)

    def testUnexpectedArchiveMember(self):
        self.makeArchive([], member='other.csv')
        with self.assertRaises(ValueError):
            assess(self.archive, self.scope, self.reuse)

    def testMalformedRow(self):
        self.makeArchive([['only one field']])
        with self.assertRaises(ValueError):
            assess(self.archive, self.scope, self.reuse)

    def testArchiveIsNotPermission(self):
        self.makeArchive([])
        with self.assertRaises(ValueError):
            assess(self.archive, self.archive, self.reuse)

    def testExplicitResearcherConfirmations(self):
        self.makeArchive([['Fictional category', 'Fictional issue', 20, 3, 1, 1, 'X', 'Example']])
        result = assess(self.archive, confirmScope=True, confirmReuse=True)
        self.assertEqual(result['DataUseConfirmationMethod'], 'ResearcherSelfReported')
        self.assertTrue(result['ResearcherConfirmsEthicsScope'])
        self.assertTrue(result['ResearcherConfirmsReusePermission'])
        self.assertFalse(result['DataUseEvidenceFilesPresent'])
        self.assertFalse(result['DataUsePermissionsIndependentlyVerified'])
        self.assertFalse(result['TrainingPerformed'])

    def testIncompleteOrMixedConfirmationStopsFirst(self):
        with self.assertRaises(ValueError):
            assess(self.archive, confirmScope=True)
        with self.assertRaises(ValueError):
            assess(self.archive, confirmReuse=True)
        with self.assertRaises(ValueError):
            assess(self.archive, self.scope, self.reuse, confirmScope=True, confirmReuse=True)


if __name__ == '__main__':
    unittest.main()
