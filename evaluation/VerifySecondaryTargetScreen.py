"""Fictional-only tests for local candidate screening."""
import csv
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

from evaluation import SecondaryDatasetAudit as audit
from evaluation.SecondaryTargetScreen import groupTexts, loadSecondary, screen


class TargetScreenTests(unittest.TestCase):
    def test_existing_groups_and_duplicates(self):
        primary = [
            {'group': 'F1', 'text': 'The theoretical exam timetable overlaps a class.'},
            {'group': 'F1', 'text': 'A different invented description of the issue.'},
        ]
        secondary = [' THE THEORETICAL EXAM TIMETABLE OVERLAPS A CLASS. ', 'The cafeteria meal selection is poor.']
        groups = groupTexts(primary, secondary)
        self.assertEqual(groups[0], groups[1])
        self.assertEqual(groups[0], groups[2])
        self.assertNotEqual(groups[0], groups[3])

    def test_near_duplicate_groups(self):
        groups = groupTexts([], ['The fictional library borrowing policy prevents me from borrowing my required book.', 'The fictional library borrowing policy prevents me from borrowing my required books.'])
        self.assertEqual(groups[0], groups[1])

    def test_target_counts_and_privacy(self):
        primary = [{'group': 'F1', 'text': 'Registration record is incorrect.'}]
        secondary = ['Registration record is incorrect.', 'My exam grade is unfair.', 'Library hours are too short.', 'My student ID is 12345678 and my exam grade is missing.']
        result = screen(primary, secondary)
        targets = {row['TargetCategory']: row for row in result['Targets']}
        self.assertEqual(targets['Registration']['CueMatchingRows'], 1)
        self.assertEqual(targets['Registration']['GroupsWithoutDetectedDevelopmentOverlapOrPrivacyCue'], 0)
        self.assertEqual(targets['Library']['GroupsWithoutDetectedDevelopmentOverlapOrPrivacyCue'], 1)
        self.assertEqual(targets['Assessment']['CueMatchingRows'], 2)
        self.assertEqual(targets['Assessment']['GroupsWithoutDetectedDevelopmentOverlapOrPrivacyCue'], 1)
        text = json.dumps(result)
        for raw in secondary:
            self.assertNotIn(raw, text)
        self.assertNotIn('12345678', text)
        self.assertFalse(result['EligibleForTraining'])
        self.assertFalse(result['IndependentTestAccessed'])

    def test_archive_gate_and_normalisation(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / 'fictional.zip'
            buf = io.StringIO(newline='')
            writer = csv.writer(buf)
            writer.writerow(['Genre','Reports','Age','Gpa','Year','Count','Gender','Nationality'])
            writer.writerow(['Fictional genre A','The fictional library is closed.',19,2,1,1,'F','Test'])
            writer.writerow(['Fictional genre B','  THE FICTIONAL LIBRARY IS CLOSED. ',18,3,1,1,'X','Test'])
            with zipfile.ZipFile(archive,'w') as z:
                z.writestr(audit.MEMBER,buf.getvalue())
            report = {'ResearcherConfirmsEthicsScope': True,'ResearcherConfirmsReusePermission': True,
            'EligibleForTraining':False,'TrainingPerformed':False,'ArchiveSHA256':hashlib.sha256(archive.read_bytes()).hexdigest(),
            'Rows':2,'UniqueNonemptyNormalisedComplaintTexts':1,'MissingComplaintText':0}
            self.assertEqual(loadSecondary(archive,report), ['The fictional library is closed.'])
            with self.assertRaises(ValueError):
                loadSecondary(archive,{**report,'ArchiveSHA256':'invalid'})
            with self.assertRaises(ValueError):
                loadSecondary(archive,{**report,'ResearcherConfirmsReusePermission':False})
            with self.assertRaises(ValueError):
                loadSecondary(archive,{**report,'Rows':3})


if __name__ == '__main__':
    unittest.main()
