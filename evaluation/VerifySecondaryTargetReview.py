"""Fictional-only tests: selection, group independence and coverage accounting."""
import unittest
from evaluation.SecondaryTargetReview import chooseCandidates, coverage, reviewDigest, CAPS


class ReviewTests(unittest.TestCase):
    def test_targets_selection_does_not_create_labels(self):
        primary = [{'id':'ECR001','group':'P1','text':'My exam mark is wrong.'}]
        secondary = ['My exam mark is wrong.', 'I cannot register because the course is full.',
                     'Courses available do not meet degree requirements.', 'My final grade was unfair.',
                     'Library hours are too short.', 'My student ID is 123456789 and registration is wrong.']
        rows, report, roots = chooseCandidates(primary, secondary)
        texts = {r['text'] for r in rows}
        self.assertNotIn('My exam mark is wrong.', texts)
        self.assertNotIn(secondary[-1], texts)
        self.assertIn(secondary[1], texts)
        self.assertIn(secondary[2], texts)
        self.assertIn(secondary[3], texts)
        self.assertIn(secondary[4], texts)
        self.assertEqual(report['SelectedByCueStratum']['Registration'],2)
        self.assertTrue(report['OneRepresentativePerHeuristicGroup'])
        self.assertTrue(all('label' not in r for r in rows))
        again, another, _ = chooseCandidates(primary, secondary)
        self.assertEqual(rows, again)
        self.assertEqual(report, another)
        self.assertNotEqual(reviewDigest(rows, 'secondaryA', 'primary', roots), reviewDigest(rows, 'secondaryB', 'primary', roots))

    def test_cross_category_single_group(self):
        rows, report, _ = chooseCandidates([], ['I cannot register because my library loan is overdue.'])
        self.assertEqual(len(rows),1)
        self.assertEqual(report['SelectedByCueStratum']['Registration'],1)
        self.assertEqual(report['SelectedByCueStratum']['Library'],0)

    def test_coverage_ignores_uncertain_and_excluded(self):
        p = [{'id':'P1'}, {'id':'P2'}, {'id':'P3'}]
        original = {'P1':{'label':'Assessment','confidence':'High'}, 'P2':{'label':'Assessment','confidence':'High'},
                    'P3':{'label':'Unclear','confidence':'Medium'}}
        s = [{'id':'S1','group':'SG0010'}, {'id':'S2','group':'SG0011'}, {'id':'S3','group':'SG0012'}]
        reviewed = {'S1':{'label':'Assessment','confidence':'Medium'}, 'S2':{'label':'Library','confidence':'Low'},
                    'S3':{'label':'Out of scope','confidence':'High'}}
        result, conflicts = coverage(p, original,[0,0,2],s,reviewed,['Assessment','Library'])
        self.assertEqual(result[0]['PrimaryQualifiedRecords'],2)
        self.assertEqual(result[0]['CombinedHeuristicGroups'],2)
        self.assertEqual(result[1]['CombinedHeuristicGroups'],0)
        self.assertEqual(conflicts,0)

    def test_conflicts_detected(self):
        p = [{'id':'P1'}, {'id':'P2'}]
        original = {'P1':{'label':'Assessment','confidence':'High'},'P2':{'label':'Registration','confidence':'High'}}
        _, conflicts = coverage(p,original,[0,0],[],{},['Assessment','Registration'])
        self.assertEqual(conflicts,1)


if __name__ == '__main__':
    unittest.main()
