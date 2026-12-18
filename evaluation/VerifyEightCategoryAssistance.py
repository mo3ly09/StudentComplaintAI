"""Verification with fictional records only, including review persistence."""
import re
import tempfile
import unittest
from pathlib import Path

from evaluation import EightCategoryReview as review
from evaluation import EightCategorySuggestions as suggestions


class AssistanceTests(unittest.TestCase):
    def testTaxonomy(self):
        self.assertEqual(set(suggestions.RULES),set(review.CATEGORIES))

    def testFictionalExamples(self):
        examples = {
            'Academic':'The instructor repeatedly cancels teaching sessions.',
            'Assessment':'The final exam marks are incorrect.',
            'Registration':'My enrolment record needs correction.',
            'Fees':'My tuition invoice contains an incorrect charge.',
            'Facilities':'The restroom water supply has stopped.',
            'IT':'The Wi-Fi network disconnects repeatedly.',
            'Library':'My library loan period is too short.',
            'Student Services':'The counselling office never responds.',
        }
        for category, example in examples.items():
            with self.subTest(category=category):
                self.assertEqual(suggestions.suggestCategory(example)['label'],category)

    def testAbstention(self):
        self.assertIsNone(suggestions.suggestCategory('Please investigate this issue.')['label'])
        result=suggestions.suggestCategory('Exams and tuition both need attention.')
        self.assertIsNone(result['label'])
        self.assertEqual(set(result['alternatives']),{'Assessment','Fees'})
        self.assertIsNone(suggestions.suggestCategory('The library needs attention.')['label'])

    def testLocalUnicodeAndBoundaryHandling(self):
        self.assertEqual(suggestions.suggestCategory('Wi‑Fi is unreliable.')['label'],'IT')
        self.assertIsNone(suggestions.suggestCategory('A showcase for friendship.')['label'])

    def testPreservationAndExplicitSave(self):
        records=[
            {'id':'ECR001','text':'Fictional Wi-Fi connection failure.','group':'private1'},
            {'id':'ECR002','text':'Fictional broken washroom.','group':'private2'},
            {'id':'ECR003','text':'Fictional difficulty.','group':'private3'},
        ]
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'review.json'
            state=review.freshState('human-assisted')
            state['decisions']['ECR001']=review.decision('IT','High','Existing verified decision.')
            state['revision']=4
            review.writeState(path,state,initial=True)
            before=path.read_bytes()
            app=review.createReviewApp(records,path,'fictional-test-secret')
            client=app.test_client()
            response=client.get('/')
            html=response.get_data(as_text=True)
            self.assertEqual(response.status_code,200)
            self.assertIn('Local annotation assistance is on',html)
            self.assertIn('data-row="ECR002" data-category="Facilities"',html)
            self.assertIn('No automatic recommendation',html)
            self.assertIn('Previously saved decision',html)
            self.assertNotIn('data-row="ECR001"',html)
            self.assertNotIn('data-row="ECR003"',html)
            section=html.split('id="labelECR002"')[1].split('</select>')[0]
            self.assertNotIn(' selected',section)
            confidence=html.split('id="confidenceECR002"')[1].split('</select>')[0]
            self.assertNotIn(' selected',confidence)
            self.assertEqual(path.read_bytes(),before)
            self.assertIn("script-src 'self'",response.headers['Content-Security-Policy'])
            script=client.get('/static/EightCategorySuggestions.js')
            self.assertEqual(script.status_code,200)
            self.assertNotIn('fetch(',script.get_data(as_text=True))
            self.assertNotIn('.submit(',script.get_data(as_text=True))
            script.close()
            form={'csrf':re.search(r'name="csrf" value="([^"]+)"',html).group(1),
                  'page':'1','revision':'4','action':'save',
                  'labelECR001':'IT','confidenceECR001':'High','noteECR001':'Existing verified decision.',
                  'labelECR002':'Facilities','confidenceECR002':'Medium','noteECR002':'',
                  'labelECR003':'','confidenceECR003':'','noteECR003':''}
            self.assertEqual(client.post('/save',data={**form,'confidenceECR002':''}).status_code,400)
            self.assertEqual(path.read_bytes(),before)
            self.assertEqual(client.post('/save',data=form).status_code,303)
            saved=review.readState(path,records)
            self.assertEqual(saved['decisions']['ECR001'],state['decisions']['ECR001'])
            self.assertEqual(saved['decisions']['ECR002']['label'],'Facilities')
            self.assertNotIn('ECR003',saved['decisions'])
            self.assertEqual(saved['revision'],5)
            self.assertIn('Previously saved decision',client.get('/').get_data(as_text=True))

    def testOtherMethodsRemainUnassisted(self):
        records=[{'id':'ECR001','text':'Fictional Wi-Fi problem.','group':'private'}]
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'review.json'
            for method in ('human','ai-draft'):
                review.writeState(path,review.freshState(method))
                html=review.createReviewApp(records,path,'fictional-secret').test_client().get('/').get_data(as_text=True)
                self.assertNotIn('Local annotation assistance is on',html)
                self.assertNotIn('data-category="IT"',html)

    def testReportDoesNotClaimGoldOrTraining(self):
        state=review.freshState('human-assisted')
        summary=review.countsFor([{'id':'ECR001','text':'Fictional text','group':'G'}],state)
        self.assertTrue(summary['LocalPhraseDraftAssistantAvailable'])
        self.assertFalse(summary['PerRecordAssistanceProvenanceRecorded'])
        self.assertFalse(summary['GoldLabelsIndependentlyVerified'])
        self.assertFalse(summary['TrainingPerformed'])
        self.assertFalse(summary['EligibleForDevelopmentExperiment'])


if __name__=='__main__':
    unittest.main(verbosity=2)
