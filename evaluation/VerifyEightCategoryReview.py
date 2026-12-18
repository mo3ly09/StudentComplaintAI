"""Synthetic verification of the local review utility. Never opens research data."""
import csv
import io
from pathlib import Path
import re
import tempfile
import unittest

from evaluation import EightCategoryReview as review


def sourceRow(text, category='Academic', department='Department Head', group='PrivateGroup1'):
    return dict(zip(review.FIELDS,(text,category,department,group)))


def syntheticCoverage():
    records=[]
    state=review.freshState('human')
    for category in review.CATEGORIES:
        for i in range(12):
            ident=f'ECR{len(records)+1:03d}'
            records.append({'id':ident,'text':f'Fictional text {ident}','group':f'{category}-{i}'})
            state['decisions'][ident]=review.decision(category,'High','')
    return records,state


class ReviewTests(unittest.TestCase):
    def testNormalisationAndDeduplication(self):
        rows=[sourceRow('  Fictional CAFÉ  '),sourceRow('fictional cafe\u0301'),sourceRow('Another example',group='G2')]
        records,counts=review.prepareRows(rows)
        self.assertEqual(counts,(3,2,2))
        self.assertEqual(records,review.prepareRows(rows)[0])
        self.assertTrue(all(set(row)=={'id','text','group'} for row in records))

    def testConflictAndUnknownField(self):
        with self.assertRaises(ValueError):
            review.prepareRows([sourceRow('Same'),sourceRow('same',category='Finance')])
        with self.assertRaises(ValueError):
            review.prepareRows([sourceRow('Example',category='Fees')])

    def testPinnedSource(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'fictional.csv'
            output=io.StringIO(newline='')
            writer=csv.DictWriter(output,fieldnames=review.FIELDS)
            writer.writeheader()
            writer.writerow(sourceRow('Fictional issue.'))
            raw=output.getvalue().encode('utf-8')
            path.write_bytes(raw)
            digest=review.sha(raw)
            self.assertEqual(review.loadDevelopment(path,digest,(1,1,1))[1],(1,1,1))
            with self.assertRaises(ValueError):
                review.loadDevelopment(path,digest,(2,2,2))
            path.write_bytes(raw+b'\n')
            with self.assertRaisesRegex(ValueError,'checksum mismatch'):
                review.loadDevelopment(path,digest,(1,1,1))

    def testDecisionValidation(self):
        self.assertIsNone(review.decision('','',''))
        self.assertEqual(review.decision('Fees','Medium',' note ')['note'],'note')
        for inputs in (('Unknown','High',''),('Fees','',''),('Unclear','High',''),('Out of scope','High',''),('Academic','Low',''),('Academic','High','x'*301)):
            with self.subTest(inputs=inputs):
                with self.assertRaises(ValueError):
                    review.decision(*inputs)

    def testInvalidState(self):
        records=[{'id':'ECR001','text':'Fictional','group':'G'}]
        state=review.freshState('human')
        state['decisions']['ECR002']=review.decision('Assessment','High','')
        with self.assertRaises(ValueError):
            review.validateState(state,records,review.SOURCE_SHA)

    def testIncompleteAndExclusions(self):
        records=[{'id':f'ECR{i:03d}','text':'Fictional','group':str(i)} for i in range(1,5)]
        state=review.freshState('human')
        state['decisions']={
            'ECR001':review.decision('Academic','Low','Ambiguous'),
            'ECR002':review.decision('Unclear','Medium','Uncertain'),
            'ECR003':review.decision('Out of scope','High','No category fits')}
        summary=review.countsFor(records,state)
        self.assertEqual((summary['UnreviewedRecords'],summary['UncertainRecords'],summary['ExcludedOutOfScopeRecords']),(1,2,1))
        self.assertFalse(summary['EligibleForDevelopmentExperiment'])

    def testGroupScreenNotRowCount(self):
        records,state=syntheticCoverage()
        for row in records:
            if state['decisions'][row['id']]['label']=='Academic':
                row['group']='One repeated issue'
        result=review.countsFor(records,state)
        self.assertEqual(result['CategoryCoverage'][0]['ReviewedRecords'],12)
        self.assertEqual(result['CategoryCoverage'][0]['DistinctGroups'],1)
        self.assertFalse(result['EligibleForDevelopmentExperiment'])

    def testGroupFoldCoverageAndAiDraftGate(self):
        records,state=syntheticCoverage()
        result=review.countsFor(records,state)
        self.assertTrue(result['EligibleForDevelopmentExperiment'])
        self.assertEqual(len(result['FoldCoverage']),3)
        self.assertTrue(all(f['GroupOverlap']==0 and f['AllCategoriesInBothPartitions'] for f in result['FoldCoverage']))
        self.assertFalse(result['GoldLabelsIndependentlyVerified'])
        state['annotationMethod']='ai-draft'
        result=review.countsFor(records,state)
        self.assertFalse(result['EligibleForDevelopmentExperiment'])
        self.assertIsNone(result['ThreeFoldDevelopmentCoverageFeasible'])

    def testLocalReview(self):
        records=[{'id':f'ECR{i:03d}','text':f'Fictional <script> {i}','group':f'PRIVATEGROUP{i}'} for i in range(1,14)]
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'review.json'
            initial=review.freshState('human')
            review.writeState(path,initial,initial=True)
            start=path.read_bytes()
            with self.assertRaises(FileExistsError):
                review.writeState(path,initial,initial=True)
            app=review.createReviewApp(records,path,'test-only-secret')
            client=app.test_client()
            response=client.get('/')
            self.assertEqual(response.status_code,200)
            html=response.get_data(as_text=True)
            self.assertIn('&lt;script&gt;',html)
            self.assertNotIn('PRIVATEGROUP',html)
            self.assertNotIn('Original category',html)
            self.assertNotIn('ECR013',html)
            self.assertEqual(response.headers['Cache-Control'],'no-store')
            self.assertIn("default-src 'none'",response.headers['Content-Security-Policy'])
            self.assertEqual(path.read_bytes(),start)
            self.assertEqual(client.get('/?page=0').status_code,400)
            self.assertEqual(client.get('/?page=2&page=1').status_code,400)
            self.assertEqual(client.get('/?other=1').status_code,400)
            self.assertEqual(client.get('/',headers={'Host':'untrusted.example'}).status_code,400)
            self.assertIn('ECR013',client.get('/?page=2').get_data(as_text=True))
            form={'csrf':re.search(r'name="csrf" value="([^"]+)"',html).group(1),
                  'page':'1','revision':'0','action':'next'}
            for row in records[:12]:
                for field in ('label','confidence','note'):
                    form[field+row['id']]=''
            form['labelECR001']='Fees'
            form['confidenceECR001']='High'
            form['labelECR002']='Unclear'
            form['confidenceECR002']='Medium'
            bad=client.post('/save',data=form)
            self.assertEqual(bad.status_code,400)
            self.assertIn('No changes saved',bad.get_data(as_text=True))
            self.assertIn('value="Fees" selected',bad.get_data(as_text=True))
            self.assertEqual(path.read_bytes(),start)
            form['noteECR002']='Insufficient fictional evidence.'
            self.assertEqual(client.post('/save',data={**form,'csrf':'incorrect'}).status_code,400)
            self.assertEqual(path.read_bytes(),start)
            success=client.post('/save',data=form)
            self.assertEqual(success.status_code,303)
            self.assertIn('page=2',success.headers['Location'])
            saved=review.readState(path,records)
            self.assertEqual(saved['revision'],1)
            self.assertEqual(len(saved['decisions']),2)
            self.assertEqual(saved['decisions']['ECR001']['label'],'Fees')
            self.assertNotIn('PRIVATEGROUP',path.read_text())
            self.assertNotIn('Fictional <script>',path.read_text())
            latest=path.read_bytes()
            self.assertEqual(client.post('/save',data=form).status_code,409)
            self.assertEqual(path.read_bytes(),latest)
            self.assertEqual(list(Path(folder).glob('*.tmp')),[])
            self.assertIn('value="Fees" selected',client.get('/?page=1').get_data(as_text=True))


if __name__=='__main__':
    unittest.main(verbosity=2)
