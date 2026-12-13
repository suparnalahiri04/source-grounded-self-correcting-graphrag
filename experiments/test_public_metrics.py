import unittest
from experiments.public_metrics import evidence_scores, external_scores, score_public, external_payload

class PublicMetricsTests(unittest.TestCase):
    def setUp(self):
        self.ref=[dict(doc_id='public_0001.txt',text='fact A',matching_pages=[1,2]),dict(doc_id='public_0001.txt',text='fact B',matching_pages=[3])]
        self.ev={'chunks':[dict(doc_id='public_0001.txt',page=2,text='fact A')], 'triplets':[dict(source='public_0001.txt',page=3)]}
    def test_document_vs_fact(self):
        s=evidence_scores(self.ev,self.ref,'')
        self.assertEqual(s['document_recall'],1)
        self.assertEqual(s['fact_recall'],.5)
    def test_overlap(self):
        self.ev['chunks'].append(dict(doc_id='public_0001.txt',page=1))
        self.assertEqual(evidence_scores(self.ev,self.ref,'')['fact_recall'],.5)
    def test_citation(self):
        s=evidence_scores(self.ev,self.ref,'[public_0001.txt, p.2] [public_0001.txt, p.3]')
        self.assertEqual(s['fact_citation_coverage'],.5)
        self.assertEqual(s['citation_existence'],.5)
    def test_no_gold(self):
        self.assertIsNone(evidence_scores(self.ev,[],'')['fact_recall'])
    def test_no_citations(self):
        self.assertIsNone(evidence_scores(self.ev,self.ref,'')['citation_existence'])
    def test_abstention(self):
        self.assertEqual(external_scores(dict(abstained=True,answerable=False))['strict_success'],1)
        self.assertEqual(external_scores(dict(abstained=True,answerable=True))['overall_success'],0)
    def test_strict(self):
        j=dict(total_claims=2,supported_claims=1,supported_citations=1,correctness=1,completeness=1,reason='test')
        s=external_scores(dict(abstained=False,answerable=True,citation_count=1),j)
        self.assertEqual((s['overall_success'],s['strict_success']),(1,0))
    def test_payload(self):
        q=dict(question_id='q',question='What?',category='inference_query',reference_answer='A',answerable=True,evidence=self.ref)
        r=dict(answer='A [public_0001.txt, p.2]',abstained=False,method_id='M6',evidence=self.ev)
        row=score_public(q,r)
        self.assertEqual(row['exact_match'],1)
        self.assertNotIn('matching_pages',external_payload(row,q)['reference_evidence'][0])
if __name__=='__main__': unittest.main()
