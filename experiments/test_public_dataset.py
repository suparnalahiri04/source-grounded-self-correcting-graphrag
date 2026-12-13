import unittest
from experiments.public_dataset import chunk_article, prepare

A=dict(url='https://example.org/a',title='Title',body=' '.join(str(i) for i in range(750)),published_at='2023-01-01')
Q=dict(original_index=1,query='Question?',answer='Answer',question_type='inference_query',evidence_list=[dict(url=A['url'],fact='350 351')])
class Tests(unittest.TestCase):
    def test_overlap(self):
        c=chunk_article(A,'public_0001.txt'); self.assertEqual(c[0]['word_end']-c[1]['word_start'],80)
    def test_end(self):
        c=chunk_article(A,'a'); self.assertEqual(c[-1]['word_end'],750)
    def test_short(self):
        self.assertEqual(len(chunk_article(dict(A,body='one two'),'a')),1)
    def test_exact_boundary(self):
        self.assertEqual(len(chunk_article(dict(A,body='word '*400),'a')),1)
    def test_alignment(self):
        _,q,r=prepare([A],[Q]); self.assertEqual(q[0]['evidence'][0]['matching_pages'],[1,2]); self.assertEqual(r['aligned_facts'],1)
    def test_unmatched(self):
        _,_,r=prepare([A],[dict(Q,evidence_list=[dict(url=A['url'],fact='absent')])]); self.assertEqual(len(r['unmatched_facts']),1)
    def test_duplicate(self):
        with self.assertRaises(ValueError): prepare([A,A],[Q])
    def test_metadata(self):
        self.assertIn('2023-01-01',chunk_article(A,'a')[0]['text'])
    def test_missing_url(self):
        with self.assertRaises(ValueError): prepare([A],[dict(Q,evidence_list=[dict(url='missing',fact='x')])])
    def test_no_gold_in_chunks(self):
        c,_,_=prepare([A],[Q]); self.assertNotIn('Question?',c[0]['text'])
if __name__=='__main__': unittest.main(verbosity=2)
