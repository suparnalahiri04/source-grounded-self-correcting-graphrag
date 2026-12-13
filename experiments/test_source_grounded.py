import unittest
from types import SimpleNamespace
from unittest.mock import patch
from experiments.source_grounded import ground_evidence, GroundedEngine, GroundedAdapter
from src.pipeline import SelfCorrectingEngine
from experiments.retrieval_adapter import RetrievalAdapter

A = {'doc_id':'a.txt','page':1,'text':'A acquired B.'}
B = {'doc_id':'b.txt','page':1,'text':'B supplies C.'}
T = {'subject':'B','relation':'SUPPLIES','object':'C','source':'b.txt','page':1,'evidence':'B supplies C.'}

class GroundingTests(unittest.TestCase):
    def test_source_expansion(self):
        self.assertEqual(ground_evidence({'chunks':[A],'triplets':[T]},[A,B])['chunks'],[A,B])
    def test_missing_source(self):
        self.assertEqual(ground_evidence({'chunks':[A],'triplets':[T]},[A])['triplets'],[])
    def test_wrong_quote(self):
        self.assertEqual(ground_evidence({'chunks':[A],'triplets':[dict(T,evidence='B owns C.')]},[A,B])['triplets'],[])
    def test_empty_quote(self):
        self.assertEqual(ground_evidence({'chunks':[A],'triplets':[dict(T,evidence=' ')]},[A,B])['triplets'],[])
    def test_wrong_page(self):
        self.assertEqual(ground_evidence({'chunks':[A],'triplets':[dict(T,page=2)]},[A,B])['triplets'],[])
    def test_whitespace(self):
        self.assertEqual(len(ground_evidence({'chunks':[A],'triplets':[dict(T,evidence='B  supplies C.')]},[A,B])['triplets']),1)
    def test_no_duplicate_chunks(self):
        self.assertEqual(ground_evidence({'chunks':[A,B],'triplets':[T,T]},[A,B])['chunks'],[A,B])
    def test_adapter(self):
        adapter=GroundedAdapter(SimpleNamespace(chunks=[A,B]),None)
        with patch.object(RetrievalAdapter,'retrieve',return_value={'chunks':[A],'triplets':[T]}):
            self.assertEqual(adapter.retrieve('question')['chunks'],[A,B])
    def verify(self, answer):
        engine=GroundedEngine(None,None,None)
        with patch.object(SelfCorrectingEngine,'_verify',return_value=(1.0,[{'claim':'B supplies C','supported':True,'score':1.0}])) as mock:
            result=engine._verify(answer,{'chunks':[B],'triplets':[T]})
            self.assertEqual(mock.call_args.args[1]['triplets'],[])
            self.assertIn('[b.txt, p.1]',mock.call_args.args[1]['chunks'][0]['text'])
            return result
    def test_valid_citation(self):
        self.assertEqual(self.verify('B supplies C [b.txt, p.1]')[0],1.0)
    def test_invalid_citation(self):
        self.assertLess(self.verify('B supplies C [a.txt, p.1]')[0],1.0)
    def test_missing_citation(self):
        self.assertLess(self.verify('B supplies C')[0],1.0)
    def test_retry_grounding(self):
        engine=GroundedEngine(None,SimpleNamespace(chunks=[A,B]),None)
        with patch.object(SelfCorrectingEngine,'_expand_evidence',return_value=({'chunks':[A],'triplets':[T]},{})):
            result,event=engine._expand_evidence('question',{'chunks':[A],'triplets':[]},[])
            self.assertEqual(result['chunks'],[A,B])
            self.assertEqual(event['added_chunks'],1)

if __name__=='__main__':
    unittest.main(verbosity=2)
