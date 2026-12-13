"""Offline diagnostic tests for frozen M6. Failures are findings, not tuning targets."""
import unittest
from unittest.mock import patch
from experiments.source_grounded import ground_evidence, GroundedEngine
from src.pipeline import SelfCorrectingEngine

B = dict(doc_id='b.txt', page=1, text='B supplies C. None of the contracts expired.')
T = dict(subject='B', relation='SUPPLIES', object='C', source='b.txt', page=1, evidence='B supplies C.')

class Robustness(unittest.TestCase):
    def ground(self, changes=None, chunks=None, corpus=None, triples=None):
        return ground_evidence(dict(chunks=[] if chunks is None else chunks, triplets=[dict(T, **(changes or {}))] if triples is None else triples), [B] if corpus is None else corpus)

    def verify(self, answer):
        # Mock only semantic judgement; exercise actual M6 citation checks.
        engine = GroundedEngine(None, None, None)
        with patch.object(SelfCorrectingEngine, '_verify', return_value=(1.0, [dict(claim='B supplies C', supported=True, score=1.0)])):
            return engine._verify(answer, dict(chunks=[B], triplets=[T]))[0]

    def test_01_fabricated_suffix(self): self.assertFalse(self.ground(dict(evidence='B supplies C and D.'))['triplets'])
    def test_02_negated_quote(self): self.assertFalse(self.ground(dict(evidence='B does not supply C.'))['triplets'])
    def test_03_changed_entity(self): self.assertFalse(self.ground(dict(evidence='B supplies D.'))['triplets'])
    def test_04_case_change(self): self.assertFalse(self.ground(dict(evidence='b supplies C.'))['triplets'])
    def test_05_punctuation_change(self): self.assertFalse(self.ground(dict(evidence='B supplies C!'))['triplets'])
    def test_06_wrong_doc(self): self.assertFalse(self.ground(dict(source='other.txt'))['triplets'])
    def test_07_missing_doc(self): self.assertFalse(self.ground(dict(source=None))['triplets'])
    def test_08_string_page(self): self.assertFalse(self.ground(dict(page='1'))['triplets'])
    def test_09_wrong_page_same_quote(self): self.assertFalse(self.ground(dict(page=2))['triplets'])
    def test_10_wrong_doc_same_quote(self): self.assertFalse(self.ground(corpus=[dict(B,doc_id='other.txt')])['triplets'])
    def test_11_mixed_valid_invalid_citation(self): self.assertLess(self.verify('B supplies C [b.txt, p.1] [x.txt, p.1]'),1)
    def test_12_mixed_valid_malformed_citation(self): self.assertLess(self.verify('B supplies C [b.txt, p.1] [x.txt, page 2]'),1)
    def test_13_wrong_citation_page(self): self.assertLess(self.verify('B supplies C [b.txt, p.2]'),1)
    def test_14_repeated_valid_citation(self): self.assertEqual(self.verify('B supplies C [b.txt, p.1] [b.txt, p.1]'),1)
    def test_15_citation_spacing(self): self.assertEqual(self.verify('B supplies C [b.txt,  p. 1]'),1)
    def test_16_tab(self): self.assertEqual(len(self.ground(dict(evidence='B\tsupplies C.'))['triplets']),1)
    def test_17_newline(self): self.assertEqual(len(self.ground(dict(evidence='B\nsupplies C.'))['triplets']),1)
    def test_18_nbsp(self): self.assertEqual(len(self.ground(dict(evidence='B\u00a0supplies C.'))['triplets']),1)
    def test_19_outer_space(self): self.assertEqual(len(self.ground(dict(evidence='  B supplies C.  '))['triplets']),1)
    def test_20_zero_width(self): self.assertFalse(self.ground(dict(evidence='B\u200bsupplies C.'))['triplets'])
    def test_21_duplicate_triplets(self): self.assertEqual(len(self.ground(triples=[T,T])['triplets']),1)
    def test_22_duplicate_initial_chunks(self): self.assertEqual(len(self.ground(chunks=[B,B])['chunks']),1)
    def test_23_duplicate_corpus_chunks(self): self.assertEqual(len(self.ground(corpus=[B,B])['chunks']),1)
    def test_24_mixed_valid_invalid_triplets(self): self.assertEqual(self.ground(triples=[T,dict(T,evidence='fabricated')])['triplets'],[T])
    def test_25_relation_not_entailed(self): self.assertFalse(self.ground(dict(relation='OWNS'))['triplets'])
    def test_26_null_quote(self): self.assertFalse(self.ground(dict(evidence=None))['triplets'])
    def test_27_missing_quote(self): self.assertFalse(self.ground(triples=[{k:v for k,v in T.items() if k!='evidence'}])['triplets'])
    def test_28_empty_corpus(self): self.assertFalse(self.ground(corpus=[])['triplets'])
    def test_29_empty_triplets(self): self.assertEqual(self.ground(chunks=[B],triples=[]),dict(chunks=[B],triplets=[]))
    def test_30_empty_parent_audit(self):
        engine=GroundedEngine(None,None,None)
        with patch.object(SelfCorrectingEngine,'_verify',return_value=(0.0,[])):
            score,_=engine._verify('B supplies C [b.txt, p.1]',dict(chunks=[B],triplets=[]))
            self.assertEqual(score,0)

if __name__=='__main__': unittest.main(verbosity=2)
