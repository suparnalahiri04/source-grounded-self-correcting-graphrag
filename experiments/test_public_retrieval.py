import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch
from src.pipeline import Config, LLMClient, HybridStore
from experiments.public_retrieval import PublicStore

class LocalLLM(LLMClient):
    def __init__(self):
        self.vocab = {}
    def generate(self, *args, **kwargs):
        raise AssertionError('No API calls allowed')

class TestPublicRetrieval(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        cfg = Config(top_k_chunks=1, cache_file=Path(self.tmp.name)/'cache.json')
        self.store = PublicStore(LocalLLM(), cfg, candidate_k=1)
        self.docs = [{'doc_id': 'a.txt', 'page':1, 'text':'Alpha owns Beta'}, {'doc_id':'b.txt','page':1,'text':'Gamma owns Delta'}]
        self.store.index(self.docs)

    def test_no_extraction_at_index(self):
        self.assertEqual(self.store.extraction_requests, 0)
        self.assertEqual(self.store.triplets, [])

    def test_candidate_limit_and_isolation(self):
        def extract(d):
            a, _, b = d['text'].split()
            return [dict(subject=a, relation='OWNS', object=b, source=d['doc_id'], page=1, evidence=d['text'])]
        with patch.object(self.store, '_extract_triplets', side_effect=extract) as mock:
            self.assertEqual(self.store._graph_retrieve('Alpha')[0]['source'], 'a.txt')
            self.assertEqual(self.store._graph_retrieve('Gamma')[0]['source'], 'b.txt')
            self.assertEqual(mock.call_count, 2)
            self.assertEqual(self.store.triplets, [])

    def test_cleanup_on_failure(self):
        with patch.object(self.store, '_extract_triplets', side_effect=RuntimeError('test')):
            with self.assertRaises(RuntimeError):
                self.store._graph_retrieve('Alpha')
        self.assertEqual(self.store.triplets, [])

    def test_cache_reuse(self):
        with patch.object(self.store.llm, 'generate', return_value='[{"subject":"Alpha","relation":"owns","object":"Beta","evidence":"Alpha owns Beta"}]') as mock:
            self.store._graph_retrieve('Alpha')
            self.store._graph_retrieve('Alpha')
            self.assertEqual(mock.call_count, 1)
        self.assertTrue(self.store.cfg.cache_file.exists())

if __name__ == '__main__':
    unittest.main()
