from pathlib import Path
from tempfile import TemporaryDirectory
from src.pipeline import Config, HybridStore, SelfCorrectingEngine

class MockLLM:
    calls = 0
    def generate(self, prompt, temperature=0):
        self.calls += 1
        return '[]'

with TemporaryDirectory() as tmp:
    cfg = Config(cache_file=Path(tmp)/'cache.json')
    llm = MockLLM()
    store = HybridStore(llm, cfg)
    doc = {'doc_id':'a.pdf','page':1,'text':'Original'}
    store._extract_triplets(doc)
    store._extract_triplets(doc)
    assert llm.calls == 1
    print('Repeated document: PASS')
    store._extract_triplets(dict(doc,text='Changed'))
    assert llm.calls == 2
    print('Changed document: PASS')
    cfg.llm_models = ['other-model']
    store._extract_triplets(doc)
    assert llm.calls == 3
    print('Changed model: PASS')

class Store:
    index_revision = 1
    def retrieve(self, question):
        return {'chunks':[{'doc_id':'a.pdf','page':1,'text':'Fact'}], 'triplets':[]}

class Engine(SelfCorrectingEngine):
    def _draft_answer(self, *args, **kwargs):
        return 'Fact [a.pdf, p.1]'
    def _verify(self, *args):
        return 1.0, [{'claim':'Fact','supported':True,'score':1.0}]

engine = Engine(None, Store(), Config())
first = engine.run('Question')
assert not first['cached'] and engine.run('Question')['cached']
assert not engine.run('Question', use_cache=False)['cached']
print('Query cache and bypass: PASS')
engine.store.index_revision += 1
assert not engine.run('Question')['cached']
print('Index invalidation: PASS')
assert first['retrieved_sources'] == [{'doc_id':'a.pdf','page':1}]
first['retrieved_sources'].clear()
assert engine.run('Question')['retrieved_sources'] == [{'doc_id':'a.pdf','page':1}]
print('Source metadata and cache isolation: PASS')
print('FINAL RESULT: 6/6 tests passed')
