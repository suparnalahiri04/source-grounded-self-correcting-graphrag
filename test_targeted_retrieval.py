from src.pipeline import Config, SelfCorrectingEngine

class Store:
    def retrieve(self, question):
        chunks = [{'text': 'Initial evidence'}]
        if 'missing fact' in question:
            chunks.append({'text': 'Additional evidence'})
        return {'chunks': chunks, 'triplets': []}

class Engine(SelfCorrectingEngine):
    def _draft_answer(self, question, evidence, feedback=''):
        return 'corrected' if len(evidence['chunks']) > 1 else 'missing fact'
    def _verify(self, answer, evidence):
        ok = answer == 'corrected'
        return float(ok), [{'claim': answer, 'supported': ok, 'score': float(ok)}]

for enabled in (True, False):
    cfg = Config(targeted_retrieval=enabled)
    result = Engine(None, Store(), cfg).run('Question', use_cache=False)
    assert result['approved'] == enabled
    assert result['retries'] == (1 if enabled else 2)
    assert len(result['evidence']['chunks']) == (2 if enabled else 1)
    if enabled:
        assert result['retrieval_log'][0]['added_chunks'] == 1
    else:
        assert result['retrieval_log'] == []
    print(f'Targeted retrieval {enabled}: PASS')
print('FINAL RESULT: 2/2 tests passed')
