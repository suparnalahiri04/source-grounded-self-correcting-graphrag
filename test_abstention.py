from src.pipeline import Config, SelfCorrectingEngine

class Store:
    def retrieve(self, question):
        return {'chunks': [], 'triplets': []}

class Engine(SelfCorrectingEngine):
    def __init__(self, labels, strict=True, abstain=False, error=False):
        super().__init__(None, Store(), Config(strict_verification=strict, targeted_retrieval=False))
        self.labels, self.abstain, self.error = labels, abstain, error
    def _draft_answer(self, *args, **kwargs):
        return 'Insufficient verified evidence to answer.' if self.abstain else 'Test draft'
    def _verify(self, *args):
        audits = [{'claim': str(i), 'supported': v, 'score': float(v)} for i,v in enumerate(self.labels)]
        if self.error:
            audits[0]['verification_error'] = 'mock failure'
        return sum(a['score'] for a in audits)/len(audits), audits

def check(name, engine, approved, retries, reason=None):
    r = engine.run('Test', use_cache=False)
    assert r['approved'] == approved and r['abstained'] == (not approved)
    assert r['retries'] == retries and r['abstention_reason'] == reason
    assert (r['faithfulness'] is None) == (not approved)
    assert len(r['attempt_history']) == retries + 1
    print(name + ': PASS')

check('Fully supported', Engine([True]), True, 0)
check('Strict rejection', Engine([True]*9+[False]), False, 2, 'retry_limit')
check('Threshold mode', Engine([True]*9+[False], strict=False), True, 0)
check('Explicit abstention', Engine([], abstain=True), False, 0, 'insufficient_evidence')
check('Verification error', Engine([False], error=True), False, 2, 'verification_error')
print('FINAL RESULT: 5/5 tests passed')
