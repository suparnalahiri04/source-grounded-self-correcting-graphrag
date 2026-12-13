"""Local Ollama adapter for the existing GraphRAG LLMClient interface."""
import json
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import URLError
import numpy as np
from src.pipeline import LLMClient

MODEL = 'qwen2.5:3b'

class LocalLLMClient(LLMClient):
    def __init__(self, cfg, num_ctx=8192, num_predict=512):
        self.cfg = cfg
        cfg.llm_models = [MODEL]
        cfg.cache_file = Path('data/processed/local_qwen25_3b_triplet_cache.json')
        self.vocab = {}
        self.idf = np.empty(0, dtype=np.float32)
        self.num_ctx = num_ctx
        self.num_predict = num_predict
        self.calls = []

    def generate(self, prompt: str, temperature: float = 0.0) -> str:
        structured = prompt.startswith(('Extract factual triplets', 'Break the answer into individual atomic factual claims.'))
        body = {'model': MODEL, 'prompt': prompt, 'stream': False,
                'options': {'temperature': temperature, 'seed': 42,
                            'num_ctx': self.num_ctx, 'num_predict': self.num_predict}}
        if structured:
            body['format'] = {'type': 'array', 'items': {'type': 'object',
                'properties': ({k: {'type': 'string'} for k in ('subject','relation','object','evidence')}
                    if prompt.startswith('Extract factual triplets') else
                    {'claim': {'type': 'string'}, 'supported': {'type': 'boolean'}}),
                'required': (['subject','relation','object','evidence'] if prompt.startswith('Extract factual triplets') else ['claim','supported'])}}
        req = Request('http://127.0.0.1:11434/api/generate', data=json.dumps(body).encode(), headers={'Content-Type':'application/json'}, method='POST')
        try:
            with urlopen(req, timeout=300) as response:
                result = json.load(response)
        except (URLError, TimeoutError) as exc:
            raise RuntimeError(f'Local Ollama request failed: {exc}') from exc
        self.calls.append({k: result.get(k) for k in ('total_duration','prompt_eval_count','eval_count','eval_duration','done_reason')})
        if not result.get('done') or result.get('done_reason') == 'length':
            raise RuntimeError('Local generation incomplete or output token limit reached')
        answer = result.get('response', '').strip()
        if not answer:
            raise RuntimeError('Empty local model response')
        if structured and not isinstance(json.loads(answer), list):
            raise RuntimeError('Expected JSON array')
        return answer

if __name__ == '__main__':
    from src.pipeline import Config, HybridStore, SelfCorrectingEngine
    cfg = Config()
    llm = LocalLLMClient(cfg)
    docs = [{'doc_id':'local_test_a.txt','page':1,'text':'Garnet Bank issued bond GB-42.'},
            {'doc_id':'local_test_b.txt','page':1,'text':'Harbor Assurance guarantees bond GB-42.'}]
    store = HybridStore(llm, cfg)
    store.index(docs)
    print('Extracted triplets:', json.dumps(store.triplets, indent=2))
    engine = SelfCorrectingEngine(llm, store, cfg)
    result = engine.run('Which company guarantees the bond issued by Garnet Bank?', use_cache=False)
    print('Result:', json.dumps(result, indent=2))
    print('Local call statistics:', json.dumps(llm.calls, indent=2))
