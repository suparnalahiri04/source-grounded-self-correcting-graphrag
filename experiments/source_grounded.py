"""Experimental M6; leaves M1–M5 unchanged."""
import re
from experiments.retrieval_adapter import RetrievalAdapter
from experiments.experiment_runner import build_config
from src.pipeline import SelfCorrectingEngine


def normalize(text):
    return ' '.join(str(text).split())


def ground_evidence(evidence, corpus):
    """Resolve each triplet to a source containing its extracted quotation."""
    chunks = list(evidence['chunks'])
    seen = {(c['doc_id'], c['page'], c['text']) for c in chunks}
    accepted = []
    for t in evidence['triplets']:
        quote = normalize(t.get('evidence', ''))
        if not quote:
            continue
        matches = [c for c in corpus
                   if c['doc_id'] == t.get('source') and c['page'] == t.get('page')
                   and quote in normalize(c['text'])]
        if not matches:
            continue
        accepted.append(t)
        for c in matches:
            key = (c['doc_id'], c['page'], c['text'])
            if key not in seen:
                chunks.append(c)
                seen.add(key)
    return {'chunks': chunks, 'triplets': accepted}


class GroundedAdapter(RetrievalAdapter):
    def retrieve(self, question):
        return ground_evidence(super().retrieve(question), self.store.chunks)


class GroundedEngine(SelfCorrectingEngine):
    def _draft_answer(self, question, evidence, feedback=''):
        instruction = ('Use graph relationships only as search hints. '
                       'Base every claim on original text chunks. Cite all sources '
                       'needed for each reasoning chain using [document, p.page] '
                       'separately for each source. Do not infer exclusivity from silence.')
        return super()._draft_answer(question, evidence, (instruction + ' ' + feedback).strip())

    def _verify(self, answer, evidence):
        # Verify against text only, including source identifiers.
        labelled = [dict(c, text=f"[{c['doc_id']}, p.{c['page']}] {c['text']}")
                    for c in evidence['chunks']]
        faith, audits = super()._verify(answer, {'chunks': labelled, 'triplets': []})
        citations = re.findall(r'\[([^\[\],]+),\s*p\.\s*(\d+)\]', answer)
        available = {(str(c['doc_id']), str(c['page'])) for c in evidence['chunks']}
        invalid = [(d, p) for d, p in citations if (d.strip(), p) not in available]
        if not citations or invalid:
            audits.append({'claim': 'Missing or unavailable source citation: ' + str(invalid),
                           'supported': False, 'score': 0.0})
        return round(sum(a['score'] for a in audits) / len(audits), 4), audits

    def _expand_evidence(self, question, evidence, audits):
        expanded, event = super()._expand_evidence(question, evidence, audits)
        grounded = ground_evidence(expanded, self.store.chunks)
        event['added_chunks'] = len(grounded['chunks']) - len(evidence['chunks'])
        event['added_triplets'] = len(grounded['triplets']) - len(evidence['triplets'])
        return grounded, event


def run_grounded(question, llm, store):
    from experiments.method_config import METHODS, MODEL
    cfg = build_config('M5')
    adapter = GroundedAdapter(store, METHODS['M5'])
    engine = GroundedEngine(llm, adapter, cfg)
    result = engine.run(question, use_cache=False)
    result.update(method_id='M6', method_name='Source-Grounded Self-Correcting GraphRAG', model=MODEL)
    return result
