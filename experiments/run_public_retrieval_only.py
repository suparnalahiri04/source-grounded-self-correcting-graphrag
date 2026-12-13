"""Offline lexical retrieval sensitivity experiment; no generation or API client."""
import argparse
import csv
import hashlib
import json
import statistics
import time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from src.pipeline import LLMClient, HybridStore
from experiments.public_retrieval import PublicStore
from experiments.public_metrics import evidence_scores

ROOT = Path(__file__).resolve().parents[1]
DEPTHS = (3, 5, 10, 20)
METHODS = ('TF-IDF', 'BM25', 'Hybrid')

class OfflineLexical:
    _tokenize = staticmethod(LLMClient._tokenize)
    fit_embeddings = LLMClient.fit_embeddings
    embed = LLMClient.embed
    def __init__(self):
        self.vocab = {}
        self.idf = np.empty(0, dtype=np.float32)
    def generate(self, *args, **kwargs):
        raise RuntimeError('Generation prohibited in offline benchmark')

class OfflineStore(PublicStore):
    def __init__(self):
        # No API client, no cache reads or writes, no graph extraction.
        self.llm = OfflineLexical()
        self.index_revision = 0
    def _graph_retrieve(self, question):
        raise RuntimeError('Graph retrieval prohibited')

def rank(store, question, method):
    start = time.perf_counter()
    if method != 'BM25':
        vector = store.embeddings @ store.llm.embed([question])[0]
    if method != 'TF-IDF':
        bm25 = store._bm25_scores(question)
    scores = vector if method == 'TF-IDF' else bm25 if method == 'BM25' else .6 * vector + .4 * bm25
    indices = np.argsort(-scores, kind='stable')[:max(DEPTHS)]
    return indices, time.perf_counter() - start

def mean(rows, key):
    values = [r[key] for r in rows if r[key] is not None]
    return statistics.mean(values) if values else None

def summarize(rows):
    return dict(n=len(rows), scored=sum(r['fact_recall'] is not None for r in rows), **{key:mean(rows,key) for key in ('document_recall','document_precision','fact_recall','complete_evidence','chunk_precision','ranking_latency_s')})

def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--dry-run',action='store_true'); args=parser.parse_args()
    base=ROOT/'data/benchmark/public/prepared'
    paths=[base/'chunks.json',base/'questions.json']
    docs, questions=[json.loads(p.read_text(encoding='utf-8')) for p in paths]
    keys={(d['doc_id'],int(d['page'])) for d in docs}
    assert len(docs)==3455 and len(keys)==len(docs)
    assert len(questions)==100 and len({q['question_id'] for q in questions})==100
    assert sum(q['answerable'] for q in questions)==88
    assert sum(len(q['evidence']) for q in questions)==241
    for q in questions:
        assert bool(q['evidence'])==bool(q['answerable'])
        for e in q['evidence']:
            assert e['matching_pages'] and all((e['doc_id'],int(p)) in keys for p in e['matching_pages'])
    print(f'Input checks passed: {len(docs)} chunks, {len(questions)} questions, 1200 evaluations; no API calls.')
    if args.dry_run: return
    fingerprint=hashlib.sha256(b''.join(p.read_bytes() for p in paths+[Path(__file__),ROOT/'src/pipeline.py',ROOT/'experiments/public_retrieval.py',ROOT/'experiments/public_metrics.py'])).hexdigest()[:16]
    out=ROOT/'outputs/public_retrieval_only'/fingerprint; out.mkdir(parents=True,exist_ok=True)
    store=OfflineStore(); start=time.perf_counter(); store.index(docs); index_s=time.perf_counter()-start
    rows=[]
    for i,q in enumerate(questions,1):
        for method in METHODS:
            indices, elapsed=rank(store,q['question'],method)
            for k in DEPTHS:
                chunks=[docs[int(j)] for j in indices[:k]]
                s=evidence_scores({'chunks':chunks},q['evidence'],'')
                gold={(e['doc_id'],int(p)) for e in q['evidence'] for p in e['matching_pages']}
                rows.append(dict(question_id=q['question_id'],category=q['category'],answerable=q['answerable'],method=method,k=k,document_recall=s['document_recall'],document_precision=s['document_precision'],fact_recall=s['fact_recall'],complete_evidence=int(s['fact_recall']==1) if s['fact_recall'] is not None else None,chunk_precision=sum((c['doc_id'],int(c['page'])) in gold for c in chunks)/len(chunks) if gold else None,ranking_latency_s=elapsed,retrieved=json.dumps([[c['doc_id'],c['page']] for c in chunks])))
        if i%10==0: print(f'{i}/100 questions completed',flush=True)
    assert len(rows)==1200
    summary=[]; categories=[]
    for method in METHODS:
        for k in DEPTHS:
            subset=[r for r in rows if r['method']==method and r['k']==k]
            summary.append(dict(method=method,k=k,**summarize(subset)))
            for category in sorted({r['category'] for r in subset}):
                categories.append(dict(method=method,k=k,category=category,**summarize([r for r in subset if r['category']==category])))
    write_csv(out/'retrieval_results.csv',rows); write_csv(out/'retrieval_summary.csv',summary); write_csv(out/'category_summary.csv',categories)
    report=dict(fingerprint=fingerprint,index_seconds=index_s,questions=len(questions),evaluations=len(rows),api_calls=0,summary=summary,notes=['Recall and precision exclude null queries.','Ranking latency is measured once per question-method at K=20 and shared across depths; not independent timing by K.','Chunk precision counts chunks aligned to reference facts, not all potentially relevant chunks.','Retrieval-only evaluation, not end-to-end GraphRAG validation.'])
    (out/'retrieval_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2)); print('Outputs:',out)

if __name__=='__main__': main()
