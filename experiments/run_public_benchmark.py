"""Resumable public benchmark. Run from project root; one writer only."""
import argparse, csv, hashlib, json, random, time
from pathlib import Path
from statistics import mean
from collections import Counter
from experiments.experiment_runner import build_config, run_method
from experiments.source_grounded import run_grounded
from experiments.public_retrieval import PublicStore
from experiments.public_metrics import score_public, external_payload, external_scores
from experiments.independent_evaluation import SYSTEM, MODEL as JUDGE, validate
from src.pipeline import LLMClient
ROOT = Path(__file__).resolve().parents[1]
METHODS = tuple(f'M{i}' for i in range(1,7))
QUOTAS = dict(comparison_query=4,inference_query=4,temporal_query=3,null_query=1)
def read(p): return json.loads(p.read_text(encoding='utf-8'))
def save(p, obj):
    tmp=p.with_suffix('.tmp'); tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8'); tmp.replace(p)
def pilot(qs):
    rng=random.Random(42)
    return [q for cat,n in sorted(QUOTAS.items()) for q in rng.sample(sorted((q for q in qs if q['category']==cat),key=lambda q:q['question_id']),n)]
def main():
    p=argparse.ArgumentParser(); p.add_argument('--mode',choices=['pilot','full'],default='pilot'); p.add_argument('--dry-run',action='store_true'); a=p.parse_args()
    base=ROOT/'data/benchmark/public/prepared'; paths=[base/f'{n}.json' for n in ('chunks','questions','alignment_report')]; docs,qs,report=map(read,paths)
    assert len(docs)==3455 and len(qs)==100 and len({q['question_id'] for q in qs})==100
    assert len({(c['doc_id'],c['page']) for c in docs})==len(docs)
    assert report['facts']==report['aligned_facts']==241
    chosen=pilot(qs); selected=chosen if a.mode=='pilot' else chosen+[q for q in qs if q not in chosen]
    keys=[(q['question_id'],m) for q in selected for m in METHODS]; lookup={q['question_id']:q for q in qs}
    cfg=build_config('M5'); cfg.cache_file=ROOT/'data/processed/public_triplet_cache.json'
    files=['src/pipeline.py']+['experiments/'+n+'.py' for n in ('run_public_benchmark','public_dataset','public_retrieval','public_metrics','source_grounded','experiment_runner','retrieval_adapter','method_config','metrics','independent_evaluation')]
    h=hashlib.sha256()
    for f in paths+[ROOT/f for f in files]: h.update(f.read_bytes())
    h.update(json.dumps(vars(cfg),default=str,sort_keys=True).encode()); fingerprint=h.hexdigest()[:16]
    print('Fingerprint:',fingerprint,'Questions:',len(selected),'Runs:',len(keys),'Categories:',dict(Counter(q['category'] for q in selected)))
    print('Pilot IDs:',[q['question_id'] for q in chosen])
    if a.dry_run: print('Offline input checks passed; no API calls.'); return
    out=ROOT/'outputs/public_benchmark'/fingerprint; out.mkdir(parents=True,exist_ok=True)
    rp=out/'results.json'; ep=out/'evaluation.json'; rows=read(rp) if rp.exists() else []; ev=read(ep) if ep.exists() else []
    def key(r): return r['question_id'],r['method_id']
    done={key(r):r for r in rows}; judged={key(r):r for r in ev}
    assert len(done)==len(rows) and len(judged)==len(ev) and set(judged)<=set(done)
    if any(k not in done for k in keys):
        llm=LLMClient(cfg); store=PublicStore(llm,cfg); store.index(docs)
        print('Index ready:',store.embeddings.shape,flush=True)
        for k in keys:
            if k in done: continue
            q=lookup[k[0]]; before=store.extraction_requests
            result=run_grounded(q['question'],llm,store) if k[1]=='M6' else run_method(k[1],q['question'],llm,store)
            r=score_public(q,result); r['extraction_requests']=store.extraction_requests-before
            rows.append(r); done[k]=r; save(rp,rows)
            print('Generation',len(set(keys)&set(done)),'/',len(keys),k,'abstained=',r['abstained'],flush=True)
    from dotenv import load_dotenv
    from groq import Groq
    load_dotenv(ROOT/'.env'); client=Groq(max_retries=2,timeout=120)
    for k in keys:
        if k in judged: continue
        r=done[k]; j=None
        if not r['abstained']:
            data=external_payload(r,lookup[k[0]])
            if len(data['citations'])!=r['citation_count']: raise ValueError(f'Citation parser disagreement at {k}; inspect answer before continuing')
            for attempt in range(3):
                try:
                    response=client.chat.completions.create(model=JUDGE,messages=[{'role':'system','content':SYSTEM},{'role':'user','content':json.dumps(data,ensure_ascii=False)}],temperature=0,response_format={'type':'json_object'},max_completion_tokens=4096)
                    j=validate(json.loads(response.choices[0].message.content),len(data['citations'])); break
                except Exception:
                    if attempt==2: raise
                    time.sleep(30*(attempt+1))
        e=dict(question_id=k[0],method_id=k[1],evaluator=JUDGE,judgment=j,**external_scores(r,j)); ev.append(e); judged[k]=e; save(ep,ev)
        print('Evaluation',len(set(keys)&set(judged)),'/',len(keys),k,flush=True)
    combined=[{**done[k],**judged[k]} for k in keys]
    flat=[{k:v for k,v in r.items() if k not in ('raw_result','judgment')} for r in combined]
    def write_csv(path, records):
        with path.open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(records[0])); w.writeheader(); w.writerows(records)
    write_csv(out/f'{a.mode}_results.csv',flat)
    summary=[]
    for m in METHODS:
        group=[r for r in combined if r['method_id']==m]; s=dict(method_id=m,runs=len(group),answered=sum(not r['abstained'] for r in group),correct_abstentions=sum(r['abstained'] and not r['answerable'] for r in group),incorrect_abstentions=sum(r['abstained'] and r['answerable'] for r in group))
        for field in ('exact_match','token_f1','document_recall','document_precision','fact_recall','fact_citation_coverage','citation_existence','faithfulness','correctness','completeness','citation_accuracy','overall_success','strict_success','latency_s','retrieved_chunks'):
            vals=[r[field] for r in group if r.get(field) is not None]; s[field]=mean(vals) if vals else None
        s['answer_coverage']=s['answered']/s['runs']; summary.append(s)
    write_csv(out/f'{a.mode}_summary.csv',summary); save(out/f'{a.mode}_summary.json',summary); print('Saved:',out)
if __name__=='__main__': main()
