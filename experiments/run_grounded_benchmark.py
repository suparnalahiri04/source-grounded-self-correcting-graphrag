"""Full M6 enterprise benchmark, separate from baseline outputs; run from project root."""
import argparse
import json
import time
import hashlib
from pathlib import Path
from experiments.dataset_loader import load_enterprise
from experiments.experiment_runner import build_config
from experiments.source_grounded import run_grounded
from experiments.run_benchmark import score_result, save_json, save_csv
from experiments.independent_evaluation import payload, validate, SYSTEM, MODEL as JUDGE
from src.pipeline import LLMClient, HybridStore

ROOT = Path(__file__).resolve().parents[1]

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dry-run', action='store_true')
    args = p.parse_args()
    docs, questions = load_enterprise()
    qs = {q['question_id']: q for q in questions}
    selected = questions
    if len(docs) != 30 or len(selected) != 50 or len(qs) != 50:
        raise ValueError("Unexpected enterprise dataset size or duplicate question IDs")
    print(f'{len(docs)} documents; {len(selected)} enterprise questions')
    if args.dry_run:
        print('Dataset check passed; no API calls.')
        return
    from groq import Groq
    cfg = build_config('M5')
    fingerprint = hashlib.sha256(json.dumps([docs, selected, vars(cfg)], default=str, sort_keys=True).encode() + b''.join((ROOT / f).read_bytes() for f in ('src/pipeline.py','experiments/source_grounded.py','experiments/retrieval_adapter.py','experiments/experiment_runner.py','experiments/independent_evaluation.py','experiments/run_grounded_benchmark.py','experiments/run_benchmark.py','experiments/method_config.py','experiments/metrics.py','experiments/evidence_metrics.py','experiments/behavior_metrics.py'))).hexdigest()[:12]
    out = ROOT / 'outputs' / 'grounded_benchmark'
    out.mkdir(parents=True, exist_ok=True)
    path = out / f'm6_{fingerprint}_results.json'
    ep = out / f'm6_{fingerprint}_evaluation.json'
    rows = json.loads(path.read_text(encoding='utf-8')) if path.exists() else []
    evaluated = json.loads(ep.read_text(encoding='utf-8')) if ep.exists() else []
    done = {r['question_id'] for r in rows}
    if len(done) < len(selected):
        llm = LLMClient(cfg)
        store = HybridStore(llm, cfg)
        print('Indexing corpus (uses existing triplet cache)...', flush=True)
        store.index(docs)
        for q in selected:
            if q['question_id'] in done: continue
            r = score_result(q, run_grounded(q['question'], llm, store))
            rows.append(r)
            save_json(path, rows)
            print(q['question_id'], 'abstained=', r['abstained'], 'retries=', r['retries'], flush=True)
            time.sleep(1)
    save_csv(path.with_suffix('.csv'), rows)
    client = Groq(max_retries=2, timeout=120)
    done = {r['question_id'] for r in evaluated}
    for r in rows:
        qid = r['question_id']
        if qid in done: continue
        base = dict(question_id=qid, method_id='M6', answerable=r['answerable'], abstained=r['abstained'], evaluator=JUDGE)
        if r['abstained']:
            base['overall_success'] = int(not r['answerable'])
        else:
            data = payload(r, qs[qid])
            for attempt in range(3):
                try:
                    resp = client.chat.completions.create(model=JUDGE, messages=[{'role':'system','content':SYSTEM},{'role':'user','content':json.dumps(data,ensure_ascii=False)}], temperature=0,response_format={'type':'json_object'},max_completion_tokens=4096)
                    j = validate(json.loads(resp.choices[0].message.content),len(data['citations']))
                    break
                except Exception:
                    if attempt == 2: raise
                    time.sleep(30*(attempt+1))
            base.update(j, citation_count=len(data['citations']), faithfulness=j['supported_claims']/j['total_claims'] if j['total_claims'] else None, citation_accuracy=j['supported_citations']/len(data['citations']) if data['citations'] else None, overall_success=int(r['answerable'] and j['correctness']==1 and j['completeness']==1), evaluation_input=data)
        evaluated.append(base)
        save_json(ep, evaluated)
        print(qid, 'external faithfulness=', base.get('faithfulness'), 'success=', base['overall_success'], flush=True)
    from statistics import mean
    def avg(key):
        vals = [r[key] for r in evaluated if r.get(key) is not None]
        return mean(vals) if vals else None
    summary = dict(method_id='M6', runs=len(rows), answered=sum(not r['abstained'] for r in rows),
                   faithfulness=avg('faithfulness'), correctness=avg('correctness'),
                   completeness=avg('completeness'), citation_accuracy=avg('citation_accuracy'),
                   overall_success=avg('overall_success'),
                   incorrect_abstentions=sum(r['abstained'] and r['answerable'] for r in rows),
                   mean_latency_s=mean(r['latency_s'] for r in rows))
    save_json(out / f'm6_{fingerprint}_summary.json', summary)
    print(json.dumps(summary, indent=2))
    print('Saved:', path, ep, sep='\n')

if __name__ == '__main__':
    main()
