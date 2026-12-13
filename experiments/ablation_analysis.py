"""Offline component audit; no model calls or causal ablation claims."""
import argparse, csv, json, re
from pathlib import Path
from statistics import mean

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--baseline',type=Path,required=True)
    p.add_argument('--m6',type=Path,required=True)
    p.add_argument('--out',type=Path,default=Path('outputs/component_analysis'))
    a=p.parse_args()
    base=json.loads(a.baseline.read_text(encoding='utf-8-sig'))
    new=json.loads(a.m6.read_text(encoding='utf-8-sig'))
    groups={m:[r for r in base+new if r['method_id']==m] for m in ['M1','M2','M3','M4','M5','M6']}
    ids={r['question_id'] for r in groups['M5']}
    assert len(ids)==50 and all(len(g)==50 and {r['question_id'] for r in g}==ids for g in groups.values())
    def key(c): return (c['doc_id'],str(c['page']))
    def norm(s): return ' '.join(str(s).split())
    def evidence(r): return r['raw_result']['evidence']
    corpus={}
    for r in base+new:
        for c in evidence(r)['chunks']:
            corpus.setdefault(key(c),set()).add(norm(c['text']))
    rows=[]
    for m,g in groups.items():
        for r in g:
            e=evidence(r); chunks=e['chunks']; triples=e['triplets']; sources={key(c) for c in chunks}
            valid=[]; unknown=0
            for t in triples:
                k=(t['source'],str(t['page'])); q=norm(t.get('evidence',''))
                if k not in corpus: unknown+=1
                elif q and any(q in s for s in corpus[k]): valid.append(k)
            citations=[(d.strip(),n) for d,n in re.findall(r'\[([^\[\],]+),\s*p\.\s*(\d+)\]',r['answer'])] if not r['abstained'] else []
            rows.append(dict(method=m,question_id=r['question_id'],answerable=r['answerable'],abstained=r['abstained'],chunks=len(chunks),text_sources=len(sources),triplets=len(triples),quote_matched=len(valid),quote_unknown=unknown,quote_unmatched=len(triples)-len(valid)-unknown,matched_graph_sources_missing_text=len(set(valid)-sources),citations=len(citations),citations_in_text=sum(c in sources for c in citations),all_citations_available=int(bool(citations) and all(c in sources for c in citations)) if not r['abstained'] else None,retries=r['retries']))
    summary=[]
    for m in groups:
        g=[r for r in rows if r['method']==m]; answered=[r for r in g if not r['abstained']]
        summary.append(dict(method=m,n=len(g),answered=len(answered),mean_chunks=mean(r['chunks'] for r in g),mean_triplets=mean(r['triplets'] for r in g),triplets=sum(r['triplets'] for r in g),quote_matched=sum(r['quote_matched'] for r in g),quote_unknown=sum(r['quote_unknown'] for r in g),quote_unmatched=sum(r['quote_unmatched'] for r in g),graph_sources_missing_text=sum(r['matched_graph_sources_missing_text'] for r in g),citations=sum(r['citations'] for r in g),citations_in_text=sum(r['citations_in_text'] for r in g),answers_all_citations_available=sum(r['all_citations_available'] for r in answered),questions_retried=sum(r['retries']>0 for r in g)))
    a.out.mkdir(parents=True,exist_ok=True)
    for name,data in [('component_details.csv',rows),('component_summary.csv',summary)]:
        with (a.out/name).open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0])); w.writeheader(); w.writerows(data)
    report={'observed_source_pages':len(corpus),'limitations':['Final saved evidence only; source lookup reconstructed from observed original chunks, not a new retrieval run.','Quotation matching and citation availability do not establish semantic entailment.','Counts are occurrences across questions, not unique graph edges.','No isolated component intervention or causal inference.'],'summary':summary}
    (a.out/'component_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))
if __name__=='__main__': main()
