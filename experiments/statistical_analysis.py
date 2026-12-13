"""Offline exploratory paired analysis; Python standard library only."""
import argparse,csv,json,math,random,statistics as st
from pathlib import Path

def mean(a):
    a=[x for x in a if x is not None]; return st.mean(a) if a else None

def read(p): return json.loads(p.read_text(encoding='utf-8'))
def key(r): return r['question_id'],r['method_id']
def unique(rows):
    d={key(r):r for r in rows}
    if len(d)!=len(rows): raise ValueError('Duplicate keys')
    return d

def ci(d):
    rng=random.Random(42); n=len(d)
    if not n:return None,None
    a=sorted(st.mean(rng.choices(d,k=n)) for _ in range(10000))
    return a[249],a[9749]

def mcnemar(a,b):
    x=sum(i==1 and j==0 for i,j in zip(a,b)); y=sum(i==0 and j==1 for i,j in zip(a,b)); n=x+y
    return x,y,min(1,2*sum(math.comb(n,k) for k in range(min(x,y)+1))/2**n)

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]);p.add_argument('--files',nargs=4,type=Path);p.add_argument('--out',type=Path);p.add_argument('--stress',type=Path);a=p.parse_args(); root=a.root
    paths=a.files or [root/'outputs/benchmark/enterprise_results.json',root/'outputs/independent_evaluation/full_b4eb64adf0555a35.json',root/'outputs/grounded_benchmark/m6_0217ffb1061b_results.json',root/'outputs/grounded_benchmark/m6_0217ffb1061b_evaluation.json']
    r=unique(read(paths[0])+read(paths[2])); e=unique(read(paths[1])+read(paths[3])); assert r.keys()==e.keys() and len(r)==300
    methods=[f'M{i}' for i in range(1,7)]; ids=sorted({q for q,m in r});assert len(ids)==50 and set(r)=={(q,m) for q in ids for m in methods}
    for k,v in r.items():
        j=e[k]; assert all(v[f]==j[f] for f in ('answerable','abstained'))
        assert v['question']==r[k[0],'M1']['question'] and v['answerable']==r[k[0],'M1']['answerable']
        if not v['abstained']: assert j['evaluation_input']['answer']==v['answer']
        j['strict_success']=int(j['overall_success']==1 and (j['abstained'] or j.get('faithfulness')==1))
        j['grounded_cited_success']=int(j['strict_success']==1 and (j['abstained'] or j.get('citation_accuracy')==1))
    out=a.out or root/'outputs/statistical_analysis';out.mkdir(parents=True,exist_ok=True)
    def save(name,rows):
        if not rows:return
        with (out/(name+'.csv')).open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    desc=[];cats=[];ab=[];fail=[];pairs=[]
    metrics=['overall_success','strict_success','grounded_cited_success','faithfulness','citation_accuracy']
    for m in methods:
        rr=[r[q,m] for q in ids];ee=[e[q,m] for q in ids]; answered=[j for j in ee if not j['abstained']]; lat=[v['latency_s'] for v in rr]; quart=st.quantiles(lat,n=4,method='inclusive')
        desc.append(dict(method=m,n=50,answered=len(answered),**{f:mean([j.get(f) for j in ee]) for f in metrics},faithfulness_n=sum(j.get('faithfulness') is not None for j in ee),citation_n=sum(j.get('citation_accuracy') is not None for j in ee),latency_mean=mean(lat),latency_median=st.median(lat),latency_iqr=quart[2]-quart[0],retrieval_recall=mean([v.get('retrieval_recall') for v in rr])))
        tp=sum(j['abstained'] and not j['answerable'] for j in ee);fp=sum(j['abstained'] and j['answerable'] for j in ee);fn=sum(not j['abstained'] and not j['answerable'] for j in ee);tn=50-tp-fp-fn
        ab.append(dict(method=m,tp=tp,fp=fp,fn=fn,tn=tn,precision=tp/(tp+fp) if tp+fp else None,recall=tp/(tp+fn) if tp+fn else None,f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None))
        for c in sorted({v['category'] for v in rr}):
            jj=[e[q,m] for q in ids if r[q,m]['category']==c];cats.append(dict(method=m,category=c,n=len(jj),**{f:mean([j.get(f) for j in jj]) for f in metrics}))
        for q in ids:
            j=e[q,m];v=r[q,m]
            if not j['grounded_cited_success']:fail.append(dict(method=m,question_id=q,category=v['category'],abstained=j['abstained'],overall_success=j['overall_success'],faithfulness=j.get('faithfulness'),citation_accuracy=j.get('citation_accuracy'),reason=j.get('reason',v['raw_result'].get('abstention_reason')),answer=v['answer']))
    for m in methods[:-1]:
        for f in metrics:
            abp=[(e[q,m].get(f),e[q,'M6'].get(f)) for q in ids];abp=[(x,y) for x,y in abp if x is not None and y is not None];x=[i for i,j in abp];y=[j for i,j in abp];d=[j-i for i,j in abp];lo,hi=ci(d);loss,gain,pv=mcnemar(x,y) if f in metrics[:3] else (None,None,None)
            pairs.append(dict(baseline=m,metric=f,n=len(d),baseline_mean=mean(x),m6_mean=mean(y),difference=mean(d),ci_low=lo,ci_high=hi,m6_losses=loss,m6_gains=gain,p=pv,holm_p=None))
    ordered=sorted([v for v in pairs if v['p'] is not None],key=lambda v:v['p']);prev=0
    for i,v in enumerate(ordered):prev=max(prev,min(1,v['p']*(len(ordered)-i)));v['holm_p']=prev
    for name,rows in [('descriptive_statistics',desc),('paired_comparisons',pairs),('category_analysis',cats),('abstention_analysis',ab),('failure_analysis',fail)]:save(name,rows)
    stress=a.stress or root/'outputs/benchmark/stress_results_v2.json';ss=[]
    if stress.exists():
        sr=read(stress)
        for m in sorted({v['mode'] for v in sr}):
            vv=[v for v in sr if v['mode']==m];ss.append(dict(mode=m,n=len(vv),detection=mean([v['unsupported_claim_detected'] for v in vv]),correction=mean([v['correction_success'] for v in vv]),final_faithfulness=mean([v['final_faithfulness'] for v in vv])))
        save('stress_analysis',ss)
    report=dict(descriptive=desc,paired=pairs,stress=ss,notes=['Exploratory development-set analysis; no independent generalization claim.','Faithfulness and citation comparisons use common nonmissing question pairs only; conditional selection bias possible.','Bootstrap percentile intervals are unadjusted; Holm applies to 15 binary comparisons.','Strict success requires semantic success and full faithfulness; grounded cited success additionally requires full citation accuracy, not citation completeness.','Stress counts must be checked for completeness; no stress significance test.'])
    (out/'statistical_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(desc,indent=2));print('Saved:',out)
if __name__=='__main__':main()
