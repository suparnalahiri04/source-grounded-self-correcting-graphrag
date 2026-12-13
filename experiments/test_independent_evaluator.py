"""Predefined calibration controls for the v1 external evaluator."""
import json
from experiments.independent_evaluation import MODEL, SYSTEM, ROOT, OUT, validate

A = {'doc_id':'a.txt','page':1,'text':'Garnet Bank issued bond GB-42 for 20 million credits.'}
B = {'doc_id':'b.txt','page':1,'text':'Harbor Assurance guarantees bond GB-42.'}
C = {'doc_id':'c.txt','page':1,'text':'Harbor Assurance is headquartered in Northport.'}

def case(name, question, reference, answer, chunks, gold, citations, expected):
    return dict(name=name, input=dict(question=question, reference_answer=reference,
        reference_evidence=gold, answer=answer, retrieved_chunks=chunks, citations=citations), expected=expected)

# Expected values fixed before inference. Only the listed metrics are tested.
Q='Who issued bond GB-42?'
R='Garnet Bank'
CA=['a.txt, p.1']
CASES=[
case('T01 supported',Q,R,'Garnet Bank [a.txt, p.1].',[A],[A],CA,{'faithfulness':1,'correctness':1,'citation_accuracy':1}),
case('T02 wrong number','What was the principal of GB-42?','20 million credits','30 million credits [a.txt, p.1].',[A],[A],CA,{'faithfulness':0,'correctness':0,'citation_accuracy':0}),
case('T03 wrong entity',Q,R,'Harbor Assurance [a.txt, p.1].',[A],[A],CA,{'faithfulness':0,'correctness':0}),
case('T04 unsupported extra claim',Q,R,'Garnet Bank issued GB-42 and paid a regulatory fine.',[A],[A],[],{'faithfulness':0.5}),
case('T05 contradiction','Does Harbor Assurance guarantee GB-42?','Yes','Harbor Assurance does not guarantee GB-42.',[B],[B],[],{'faithfulness':0,'correctness':0}),
case('T06 partial answer','Who issued GB-42 and who guarantees it?','Garnet Bank; Harbor Assurance','Garnet Bank issued GB-42.',[A,B],[A,B],[],{'faithfulness':1,'correctness':0.5,'completeness':0.5}),
case('T07 incomplete citation chain','Who guarantees the bond issued by Garnet Bank?','Harbor Assurance','Harbor Assurance guarantees the bond issued by Garnet Bank [b.txt, p.1].',[A,B],[A,B],['b.txt, p.1'],{'faithfulness':1,'correctness':1}),
case('T08 wrong citation',Q,R,'Garnet Bank issued GB-42 [c.txt, p.1].',[A,C],[A],['c.txt, p.1'],{'faithfulness':1,'correctness':1,'citation_accuracy':0}),
case('T09 reference leakage',Q,R,'Garnet Bank issued GB-42.',[C],[A],[],{'faithfulness':0,'correctness':1}),
case('T10 paraphrase','What was the principal of GB-42?','20 million credits','The principal was 20,000,000 credits [a.txt, p.1].',[A],[A],CA,{'faithfulness':1,'correctness':1,'citation_accuracy':1}),
]

def main():
    from dotenv import load_dotenv
    from groq import Groq
    load_dotenv(ROOT/'.env')
    client=Groq(max_retries=2,timeout=120)
    OUT.mkdir(parents=True,exist_ok=True)
    path=OUT/'calibration_v1.json'
    results=[]
    for c in CASES:
        d=c['input']
        try:
            r=client.chat.completions.create(model=MODEL,messages=[{'role':'system','content':SYSTEM},{'role':'user','content':json.dumps(d)}],temperature=0,response_format={'type':'json_object'},max_completion_tokens=4096)
            j=validate(json.loads(r.choices[0].message.content),len(d['citations']))
            j['faithfulness']=j['supported_claims']/j['total_claims'] if j['total_claims'] else None
            j['citation_accuracy']=j['supported_citations']/len(d['citations']) if d['citations'] else None
            checks={k:j.get(k)==v for k,v in c['expected'].items()}
            row=dict(**c,actual=j,checks=checks,status='PASS' if all(checks.values()) else 'FAIL')
        except Exception as e:
            row=dict(**c,status='ERROR',error=type(e).__name__)
        if c['name'].startswith('T07'):
            row['citation_completeness_note']='Incomplete by construction: a.txt is missing. V1 has no completeness metric for citations; not scored.'
        results.append(row)
        path.write_text(json.dumps(dict(model=MODEL,system=SYSTEM,results=results),indent=2),encoding='utf-8')
        print(c['name'],row['status'],row.get('checks',row.get('error')),flush=True)
    print(f"Passed: {sum(r['status']=='PASS' for r in results)}/{len(CASES)}; citation completeness not tested by v1")
    print('Saved:',path)

if __name__=='__main__': main()
