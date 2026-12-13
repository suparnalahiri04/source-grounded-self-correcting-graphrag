"""Public evaluation only: never pass reference evidence to retrieval."""
import re
from experiments.metrics import exact_match, token_f1
from experiments.independent_evaluation import payload, validate

CITATION = re.compile(r'\[(public_\d+\.txt)\s*,\s*p\.?\s*(\d+)\]', re.I)

def ratio(n, d):
    return n / d if d else None

def evidence_scores(evidence, reference, answer):
    chunks = {(c['doc_id'], int(c['page'])) for c in evidence.get('chunks', [])}
    docs = {d for d, p in chunks}
    gold_docs = {e['doc_id'] for e in reference}
    facts = {(e['doc_id'], ' '.join(e['text'].split())): set(e['matching_pages']) for e in reference}
    citations = [(d.lower(), int(p)) for d,p in CITATION.findall(answer)]
    cited = set(citations) & chunks
    def covered(keys):
        return sum(any((d,p) in keys for p in pages) for (d,_),pages in facts.items())
    return dict(document_recall=ratio(len(docs & gold_docs),len(gold_docs)),
                document_precision=ratio(len(docs & gold_docs),len(docs)) if gold_docs else None,
                fact_recall=ratio(covered(chunks),len(facts)),
                fact_citation_coverage=ratio(covered(cited),len(facts)),
                citation_existence=ratio(sum(c in chunks for c in citations),len(citations)),
                citation_count=len(citations), retrieved_chunks=len(chunks), required_facts=len(facts))

def score_public(q, result):
    answer = result['answer']
    scored = q['answerable'] and not result['abstained']
    return dict(question_id=q['question_id'], question=q['question'], category=q['category'],
                reference_answer=q['reference_answer'], answerable=q['answerable'],
                answer=answer, abstained=result['abstained'], method_id=result['method_id'],
                retries=result.get('retries',0), approved=result.get('approved',False),
                latency_s=result.get('latency_s'), raw_result=result,
                exact_match=exact_match(answer,q['reference_answer']) if scored else None,
                token_f1=token_f1(answer,q['reference_answer']) if scored else None,
                **evidence_scores(result['evidence'],q['evidence'],answer))

def external_payload(row,q):
    # Gold facts are evaluation-only; omit alignment hints from judge input.
    data = payload(row,q)
    data['reference_evidence'] = [{'doc_id':e['doc_id'],'text':e['text']} for e in q['evidence']]
    return data

def external_scores(row, judgment=None):
    if row['abstained']:
        success=int(not row['answerable'])
        return dict(overall_success=success,strict_success=success,faithfulness=None,correctness=None,completeness=None,citation_accuracy=None)
    if judgment is None: raise ValueError('Released answer requires judgment')
    j=validate(judgment,row['citation_count'])
    faith=ratio(j['supported_claims'],j['total_claims'])
    success=int(row['answerable'] and j['correctness']==1 and j['completeness']==1)
    return dict(overall_success=success,strict_success=int(success and faith==1),faithfulness=faith,
                correctness=j['correctness'],completeness=j['completeness'],
                citation_accuracy=ratio(j['supported_citations'],row['citation_count']))
