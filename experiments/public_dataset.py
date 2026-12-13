"""Offline public benchmark preparation; no model calls or gold-guided retrieval."""
import json
import hashlib
from pathlib import Path
from collections import Counter, defaultdict

BASE = Path(__file__).resolve().parents[1] / 'data/benchmark/public'
SIZE, OVERLAP = 400, 80

def normalize(text):
    return ' '.join(text.split())

def chunk_article(article, doc_id, size=SIZE, overlap=OVERLAP):
    if not 0 <= overlap < size:
        raise ValueError('Invalid chunk parameters')
    words = article['body'].split()
    if not words:
        raise ValueError('Empty article: ' + article['url'])
    chunks = []
    for start in range(0, len(words), size-overlap):
        end = min(start+size, len(words))
        body = ' '.join(words[start:end])
        text = f"Title: {article['title']}\nPublished: {article.get('published_at') or 'Unknown'}\n{body}"
        chunks.append(dict(doc_id=doc_id, page=len(chunks)+1, text=text,
                           url=article['url'], published_at=article.get('published_at'),
                           word_start=start, word_end=end, body=body))
        if end == len(words):
            break
    return chunks

def prepare(corpus, sample):
    urls = [a['url'] for a in corpus]
    if len(set(urls)) != len(urls) or any(not u for u in urls):
        raise ValueError('Duplicate or empty article URL')
    ids = {u:f'public_{i:04d}.txt' for i,u in enumerate(sorted(urls),1)}
    chunks, by_url = [], defaultdict(list)
    for a in sorted(corpus,key=lambda a:a['url']):
        cs = chunk_article(a,ids[a['url']]); chunks.extend(cs); by_url[a['url']].extend(cs)
    questions=[]; counts=Counter(); unmatched=[]
    if len({q['original_index'] for q in sample}) != len(sample):
        raise ValueError('Duplicate question index')
    for q in sample:
        evidence=[]
        for e in q['evidence_list']:
            url=e['url']; fact=normalize(e['fact'])
            if url not in ids or not fact:
                raise ValueError('Missing source or empty reference fact')
            pages=[c['page'] for c in by_url[url] if fact in normalize(c['body'])]
            counts['facts']+=1; counts['aligned']+=bool(pages)
            evidence.append(dict(doc_id=ids[url],url=url,text=e['fact'],matching_pages=pages))
            if not pages: unmatched.append(dict(question_id=f"public_{q['original_index']}",url=url,fact=e['fact']))
        questions.append(dict(question_id=f"public_{q['original_index']}",question=q['query'],reference_answer=q['answer'],category=q['question_type'],answerable=q['question_type']!='null_query',evidence=evidence))
    fingerprint=hashlib.sha256(json.dumps([corpus,sample,SIZE,OVERLAP],sort_keys=True,ensure_ascii=False).encode()).hexdigest()[:16]
    report=dict(fingerprint=fingerprint,articles=len(corpus),chunks=len(chunks),questions=len(questions),categories=dict(Counter(q['category'] for q in questions)),facts=counts['facts'],aligned_facts=counts['aligned'],unmatched_facts=unmatched)
    return chunks,questions,report

def load_public():
    corpus=json.loads((BASE/'corpus.json').read_text(encoding='utf-8'))
    sample=json.loads((BASE/'sample_100.json').read_text(encoding='utf-8'))
    return prepare(corpus,sample)

if __name__=='__main__':
    chunks,questions,report=load_public()
    out=BASE/'prepared'; out.mkdir(exist_ok=True)
    for name,obj in [('chunks',chunks),('questions',questions),('alignment_report',report)]:
        (out/f'{name}.json').write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k!='unmatched_facts'},indent=2))
    print('Unmatched facts:',len(report['unmatched_facts']))
    print('Saved to:',out)
