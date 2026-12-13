import json
import hashlib
import copy
import math
import os
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from dotenv import load_dotenv
from groq import Groq

load_dotenv()


@dataclass
class Config:
    processed_dir: Path = Path("data/processed")
    cache_file: Path = Path("data/processed/triplet_cache.json")
    llm_models: List[str] = field(
        default_factory=lambda: ["qwen/qwen3.8-27b"]
    )
    faithfulness_threshold: float = 0.85
    max_retries: int = 2
    top_k_chunks: int = 3
    max_hops: int = 2
    max_graph_triplets: int = 12
    strict_verification: bool = True
    targeted_retrieval: bool = True
    max_claim_queries: int = 3
    extra_chunks_per_retry: int = 2
    extra_triplets_per_retry: int = 4


SAMPLE_DOCS = [
    {
        "doc_id": "doc1.pdf",
        "page": 1,
        "text": "AlphaTech acquired a 65% controlling stake in Nexis Logistics in 2025 to expand regional freight operations.",
    },
    {
        "doc_id": "doc2.pdf",
        "page": 2,
        "text": "Nexis Logistics operates a primary maritime supply-chain partnership with Vanguard Shipping across Southeast Asian ports.",
    },
    {
        "doc_id": "doc3.pdf",
        "page": 3,
        "text": "Vanguard Shipping was placed on a restricted trade sanctions list due to compliance violations in maritime transit.",
    },
    {
        "doc_id": "doc4.pdf",
        "page": 1,
        "text": "Kestrel DB is an open-source columnar analytics engine designed for low-latency time-series aggregations.",
    },
]

SAMPLE_QUESTIONS = [
    "Does AlphaTech have indirect exposure to sanctioned trade entities?",
    "Which company has a supply-chain partnership with Vanguard Shipping?",
]


class LLMClient:
    """Groq LLM client + fast local TF-IDF vector embeddings (zero rate limits)."""

    def __init__(self, cfg: Config):
        api_key = os.getenv("GROQ_API_KEY", "").strip()
        if not api_key:
            raise ValueError("GROQ_API_KEY is missing. Add it to your .env file.")
        self.client = Groq(api_key=api_key)
        self.cfg = cfg
        self.vocab: Dict[str, int] = {}
        self.idf: np.ndarray = np.empty(0, dtype=np.float32)

        print(f"Using fixed Groq model: {self.cfg.llm_models[0]}", flush=True)
        

    def generate(self, prompt: str, temperature: float = 0.0) -> str:
        last_err = None
        for model in self.cfg.llm_models:
            for attempt in range(3):
                try:
                    resp = self.client.chat.completions.create(
                        model=model,
                        messages=[{"role": "user", "content": prompt}],
                        temperature=temperature,
                        max_completion_tokens=512,
                    )
                    return (resp.choices[0].message.content or "").strip()
                except Exception as exc:
                    last_err = exc
                    if "404" in str(exc) or "model_not_found" in str(exc):
                        break
                    time.sleep(1.0 * (attempt + 1))
        raise RuntimeError(f"LLM generation failed: {last_err}")

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        return re.findall(r"[a-z0-9]+", text.lower())

    def fit_embeddings(self, texts: List[str]) -> np.ndarray:
        tokenized = [self._tokenize(t) for t in texts]
        df: Counter = Counter()
        for toks in tokenized:
            df.update(set(toks))
        self.vocab = {w: i for i, w in enumerate(sorted(df.keys()))}
        n_docs = len(texts)
        self.idf = np.array(
            [math.log((1 + n_docs) / (1 + df[w])) + 1.0 for w in sorted(df.keys())],
            dtype=np.float32,
        )
        return self.embed(texts)

    def embed(self, texts: List[str]) -> np.ndarray:
        if not self.vocab:
            return self.fit_embeddings(texts)
        vecs = np.zeros((len(texts), len(self.vocab)), dtype=np.float32)
        for row, text in enumerate(texts):
            counts = Counter(self._tokenize(text))
            for w, c in counts.items():
                if w in self.vocab:
                    idx = self.vocab[w]
                    vecs[row, idx] = c * self.idf[idx]
        norms = np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12
        return vecs / norms


GeminiClient = LLMClient


class HybridStore:
    """Hybrid Vector + BM25 Lexical + Knowledge Graph Store."""

    def __init__(self, llm: LLMClient, cfg: Config):
        self.llm = llm
        self.cfg = cfg
        self.chunks: List[dict] = []
        self.triplets: List[dict] = []
        self.embeddings: np.ndarray = np.empty((0, 1), dtype=np.float32)
        self.doc_tokens: List[List[str]] = []
        self.avg_dl: float = 1.0
        self.doc_freq: Counter = Counter()
        self.cache: Dict[str, List[dict]] = {}
        self.index_revision = 0
        if self.cfg.cache_file.exists():
            try:
                loaded = json.loads(self.cfg.cache_file.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    self.cache = loaded
            except (OSError, ValueError):
                pass

    def _save_cache(self) -> None:
        self.cfg.cache_file.parent.mkdir(parents=True, exist_ok=True)
        self.cfg.cache_file.write_text(
            json.dumps(self.cache, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def _extract_triplets(self, doc: dict) -> List[dict]:
        key = hashlib.sha256(json.dumps(
            ["triplet-v2", self.cfg.llm_models, doc["doc_id"], doc["page"], doc["text"]],
            ensure_ascii=False, sort_keys=True
        ).encode("utf-8")).hexdigest()
        if key in self.cache:
            return self.cache[key]

        prompt = (
            "Extract factual triplets as a JSON list with keys: subject, relation, object, evidence.\n"
            "Use UPPER_SNAKE_CASE for relation and keep evidence as a short exact quote.\n"
            "Return ONLY valid JSON, no extra text.\n\n"
            f"Text: {doc['text']}"
        )
        raw = self.llm.generate(prompt, temperature=0.0)
        match = re.search(r"\[.*\]", raw, flags=re.DOTALL)
        if not match:
            return []
        cleaned = match.group(0)
        try:
            items = json.loads(cleaned)
        except (ValueError, TypeError):
            return []
        if not isinstance(items, list):
            return []

        triplets = []
        for it in items if isinstance(items, list) else []:
            if isinstance(it, dict) and all(k in it for k in ("subject", "relation", "object")):
                triplets.append(
                    {
                        "subject": str(it["subject"]).strip(),
                        "relation": str(it["relation"]).strip().upper().replace(" ", "_"),
                        "object": str(it["object"]).strip(),
                        "source": doc["doc_id"],
                        "page": doc["page"],
                        "evidence": str(it.get("evidence", doc["text"])).strip(),
                    }
                )

        self.cache[key] = triplets
        self._save_cache()
        return triplets

    def index(self, docs: List[dict]) -> None:
        self.index_revision += 1
        self.chunks = list(docs)
        all_triplets = []
        for doc in self.chunks:
            all_triplets.extend(self._extract_triplets(doc))
        self.triplets = all_triplets
        self.embeddings = self.llm.fit_embeddings([d["text"] for d in self.chunks])

        # Build BM25 lexical index (Progress Report Section 4.4)
        self.doc_tokens = [self.llm._tokenize(d["text"]) for d in self.chunks]
        self.avg_dl = sum(len(t) for t in self.doc_tokens) / max(1, len(self.doc_tokens))
        self.doc_freq = Counter()
        for toks in self.doc_tokens:
            self.doc_freq.update(set(toks))

    def _bm25_scores(self, query: str, k1: float = 1.5, b: float = 0.75) -> np.ndarray:
        q_toks = self.llm._tokenize(query)
        n_docs = len(self.doc_tokens)
        scores = np.zeros(n_docs, dtype=np.float32)
        for i, toks in enumerate(self.doc_tokens):
            dl = len(toks)
            tf = Counter(toks)
            score = 0.0
            for w in q_toks:
                if w not in tf:
                    continue
                df = self.doc_freq[w]
                idf = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
                num = tf[w] * (k1 + 1.0)
                den = tf[w] + k1 * (1.0 - b + b * dl / max(1.0, self.avg_dl))
                score += idf * (num / den)
            scores[i] = score
        max_s = float(np.max(scores)) if len(scores) else 0.0
        return scores / max_s if max_s > 0 else scores

    def retrieve(self, question: str) -> dict:
        # Fuse vector cosine similarity (60%) + BM25 lexical score (40%)
        q_vec = self.llm.embed([question])[0]
        vec_scores = self.embeddings @ q_vec
        bm25_scores = self._bm25_scores(question)
        combined = 0.6 * vec_scores + 0.4 * bm25_scores

        top_idx = np.argsort(-combined)[: self.cfg.top_k_chunks]
        vec_chunks = [self.chunks[int(i)] for i in top_idx]

        matched_triplets = self._graph_retrieve(question)
        return {"chunks": vec_chunks, "triplets": matched_triplets}

    @staticmethod
    def _normalize_entity(text: str) -> str:
        return " ".join(re.findall(r"[^\W_]+", text.casefold()))

    def _graph_retrieve(self, question: str) -> List[dict]:
        query = self._normalize_entity(question)
        query_tokens = set(query.split())
        adjacency = {}
        endpoints = []
        for i, triplet in enumerate(self.triplets):
            subject = self._normalize_entity(triplet["subject"])
            obj = self._normalize_entity(triplet["object"])
            endpoints.append((subject, obj))
            if not subject or not obj:
                continue
            for entity in {subject, obj}:
                adjacency.setdefault(entity, []).append(i)

        frontier = {entity for entity in adjacency
                    if f" {entity} " in f" {query} "}
        visited = set(frontier)
        seen_edges = set()
        selected = []
        budget = max(0, self.cfg.max_graph_triplets)
        for _ in range(max(0, self.cfg.max_hops)):
            if not frontier or len(selected) >= budget:
                break
            candidates = {i for entity in frontier for i in adjacency[entity]}
            candidates -= seen_edges

            def rank(i):
                t = self.triplets[i]
                tokens = set(self._normalize_entity(" ".join(
                    str(t.get(k, "")) for k in
                    ("subject", "relation", "object", "evidence")
                )).split())
                return (-len(query_tokens & tokens), i)

            next_frontier = set()
            for i in sorted(candidates, key=rank):
                if len(selected) >= budget:
                    break
                seen_edges.add(i)
                t = self.triplets[i]
                if t not in selected:
                    selected.append(t)
                next_frontier.update(endpoints[i])
            frontier = next_frontier - visited
            visited.update(frontier)
        return selected


class SelfCorrectingEngine:
    def __init__(self, llm: LLMClient, store: HybridStore, cfg: Config):
        self.llm = llm
        self.store = store
        self.cfg = cfg
        # In-Memory Query Cache (Progress Report Section 4.4)
        self.query_cache: Dict[tuple, dict] = {}

    def _draft_answer(self, question: str, evidence: dict, feedback: str = "") -> str:
        chunks_str = "\n".join(
            f"- [{c['doc_id']}, p.{c['page']}] {c['text']}" for c in evidence["chunks"]
        )
        triplets_str = "\n".join(
            f"- ({t['subject']}) -[{t['relation']}]-> ({t['object']}) [{t['source']}, p.{t['page']}]"
            for t in evidence["triplets"]
        )
        retry_note = f"\nFix these issues from the previous check: {feedback}\n" if feedback else ""
        prompt = (
            "Answer the question strictly using the provided chunks and graph triplets.\n"
            "Do not add outside facts or unverified details. Be concise.\n"
            "Cite supporting document and page for each factual claim using [document, p.page].\n"
            "If evidence cannot answer the question, return exactly: Insufficient verified evidence to answer.\n"
            f"{retry_note}\n"
            f"Question: {question}\n\n"
            f"Chunks:\n{chunks_str}\n\n"
            f"Triplets:\n{triplets_str}\n\n"
            "Answer:"
        )
        return self.llm.generate(prompt, temperature=0.0)

    def _verify(self, answer: str, evidence: dict) -> Tuple[float, List[dict]]:
        ev_str = "\n".join(
            f"- {c['text']}" for c in evidence["chunks"]
        ) + "\n" + "\n".join(
            f"- ({t['subject']}) -[{t['relation']}]-> "
            f"({t['object']}): {t['evidence']}"
            for t in evidence["triplets"]
        )

        prompt = (
            "Break the answer into individual atomic factual claims.\n"
            "Verify every claim strictly against the supplied evidence.\n"
            "Do not use external knowledge or assumptions.\n"
            "Mark a claim as supported only if the evidence "
            "directly supports it or logically entails it.\n"
            "Return ONLY a valid JSON list of objects with keys: "
            "claim and supported (true or false).\n"
            "Do not omit unsupported factual claims.\n\n"
            f"Evidence:\n{ev_str}\n\n"
            f"Answer:\n{answer}"
        )

        def verification_failure(reason):
            return 0.0, [
                {
                    "claim": answer,
                    "supported": False,
                    "score": 0.0,
                    "verification_error": reason,
                }
            ]

        if not answer.strip():
            return verification_failure("Empty answer")

        try:
            raw = self.llm.generate(
                prompt, temperature=0.0
            )

            match = re.search(
                r"\[.*\]", raw, flags=re.DOTALL
            )

            if not match:
                return verification_failure(
                    "No JSON list returned"
                )

            items = json.loads(match.group(0))

        except Exception as exc:
            return verification_failure(
                f"Verification failed: {type(exc).__name__}"
            )

        if not isinstance(items, list) or not items:
            return verification_failure(
                "No valid claims extracted"
            )

        audits = []

        for item in items:
            if not isinstance(item, dict):
                return verification_failure(
                    "Invalid claim structure"
                )

            claim = item.get("claim")
            supported = item.get("supported")

            if (
                not isinstance(claim, str)
                or not claim.strip()
                or not isinstance(supported, bool)
            ):
                return verification_failure(
                    "Invalid claim or support label"
                )

            audits.append(
                {
                    "claim": claim.strip(),
                    "supported": supported,
                    "score": 1.0 if supported else 0.0,
                }
            )

        faith = sum(
            a["score"] for a in audits
        ) / len(audits)

        return round(faith, 4), audits

    def _expand_evidence(self, question, evidence, audits):
        """Search the indexed corpus using failed claims, not external facts."""
        expanded = {k: list(evidence[k]) for k in ("chunks", "triplets")}
        def key(item):
            return json.dumps(item, sort_keys=True, ensure_ascii=False)
        seen = {k: {key(x) for x in expanded[k]} for k in expanded}
        limits = {"chunks": self.cfg.extra_chunks_per_retry,
                  "triplets": self.cfg.extra_triplets_per_retry}
        added = {k: 0 for k in expanded}
        queries = list(dict.fromkeys(
            a["claim"] for a in audits
            if not a["supported"] and not a.get("verification_error")
        ))[:self.cfg.max_claim_queries]
        for claim in queries:
            # Search terms are hypotheses, never evidence themselves.
            candidate = self.store.retrieve(question + " " + claim)
            for k in expanded:
                for item in candidate[k]:
                    identity = key(item)
                    if added[k] >= limits[k]:
                        break
                    if identity not in seen[k]:
                        expanded[k].append(item)
                        seen[k].add(identity)
                        added[k] += 1
        return expanded, {"queries": queries, "added_chunks": added["chunks"],
                          "added_triplets": added["triplets"]}

    @staticmethod
    def _retrieved_sources(evidence):
        sources = [
    (c["doc_id"], c["page"])
    for c in evidence["chunks"]
    if "doc_id" in c and "page" in c
]
        sources += [(t["source"], t["page"]) for t in evidence["triplets"]]
        return [{"doc_id": d, "page": p} for d, p in dict.fromkeys(sources)]

    def run(self, question: str, use_cache: bool = True) -> dict:
        t0 = time.perf_counter()
        cache_key = (question.strip(), getattr(self.store, "index_revision", 0), self.cfg.targeted_retrieval,
                     self.cfg.max_claim_queries, self.cfg.extra_chunks_per_retry,
                     self.cfg.extra_triplets_per_retry, self.cfg.max_hops,
                     self.cfg.max_graph_triplets, self.cfg.strict_verification,
                     self.cfg.faithfulness_threshold, self.cfg.max_retries,
                     self.cfg.top_k_chunks, tuple(self.cfg.llm_models))
        if use_cache and cache_key in self.query_cache:
            cached = copy.deepcopy(self.query_cache[cache_key])
            cached["cached"] = True
            cached["latency_s"] = round(time.perf_counter() - t0, 4)
            return cached

        evidence = self.store.retrieve(question)
        feedback = ""
        retrieval_log = []
        history = []
        abstention = "Insufficient verified evidence to answer."
        for attempt in range(self.cfg.max_retries + 1):
            draft = self._draft_answer(question, evidence, feedback=feedback)
            explicit_abstention = draft.strip().casefold().rstrip(".") == abstention.casefold().rstrip(".")
            faith, audits = (None, []) if explicit_abstention else self._verify(draft, evidence)
            error = any(a.get("verification_error") for a in audits)
            approved = (faith is not None and bool(audits) and not error
                        and faith >= self.cfg.faithfulness_threshold
                        and (not self.cfg.strict_verification or all(a["supported"] for a in audits)))
            history.append({"attempt": attempt, "draft": draft, "faithfulness": faith,
                            "audits": audits, "verification_error": error,
                            "explicit_abstention": explicit_abstention})
            if approved or explicit_abstention or attempt == self.cfg.max_retries:
                result = {"question": question, "answer": draft if approved else abstention,
                          "faithfulness": faith if approved else None,
                          "approved": approved, "abstained": not approved,
                          "abstention_reason": None if approved else (
                              "insufficient_evidence" if explicit_abstention else
                              "verification_error" if error else "retry_limit"),
                          "retries": attempt, "audits": audits if approved else [],
                          "attempt_history": history, "retrieval_log": retrieval_log,
                          "evidence": evidence, "cached": False,
                          "retrieved_sources": self._retrieved_sources(evidence),
                          "latency_s": round(time.perf_counter() - t0, 3)}
                if use_cache:
                    self.query_cache[cache_key] = copy.deepcopy(result)
                return result
            if self.cfg.targeted_retrieval:
                evidence, event = self._expand_evidence(question, evidence, audits)
                retrieval_log.append({"retry": attempt + 1, **event})
            bad_claims = [a["claim"] for a in audits if not a["supported"]]
            feedback = ("Verification failed; produce a clear evidence-grounded answer."
                        if error else "Remove or ground these unsupported claims: " + "; ".join(bad_claims))


def main() -> None:
    cfg = Config()
    llm = LLMClient(cfg)
    store = HybridStore(llm, cfg)
    store.index(SAMPLE_DOCS)

    engine = SelfCorrectingEngine(llm, store, cfg)
    for q in SAMPLE_QUESTIONS:
        out = engine.run(q)
        print("\nQ:", out["question"])
        print("A:", out["answer"])
        print(
            f"Faithfulness: {out['faithfulness']} | Approved (>=0.85): {out['approved']} | "
            f"Retries: {out['retries']} | Latency: {out['latency_s']}s"
        )


if __name__ == "__main__":
    main()