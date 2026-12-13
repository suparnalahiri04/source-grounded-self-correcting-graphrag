"""Public benchmark adaptation: lexical index and query-local graph."""
from collections import Counter
import numpy as np
from src.pipeline import HybridStore

class PublicStore(HybridStore):
    def __init__(self, llm, cfg, candidate_k=12):
        if candidate_k < cfg.top_k_chunks or candidate_k < 1:
            raise ValueError('candidate_k must cover initial text retrieval')
        super().__init__(llm, cfg)
        self.candidate_k = candidate_k
        self.extraction_requests = 0

    def index(self, docs):
        self.chunks = list(docs)
        if not self.chunks:
            raise ValueError('Empty corpus')
        self.index_revision += 1
        self.triplets = []
        self.embeddings = self.llm.fit_embeddings([d['text'] for d in self.chunks])
        self.doc_tokens = [self.llm._tokenize(d['text']) for d in self.chunks]
        self.avg_dl = sum(map(len, self.doc_tokens)) / len(self.doc_tokens)
        self.doc_freq = Counter()
        for tokens in self.doc_tokens:
            self.doc_freq.update(set(tokens))

    def _graph_retrieve(self, question):
        # Existing RetrievalAdapter calls this only for graph-enabled methods.
        scores = 0.6 * (self.embeddings @ self.llm.embed([question])[0]) + 0.4 * self._bm25_scores(question)
        indices = np.argsort(-scores, kind='stable')[:self.candidate_k]
        self.triplets = []
        try:
            for i in indices:
                self.extraction_requests += 1  # includes cache hits, not API count
                self.triplets.extend(self._extract_triplets(self.chunks[int(i)]))
            return super()._graph_retrieve(question)
        finally:
            self.triplets = []

    def _save_cache(self):
        # Atomic replacement; run only one writer at a time.
        import json
        path = self.cfg.cache_file
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + '.tmp')
        tmp.write_text(json.dumps(self.cache, ensure_ascii=False), encoding='utf-8')
        tmp.replace(path)
