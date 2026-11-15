"""Retrieval engine supporting Okapi BM25 and Query Likelihood with Dirichlet smoothing.

Usage:
    from retrieval.engine import PodcastSearchEngine
    engine = PodcastSearchEngine("data/chunks/lex.jsonl")
    results = engine.search("artificial intelligence safety", model="bm25", top_k=10)
"""
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
import re

def tokenize(text):
    """Simple lowercase tokenizer removing non-alphanumeric words."""
    return re.findall(r'\b[a-z0-9]+\b', text.lower())

class PodcastSearchEngine:
    def __init__(self, jsonl_path, k1=1.5, b=0.75, mu=2000):
        self.k1 = k1
        self.b = b
        self.mu = mu  # Dirichlet smoothing parameter
        
        self.chunks = []
        self.doc_lengths = []
        self.avg_dl = 0.0
        self.N = 0
        
        self.doc_freqs = defaultdict(int)       # df[term] = num docs containing term
        self.term_freqs = []                    # list of Counters for each doc
        self.collection_term_freqs = Counter()  # total count of term in corpus
        self.collection_length = 0              # total tokens in corpus
        
        self._load_corpus(jsonl_path)

    def _load_corpus(self, path):
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Corpus not found at {path}")
            
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                chunk = json.loads(line)
                tokens = tokenize(chunk["text"])
                
                self.chunks.append(chunk)
                dl = len(tokens)
                self.doc_lengths.append(dl)
                self.collection_length += dl
                
                tf = Counter(tokens)
                self.term_freqs.append(tf)
                
                for term in tf:
                    self.doc_freqs[term] += 1
                    self.collection_term_freqs[term] += tf[term]
                    
        self.N = len(self.chunks)
        if self.N > 0:
            self.avg_dl = sum(self.doc_lengths) / self.N

    def _idf(self, term):
        """Compute standard IDF with Robertson/Spärck Jones formulation."""
        df = self.doc_freqs.get(term, 0)
        # Adding smoothing to avoid division by zero / negative IDF for frequent terms
        return math.log(1.0 + (self.N - df + 0.5) / (df + 0.5))

    def score_bm25(self, query_tokens):
        scores = [0.0] * self.N
        for term in query_tokens:
            if term not in self.doc_freqs:
                continue
            idf = self._idf(term)
            for idx, tf_dict in enumerate(self.term_freqs):
                tf = tf_dict.get(term, 0)
                if tf == 0:
                    continue
                dl = self.doc_lengths[idx]
                numerator = tf * (self.k1 + 1)
                denominator = tf + self.k1 * (1.0 - self.b + self.b * (dl / self.avg_dl))
                scores[idx] += idf * (numerator / denominator)
        return scores

    def score_query_likelihood_dirichlet(self, query_tokens):
        """Query Likelihood with Dirichlet Prior Smoothing."""
        scores = [0.0] * self.N
        # Precompute collection language model probabilities P(t|C)
        p_c = {term: count / self.collection_length for term, count in self.collection_term_freqs.items()}
        
        for idx, tf_dict in enumerate(self.term_freqs):
            dl = self.doc_lengths[idx]
            log_prob_sum = 0.0
            for term in query_tokens:
                tf = tf_dict.get(term, 0)
                ptc = p_c.get(term, 1e-6 / self.collection_length) # smoothing fallback
                # Dirichlet smoothing formula: P(t|d) = (tf(t,d) + mu * P(t|C)) / (|d| + mu)
                prob = (tf + self.mu * ptc) / (dl + self.mu)
                log_prob_sum += math.log(prob)
            scores[idx] = log_prob_sum
        return scores

    def search(self, query, model="bm25", top_k=10, episode_id=None):
        query_tokens = tokenize(query)
        if not query_tokens:
            return []
            
        if model == "bm25":
            scores = self.score_bm25(query_tokens)
        elif model == "ql_dir":
            scores = self.score_query_likelihood_dirichlet(query_tokens)
        else:
            raise ValueError(f"Unknown retrieval model: {model}. Use 'bm25' or 'ql_dir'.")

        candidate_indices = []
        for idx in range(len(scores)):
            chunk = self.chunks[idx]
            if episode_id is not None and chunk["episode_id"] != episode_id:
                continue
            if model == "bm25" and scores[idx] <= 0.0:
                continue
            candidate_indices.append(idx)
            
        # Rank chunks by score descending
        ranked_indices = sorted(candidate_indices, key=lambda i: scores[i], reverse=True)
        
        results = []
        for rank, idx in enumerate(ranked_indices[:top_k]):
            chunk = self.chunks[idx].copy()
            chunk["score"] = scores[idx]
            chunk["rank"] = rank + 1
            results.append(chunk)
        return results