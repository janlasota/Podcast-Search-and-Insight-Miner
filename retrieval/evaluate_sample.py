"""Retrieval engine and nDCG evaluation script using sample_chunks.jsonl.

Usage:
    python -m retrieval.evaluate_sample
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
        p_c = {term: count / self.collection_length for term, count in self.collection_term_freqs.items()}
        
        for idx, tf_dict in enumerate(self.term_freqs):
            dl = self.doc_lengths[idx]
            log_prob_sum = 0.0
            for term in query_tokens:
                tf = tf_dict.get(term, 0)
                ptc = p_c.get(term, 1e-6 / self.collection_length)
                prob = (tf + self.mu * ptc) / (dl + self.mu)
                log_prob_sum += math.log(prob)
            scores[idx] = log_prob_sum
        return scores

    def search(self, query, model="bm25", top_k=5):
        query_tokens = tokenize(query)
        if not query_tokens:
            return []
            
        if model == "bm25":
            scores = self.score_bm25(query_tokens)
        elif model == "ql_dir":
            scores = self.score_query_likelihood_dirichlet(query_tokens)
        else:
            raise ValueError(f"Unknown retrieval model: {model}. Use 'bm25' or 'ql_dir'.")
            
        ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        
        results = []
        for rank, idx in enumerate(ranked_indices[:top_k]):
            chunk = self.chunks[idx].copy()
            chunk["score"] = scores[idx]
            chunk["rank"] = rank + 1
            results.append(chunk)
        return results


def dcg_at_k(relevances, k):
    dcg = 0.0
    for i, rel in enumerate(relevances[:k]):
        dcg += (2**rel - 1) / math.log2(i + 2)
    return dcg

def ndcg_at_k(retrieved_chunk_ids, qrels, k=5):
    relevances = [qrels.get(cid, 0) for cid in retrieved_chunk_ids[:k]]
    actual_dcg = dcg_at_k(relevances, k)
    
    ideal_relevances = sorted(qrels.values(), reverse=True)
    ideal_dcg = dcg_at_k(ideal_relevances, k)
    
    if ideal_dcg == 0:
        return 0.0
    return actual_dcg / ideal_dcg


def main():
    sample_path = Path("data/sample_chunks.jsonl")
    if not sample_path.exists():
        print(f"Error: Could not find {sample_path}. Make sure it is in your working directory.")
        return

    print("Initializing Podcast Search Engine with sample chunks...")
    engine = PodcastSearchEngine(sample_path)
    print(f"Loaded {engine.N} chunks into the index (Average doc length: {engine.avg_dl:.1f} tokens).")

    # Sample query evaluation suite mapped to the contents of sample_chunks.jsonl
    sample_queries = [
        {
            "query": "disagreement quality social media",
            "relevant_judgments": {
                "jimmy-wales_00123": 3,
                "jimmy-wales_00122": 2,
                "jimmy-wales_00124": 1
            }
        },
        {
            "query": "intelligence open source model weights",
            "relevant_judgments": {
                "george-hotz-3_00126": 3,
                "george-hotz-3_00124": 2,
                "george-hotz-3_00127": 1
            }
        },
        {
            "query": "drug addicts community housing",
            "relevant_judgments": {
                "2792f4fff0d545e3_00021": 3,
                "2792f4fff0d545e3_00022": 3,
                "2792f4fff0d545e3_00023": 2
            }
        }
    ]

    models = ["bm25", "ql_dir"]
    ndcg_scores = {model: [] for model in models}

    print("\n--- Running Sample Query Test & Evaluation ---")
    for item in sample_queries:
        q = item["query"]
        print(f"\nQuery: '{q}'")
        for model in models:
            results = engine.search(q, model=model, top_k=5)
            retrieved_ids = [r["chunk_id"] for r in results]
            score = ndcg_at_k(retrieved_ids, item["relevant_judgments"], k=5)
            ndcg_scores[model].append(score)
            print(f"  [{model.upper()}] Top Result: {retrieved_ids[0]} (Score: {results[0]['score']:.2f}) | nDCG@5: {score:.4f}")

    print("\n========================================")
    print("--- Final Sample Evaluation Summary ---")
    for model in models:
        mean_ndcg = sum(ndcg_scores[model]) / len(ndcg_scores[model])
        print(f"Model: {model.upper():<10} | Mean nDCG@5: {mean_ndcg:.4f}")
        
    best_model = max(ndcg_scores, key=lambda m: sum(ndcg_scores[m]) / len(ndcg_scores[m]))
    print(f"\n[Selection] Keeping model: {best_model.upper()} based on sample evaluation.")

if __name__ == "__main__":
    main()