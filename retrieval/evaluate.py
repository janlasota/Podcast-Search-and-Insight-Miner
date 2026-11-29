"""Evaluate BM25 vs Query Likelihood using nDCG@10.

Usage:
    python -m retrieval.evaluate
"""
import json
import math
from pathlib import Path
from retrieval.engine import PodcastSearchEngine

def dcg_at_k(relevances, k):
    dcg = 0.0
    for i, rel in enumerate(relevances[:k]):
        dcg += (2**rel - 1) / math.log2(i + 2)
    return dcg

def ndcg_at_k(retrieved_chunk_ids, qrels, k=10):
    relevances = [qrels.get(cid, 0) for cid in retrieved_chunk_ids[:k]]
    actual_dcg = dcg_at_k(relevances, k)
    
    ideal_relevances = sorted(qrels.values(), reverse=True)
    ideal_dcg = dcg_at_k(ideal_relevances, k)
    
    if ideal_dcg == 0:
        return 0.0
    return actual_dcg / ideal_dcg

def main():
    corpus_path = Path("data/chunks/lex.jsonl")
    queries_path = Path("retrieval/labeled_queries.json")
    
    if not corpus_path.exists() or not queries_path.exists():
        print("Dataset or queries file missing. Please ensure sample chunks or full data are available.")
        return

    print("Initializing Podcast Search Engine...")
    engine = PodcastSearchEngine(corpus_path)
    
    queries_data = json.loads(queries_path.read_text(encoding="utf-8"))
    
    models = ["bm25", "ql_dir"]
    ndcg_scores = {model: [] for model in models}
    
    for item in queries_data:
        query = item["query"]
        qrels = item["relevant_judgments"]
        
        for model in models:
            results = engine.search(query, model=model, top_k=10)
            retrieved_ids = [r["chunk_id"] for r in results]
            score = ndcg_at_k(retrieved_ids, qrels, k=10)
            ndcg_scores[model].append(score)
            
    print("\n--- Retrieval Evaluation Results (nDCG@10) ---")
    for model in models:
        mean_ndcg = sum(ndcg_scores[model]) / len(ndcg_scores[model]) if ndcg_scores[model] else 0.0
        print(f"Model: {model.upper():<10} | Mean nDCG@10: {mean_ndcg:.4f}")
        
    best_model = max(ndcg_scores, key=lambda m: sum(ndcg_scores[m]) / len(ndcg_scores[m]))
    print(f"\n[Selection] Keeping model: {best_model.upper()} based on superior nDCG@10 score.")

if __name__ == "__main__":
    main()