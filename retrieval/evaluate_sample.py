"""Retrieval engine and nDCG evaluation script using sample_chunks.jsonl.

Usage:
    python -m retrieval.evaluate_sample
"""
import json
from pathlib import Path
from retrieval.engine import PodcastSearchEngine
from retrieval.evaluate import ndcg_at_k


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
            print(f"  [{model.upper()}] Top Result: {retrieved_ids[0] if retrieved_ids else 'None'} (Score: {results[0]['score']:.2f}) | nDCG@5: {score:.4f}")

    print("\n========================================")
    print("--- Final Sample Evaluation Summary ---")
    for model in models:
        mean_ndcg = sum(ndcg_scores[model]) / len(ndcg_scores[model]) if ndcg_scores[model] else 0.0
        print(f"Model: {model.upper():<10} | Mean nDCG@5: {mean_ndcg:.4f}")
        
    best_model = max(ndcg_scores, key=lambda m: sum(ndcg_scores[m]) / len(ndcg_scores[m]) if ndcg_scores else "bm25")
    print(f"\n[Selection] Keeping model: {best_model.upper()} based on sample evaluation.")

if __name__ == "__main__":
    main()