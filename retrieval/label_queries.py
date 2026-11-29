"""Hand label search results for the retrieval evaluation.

Type a query, then score each result from 0 to 3. The results are the top 10 of
both BM25 and query likelihood, shuffled so you can't tell which model found them.
Scores are saved to retrieval/labeled_queries.json after every answer.

Usage: python -m retrieval.label_queries
"""
import json
import random
import textwrap
from pathlib import Path

from retrieval.engine import PodcastSearchEngine
from retrieval.evaluate import ndcg_at_k

CORPUS_PATH = Path("data/chunks/lex.jsonl")
QUERIES_PATH = Path("retrieval/labeled_queries.json")
MODELS = ["bm25", "ql_dir"]
TOP_K = 10


def show_chunk(chunk, position, total):
    minutes, seconds = divmod(int(chunk["start_time"]), 60)
    hours, minutes = divmod(minutes, 60)
    speaker = chunk.get("speaker") or "Unknown"
    print(
        f"\n--- {position} of {total} | {chunk['episode_id']} at "
        f"{hours}:{minutes:02}:{seconds:02} | {speaker} ---"
    )
    print(textwrap.fill(chunk["text"], width=88))


def ask_score():
    prompt = (
        "\n3 = fully answers it, 2 = partly answers it,\n"
        "1 = mentions the topic but doesn't answer, 0 = off topic\n"
        "Score: "
    )
    while True:
        answer = input(prompt).strip()
        if answer in ("0", "1", "2", "3"):
            return int(answer)


def load_queries():
    if not QUERIES_PATH.exists():
        return []
    return json.loads(QUERIES_PATH.read_text(encoding="utf-8"))


def find_entry(queries, query):
    target = query.lower()
    return next((entry for entry in queries if entry["query"].lower() == target), None)


def saved_judgments(query):
    entry = find_entry(load_queries(), query)
    return entry["relevant_judgments"] if entry else {}


def save_score(query, chunk_id, score):
    queries = load_queries()
    entry = find_entry(queries, query)
    # Only add new query entry once at least one chunk has a score
    if entry is None:
        entry = {"query": query, "relevant_judgments": {}}
        queries.append(entry)
    entry["relevant_judgments"][chunk_id] = score
    QUERIES_PATH.parent.mkdir(parents=True, exist_ok=True)
    QUERIES_PATH.write_text(
        json.dumps(queries, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def label_query(engine, query):
    rankings = {}
    retrieved = {}
    for model in MODELS:
        results = engine.search(query, model=model, top_k=TOP_K)
        rankings[model] = [result["chunk_id"] for result in results]
        retrieved.update({result["chunk_id"]: result for result in results})

    if not rankings["bm25"]:
        print("No matching chunks found - query not saved.")
        return

    already_scored = saved_judgments(query)
    unscored_ids = [chunk_id for chunk_id in retrieved if chunk_id not in already_scored]
    random.shuffle(unscored_ids)

    for index, chunk_id in enumerate(unscored_ids, start=1):
        show_chunk(retrieved[chunk_id], index, len(unscored_ids))
        score = ask_score()
        save_score(query, chunk_id, score)

    judgments = saved_judgments(query)
    remaining = sum(chunk_id not in judgments for chunk_id in retrieved)
    if remaining:
        print(f"\n{remaining} results still need a score. Type the query again to finish.")
        return

    print(f"\nAll {len(retrieved)} results are scored. nDCG@{TOP_K} for this query:")
    for model in MODELS:
        print(f"  {model:<7} {ndcg_at_k(rankings[model], judgments, k=TOP_K):.4f}")


def main():
    if not CORPUS_PATH.exists():
        raise SystemExit(f"{CORPUS_PATH} not found. Build the lex chunks first.")
    
    print("Loading chunks...")

    engine = PodcastSearchEngine(CORPUS_PATH)
    while query := input("\nQuery (blank to quit): ").strip():
        label_query(engine, query)
        
    print("For the average over all queries: python -m retrieval.evaluate")


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print()