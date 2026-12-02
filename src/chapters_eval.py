from chapters import generate_chapters
from utils import load_jsonl, extract_chunks_by_episode
import math

def compute_average_chunk_duration(chunks: list[dict]) -> float:
    """Calculates the average chunk duration in seconds for an episode."""
    durations = [c["end_time"] - c["start_time"] for c in chunks if "start_time" in c and "end_time" in c]
    return sum(durations) / len(durations) if durations else 0.0

def evaluate_chapters_against_ground_truth(generated_chapters: list[dict],ground_truth_start_times: list[float],tolerance_seconds: float = 120.0) -> dict:
    """Calculates some metrics in an attempt to compare performance of generated chapters with ground truth."""
    # extract predicted and reference start times ignoring episode start at 0.0s
    pred_starts = [ch["start_time"]for ch in generated_chapters if ch.get("start_time") and ch["start_time"] > 0.0]
    ref_starts = [ts for ts in ground_truth_start_times if ts > 0.0]

    if not pred_starts:
        return {
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "true_positives": 0,
            "predicted_count": 0,
            "ground_truth_count": len(ref_starts),
            "matches": [],
        }

    matched_ref_indices, matches = set(), []

    # pair predicted timestamps to closest unmatched ground truth timestamp within tolerance
    for ch in generated_chapters:
        pred_ts = ch.get("start_time")
        if not pred_ts or pred_ts == 0.0:
            continue

        best_match, min_diff = None, float("inf")
        for ref_idx, ref_ts in enumerate(ref_starts):
            if (
                ref_idx not in matched_ref_indices
                and abs(pred_ts - ref_ts) <= tolerance_seconds
                and abs(pred_ts - ref_ts) < min_diff
            ):
                min_diff = abs(pred_ts - ref_ts)
                best_match = ref_idx

        if best_match is not None:
            matched_ref_indices.add(best_match)
            matches.append(
                {
                    "chapter_number": ch["chapter_number"],
                    "pred_start_time": pred_ts,
                    "gt_start_time": ref_starts[best_match],
                    "time_error_seconds": round(min_diff, 2),
                }
            )

    # compute final evaluation metrics
    tp = len(matches)
    precision = tp / len(pred_starts) if pred_starts else 0.0
    recall = tp / len(ref_starts) if ref_starts else 0.0
    f1 = ((2 * precision * recall) / (precision + recall)if (precision + recall) > 0 else 0.0)

    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "true_positives": tp,
        "predicted_count": len(pred_starts),
        "ground_truth_count": len(ref_starts),
        "matches": matches,
    }

def main():    
    print("Running complete LEX evaluation...")

    #============================== LEX ===================================
    #load the data
    data_chunks = load_jsonl("data/chunks/lex.jsonl")
    data_chapters = load_jsonl("data/chunks/lex_chapters.jsonl")

    #get unique episodes + start times of chapters for eval
    episode_chapter_starts: dict[str, list[float]] = {}

    for chapter in data_chapters:
        episode_id = chapter["episode_id"]
        start_time = chapter["start_time"]
        episode_chapter_starts.setdefault(episode_id, []).append(start_time)

    #for each episode, generate chapters, and compare against ground truth
    for episode in episode_chapter_starts:
        chunks = extract_chunks_by_episode(data_chunks, episode)
        window_size, threshold = 5, 0.75
        chapters = generate_chapters(chunks, window_size, threshold)
        tolerance_seconds = compute_average_chunk_duration(chunks) * math.ceil(float(window_size)/2.0)
        eval = evaluate_chapters_against_ground_truth(chapters, episode_chapter_starts[episode], tolerance_seconds)
    #======================================================================


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print()