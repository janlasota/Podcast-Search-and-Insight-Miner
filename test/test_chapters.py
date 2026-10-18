import sys
from pathlib import Path

root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from src.chapters import generate_chapters
from src.utils import load_jsonl, extract_chunks_by_episode
from src.chapters_eval import evaluate_chapters_against_ground_truth, compute_average_chunk_duration
import math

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

#============================== COFFEE ===================================
#load the data
data_chunks = load_jsonl("data/chunks/coffee.jsonl")

#get unique episodes + start times of chapters for eval
unique_coffee_episodes = set()

for chunk in data_chunks:
    episode_id = chunk["episode_id"]
    unique_coffee_episodes.add(episode_id)

#for each episode, generate chapters, and compare against ground truth
for episode in unique_coffee_episodes:
    chunks = extract_chunks_by_episode(data_chunks, episode)
    window_size, threshold = 5, 0.75
    chapters = generate_chapters(chunks, window_size, threshold)
#======================================================================
