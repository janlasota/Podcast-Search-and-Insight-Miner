import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from utils import extract_chunks_by_episode, load_jsonl
import sys
from pathlib import Path
import json
import os
import re
import urllib.error
import urllib.request

import numpy as np

OLLAMA_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
DEFAULT_OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:3b")

MAX_CHUNKS_PER_CHAPTER = 3
EXCERPT_CHAR_LIMIT = 300

TITLE_PROMPT = """Read these evenly spaced excerpts spanning a podcast chapter:
{excerpts}

Strict formatting rules:
- Output ONLY the title (no prefix, no labels, no explanation, no quotes, no markdown)
- 2 to 5 words total
- Plain English words and spaces only (no punctuation, hyphens, slashes, numbers, or emojis)
- Title Case only (capitalize the first letter of each word, lowercase after)
- If no clear topic exists, output exactly: Unclear topic"""


def clean_model_answer(raw: str) -> str:
    line = (raw.strip().splitlines() or [""])[0].strip()
    line = re.sub(r"^(chapter( title)?|topic( name)?|title|name)\s*:\s*","",line,flags=re.I,)
    return line.strip(" \"'*.`")[:60]


def _sample_chapter_span(chapter_chunks: list[dict], max_chunks: int = MAX_CHUNKS_PER_CHAPTER, char_limit: int = EXCERPT_CHAR_LIMIT,) -> str:
    """Use all chunks up to max_chunks; sample evenly across the chapter when larger."""
    non_empty = [" ".join(str(c.get("text", "")).split()) for c in chapter_chunks if str(c.get("text", "")).strip()]

    n = len(non_empty)
    if n == 0:
        return ""

    if n <= max_chunks:
        selected = non_empty
    else:
        raw_indices = np.linspace(0, n - 1, max_chunks, dtype=int)
        unique_indices = sorted({int(i) for i in raw_indices})
        selected = [non_empty[i] for i in unique_indices]

    return "\n".join(f"- {text[:char_limit]}" for text in selected)


def generate_chapter_title(chapter_chunks: list[dict], model: str = DEFAULT_OLLAMA_MODEL) -> str:
    """Generate a chapter title from minimal full-span chunks via local Ollama."""
    excerpts = _sample_chapter_span(chapter_chunks)
    if not excerpts:
        return "Unclear topic"

    payload = json.dumps(
        {
            "model": model,
            "stream": False,
            "options": {"temperature": 0},
            "messages": [{"role": "user", "content": TITLE_PROMPT.format(excerpts=excerpts)}],
        }
    ).encode("utf-8")

    req = urllib.request.Request(f"{OLLAMA_URL}/api/chat", data=payload, headers={"Content-Type": "application/json"}, method="POST",)

    try:
        with urllib.request.urlopen(req, timeout=180) as r:
            ans = json.loads(r.read().decode("utf-8")).get("message", {}).get("content", "")
    except urllib.error.URLError as e:
        raise ConnectionError(f"Ollama unreachable at {OLLAMA_URL}: {e.reason}") from e

    return clean_model_answer(ans) or "Unclear topic"

def compute_chapter_indices(chunks: list[dict], window_size=5, threshold_factor=0.75)-> list[int]:
    """Detects chapter boundaries in podcast chunks using sliding-window
    cosine similarity on TF-IDF vectors.

    :param window_size: Number of adjacent chunks to aggregate on each side
    when computing smoothed TF-IDF cosine similarity scores.
    :param threshold_factor: Multiplier (alpha) for standard deviation in the
    boundary threshold formula (mean - alpha * std). Higher values require deeper similarity drops to trigger a boundary.
    """
    #extract text
    texts = [chunk["text"] for chunk in chunks]

    if len(texts) <= window_size * 2:
        return []

    #vectorize chunks using TF-IDF to capture vocabulary shifts
    vectorizer = TfidfVectorizer(stop_words="english")

    tfidf_matrix = vectorizer.fit_transform(texts).toarray()


    # Compute similarity between adjacent chunks using a sliding window
    similarities = []
    for i in range(len(texts) - 1):
        current_chunk_vector = tfidf_matrix[i : i + 1]
        next_chunk_vector = tfidf_matrix[i + 1 : i + 2]

        similarity_matrix = cosine_similarity(current_chunk_vector, next_chunk_vector)
        similarity_score = similarity_matrix[0][0]
        similarities.append(similarity_score)

    smoothed_sims = np.convolve(similarities, np.ones(window_size) / window_size, mode="valid")

    # Identify drops below a dynamic threshold as chapter boundaries
    mean_sim = np.mean(smoothed_sims)
    std_sim = np.std(smoothed_sims)
    threshold = mean_sim - (threshold_factor * std_sim)

    boundary_indices = []
    offset = window_size - 1

    for i, sim in enumerate(smoothed_sims):
        # A significant drop in similarity signals a topic shift
        if sim < threshold:
            actual_idx = i + offset + 1

            # Prevent adjacent duplicate boundary triggers
            if not boundary_indices or (actual_idx - boundary_indices[-1]) >= max(2,window_size):
                boundary_indices.append(actual_idx)

    return boundary_indices

def group_chunks_into_chapters(chunks: list[dict], boundary_indices: list[int]) -> list[dict]:
    """Groups a list of transcript chunk dictionaries into chapters based on boundary indices."""

    #if not chunks return blank list
    if not chunks:
        return []

    #[0] ensure start at first chapter, [len(chunks)] ensures trailing chunks are wrapped into final chapter
    slice_points = sorted(list(set([0] + boundary_indices + [len(chunks)])))

    chapters = []
    for chapter_num, (start, end) in enumerate(zip(slice_points[:-1], slice_points[1:]), start=1):
        chapter_chunks = chunks[start:end]
        chapter_title = generate_chapter_title(chapter_chunks)
        print(f"Generated chapter {chapter_num}: {chapter_title}")
        chapters.append(
            {
                "chapter_number": chapter_num,
                "chapter_title": chapter_title,
                "start_chunk_idx": start,
                "end_chunk_idx": end - 1,
                "chunk_count": len(chapter_chunks),
                "start_time": chapter_chunks[0].get("start_time"),
                "end_time": chapter_chunks[-1].get("end_time"),
                "chunks": chapter_chunks,
            }
        )

    return chapters

def pretty_print_chapters(chapters: list[dict], show_chunks: bool = False):
    """Pretty-print segmented chapters with timestamps, chunk ranges, and optional text."""
    if not chapters:
        print("No chapters found.")
        return

    for ch in chapters:
        num = ch.get("chapter_number", "?")
        title = (ch.get("chapter_title") or "").strip() or "(untitled)"
        start_idx = ch.get("start_chunk_idx", "?")
        end_idx = ch.get("end_chunk_idx", "?")
        count = ch.get("chunk_count", len(ch.get("chunks", [])))
        start_t = ch.get("start_time")
        end_t = ch.get("end_time")

        time_span = f"{start_t} -> {end_t}" if (start_t is not None or end_t is not None) else "n/a"
        print(f"Chapter {num}: {title}")
        print(f"  Time:   {time_span}")
        print(f"  Chunks: {start_idx}..{end_idx} ({count} chunks)")

        if show_chunks:
            for chunk in ch.get("chunks", []):
                c_start = chunk.get("start_time", "")
                c_text = str(chunk.get("text", "")).strip().replace("\n", " ")
                prefix = f"[{c_start}] " if c_start != "" else ""
                print(f"    - {prefix}{c_text}")

        print("-" * 50)

def generate_chapters(chunks: list[dict], window_size=5, threshold_factor=0.75) -> list[dict]:
    """Helper function to generate chapters from a given set of chunks

    :param window_size: Number of adjacent chunks to aggregate on each side
    when computing smoothed TF-IDF cosine similarity scores.
    :param threshold_factor: Multiplier (alpha) for standard deviation in the
    boundary threshold formula (mean - alpha * std). Higher values require deeper similarity drops to trigger a boundary.
    """
    #generate the indices
    indices = compute_chapter_indices(chunks, window_size, threshold_factor)
    #build the chapters
    chapters = group_chunks_into_chapters(chunks,indices)

    return chapters

def generate_chapters_from_episode(podcast_chunks: list[dict], episode_id: str):

    episode_chunks = extract_chunks_by_episode(podcast_chunks, episode_id)

    window_size, threshold = 5, 0.75
    chapters = generate_chapters(episode_chunks, window_size, threshold)

    return chapters


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print(f"Usage: python {sys.argv[0]} <podcast> <episode_id>")
        sys.exit(1)

    podcast = sys.argv[1].lower()
    episode_id = sys.argv[2]

    podcast_path = Path(f"data/chunks/{podcast}.jsonl")

    if not podcast_path.is_file():
        print(f"Could not find chunks for {podcast}!")
        sys.exit(1)
    chunks = load_jsonl(str(podcast_path))
    
    try:
        chapters = generate_chapters_from_episode(chunks, episode_id)
        print(f"\nPodcast: {podcast} | Episode: {episode_id}\n")
        pretty_print_chapters(chapters)
    except (KeyboardInterrupt, EOFError):
        print()