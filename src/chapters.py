import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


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
        chapters.append(
            {
                "chapter_number": chapter_num,
                "chapter_title": "", #placeholder for now
                "start_chunk_idx": start,
                "end_chunk_idx": end - 1,
                "chunk_count": len(chapter_chunks),
                "start_time": chapter_chunks[0].get("start_time"),
                "end_time": chapter_chunks[-1].get("end_time"),
                "full_text": " ".join(c["text"] for c in chapter_chunks if "text" in c),
                "chunks": chapter_chunks,
            }
        )

    return chapters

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
