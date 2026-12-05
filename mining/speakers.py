# speaker / topic associations
import numpy as np
import pandas as pd

from schema import split_words_by_speaker


# for each speaker group, how much of what they say is about each topic
# lift range and meaning: [1.0 = same as everyone, 2.0 = twice as much]
def speaker_topic_association(chunks: pd.DataFrame, chunk_topic_mix: np.ndarray, speaker_column: str = "speaker",
                              min_words: int = 2000) -> pd.DataFrame:
    spoken = split_words_by_speaker(chunks, speaker_column)
    words_spoken = spoken["words"].to_numpy(dtype=float)
    n_topics = chunk_topic_mix.shape[1]

    # a speaker's words in a chunk get that chunk's topic mix
    weighted_topic_mix = chunk_topic_mix[spoken["chunk"].to_numpy()] * words_spoken.reshape(-1, 1)
    overall_topic_share = weighted_topic_mix.sum(axis=0) / words_spoken.sum()

    rows = []
    for speaker in sorted(spoken[speaker_column].unique()):
        is_this_speaker = (spoken[speaker_column] == speaker).to_numpy()
        speaker_words = words_spoken[is_this_speaker].sum()
        if speaker_words < min_words:
            continue

        speaker_topic_share = weighted_topic_mix[is_this_speaker].sum(axis=0) / speaker_words
        for topic_number in range(n_topics):
            rows.append({
                speaker_column: speaker,
                "topic": topic_number,
                "words": int(speaker_words),
                "share": speaker_topic_share[topic_number],
                "lift": speaker_topic_share[topic_number] / overall_topic_share[topic_number],
            })

    if len(rows) == 0:
        raise ValueError(f"no speaker has {min_words}+ words; lower min_words")
    return pd.DataFrame(rows)
