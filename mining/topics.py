# Topic modeling over time
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from schema import EPISODE_ONLY_LABEL_PATTERN, UNKNOWN_SPEAKERS

# use MP2's stopwords and add more that are impacting results
STOPWORDS_FILE = Path(__file__).parent / "stopwords.txt"
FILLER_WORDS = {
    "um", "uh", "yeah", "okay", "like", "know", "just", "really", "going", "gonna",
    "think", "right", "mean", "sort", "kind", "thing", "things", "said", "says",
    "say", "year", "years", "new", "mr", "mrs", "ms", "ap",
    "doesn", "didn", "isn", "wasn", "weren", "wouldn", "couldn", "shouldn", "aren",
    "hasn", "haven", "hadn", "don", "won", "ll", "ve",
    "able", "actually", "basically", "best", "better", "big", "bit", "came", "com", "come", "cool", "definitely",
    "did", "different", "done", "exactly", "feel", "felt", "get", "getting", "give", "given", "good", "got", "gotta",
    "great", "guess", "guy", "guys", "hey", "let", "lets", "literally", "look", "looked", "looking", "lot", "made",
    "make", "making", "man", "maybe", "need", "nice", "oh", "people", "point", "pretty", "probably", "put",
    "saying", "stuff", "sure", "take", "talk", "talking", "tell", "thank", "thanks", "time", "times", "today",
    "told", "took", "try", "trying", "use", "used", "wanna", "way", "ways", "went", "wow", "yep", "yes",
}

# ignore words that are not >= 3 chars as they carry almost no meaning
WORD_TOKEN_PATTERN = r"(?u)\b[a-zA-Z][a-zA-Z]{2,}\b"

# attempt to ignore caption annotations such as [inaudible 00:10:38] or [laughter].
BRACKETED_ANNOTATION_PATTERN = re.compile(r"\[[^\]]{0,60}\]")

NMF_MAX_ITERATIONS = 500

# a phrase this long, heard in at least this many episodes, counts as repeated segment.
# this is to try and eliminate intros, outros and ad reads
REPEATED_PHRASE_WORDS = 6
REPEATED_PHRASE_MIN_EPISODES = 5
REPEATED_PHRASE_MIN_EPISODE_SHARE = 0.15


def load_stopwords() -> list[str]:
    stop_words = set()
    for line in STOPWORDS_FILE.read_text(encoding="utf-8").splitlines():
        stop_words.add(line.strip().lower())
    return sorted(stop_words.union(FILLER_WORDS))


# attempt to remove annotated text
def remove_annotations(text: str) -> str:
    return BRACKETED_ANNOTATION_PATTERN.sub(" ", text.lower())


# exclude the speakers' names because they keep turning into topics
def speaker_name_words_to_exclude(chunks: pd.DataFrame, windows: pd.DataFrame,
                                  min_share_in_own_episodes: float = 0.5) -> set[str]:
    episodes_by_name = {}
    for episode_id, episode_chunks in chunks.groupby("episode_id"):
        speaker_names = set(episode_chunks["speaker"].astype(str))
        for speakers_in_chunk in episode_chunks["speakers"]:
            speaker_names.update(speakers_in_chunk)

        name_pieces = set()
        for speaker_name in speaker_names:
            if speaker_name in UNKNOWN_SPEAKERS or EPISODE_ONLY_LABEL_PATTERN.fullmatch(speaker_name):
                continue
            for word in re.findall(r"[A-Za-z]{3,}", speaker_name):
                name_pieces.add(word.lower())

        for name_piece in name_pieces:
            if name_piece not in episodes_by_name:
                episodes_by_name[name_piece] = set()
            episodes_by_name[name_piece].add(episode_id)
    name_counter = CountVectorizer(vocabulary=sorted(episodes_by_name), preprocessor=remove_annotations,
                                   token_pattern=WORD_TOKEN_PATTERN)
    name_counts = name_counter.transform(windows["text"]).tocsc()
    window_episode_ids = windows["episode_id"].to_numpy()

    excluded_name_pieces = set()
    for piece_index, name_piece in enumerate(name_counter.get_feature_names_out()):
        uses_per_window = name_counts.getcol(piece_index).toarray().ravel()
        window_is_in_own_episode = np.isin(window_episode_ids, list(episodes_by_name[name_piece]))
        total_uses = uses_per_window.sum()
        uses_in_own_episodes = uses_per_window[window_is_in_own_episode].sum()
        if total_uses == 0 or uses_in_own_episodes / total_uses >= min_share_in_own_episodes:
            excluded_name_pieces.add(name_piece)
    return excluded_name_pieces


# merge the text chunks into longer text windows so the topic model has more text context to learn topics from
def merge_chunks_into_windows(chunks: pd.DataFrame, target_words: int = 600) -> pd.DataFrame:
    window_rows = []
    for episode_id, episode_chunks in chunks.groupby("episode_id", sort=False):
        chunk_texts = []
        word_count = 0
        start_time = None
        for chunk in episode_chunks.itertuples():
            if start_time is None:
                start_time = chunk.start_time
            chunk_texts.append(chunk.text)
            word_count += chunk.words
            if word_count >= target_words:
                window_rows.append(build_window(episode_chunks, episode_id, chunk_texts, start_time, word_count))
                chunk_texts = []
                word_count = 0
                start_time = None

        if chunk_texts:
            leftover_is_small = word_count < target_words / 2
            has_previous_window = len(window_rows) > 0 and window_rows[-1]["episode_id"] == episode_id
            if has_previous_window and leftover_is_small:
                previous_window = window_rows[-1]
                previous_window["text"] += " " + " ".join(chunk_texts)
                previous_window["words"] += word_count
            else:
                window_rows.append(build_window(episode_chunks, episode_id, chunk_texts, start_time, word_count))

    return pd.DataFrame(window_rows)


def build_window(episode_chunks, episode_id, chunk_texts, start_time, word_count) -> dict:
    return {
        "episode_id": episode_id,
        "episode_date": episode_chunks.iloc[0]["episode_date"],
        "text": " ".join(chunk_texts),
        "start_time": start_time,
        "words": word_count,
    }


class TopicModel:
    def __init__(self, vectorizer: TfidfVectorizer, nmf_model: NMF):
        self.vectorizer = vectorizer
        self.nmf_model = nmf_model

    def topic_mix_for_texts(self, texts) -> np.ndarray:
        weights = self.nmf_model.transform(self.vectorizer.transform(texts))
        weights = weights * self.nmf_model.components_.sum(axis=1)
        totals = weights.sum(axis=1, keepdims=True)
        return np.divide(weights, totals, out=np.zeros_like(weights), where=totals > 0)

    def top_words_per_topic(self, n_words: int = 10) -> list[list[str]]:
        vocabulary = np.array(self.vectorizer.get_feature_names_out())
        top_words = []
        for word_weights in self.nmf_model.components_:
            weakest_to_strongest = np.argsort(word_weights)
            strongest_to_weakest = weakest_to_strongest[::-1]
            top_word_positions = strongest_to_weakest[:n_words]
            top_words.append(vocabulary[top_word_positions].tolist())
        return top_words


# NMF over TF-IDF weighted word counts
def fit_topic_model(windows: pd.DataFrame, n_topics: int, seed: int = 0, min_windows_with_word: int = 3,
                    max_window_share_with_word: float = 0.5, extra_stopwords: set[str] | None = None) -> TopicModel:
    if extra_stopwords is None:
        extra_stopwords = set()
    stop_words = sorted(set(load_stopwords()).union(extra_stopwords))

    vectorizer = TfidfVectorizer(
        stop_words=stop_words,
        preprocessor=remove_annotations,
        token_pattern=WORD_TOKEN_PATTERN,
        min_df=min_windows_with_word,
        max_df=max_window_share_with_word,
        sublinear_tf=True,
    )
    window_word_weights = vectorizer.fit_transform(windows["text"])

    # with a fixed seed, nndsvd gives the same topics every run. It needs at least as many windows and words as topics
    start = "nndsvd" if n_topics <= min(window_word_weights.shape) else "random"
    nmf_model = NMF(
        n_components=n_topics,
        init=start,
        max_iter=NMF_MAX_ITERATIONS,
        random_state=seed,
    ).fit(window_word_weights)

    return TopicModel(vectorizer, nmf_model)


def repeated_wording_per_window(windows: pd.DataFrame) -> np.ndarray:
    words_per_window = [re.findall(r"[a-z']+", text.lower()) for text in windows["text"]]

    episodes_by_phrase = {}
    for episode_id, words in zip(windows["episode_id"], words_per_window):
        for start in range(len(words) - REPEATED_PHRASE_WORDS + 1):
            phrase = tuple(words[start:start + REPEATED_PHRASE_WORDS])
            episodes_by_phrase.setdefault(phrase, set()).add(episode_id)

    episodes_needed = max(REPEATED_PHRASE_MIN_EPISODES,
                          int(REPEATED_PHRASE_MIN_EPISODE_SHARE * windows["episode_id"].nunique()))
    shares = []
    for words in words_per_window:
        is_repeated = np.zeros(len(words), dtype=bool)
        for start in range(len(words) - REPEATED_PHRASE_WORDS + 1):
            if len(episodes_by_phrase[tuple(words[start:start + REPEATED_PHRASE_WORDS])]) >= episodes_needed:
                is_repeated[start:start + REPEATED_PHRASE_WORDS] = True
        shares.append(is_repeated.mean() if len(words) else 0.0)
    return np.array(shares)


def topic_share_per_episode(windows: pd.DataFrame, window_topic_mix: np.ndarray) -> pd.DataFrame:
    n_topics = window_topic_mix.shape[1]
    topic_columns = list(range(n_topics))

    words_per_window = windows["words"].to_numpy()
    weighted = pd.DataFrame(window_topic_mix * words_per_window.reshape(-1, 1), columns=topic_columns)
    weighted["episode_id"] = windows["episode_id"].to_numpy()
    weighted["episode_date"] = windows["episode_date"].to_numpy()
    weighted["words"] = words_per_window

    by_episode = weighted.groupby(["episode_date", "episode_id"], sort=True)
    topic_words_per_episode = by_episode[topic_columns].sum()
    words_per_episode = by_episode["words"].sum()

    share_per_episode = topic_words_per_episode.div(words_per_episode, axis=0)
    return share_per_episode.reset_index().set_index("episode_date")
