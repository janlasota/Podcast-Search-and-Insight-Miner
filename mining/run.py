# run the mining pipeline manually
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from schema import load_chunks_and_find_host, profile
from speakers import speaker_topic_association
from topics import (fit_topic_model, merge_chunks_into_windows, repeated_wording_per_window,
                    speaker_name_words_to_exclude, topic_share_per_episode)

# passages saved per topic to show as evidence in the ui
EXAMPLE_PASSAGES_PER_TOPIC = 10

DEFAULT_TOPICS = 20
DEFAULT_WINDOW_WORDS = 600
DEFAULT_MIN_SPEAKER_WORDS = 2000
RANDOM_SEED = 0

# trying to identify intros, outros and ad reads
RECURRING_REPEATED_WORD_SHARE = 0.05
STRONGEST_WINDOWS_CHECKED = 20
# make sure we have enough data before trying to find a pattern
RECURRING_MIN_EPISODES = 10


def mine_topics_and_speakers(chunks: pd.DataFrame, n_topics: int, speaker_column: str,
                             window_words: int = DEFAULT_WINDOW_WORDS, seed: int = RANDOM_SEED,
                             min_speaker_words: int = DEFAULT_MIN_SPEAKER_WORDS, remove_speaker_names: bool = True):
    windows = merge_chunks_into_windows(chunks, window_words)

    extra_stopwords = set()
    if remove_speaker_names:
        extra_stopwords.update(speaker_name_words_to_exclude(chunks, windows))

    model = fit_topic_model(windows, n_topics, seed=seed, extra_stopwords=extra_stopwords)
    window_topic_mix = model.topic_mix_for_texts(windows["text"])
    chunk_topic_mix = model.topic_mix_for_texts(chunks["text"])

    return {
        "windows": windows,
        "model": model,
        "window_topic_mix": window_topic_mix,
        "chunk_topic_mix": chunk_topic_mix,
        "prevalence": topic_share_per_episode(windows, window_topic_mix),
        "speakers": speaker_topic_association(chunks, chunk_topic_mix, speaker_column=speaker_column,
                                              min_words=min_speaker_words),
    }


def topic_labels_from_top_words(top_words: list[list[str]]) -> list[str]:
    labels = []
    for topic_number, words in enumerate(top_words):
        labels.append(f"T{topic_number}: " + ", ".join(words[:3]))
    return labels


def best_windows_from_different_episodes(window_scores: np.ndarray, window_episode_ids: np.ndarray,
                                         n_windows: int) -> list[int]:
    picked_windows = []
    episodes_already_used = set()

    weakest_to_strongest = np.argsort(window_scores)
    strongest_to_weakest = weakest_to_strongest[::-1]
    for window_index in strongest_to_weakest:
        episode_id = window_episode_ids[window_index]
        if episode_id in episodes_already_used:
            continue
        episodes_already_used.add(episode_id)
        picked_windows.append(int(window_index))
        if len(picked_windows) == n_windows:
            break
    return picked_windows


# how much of each topic's exact wording that also shows up in other episodes
# trying to identify intros, outros and ad reads
def repeated_wording_per_topic(windows: pd.DataFrame, window_topic_mix: np.ndarray) -> list[float]:
    repeated = repeated_wording_per_window(windows)
    shares = []
    for topic_number in range(window_topic_mix.shape[1]):
        topic_scores = window_topic_mix[:, topic_number]
        strongest = np.argsort(topic_scores)[::-1][:STRONGEST_WINDOWS_CHECKED]
        shares.append(float(np.average(repeated[strongest], weights=topic_scores[strongest] + 1e-9)))
    return shares


def build_topic_summaries(result: dict) -> list[dict]:
    top_words = result["model"].top_words_per_topic(12)
    windows = result["windows"]
    window_topic_mix = result["window_topic_mix"]
    words_per_window = windows["words"]
    window_episode_ids = windows["episode_id"].to_numpy()

    topic_words_per_window = pd.DataFrame(window_topic_mix * words_per_window.to_numpy().reshape(-1, 1))
    topic_words_per_episode = topic_words_per_window.groupby(window_episode_ids).sum()
    share_of_topic_per_episode = topic_words_per_episode / topic_words_per_episode.sum()
    effective_episodes = 1.0 / (share_of_topic_per_episode ** 2).sum()
    episode_spread = effective_episodes / len(topic_words_per_episode)

    repeated_wording = repeated_wording_per_topic(windows, window_topic_mix)
    enough_episodes = len(topic_words_per_episode) >= RECURRING_MIN_EPISODES
    labels = topic_labels_from_top_words(top_words)
    summaries = []
    for topic_number, label in enumerate(labels):
        topic_scores = window_topic_mix[:, topic_number]
        best_windows = best_windows_from_different_episodes(topic_scores, window_episode_ids,
                                                            EXAMPLE_PASSAGES_PER_TOPIC)
        examples = []
        for window_index in best_windows:
            window = windows.iloc[window_index]
            examples.append({
                "episode_id": window["episode_id"],
                "date": str(window["episode_date"].date()),
                "start_time": window["start_time"],
                "proportion": float(window_topic_mix[window_index, topic_number]),
                "excerpt": " ".join(window["text"].split()[:60]),
            })

        overall_share = (topic_scores * words_per_window).sum() / words_per_window.sum()
        summaries.append({
            "topic": topic_number,
            "label": label,
            "top_words": top_words[topic_number],
            "episode_spread": float(episode_spread[topic_number]),
            "repeated_wording": repeated_wording[topic_number],
            "recurring": enough_episodes and repeated_wording[topic_number] >= RECURRING_REPEATED_WORD_SHARE,
            "overall_share": float(overall_share),
            "examples": examples,
        })
    return summaries


def best_speaker_comparison(host: str | None, repeat_guest_share: float) -> tuple[str, str]:
    if host and repeat_guest_share < 0.5:
        reason = (f"Chosen automatically: only {repeat_guest_share:.0%} of the other named speakers appear in more "
                  "than one episode, so comparing the host with the guests is more useful than comparing guests.")
        return "speaker_role", reason
    if host:
        return "speaker", "Chosen automatically: guests come back often enough to be compared one by one."
    return "speaker", "Chosen automatically: no host was detected, so each speaker is compared."


def build_settings(chunk_file, n_topics: int, window_words: int, speaker_column: str, host: str | None,
                   min_speaker_words: int) -> dict:
    return {"file": str(chunk_file), "topics": n_topics, "window_words": int(window_words), "seed": RANDOM_SEED,
            "speaker_comparison": speaker_column, "host_detected": host, "min_speaker_words": min_speaker_words}


def write_run_files(out_dir: Path, topics: list[dict], prevalence: pd.DataFrame, speakers: pd.DataFrame,
                    settings: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "topics.json").write_text(json.dumps(topics, indent=1))
    prevalence.to_csv(out_dir / "prevalence.csv")
    speakers.to_csv(out_dir / "speaker_assoc.csv", index=False)
    (out_dir / "settings.json").write_text(json.dumps(settings, indent=1))


def topic_display_name(topic: dict) -> str:
    llm_label = topic.get("llm_label")
    if llm_label:
        return f"T{topic['topic']}: {llm_label}"
    return topic["label"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("chunks", type=Path)
    parser.add_argument("--topics", type=int, default=DEFAULT_TOPICS)
    parser.add_argument("--speaker-col",
                        help="column that identifies a speaker across episodes (speaker or speaker_role). "
                             "will attempt to choose automatically if left out")
    parser.add_argument("--host", help="host's name as it appears in `speaker`. will attempt to find automatically if left out")
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "outputs")
    parser.add_argument("--window-words", type=int, default=DEFAULT_WINDOW_WORDS)
    parser.add_argument("--keep-names", action="store_true",
                        help="keep speaker names in the vocabulary")
    args = parser.parse_args()

    chunks, host = load_chunks_and_find_host(args.chunks, args.host)

    speaker_column = args.speaker_col
    if speaker_column is None:
        repeat_guest_share = profile(chunks, host)["repeat_guest_share"]
        speaker_column, reason = best_speaker_comparison(host, repeat_guest_share)
        print(reason)
    print(f"host: {host or 'none found'}; comparing speakers by '{speaker_column}'")

    result = mine_topics_and_speakers(chunks, args.topics, speaker_column, args.window_words,
                                      remove_speaker_names=not args.keep_names)
    settings = build_settings(args.chunks, args.topics, args.window_words, speaker_column, host,
                              DEFAULT_MIN_SPEAKER_WORDS)
    write_run_files(args.out, build_topic_summaries(result), result["prevalence"], result["speakers"], settings)
    print(f"{len(chunks)} chunks -> {len(result['windows'])} windows, {args.topics} topics; wrote {args.out}")


if __name__ == "__main__":
    main()
