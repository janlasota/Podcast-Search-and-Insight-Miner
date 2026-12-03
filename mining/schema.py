import json
import re
from pathlib import Path
import pandas as pd

REQUIRED_FIELDS = ["show", "episode_id", "episode_date", "chunk_id", "start_time", "end_time", "speaker", "speakers", "text"]

# Speakers that couldn't be identified are labeled as a generic speaker. The numbers restart in every
# episode, so the same label in two episodes is usually two different people
EPISODE_ONLY_LABEL_PATTERN = re.compile(r"(?i)speaker[ _]\d+")
UNNAMED_SPEAKERS = "Unnamed speakers"
# speaker values that don't stand for one particular person
UNKNOWN_SPEAKERS = [UNNAMED_SPEAKERS, "UNKNOWN"]


# the name to compare a speaker by
def comparable_speaker_name(speaker: str) -> str:
    if speaker == "":
        return "UNKNOWN"
    if EPISODE_ONLY_LABEL_PATTERN.fullmatch(str(speaker)):
        return UNNAMED_SPEAKERS
    return speaker


def rename_speaker_words(speaker_words: dict) -> dict:
    renamed = {}
    for speaker, words in speaker_words.items():
        name = comparable_speaker_name(speaker)
        renamed[name] = renamed.get(name, 0) + words
    return renamed


# one row for each speaker in each chunk with the words that speaker said in it
def split_words_by_speaker(chunks: pd.DataFrame, speaker_column: str = "speaker") -> pd.DataFrame:
    if "speaker_words" not in chunks.columns or speaker_column not in ["speaker", "speaker_role"]:
        return pd.DataFrame({"chunk": range(len(chunks)), speaker_column: chunks[speaker_column].to_numpy(),
                             "words": chunks["words"].to_numpy()})

    host_names = set()
    if speaker_column == "speaker_role":
        host_names = set(chunks.loc[chunks["speaker_role"] == "host", "speaker"])

    rows = []
    for chunk_position, speaker_words in enumerate(chunks["speaker_words"]):
        for speaker, words in speaker_words.items():
            if speaker_column == "speaker_role":
                speaker = "host" if speaker in host_names else "guest"
            rows.append({"chunk": chunk_position, speaker_column: speaker, "words": words})
    return pd.DataFrame(rows)


# read the jsonl, add the columns we need for data mining
def load_chunks(path: str | Path, host: str | None = None) -> pd.DataFrame:
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    if not rows:
        raise ValueError(f"{path} has no chunks")

    chunks = pd.DataFrame(rows)
    missing_fields = []
    for field in REQUIRED_FIELDS:
        if field not in chunks.columns:
            missing_fields.append(field)
    if missing_fields:
        raise ValueError(f"{path} is missing fields: {missing_fields}")

    chunks["episode_date"] = pd.to_datetime(chunks["episode_date"], errors="raise")

    # fill gaps just for consistency
    chunks["speaker"] = chunks["speaker"].fillna("UNKNOWN")
    chunks["speaker"] = chunks["speaker"].map(comparable_speaker_name)
    if "speaker_words" in chunks.columns:
        chunks["speaker_words"] = chunks["speaker_words"].map(rename_speaker_words)
    chunks["words"] = chunks["text"].str.split().str.len()
    if host:
        chunks["speaker_role"] = "guest"
        chunks.loc[chunks["speaker"] == host, "speaker_role"] = "host"
    if chunks["chunk_id"].duplicated().any():
        raise ValueError("chunk_id values must be unique")

    chunks = chunks.sort_values(["episode_date", "episode_id", "start_time"])
    return chunks.reset_index(drop=True)


def guess_host(chunks: pd.DataFrame) -> str | None:
    episodes_per_speaker = chunks.groupby("speaker")["episode_id"].nunique()
    episodes_per_speaker = episodes_per_speaker.drop(labels=UNKNOWN_SPEAKERS, errors="ignore")
    if episodes_per_speaker.empty:
        return None

    most_episodes_first = episodes_per_speaker.sort_values(ascending=False)
    top_speaker = most_episodes_first.index[0]
    top_speaker_episodes = most_episodes_first.iloc[0]
    total_episodes = chunks["episode_id"].nunique()
    if top_speaker_episodes >= 0.5 * total_episodes:
        return str(top_speaker)
    return None


# load the chunks and find the host ourselves unless a host name is given
def load_chunks_and_find_host(path: str | Path, host: str | None = None):
    chunks = load_chunks(path, host=host)
    if host is None:
        host = guess_host(chunks)
        if host:
            chunks = load_chunks(path, host=host)
    return chunks, host


def profile(chunks: pd.DataFrame, host: str | None = None) -> dict:
    episodes_per_speaker = chunks.groupby("speaker")["episode_id"].nunique()
    named_speakers = episodes_per_speaker.drop(labels=UNKNOWN_SPEAKERS, errors="ignore")
    if host:
        other_speakers = named_speakers.drop(labels=[host], errors="ignore")
    else:
        other_speakers = named_speakers

    spoken = split_words_by_speaker(chunks)
    unnamed_words = spoken.loc[spoken["speaker"] == UNNAMED_SPEAKERS, "words"].sum()

    # named non host speakers who appear in more than one episode
    repeat_guest_share = 0.0
    if len(other_speakers) > 0:
        repeat_guest_share = float((other_speakers > 1).mean())

    host_word_share = 0.0
    if host:
        host_words = spoken.loc[spoken["speaker"] == host, "words"].sum()
        host_word_share = float(host_words / chunks["words"].sum())

    return {
        "chunks": len(chunks),
        "episodes": int(chunks["episode_id"].nunique()),
        "start": chunks["episode_date"].min().date(),
        "end": chunks["episode_date"].max().date(),
        "words": int(chunks["words"].sum()),
        "speakers": int(len(named_speakers)),
        "unnamed_word_share": float(unnamed_words / chunks["words"].sum()),
        "repeat_guest_share": repeat_guest_share,
        "host": host,
        "host_word_share": host_word_share,
    }
