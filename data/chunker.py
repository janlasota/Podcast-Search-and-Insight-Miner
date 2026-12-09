"""Chunk raw transcripts into the shared chunk format.

For each folder data/raw/<name>/ (from scrape_lex.py or pull_sporc.py), writes to
data/chunks/<name>.jsonl, plus data/chunks/<name>_chapters.jsonl if the show has chapters.

Each "segment" in the raw files is one speaker turn. Sentences are pooled across
speaker turns and grouped into chunks of about 120 words (see MIN_CHUNK_WORDS).

Usage: python data/chunker.py
"""
import json
import re
from collections import Counter, namedtuple
from pathlib import Path

# A chunk closes at the first sentence end after this many words (floor, not a limit)
MIN_CHUNK_WORDS = 120
# At the end of an episode, there can be a short leftover (< 40) of text
# so we merge into the previous chunk
MIN_LAST_CHUNK_WORDS = 40
# A sentence with no punctuation (edge case: one Adams episode has 4,698 words) gets cut up
MAX_SENTENCE_WORDS = 150
# Estimated speaking speed (just used to end the last chunk of an episode)
WORDS_PER_SECOND = 2.5

DATA_DIR = Path(__file__).parent
RAW_DIR = DATA_DIR / "raw"
OUTPUT_DIR = DATA_DIR / "chunks"

# Split after . ! ? (plus closing quotes) before a capital/digit/opening quote,
# but not after a lone initial like "T."
# edge case: This still splits after abbreviations like "Dr." or "Mr." so we might
# consider fixing that
SENTENCE_SPLIT_PATTERN = re.compile(
    r'(?<![\s(][A-Z]\.)(?<=[.!?])["”’)]*\s+(?=["“‘(\[]*[A-Z0-9])'
)


Sentence = namedtuple("Sentence", ["speaker", "start_time", "text"])


def split_long_sentence(text):
    """Break a sentence longer than MAX_SENTENCE_WORDS."""
    words = text.split()
    if len(words) <= MAX_SENTENCE_WORDS:
        return [text] if text.strip() else []
    return [" ".join(words[start:start + MIN_CHUNK_WORDS])
            for start in range(0, len(words), MIN_CHUNK_WORDS)]


def split_into_sentences(segments):
    """Flatten turns into (speaker, start_time, text) sentences and return the
    estimated end time of the episode."""
    all_sentences, speaker = [], ""
    for index, segment in enumerate(segments):
        speaker = segment["speaker"] or speaker  # blank name means same speaker continues
        turn_start = segment["start_time"]
        if index + 1 < len(segments):
            turn_end = segments[index + 1]["start_time"]
        else:
            turn_end = turn_start + len(segment["text"].split()) / WORDS_PER_SECOND
        turn_characters = max(len(segment["text"]), 1)
        characters_so_far = 0
        for sentence in SENTENCE_SPLIT_PATTERN.split(segment["text"]):
            for piece in split_long_sentence(sentence):
                start_time = (turn_start
                              + (turn_end - turn_start) * characters_so_far / turn_characters)
                all_sentences.append(Sentence(speaker, start_time, piece))
                characters_so_far += len(piece) + 1  # +1 is for the space between sentences
    last_segment = segments[-1]
    episode_end = last_segment["start_time"] + len(last_segment["text"].split()) / WORDS_PER_SECOND
    return all_sentences, episode_end


def group_sentences(all_sentences):
    """Group sentences into chunks. A chunk is closed once it reaches
    MIN_CHUNK_WORDS. If there is a short leftover at the end of the episode,
    it is merged into the previous chunk."""
    sentence_groups, current_group, current_words = [], [], 0
    for sentence in all_sentences:
        current_group.append(sentence)
        current_words += len(sentence.text.split())
        if current_words >= MIN_CHUNK_WORDS:
            sentence_groups.append(current_group)
            current_group, current_words = [], 0
    if current_group:
        if sentence_groups and current_words < MIN_LAST_CHUNK_WORDS:
            sentence_groups[-1].extend(current_group)
        else:
            sentence_groups.append(current_group)
    return sentence_groups


def get_episode_id(episode):
    # Lex's slugs end in "-transcript", but SPoRC's episode ids do not
    return episode["slug"].removesuffix("-transcript")


def chunk_episode(episode):
    """Build the chunk records for one episode."""
    episode_id = get_episode_id(episode)
    all_sentences, episode_end = split_into_sentences(episode["segments"])
    sentence_groups = group_sentences(all_sentences)
    chunks = []
    for chunk_index, sentence_group in enumerate(sentence_groups):
        words_by_speaker = Counter()
        for sentence in sentence_group:
            words_by_speaker[sentence.speaker] += len(sentence.text.split())
        start_time = sentence_group[0].start_time
        if chunk_index + 1 < len(sentence_groups):
            end_time = sentence_groups[chunk_index + 1][0].start_time
        else:
            end_time = episode_end
        chunks.append({
            "show": episode["show"],
            "episode_id": episode_id,
            "episode_date": episode["date"],
            "chunk_id": f"{episode_id}_{chunk_index:05d}",
            "start_time": round(start_time, 1),
            "end_time": round(max(end_time, start_time), 1),
            "speaker": words_by_speaker.most_common(1)[0][0],
            "speakers": list(dict.fromkeys(sentence.speaker for sentence in sentence_group)),
            "speaker_words": dict(words_by_speaker),
            "text": " ".join(sentence.text for sentence in sentence_group),
        })
    return chunks


def write_jsonl(path, records):
    with open(path, "w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


def main():
    # For each show folder in data/raw/, chunk every episode and write the chunks, plus
    # the chapters if the show has any, to data/chunks/.
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for show_dir in sorted(path for path in RAW_DIR.iterdir() if path.is_dir()):
        episode_paths = sorted(show_dir.glob("*.json"))
        chunks, chapters = [], []
        for episode_path in episode_paths:
            episode = json.loads(episode_path.read_text(encoding="utf-8"))
            chunks += chunk_episode(episode)
            chapters += [{"episode_id": get_episode_id(episode), **chapter}
                         for chapter in episode["chapters"]]
        write_jsonl(OUTPUT_DIR / f"{show_dir.name}.jsonl", chunks)
        chapters_path = OUTPUT_DIR / f"{show_dir.name}_chapters.jsonl"
        if chapters:
            write_jsonl(chapters_path, chapters)
        else:  # The show has no chapters (SPoRC content)
            chapters_path.unlink(missing_ok=True)
        print(f"{show_dir.name}: {len(episode_paths)} episodes, {len(chunks)} chunks, "
              f"{len(chapters)} chapters")


if __name__ == "__main__":
    main()
