"""Pull one podcast's transcripts from SPoRC into data/raw/<name>/<episode_id>.json.

SPoRC stores each episode as "turns" (one stretch of speech by one speaker, which
ends when a different speaker starts). Each turn becomes one "segment" in the output.

Speaker labels start as SPoRC's "SPEAKER_NN" and are replaced by an inferred name
if SPoRC has one for that label in that episode.

With --host, the label that speaks the most words in each episode is renamed to
the --host name.

Output has the same format as scrape_lex.py.

Usage: python data/pull_sporc.py <podcast_id> <name> [--host "Name"]
  e.g. python data/pull_sporc.py 6650e083b36c coffee --host "Scott Adams"
"""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

METADATA_DIR = Path(__file__).parent.parent / "SPoRC" / "metadata"
OUTPUT_DIR = Path(__file__).parent / "raw"
# What SPoRC writes in inferred_speaker_name when it has no name for the speaker
NO_INFERRED_SPEAKER = "NO_INFERRED_SPEAKER"


def main():
    # Look up the podcast in the metadata, find where its turns are stored, download
    # just those, then write one JSON file per episode.
    arg_parser = argparse.ArgumentParser()
    arg_parser.add_argument("podcast_id")
    arg_parser.add_argument("name", help="folder name under data/raw/")
    arg_parser.add_argument("--host", help="name to give the top speaker of each episode")
    args = arg_parser.parse_args()

    if not METADATA_DIR.exists():
        raise SystemExit(f"SPoRC metadata not found at {METADATA_DIR}. "
                         "See the README for the download command.")

    podcast_catalog = pd.read_parquet(
        METADATA_DIR / "podcast_catalog.parquet", columns=["podcast_id", "pod_title"])
    matching_podcasts = podcast_catalog[podcast_catalog.podcast_id == args.podcast_id]
    if matching_podcasts.empty:
        raise SystemExit(f"No podcast with id {args.podcast_id} in the SPoRC catalog.")
    show = matching_podcasts.pod_title.iloc[0]

    episode_catalog = pd.read_parquet(
        METADATA_DIR / "episode_catalog.parquet",
        columns=["episode_id", "podcast_id", "ep_title", "episode_date"])
    episode_catalog = episode_catalog[
        episode_catalog.podcast_id == args.podcast_id].set_index("episode_id")

    shard_map = pd.read_parquet(METADATA_DIR / "shard_map.parquet")
    turns_locations = shard_map[
        (shard_map.podcast_id == args.podcast_id) & (shard_map.tree == "turns_text")]
    if turns_locations.empty:
        raise SystemExit(f"{show} has transcripts in SPoRC but no speaker turns, so it "
                         "can't be used.")
    turns_location = turns_locations.iloc[0]
    with HfFileSystem().open(
            f"datasets/blitt/SPoRC/turns/text/{turns_location.part}", "rb") as turns_file:
        turns = pq.ParquetFile(turns_file).read_row_group(
            int(turns_location.row_group)).to_pandas()

    show_output_dir = OUTPUT_DIR / args.name
    show_output_dir.mkdir(parents=True, exist_ok=True)
    for episode_id, episode_turns in turns.groupby("episode_id"):
        episode_turns = episode_turns.sort_values("turn_count")
        episode_turns = episode_turns[episode_turns.turn_text.str.strip() != ""]
        # The first speaker if two overlap
        speaker_labels = episode_turns.speaker.map(
            lambda speakers: speakers[0] if len(speakers) else "SPEAKER_00")
        named_turns = episode_turns[episode_turns.inferred_speaker_name != NO_INFERRED_SPEAKER]
        label_to_name = dict(zip(speaker_labels[named_turns.index],
                                 named_turns.inferred_speaker_name))
        if args.host:
            # The label with the most words in this episode
            top_label = (episode_turns.turn_text.str.split().str.len()
                         .groupby(speaker_labels).sum().idxmax())
            label_to_name[top_label] = args.host
        segments = [
            {"speaker": label_to_name.get(speaker_label, speaker_label),
             "start_time": round(start_time, 2), "text": text.strip()}
            for speaker_label, start_time, text in zip(
                speaker_labels, episode_turns.start_time, episode_turns.turn_text)
        ]
        if not segments:
            continue
        episode_row = episode_catalog.loc[episode_id]
        # SPoRC dates are Unix milliseconds
        date = datetime.fromtimestamp(
            int(episode_row.episode_date) / 1000, timezone.utc).strftime("%Y-%m-%d")
        # SPoRC has no readable slug, so the episode id is used. It also has no
        # episode page link, so url is left empty (there's actually an audio link
        # named mp3_url but that isn't useful here).
        (show_output_dir / f"{episode_id}.json").write_text(json.dumps(
            {"show": show, "slug": episode_id, "url": "", "title": episode_row.ep_title,
             "date": date, "chapters": [], "segments": segments},
            ensure_ascii=False), encoding="utf-8")
    saved_episodes = len(list(show_output_dir.glob("*.json")))
    print(f"{show}: wrote {saved_episodes} episodes to {show_output_dir}")


if __name__ == "__main__":
    main()
