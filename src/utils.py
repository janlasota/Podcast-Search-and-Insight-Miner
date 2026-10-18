import json


def load_jsonl(file_path: str) -> list[dict]:
    """Loads a JSONL file into a list of Python dictionaries."""
    data = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data


def extract_chunks_by_episode(data: list[dict], target_episode_id: str) -> list[dict]:
    """Filters loaded transcript data and returns all chunks matching target_episode_id."""
    return [chunk for chunk in data if chunk.get("episode_id") == target_episode_id]
    