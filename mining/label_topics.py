# name each topic with a local LLM
import argparse
import json
import os
import re
import sys
from pathlib import Path

import requests

OLLAMA_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
DEFAULT_OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:3b")

# how many example passages to show the model per topic
PASSAGES_IN_PROMPT = 3
RECURRING_SEGMENT = "Recurring segment or ad"

NAMING_PROMPT = """You are naming a topic found by a topic model in podcast transcripts.

Top words (most characteristic first):
{words}

Passages where this topic is strongest:
{passages}

Write a short name for this topic: 2 to 5 words, in plain English, no punctuation.
If the words do not form a coherent topic, answer exactly: Unclear association
Reply with only the name."""


# strip quotes and punctuation, and cut it to 60 characters
def clean_model_answer(raw_answer: str) -> str:
    stripped_answer = raw_answer.strip()
    if stripped_answer:
        first_line = stripped_answer.splitlines()[0]
    else:
        first_line = ""

    first_line = re.sub(r"^(topic( name)?|name)\s*:\s*", "", first_line.strip(), flags=re.I)
    return first_line.strip(" \"'*.`")[:60]


# ask the model for a short name for each topic
def name_topic_with_llm(topic: dict, model: str) -> str:
    # attempt to ignore intros, outros and ad reads
    if topic.get("recurring"):
        return f"{RECURRING_SEGMENT} ({', '.join(topic['top_words'][:2])})"

    passage_lines = []
    for example in topic["examples"][:PASSAGES_IN_PROMPT]:
        passage_lines.append(f"- {example['excerpt']}")
    passages = "\n".join(passage_lines)

    prompt = NAMING_PROMPT.format(words=", ".join(topic["top_words"]), passages=passages)
    request_body = {
        "model": model,
        "stream": False,
        "options": {"temperature": 0, "num_ctx": 4096},
        "messages": [{"role": "user", "content": prompt}],
    }

    response = requests.post(f"{OLLAMA_URL}/api/chat", json=request_body, timeout=(5, 180))
    response.raise_for_status()
    answer = response.json()["message"]["content"]
    return clean_model_answer(answer)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--model", default=DEFAULT_OLLAMA_MODEL)
    args = parser.parse_args()

    topics_path = args.out_dir / "topics.json"
    topics = json.loads(topics_path.read_text(encoding="utf-8"))
    try:
        for topic in topics:
            topic["llm_label"] = name_topic_with_llm(topic, args.model) or "Unclear association"
            print(f"T{topic['topic']:<3}{topic['llm_label']:<34}{', '.join(topic['top_words'][:5])}")
    except requests.ConnectionError:
        sys.exit(f"Can't reach Ollama at {OLLAMA_URL}. Start it with `ollama serve`.")
    except requests.HTTPError as error:
        sys.exit(f"Ollama error: {error.response.text}")

    topics_path.write_text(json.dumps(topics, indent=1))
    print(f"updated {args.out_dir}/topics.json")


if __name__ == "__main__":
    main()
