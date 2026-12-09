import html
import re
import sys
from pathlib import Path

import gradio as gr

# the retrieval folder is in the repo root, one folder up from here
sys.path.append(str(Path(__file__).parent.parent))
from retrieval.engine import PodcastSearchEngine, tokenize

from schema import comparable_speaker_name
from topics import load_stopwords
from viewer import pretty

DATA_FOLDER = Path(__file__).parent.parent / "data" / "chunks"

DEFAULT_RESULTS = 10
MAX_RESULTS = 30
ALL_EPISODES = ""
MODEL_CHOICES = [("BM25", "bm25"), ("Query likelihood", "ql_dir")]

# common words are not highlighted in the passages
STOPWORDS = set(load_stopwords())

CSS = """
.gradio-container {width: 100% !important; max-width: 1000px !important; margin-left: auto !important;
                   margin-right: auto !important; box-sizing: border-box}
.lead {font-size: 1.1rem; line-height: 1.55}
.result {padding: 12px 4px; border-bottom: 1px solid var(--border-color-primary)}
.result .meta {display: flex; flex-wrap: wrap; gap: 4px 14px; align-items: baseline; margin-bottom: 6px}
.result .rank {font-size: 1.2rem; color: var(--body-text-color-subdued); min-width: 28px}
.result .episode {font-weight: 600}
.result .when, .result .speaker, .result .score {color: var(--body-text-color-subdued); font-size: .92rem}
.result .score {margin-left: auto; font-variant-numeric: tabular-nums}
.result .text {line-height: 1.55}
.result mark {background: var(--color-accent-soft); color: inherit; border-radius: 3px; padding: 0 2px}
.note {color: var(--body-text-color-subdued); font-size: .88rem; margin: .6em 0 0}
"""

# one search engine for each chunk file, built the first time it is needed
engines = {}

# every chunk file we can find
def find_chunk_files() -> list[tuple[str, str]]:
    found = []
    for path in sorted(DATA_FOLDER.glob("*.jsonl")):
        if path.stem.endswith("_chapters"):
            continue

        found.append((path.stem, str(path)))
    return found


def get_engine(path: str) -> PodcastSearchEngine:
    if path not in engines:
        engines[path] = PodcastSearchEngine(path)
    return engines[path]


# fill the episode list for the chosen podcast
def fill_episode_list(path: str):
    if not path:
        return gr.Dropdown(choices=[("All episodes", ALL_EPISODES)], value=ALL_EPISODES)

    engine = get_engine(path)
    episode_ids = set()
    for chunk in engine.chunks:
        episode_ids.add(chunk["episode_id"])

    choices = [("All episodes", ALL_EPISODES)]
    for episode_id in sorted(episode_ids):
        choices.append((pretty(episode_id), episode_id))
    return gr.Dropdown(choices=choices, value=ALL_EPISODES)


def seconds_to_clock(seconds: float) -> str:
    minutes, seconds = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02}:{seconds:02}"


# mark the words from the question that show up in the passage
def highlight(text: str, query_words: set[str]) -> str:
    marked = ""
    for piece in re.split(r"([A-Za-z0-9]+)", text):
        if piece.lower() in query_words:
            marked += f"<mark>{html.escape(piece)}</mark>"
        else:
            marked += html.escape(piece)
    return marked


def results_html(results: list[dict], query: str, model: str) -> str:
    query_words = set()
    for word in tokenize(query):
        if word not in STOPWORDS:
            query_words.add(word)

    cards = []
    for chunk in results:
        speaker = comparable_speaker_name(chunk.get("speaker") or "")
        cards.append(
            f'<div class="result"><div class="meta"><span class="rank">{chunk["rank"]}</span>'
            f'<span class="episode">{html.escape(pretty(chunk["episode_id"]))}</span>'
            f'<span class="when">{chunk["episode_date"]} · {seconds_to_clock(chunk["start_time"])}</span>'
            f'<span class="speaker">{html.escape(speaker)}</span>'
            f'<span class="score">score {chunk["score"]:.2f}</span></div>'
            f'<div class="text">{highlight(chunk["text"], query_words)}</div></div>')

    note = ""
    if model == "ql_dir":
        note = ' <span class="note">(scores are log probabilities, closer to 0 is better)</span>'
    return f'<p class="lead">Top {len(results)} passages{note}</p>' + "".join(cards)


def run_search(path: str, query: str, model: str, result_count: int, episode_id: str):
    if not path:
        raise gr.Error("No chunk files found. Run data/chunker.py first.")

    query = (query or "").strip()
    if query == "":
        return '<p class="lead">Type a question above and press Search.</p>'

    engine = get_engine(path)
    results = engine.search(query, model=model, top_k=int(result_count), episode_id=episode_id or None)
    if len(results) == 0:
        return '<p class="lead">Nothing matched. Try different words.</p>'
    return results_html(results, query, model)


chunk_files = find_chunk_files()
first_chunk_file = None
for name, file_path in chunk_files:
    if name == "lex":
        first_chunk_file = file_path
if first_chunk_file is None and chunk_files:
    first_chunk_file = chunk_files[0][1]

with gr.Blocks(title="Search the transcripts") as demo:
    gr.HTML('<div style="text-align:right"><a href="/" target="_self"><- Back to the viewer</a></div>')
    gr.Markdown("# Search the transcripts")
    gr.Markdown("Type a question and see the passages that match it best.", elem_classes="lead")

    with gr.Row():
        query = gr.Textbox(label="Question", placeholder="how do false memories form?", scale=4, autofocus=True)
        search_button = gr.Button("Search", variant="primary", scale=1)
    with gr.Row():
        path = gr.Dropdown(choices=chunk_files, value=first_chunk_file, label="Podcast",
                           info="Chunk files from data/chunks.")
        episode = gr.Dropdown(choices=[("All episodes", ALL_EPISODES)], value=ALL_EPISODES, label="Episode",
                              info="Defaults to all episodes.")
        model = gr.Radio(MODEL_CHOICES, value="bm25", label="Ranking method",
                         info="How the passages are ranked.")
        result_count = gr.Slider(1, MAX_RESULTS, value=DEFAULT_RESULTS, step=1, label="Passages")
    results = gr.HTML()

    search_inputs = [path, query, model, result_count, episode]
    demo.load(fill_episode_list, [path], [episode])
    path.change(fill_episode_list, [path], [episode])
    search_button.click(run_search, search_inputs, [results])
    query.submit(run_search, search_inputs, [results])
