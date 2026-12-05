# interactive explorer for running the mining pipeline. Save writes the run to outputs/
import warnings
from pathlib import Path

import gradio as gr
import pandas as pd
import requests

from label_topics import DEFAULT_OLLAMA_MODEL, name_topic_with_llm
from run import (DEFAULT_MIN_SPEAKER_WORDS, DEFAULT_TOPICS, DEFAULT_WINDOW_WORDS, EXAMPLE_PASSAGES_PER_TOPIC,
                 RANDOM_SEED, best_speaker_comparison, build_settings, build_topic_summaries,
                 mine_topics_and_speakers, topic_display_name, write_run_files)
from schema import load_chunks_and_find_host, profile
from viewer import CHART_CSS, auto_period, chart_html

warnings.filterwarnings("ignore")

CWD = Path(__file__).parent

DATA_FOLDERS = [CWD.parent / "data" / "chunks"]
SAVE_FOLDER = CWD / "outputs" / "explorer"

DEFAULT_PASSAGES_SHOWN = 5

PAGE_STYLE = """
.gradio-container {max-width: none !important}
.summary p {margin: .2em 0}
#status {padding: .6em .9em; border-radius: 8px; background: var(--background-fill-secondary)}
.chart {max-width: 1100px}
""" + CHART_CSS

HELP_TEXT = """
**How to read the results**
- **share %** is how much of the corpus a topic accounts for.
- **spread** is the fraction of episodes it is spread over.
- **general** topics (≥ 0.5) appear in most episodes, **unique** topics (≤ 0.1) appear in only a few episodes and
  may be about one specific guest.
- A topic is only as good as its words and examples. Check the **Examples** tab before trusting a name or trend.
- **lift** compares how much a speaker talks about a topic compared to everyone else (2.0 = twice as much).
"""


# every chunk file we can find
def find_chunk_files() -> list[tuple[str, str]]:
    found = []
    for folder in DATA_FOLDERS:
        for path in sorted(folder.glob("*.jsonl")):
            if path.stem.endswith("_chapters"):
                continue

            found.append((path.stem, str(path)))
    return found


# warn about podcasts that may not parse great
def data_warnings(chunks: pd.DataFrame, stats: dict) -> list[str]:
    found = []
    if stats["episodes"] < 10:
        found.append(f"Only {stats['episodes']} episodes. Trends over time will have little meaning.")

    first_chunk_of_each_episode = chunks.drop_duplicates("episode_id")
    distinct_dates = first_chunk_of_each_episode["episode_date"].nunique()
    if distinct_dates < 6:
        found.append(f"The episodes only fall on {distinct_dates} different dates. Time based results may be useless.")

    unknown_words = chunks.loc[chunks["speaker"] == "UNKNOWN", "words"].sum()
    unknown_share = unknown_words / chunks["words"].sum()
    if unknown_share > 0.2:
        found.append(f"{unknown_share:.0%} of the words have no speaker label, so speaker results will be inconclusive.")

    if "speaker_words" not in chunks.columns:
        found.append("This file has no speaker_words field, so each chunk is credited to whoever spoke most in it. "
                     "Rebuild it with data/chunker.py for accurate speaker results.")

    if stats["unnamed_word_share"] > 0.1:
        found.append(f"{stats['unnamed_word_share']:.0%} of the words come from numbered labels such as SPEAKER 1, "
                     "which restart in every episode. They are grouped as 'Unnamed speakers' and can't be compared one by one.")

    if stats["host"] and stats["host_word_share"] > 0.7:
        found.append(f"{stats['host']} speaks {stats['host_word_share']:.0%} of the words, so speaker comparisons may be sparse.")
    return found


def corpus_summary(chunks: pd.DataFrame, host: str | None) -> str:
    stats = profile(chunks, host)
    lines = [f"**{stats['chunks']:,} chunks**, **{stats['episodes']} episodes** ({stats['start']} to {stats['end']}), "
             f"{stats['words']:,} words, {stats['speakers']} named speakers."]

    if host:
        episodes_with_host = chunks.loc[chunks["speaker"] == host, "episode_id"].nunique()
        lines.append(f"Host detected: **{host}** (in {episodes_with_host} of {stats['episodes']} episodes, "
                     f"{stats['host_word_share']:.0%} of the words). {stats['repeat_guest_share']:.0%} of the "
                     "other named speakers appear in more than one episode.")
    else:
        lines.append("No host detected: no speaker appears in at least half of the episodes.")

    for warning in data_warnings(chunks, stats):
        lines.append(f"Warning: {warning}")
    return "\n\n".join(lines)


def speaker_comparison_choices(host: str | None) -> list[tuple[str, str]]:
    choices = []
    if host:
        choices.append(("Host vs. guests", "speaker_role"))
    choices.append(("Each named speaker", "speaker"))
    return choices


def inspect_file(path: str):
    if not path:
        return "", gr.skip()
    try:
        chunks, host = load_chunks_and_find_host(path)
    except (OSError, ValueError) as error:
        return f"Could not read this file: {error}", gr.skip()

    stats = profile(chunks, host)
    best_column, reason = best_speaker_comparison(host, stats["repeat_guest_share"])
    choices = speaker_comparison_choices(host)
    return corpus_summary(chunks, host), gr.Radio(choices=choices, value=best_column, info=reason)


def rescan_folders():
    found = find_chunk_files()
    first_path = None
    if found:
        first_path = found[0][1]
    return gr.Dropdown(choices=found, value=first_path)


def topic_note(spread: float) -> str:
    if spread >= 0.5:
        return "general"
    if spread <= 0.1:
        return "unique"
    return ""


def name_without_number(display_name: str) -> str:
    if ": " in display_name:
        return display_name.split(": ", 1)[1]
    return display_name


# the topic table
def build_tables(state: dict):
    topics = state["topics"]
    names = {}
    for topic in topics:
        names[topic["topic"]] = topic_display_name(topic)

    rows = []
    for topic in topics:
        rows.append({
            "topic": topic["topic"],
            "name": name_without_number(names[topic["topic"]]),
            "share %": round(100 * topic["overall_share"], 1),
            "spread": round(topic["episode_spread"], 2),
            "note": topic_note(topic["episode_spread"]),
            "top words": ", ".join(topic["top_words"][:9]),
        })
    topic_table = pd.DataFrame(rows).sort_values("share %", ascending=False)

    speaker_links = state["speakers"].copy()
    speaker_links["topic"] = speaker_links["topic"].map(names)
    return topic_table, speaker_links, names


def run_for_chart(state: dict) -> dict:
    episode_rows = state["prevalence"].reset_index()
    column_names = []
    for column in episode_rows.columns:
        column_names.append(str(column))
    episode_rows.columns = column_names

    topic_columns = []
    for column in column_names:
        if column.isdigit():
            topic_columns.append(column)

    topics_by_number = {}
    for topic in state["topics"]:
        topics_by_number[topic["topic"]] = topic
    return {"topics": topics_by_number, "prev": episode_rows, "topic_cols": topic_columns}


# the over time chart
def trend_chart(state: dict, names: dict, shown_topics: list[str], period: str) -> str:
    topic_numbers_by_name = {}
    for topic_number, topic_name in names.items():
        topic_numbers_by_name[topic_name] = topic_number

    shown_numbers = []
    for topic_name in shown_topics:
        if topic_name in topic_numbers_by_name:
            shown_numbers.append(topic_numbers_by_name[topic_name])
    return chart_html(run_for_chart(state), shown_numbers, period, names)


# the speaker table
def speaker_view(state: dict, min_lift: float, speaker_links: pd.DataFrame | None = None):
    if not state:
        return gr.skip(), gr.skip()
    if speaker_links is None:
        speaker_links = build_tables(state)[1]

    speaker_column = state["speaker_col"]
    strong_links = speaker_links[speaker_links["lift"] >= min_lift].sort_values("lift", ascending=False)
    strong_links = strong_links[[speaker_column, "topic", "lift", "share", "words"]].copy()
    strong_links["share"] = strong_links["share"].round(3)
    strong_links["lift"] = strong_links["lift"].round(2)

    message = f"**{len(strong_links)} of {len(speaker_links)} speaker:topic pairs** have lift ≥ {min_lift:g}."
    if len(strong_links) == 0:
        message += " Nothing to show, lower the minimum lift."
    return strong_links, message


def run_warnings(n_topics: int, stats: dict, speaker_column: str) -> str:
    found = []
    if stats["episodes"] < 30 and n_topics > 15:
        found.append(f"Only {stats['episodes']} episodes for {n_topics} topics! Expect duplicate topics.")
    if speaker_column == "speaker" and stats["repeat_guest_share"] < 0.2:
        found.append("Most speakers appear in only one episode! Per-speaker results will be thin, try comparing host vs. guests instead.")

    text = ""
    for warning in found:
        text += f"\n\nWarning: {warning}"
    return text


def run_mining(path, n_topics, window_words, speaker_column, min_words, min_lift, progress=gr.Progress()):
    if not path:
        raise gr.Error("Choose a chunk file first.")

    progress(0.1, desc="Loading chunks")
    try:
        chunks, host = load_chunks_and_find_host(path)
    except (OSError, ValueError) as error:
        raise gr.Error(f"Could not load {path}: {error}")
    if speaker_column not in chunks.columns:
        raise gr.Error(f"This file has no '{speaker_column}' column.")

    n_topics = int(n_topics)
    min_words = int(min_words)
    progress(0.3, desc=f"Fitting {n_topics} topics")
    result = mine_topics_and_speakers(chunks, n_topics, speaker_column, int(window_words), RANDOM_SEED, min_words)

    settings = build_settings(path, n_topics, window_words, speaker_column, host, min_words)
    state = {"topics": build_topic_summaries(result), "prevalence": result["prevalence"],
             "speakers": result["speakers"], "speaker_col": speaker_column, "settings": settings}

    stats = profile(chunks, host)
    speaker_groups = result["speakers"][speaker_column].nunique()
    status = (f"**{stats['chunks']:,} chunks** from {stats['episodes']} episodes ({stats['start']} to {stats['end']}) "
              f"-> {len(result['windows'])} windows -> **{n_topics} topics**. "
              f"{speaker_groups} speaker groups have ≥ {min_words} words."
              + run_warnings(n_topics, stats, speaker_column))
    return (state, status) + refresh_views(state, min_lift=min_lift)


# rebuild from the saved state
def refresh_views(state: dict, min_lift: float = 1.3, period: str | None = None,
                  passage_count: int = DEFAULT_PASSAGES_SHOWN):
    topic_table, speaker_links, names = build_tables(state)
    top_first = topic_table["topic"].map(names).tolist()
    shown_topics = top_first[:5]
    pick = top_first[0]

    # a new run picks the grouping that gives the chart enough points
    if period is None:
        period = auto_period(run_for_chart(state))

    speaker_table, speaker_message = speaker_view(state, min_lift, speaker_links)

    topics_by_number = {}
    for topic in state["topics"]:
        topics_by_number[topic["topic"]] = topic

    # largest share first
    topic_choices = []
    for topic_number in topic_table["topic"]:
        topic_name = names[topic_number]
        share = topics_by_number[topic_number]["overall_share"]
        topic_choices.append((f"{topic_name} ({share:.1%})", topic_name))

    topic_numbers = sorted(names)
    editable_names = []
    top_words_text = []
    for topic_number in topic_numbers:
        editable_names.append(name_without_number(names[topic_number]))
        top_words_text.append(", ".join(topics_by_number[topic_number]["top_words"]))
    rename_table = pd.DataFrame({"topic": topic_numbers, "name": editable_names, "top words": top_words_text})

    return (topic_table, gr.CheckboxGroup(choices=topic_choices, value=shown_topics),
            trend_chart(state, names, shown_topics, period), speaker_table, speaker_message,
            gr.Dropdown(choices=topic_choices, value=pick), examples_text(state, pick, passage_count), rename_table,
            gr.Radio(value=period))


def update_trend(state, shown_topics, period):
    if not state:
        return gr.skip()
    names = build_tables(state)[2]
    return trend_chart(state, names, shown_topics, period)


def choose_topics_to_plot(state, which, period):
    if not state:
        return gr.skip(), gr.skip()
    topic_table, speaker_links, names = build_tables(state)
    top_first = topic_table["topic"].map(names).tolist()

    if which == "top five":
        shown_topics = top_first[:5]
    elif which == "all":
        shown_topics = top_first
    else:
        shown_topics = []
    return gr.CheckboxGroup(value=shown_topics), trend_chart(state, names, shown_topics, period)


def plot_top_five(state, period):
    return choose_topics_to_plot(state, "top five", period)


def plot_all_topics(state, period):
    return choose_topics_to_plot(state, "all", period)


def plot_no_topics(state, period):
    return choose_topics_to_plot(state, "none", period)


# strongest episodes / strongest passages for a topic
def examples_text(state: dict, topic_name: str, passage_count: int) -> str:
    if not state:
        return ""

    for topic in state["topics"]:
        if topic_display_name(topic) != topic_name:
            continue

        share_per_episode = state["prevalence"].set_index("episode_id")[topic["topic"]]
        strongest_episodes = share_per_episode.sort_values(ascending=False).head(5)
        episode_texts = []
        for episode_id, share in strongest_episodes.items():
            episode_texts.append(f"{episode_id} ({share:.0%})")

        lines = [f"### {topic_name}",
                 "", f"**Top words:** {', '.join(topic['top_words'])}",
                 "", f"**Share of corpus:** {topic['overall_share']:.1%} · **spread:** {topic['episode_spread']:.2f} "
                 f"{topic_note(topic['episode_spread'])}",
                 "", f"**Episodes where this topic is largest:** {'; '.join(episode_texts)}",
                 "", "**Strongest passages**", ""]
        for example in topic["examples"][:int(passage_count)]:
            lines.append(f"> **{example['episode_id']}** · {example['date']} · {example['start_time']:.0f}s · "
                         f"topic share {example['proportion']:.0%}\n>\n> {example['excerpt']}…\n")
        return "\n".join(lines)
    return ""


# take our topic words and ask the llm for a nicely worded name
def name_topics_with_llm(state: dict, model: str, period, min_lift, passage_count, progress=gr.Progress()):
    if not state:
        raise gr.Error("Run the mining first.")

    topics = state["topics"]
    try:
        for position, topic in enumerate(topics):
            progress((position + 1) / len(topics), desc=f"Naming topic {position + 1}/{len(topics)}")
            topic["llm_label"] = name_topic_with_llm(topic, model) or "Unclear association"
    except requests.ConnectionError:
        raise gr.Error("Can't reach Ollama. Start it with `ollama serve`.")
    except requests.HTTPError as error:
        raise gr.Error(f"Ollama error: {error.response.text}")
    return (state, gr.skip()) + refresh_views(state, period=period, min_lift=min_lift, passage_count=passage_count)


# write the run to outputs/explorer/<file>_K<topics>_window<words>/
def save_results(state: dict, renames: pd.DataFrame):
    if not state:
        raise gr.Error("Run the mining first.")

    current_names = {}
    for topic in state["topics"]:
        current_names[topic["topic"]] = name_without_number(topic_display_name(topic))

    for row in renames.itertuples(index=False):
        topic_number = int(row.topic)
        new_name = str(row.name).strip()
        if new_name == "" or topic_number not in current_names:
            continue
        if new_name != current_names[topic_number]:
            for topic in state["topics"]:
                if topic["topic"] == topic_number:
                    topic["llm_label"] = new_name

    settings = state["settings"]
    folder_name = f"{Path(settings['file']).stem}_K{settings['topics']}_window{settings['window_words']}"
    out_folder = SAVE_FOLDER / folder_name
    write_run_files(out_folder, state["topics"], state["prevalence"], state["speakers"], settings)

    saved_files = []
    for saved_path in out_folder.iterdir():
        saved_files.append(str(saved_path))
    saved_files.sort()
    return gr.File(value=saved_files, visible=True), (f"Saved to `{out_folder}`. "
                                                 '<a href="/" target="_self">Open it in the viewer -></a>')


chunk_files = find_chunk_files()
first_chunk_file = None
if chunk_files:
    first_chunk_file = chunk_files[0][1]

with gr.Blocks(title="Podcast topic explorer", fill_height=True) as demo:
    state = gr.State({})

    with gr.Sidebar(width=360):
        gr.HTML('<a href="/" target="_self"><- Back to the viewer</a>')
        gr.Markdown("## Podcast topic explorer")
        gr.Markdown("### 1. Data")
        path = gr.Dropdown(choices=chunk_files, value=first_chunk_file, label="Chunk file", allow_custom_value=True,
                           info="Chunk files from data/chunks.")
        rescan_button = gr.Button("Rescan folders", size="sm")
        summary = gr.Markdown(elem_classes="summary")

        gr.Markdown("### 2. Topic model")
        n_topics = gr.Slider(2, 60, value=DEFAULT_TOPICS, step=1, label="Number of topics",
                             info="More topics = finer themes but more noise.")
        window_words = gr.Slider(150, 2000, value=DEFAULT_WINDOW_WORDS, step=50, label="Passage length (words)",
                                 info="Shorter passages give noisier topics. Long passages may blur themes together.")

        gr.Markdown("### 3. Speakers")
        speaker_comparison = gr.Radio(choices=[], label="Compare speakers by",
                                      info="Chosen automatically when you pick a file")
        min_words = gr.Number(value=DEFAULT_MIN_SPEAKER_WORDS, precision=0, label="Ignore speakers with fewer words than",
                              info="Small speakers give noisy results. Hide them, but keep topics unchanged.")
        run_button = gr.Button("Run mining", variant="primary", size="lg")

        gr.Markdown("### Optional: name topics with an LLM")
        model = gr.Textbox(value=DEFAULT_OLLAMA_MODEL, label="Ollama model",
                           info="Needs Ollama running and for a mining run to have been completed.")
        name_button = gr.Button("Name topics with LLM")

    status = gr.Markdown("Pick a file, check the summary, and press **Run mining**.", elem_id="status")
    with gr.Tabs():
        with gr.Tab("Topics"):
            topic_table = gr.Dataframe(headers=["topic", "name", "share %", "spread", "note", "top words"],
                                       column_widths=["8%", "20%", "9%", "9%", "10%", "44%"], max_height=900,
                                       interactive=False, wrap=True, show_search="filter")
            with gr.Accordion("How to read the results", open=False):
                gr.Markdown(HELP_TEXT)
        with gr.Tab("Over time"):
            gr.Markdown("How much of the conversation is about each topic over time. ")
            period = gr.Radio(["Month", "Quarter", "Year"], value="Quarter", label="Group by")
            trend = gr.HTML()
            with gr.Row():
                top_button = gr.Button("Top 5", size="sm")
                all_button = gr.Button("All", size="sm")
                none_button = gr.Button("None", size="sm")
            shown = gr.CheckboxGroup(choices=[], label="Topics to plot")
        with gr.Tab("Speakers"):
            gr.Markdown("For each speaker group and topic, **share** is how much of that speaker's dialog is about the "
                        "topic. **lift** is that share divided by everyone's share. For example, Lift = 1.0 means the same as "
                        "everyone, 2.0 means twice as much, 0.5 means half as much.")
            min_lift = gr.Slider(0.0, 4.0, value=1.15, step=0.05, label="Only show pairs with a lift of at least",
                                 info="Only filters this table. Saved files always keep every pair.")
            speaker_message = gr.Markdown()
            speaker_table = gr.Dataframe(headers=["speaker", "topic", "lift", "share", "words"],
                                         column_widths=["22%", "36%", "10%", "10%", "10%"],
                                         interactive=False, wrap=True, show_search="filter")
        with gr.Tab("Examples"):
            topic_pick = gr.Dropdown(choices=[], label="Topic",
                                    info="The percentage is the topic's share of the corpus.")
            passage_count = gr.Slider(1, EXAMPLE_PASSAGES_PER_TOPIC, value=DEFAULT_PASSAGES_SHOWN, step=1,
                                      label="How many passages to show",
                                      info="Each one comes from a different episode, strongest first.")
            examples = gr.Markdown()
        with gr.Tab("Save"):
            gr.Markdown("Double-click a cell in the `name` column to rename a topic before saving. "
                "You can automatically rename topics by clicking the `Name topics with LLM` button in the bottom left panel")
            rename_table = gr.Dataframe(headers=["topic", "name", "top words"], datatype=["number", "str", "str"],
                                        interactive=True, col_count=(3, "fixed"), static_columns=[0, 2], wrap=True,
                                        column_widths=["12%", "26%", "62%"])
            save_button = gr.Button("Save results", variant="primary")
            gr.Markdown("Saving writes the run to `mining/outputs/explorer/<file>_K<topics>_window<words>/` ")
            save_message = gr.Markdown()
            save_files = gr.File(file_count="multiple", visible=False, label="Saved files")

    views = [topic_table, shown, trend, speaker_table, speaker_message, topic_pick, examples, rename_table, period]

    demo.load(inspect_file, [path], [summary, speaker_comparison])
    path.change(inspect_file, [path], [summary, speaker_comparison])
    rescan_button.click(rescan_folders, None, [path])
    run_button.click(run_mining, [path, n_topics, window_words, speaker_comparison, min_words, min_lift],
                     [state, status] + views, show_progress_on=[status])
    name_button.click(name_topics_with_llm, [state, model, period, min_lift, passage_count], [state, status] + views,
                      show_progress_on=[status])

    shown.input(update_trend, [state, shown, period], [trend], trigger_mode="always_last")
    period.input(update_trend, [state, shown, period], [trend], trigger_mode="always_last")
    top_button.click(plot_top_five, [state, period], [shown, trend], trigger_mode="always_last")
    all_button.click(plot_all_topics, [state, period], [shown, trend], trigger_mode="always_last")
    none_button.click(plot_no_topics, [state, period], [shown, trend], trigger_mode="always_last")
    min_lift.change(speaker_view, [state, min_lift], [speaker_table, speaker_message])
    topic_pick.input(examples_text, [state, topic_pick, passage_count], [examples])
    passage_count.input(examples_text, [state, topic_pick, passage_count], [examples])
    save_button.click(save_results, [state, rename_table], [save_files, save_message])
