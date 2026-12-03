import html
import json
import math
from pathlib import Path

import gradio as gr
import pandas as pd

CWD = Path(__file__).parent
OUT = CWD / "outputs"
MIN_EPISODES = 3
DEFAULT_QUOTES = 3

CHART_CSS = """
.chart svg {width: 100%; height: auto; display: block}
.chart .grid {stroke: var(--border-color-primary); stroke-width: 1}
.chart .axis {fill: var(--body-text-color-subdued); font-size: 12px}
.chart .ln {transition: opacity .15s}
.chart .legend {display: flex; flex-wrap: wrap; gap: 6px 16px; margin-top: 10px}
.chart .lg {display: inline-flex; align-items: center; gap: 6px; font-size: .92rem}
.chart .lg i {width: 14px; height: 4px; border-radius: 2px; display: inline-block}
.chart .note {color: var(--body-text-color-subdued); font-size: .88rem; margin: .6em 0 0}
"""
for series_number in range(60):
    CHART_CSS += f".chart:has(.k{series_number}:hover) .ln:not(.k{series_number}) {{opacity: .15}}\n"

CSS = """
.gradio-container {width: 100% !important; max-width: 1000px !important; margin-left: auto !important;
                   margin-right: auto !important; box-sizing: border-box}
.lead {font-size: 1.1rem; line-height: 1.55}
.topic-row {display: flex; gap: 14px; padding: 12px 4px; border-bottom: 1px solid var(--border-color-primary)}
.topic-row .rank {font-size: 1.2rem; color: var(--body-text-color-subdued); width: 28px; text-align: right}
.topic-row .body {flex: 1; min-width: 0}
.topic-row .top {display: flex; justify-content: space-between; gap: 12px; align-items: baseline}
.topic-row .title {font-size: 1.15rem; font-weight: 600}
.topic-row .pct {font-size: 1.15rem; font-variant-numeric: tabular-nums}
.topic-row .bar {height: 8px; border-radius: 4px; background: var(--background-fill-secondary); margin: 6px 0}
.topic-row .bar div {height: 100%; border-radius: 4px; background: var(--color-accent)}
.topic-row .words {color: var(--body-text-color-subdued); font-size: .92rem}
.topic-row .tag {font-size: .78rem; padding: 1px 8px; border-radius: 10px; margin-left: 8px;
                 background: var(--background-fill-secondary); color: var(--body-text-color-subdued)}
/* Every tab gets the same fixed height and scrolls inside, so the page never grows or shrinks as you switch
   tabs. Pixels, not vh: vh breaks when the page sits in a window that resizes itself to fit its content. */
.tabitem {height: 720px !important; min-height: 0 !important; overflow-y: auto !important}
.subjects {max-height: 380px; overflow-y: auto}
""" + CHART_CSS


# ---------- load data ----------

def runs() -> list[tuple[str, str]]:
    found = []
    for topics in sorted(OUT.rglob("topics.json")):
        folder = topics.parent
        if (folder / "prevalence.csv").exists():
            found.append((str(folder.relative_to(OUT)), str(folder)))

    found.sort()
    lex_runs = []
    other_runs = []
    for run_name, run_path in found:
        if run_name == "lex":
            lex_runs.append((run_name, run_path))
        else:
            other_runs.append((run_name, run_path))
    return lex_runs + other_runs


NO_RUNS_MESSAGE = ('<p class="lead">No saved podcasts. <a href="/explorer/" target="_self">Set one up in the explorer</a></p>')


# look for saved runs again whenever the page opens, so runs saved from the explorer show up without a restart
def refresh_run_list(current_run):
    found = runs()
    if len(found) == 0:
        return gr.Dropdown(choices=[], value=None), NO_RUNS_MESSAGE

    run_paths = []
    for run_name, run_path in found:
        run_paths.append(run_path)
    chosen_run = found[0][1]
    if current_run in run_paths:
        chosen_run = current_run
    return gr.Dropdown(choices=found, value=chosen_run), ""


# fill every tab for the chosen run, or leave the page alone when there are no saved runs yet
def show_run_if_any(path):
    if not path:
        number_of_outputs = 12
        unchanged = []
        for position in range(number_of_outputs):
            unchanged.append(gr.skip())
        return tuple(unchanged)
    return show_run(path)


def load(folder: str) -> dict:
    folder_path = Path(folder)
    topics = json.loads((folder_path / "topics.json").read_text(encoding="utf-8"))
    episode_shares = pd.read_csv(folder_path / "prevalence.csv", parse_dates=["episode_date"])

    topic_columns = []
    for column in episode_shares.columns:
        if column.isdigit():
            topic_columns.append(column)

    topics_by_number = {}
    for topic in topics:
        topics_by_number[topic["topic"]] = topic
    return {"topics": topics_by_number, "prev": episode_shares, "topic_cols": topic_columns}


def title(topic: dict) -> str:
    llm_label = topic.get("llm_label")
    if llm_label:
        return llm_label

    capitalized_words = []
    for word in topic["top_words"][:3]:
        capitalized_words.append(word.capitalize())
    return " · ".join(capitalized_words)


def pretty(episode_id: str) -> str:
    words = episode_id.replace("_", "-").split("-")
    pretty_words = []
    for word in words:
        has_digit = False
        for character in word:
            if character.isdigit():
                has_digit = True
        if has_digit:
            pretty_words.append(word)
        else:
            pretty_words.append(word.capitalize())
    return " ".join(pretty_words)


def pct(percent: float) -> str:
    if percent < 10:
        return f"{percent:.1f}%"
    return f"{percent:.0f}%"


def overall_share_of(topic: dict) -> float:
    return topic["overall_share"]


def ranked(run: dict) -> list[dict]:
    return sorted(run["topics"].values(), key=overall_share_of, reverse=True)


# ---------- the render sections ----------

def summary_md(run: dict) -> str:
    episode_shares = run["prev"]
    return (f"**{len(episode_shares)} episodes** · {episode_shares['episode_date'].min():%b %Y} to "
            f"{episode_shares['episode_date'].max():%b %Y} · "
            f"**{len(run['topics'])} subjects** found automatically")


def kind_tag(spread: float) -> str:
    if spread >= 0.5:
        return "comes up in most episodes"
    if spread <= 0.1:
        return "concentrated in a few episodes"
    return ""


def overview_html(run: dict) -> str:
    topics = ranked(run)
    largest_share = topics[0]["overall_share"]
    rows = []
    rank = 0
    for topic in topics:
        rank += 1
        tag = kind_tag(topic.get("episode_spread", 0.3))
        tag_html = ""
        if tag:
            tag_html = f'<span class="tag">{tag}</span>'
        bar_width = 100 * topic["overall_share"] / largest_share

        row = (f'<div class="topic-row"><div class="rank">{rank}</div><div class="body">'
               f'<div class="top"><span><span class="title">{html.escape(title(topic))}</span>')
        row += tag_html
        row += (f'</span><span class="pct">{pct(100 * topic["overall_share"])}</span></div>'
                f'<div class="bar"><div style="width:{bar_width:.1f}%"></div></div>'
                f'<div class="words">{html.escape(", ".join(topic["top_words"][:8]))}</div></div></div>')
        rows.append(row)
    return "".join(rows)


PERIOD_FREQUENCIES = {"Month": "M", "Quarter": "Q", "Year": "Y"}


def period_means(run: dict, topic_ids: list[int], period: str) -> tuple[pd.DataFrame, pd.Series]:
    episode_shares = run["prev"]
    period_starts = episode_shares["episode_date"].dt.to_period(PERIOD_FREQUENCIES[period]).dt.start_time
    grouped = episode_shares.groupby(period_starts)
    episode_counts = grouped.size()

    topic_columns = []
    for topic_id in topic_ids:
        topic_columns.append(str(topic_id))
    means = grouped[topic_columns].mean() * 100

    enough_episodes = episode_counts >= MIN_EPISODES
    return means[enough_episodes], episode_counts[enough_episodes]


PALETTE = ["#4e79a7", "#f28e2b", "#e15759", "#76b7b2", "#59a14f", "#b07aa1", "#edc948", "#9c755f",
           "#ff9da7", "#8cd17d"]
DASHES = ["", "7 4", "2 4"]
PERIODS = {"Month": "months", "Quarter": "quarters", "Year": "years"}

CHART_WIDTH = 900
CHART_HEIGHT = 340
MARGIN_LEFT = 54
MARGIN_RIGHT = 16
MARGIN_TOP = 14
MARGIN_BOTTOM = 34


def period_label(timestamp: pd.Timestamp, period: str) -> str:
    if period == "Month":
        return f"{timestamp:%b %Y}"
    if period == "Quarter":
        quarter = (timestamp.month - 1) // 3 + 1
        return f"Q{quarter} {timestamp.year}"
    return f"{timestamp.year}"


def clean_axis(largest_value: float) -> tuple[float, float]:
    axis_max = max(largest_value * 1.08, 1.0)
    step = 100
    for candidate_step in (1, 2, 5, 10, 20, 25, 50, 100):
        if axis_max / candidate_step <= 5:
            step = candidate_step
            break
    return math.ceil(axis_max / step) * step, step


def x_position(time_value: float, first_time: float, last_time: float) -> float:
    plot_width = CHART_WIDTH - MARGIN_LEFT - MARGIN_RIGHT
    return MARGIN_LEFT + (time_value - first_time) / (last_time - first_time) * plot_width


def y_position(value: float, axis_top: float) -> float:
    plot_height = CHART_HEIGHT - MARGIN_TOP - MARGIN_BOTTOM
    return MARGIN_TOP + (1 - value / axis_top) * plot_height


def auto_period(run: dict) -> str:
    probe = [int(run["topic_cols"][0])]
    episode_counts_by_period = {}
    for period in PERIODS:
        episode_counts_by_period[period] = period_means(run, probe, period)[1]

    for period, episode_counts in episode_counts_by_period.items():
        if len(episode_counts) >= 6 and episode_counts.median() >= 6:
            return period

    best_period = None
    most_points = -1
    for period, episode_counts in episode_counts_by_period.items():
        if len(episode_counts) > most_points:
            best_period = period
            most_points = len(episode_counts)
    return best_period


def chart_html(run: dict, topic_ids: list[int], period: str, names_by_topic: dict | None = None) -> str:
    if not topic_ids:
        return "<p class='lead'>Pick at least one subject above to see its line.</p>"
    means, episode_counts = period_means(run, topic_ids, period)
    point_count = len(means)
    if point_count < 2:
        return ("<p class='lead'>Too few " + PERIODS[period] + " with at least "
                f"{MIN_EPISODES} episodes to draw a line. Try a longer grouping.</p>")

    names = []
    for column in means.columns:
        if names_by_topic:
            names.append(names_by_topic[int(column)])
        else:
            names.append(title(run["topics"][int(column)]))

    time_values = means.index.astype("int64").to_numpy().astype(float)
    first_time = time_values[0]
    last_time = time_values[-1]
    axis_top, axis_step = clean_axis(float(means.to_numpy().max()))

    svg = [f'<svg viewBox="0 0 {CHART_WIDTH} {CHART_HEIGHT}" role="img" aria-label="Share of conversation over time">']
    for gridline in range(int(round(axis_top / axis_step)) + 1):
        value = gridline * axis_step
        y = y_position(value, axis_top)
        svg.append(f'<line class="grid" x1="{MARGIN_LEFT}" x2="{CHART_WIDTH - MARGIN_RIGHT}" y1="{y:.1f}" y2="{y:.1f}"/>'
                   f'<text class="axis" x="{MARGIN_LEFT - 8}" y="{y + 4:.1f}" text-anchor="end">{value:g}%</text>')

    tick_count = min(6, point_count - 1)
    labeled_points = set()
    for tick in range(tick_count + 1):
        labeled_points.add(round(tick * (point_count - 1) / tick_count))
    for point in sorted(labeled_points):
        if point == point_count - 1:
            anchor = "end"
        elif point == 0 and point_count > 2:
            anchor = "start"
        else:
            anchor = "middle"
        x = x_position(time_values[point], first_time, last_time)
        svg.append(f'<text class="axis" x="{x:.1f}" y="{CHART_HEIGHT - 10}" text-anchor="{anchor}">'
                   f'{period_label(means.index[point], period)}</text>')

    for series_number, column in enumerate(means.columns):
        color = PALETTE[series_number % len(PALETTE)]
        dash = DASHES[(series_number // len(PALETTE)) % len(DASHES)]
        point_pairs = []
        dots = ""
        for point in range(point_count):
            x = x_position(time_values[point], first_time, last_time)
            share = means[column].iloc[point]
            y = y_position(share, axis_top)
            point_pairs.append(f"{x:.1f},{y:.1f}")
            dots += (f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.5" fill="{color}">'
                     f'<title>{html.escape(names[series_number])}: {pct(share)} of conversation in '
                     f'{period_label(means.index[point], period)} '
                     f'(average of {int(episode_counts.iloc[point])} episodes)</title></circle>')

        points = " ".join(point_pairs)

        svg.append(f'<g class="ln k{series_number}"><polyline points="{points}" fill="none" stroke="{color}" '
                   f'stroke-width="2.2" stroke-dasharray="{dash}" stroke-linejoin="round"/>{dots}</g>')

    svg.append("</svg>")

    legend = ""
    if len(names) > 1:
        legend_items = ""
        for series_number, name in enumerate(names):
            legend_items += (f'<span class="lg k{series_number}"><i style="background:'
                             f'{PALETTE[series_number % len(PALETTE)]}"></i>{html.escape(name)}</span>')
        legend = '<div class="legend">' + legend_items + "</div>"

    note = (f"Each point is the average of episodes released in that "
            f"{period.lower()}. The height is the share of all conversation about the subject.")

    return f'<div class="chart">{"".join(svg)}{legend}<p class="note">{note}</p></div>'


def topic_md(run: dict, topic_id: int) -> str:
    topic = run["topics"][topic_id]
    topic_column = str(topic_id)
    strongest_episodes = run["prev"].nlargest(8, topic_column)
    tag = kind_tag(topic.get("episode_spread", 0.3))
    tag_text = ""
    if tag:
        tag_text = f" · {tag}"

    lines = [f"## {title(topic)}",
             f"**{pct(100 * topic['overall_share'])} of the conversation, across every episode combined**" + tag_text,
             f"\nTypical words: {', '.join(topic['top_words'][:10])}", "",
             "**Episodes that talk about it most**", "", "| Episode | Date | Share of that episode |", "|---|---|---|"]

    for episode in strongest_episodes.rename(columns={topic_column: "share"}).itertuples():
        lines.append(f"| {pretty(episode.episode_id)} | {episode.episode_date:%b %d, %Y} | "
                     f"{pct(100 * episode.share)} |")

    return "\n".join(lines)


def quotes_md(run: dict, topic_id: int, quote_count: int) -> str:
    examples = run["topics"][topic_id].get("examples", [])[:max(int(quote_count), 1)]
    if not examples:
        return "_No passages were saved for this subject._"

    quote_blocks = []
    for example in examples:
        quote_blocks.append(f"> “{example['excerpt']}…”\n>\n> — {pretty(example['episode_id'])}, {example['date']}\n")
    return "\n".join(quote_blocks)


def quote_slider(run: dict, topic_id: int, current: int) -> gr.Slider:
    available = len(run["topics"][topic_id].get("examples", []))
    requested = max(int(current or DEFAULT_QUOTES), 1)
    shown = min(requested, max(available, 1))
    return gr.Slider(minimum=1, maximum=max(available, 2), value=shown, step=1, visible=available > 1)


def resolve_topic(run: dict, choice) -> int | None:
    if choice in run["topics"]:
        return choice
    try:
        if int(choice) in run["topics"]:
            return int(choice)
    except (TypeError, ValueError):
        pass
    return None


def topic_view(path: str, topic_choice, quote_count: int = DEFAULT_QUOTES):
    run = load(path)
    topic_id = resolve_topic(run, topic_choice)
    if topic_id is None:
        return "_Pick a subject from the list above._", "", "", gr.skip()
    return (topic_md(run, topic_id), chart_html(run, [topic_id], auto_period(run)),
            quotes_md(run, topic_id, quote_count), quote_slider(run, topic_id, quote_count))


def show_quotes(path: str, topic_choice, quote_count: int):
    run = load(path)
    topic_id = resolve_topic(run, topic_choice)
    if topic_id is None:
        return ""
    return quotes_md(run, topic_id, quote_count)


def episode_html(path: str, episode_id: str) -> str:
    if not episode_id:
        return "<p class='lead'>Pick an episode to see what it talks about!</p>"
    run = load(path)
    episode_shares = run["prev"]
    episode = episode_shares[episode_shares["episode_id"] == episode_id].iloc[0]

    shares_with_topics = []
    for column in run["topic_cols"]:
        shares_with_topics.append((float(episode[column]), int(column)))
    shares_with_topics.sort(reverse=True)
    top_five = shares_with_topics[:5]
    largest_share = top_five[0][0]

    rows = []
    for share, topic_id in top_five:
        topic = run["topics"][topic_id]
        rows.append(f'<div class="topic-row"><div class="body"><div class="top"><span class="title">'
                    f'{html.escape(title(topic))}</span><span class="pct">{pct(100 * share)}</span></div>'
                    f'<div class="bar"><div style="width:{100 * share / largest_share:.1f}%"></div></div>'
                    f'<div class="words">{html.escape(", ".join(topic["top_words"][:8]))}</div></div></div>')
    return f"<h3>{html.escape(pretty(episode_id))} · {episode['episode_date']:%b %d, %Y}</h3>" + "".join(rows)


# ---------- page wiring ----------

def show_run(path: str):
    run = load(path)
    topics = ranked(run)

    subject_choices = []
    for topic in topics:
        subject_choices.append((f"{title(topic)} ({pct(100 * topic['overall_share'])})", topic["topic"]))

    episode_choices = []
    for episode in run["prev"].sort_values("episode_id").itertuples():
        episode_choices.append((f"{pretty(episode.episode_id)} ({episode.episode_date:%Y-%m-%d})", episode.episode_id))

    first = topics[0]["topic"]
    top_three = []
    for topic in topics[:3]:
        top_three.append(topic["topic"])
    period = auto_period(run)
    topic_text, topic_chart, quote_text, quote_control = topic_view(path, first)
    return (summary_md(run), overview_html(run),
            gr.Dropdown(choices=subject_choices, value=first), topic_text, topic_chart, quote_text, quote_control,
            gr.CheckboxGroup(choices=subject_choices, value=top_three), chart_html(run, top_three, period),
            gr.Dropdown(choices=episode_choices, value=None), episode_html(path, ""),
            gr.Radio(value=period))


def over_time(path: str, topic_ids: list[int], period: str):
    run = load(path)
    chosen_ids = []
    if topic_ids:
        for topic_id in topic_ids:
            chosen_ids.append(int(topic_id))
    return chart_html(run, chosen_ids, period)


def pick_subjects(path: str, which: str, period: str):
    run = load(path)
    ordered = []
    for topic in ranked(run):
        ordered.append(topic["topic"])

    if which == "all":
        topic_ids = ordered
    elif which == "none":
        topic_ids = []
    else:
        topic_ids = ordered[:3]
    return gr.CheckboxGroup(value=topic_ids), over_time(path, topic_ids, period)


def select_all_subjects(path: str, period: str):
    return pick_subjects(path, "all", period)


def clear_subjects(path: str, period: str):
    return pick_subjects(path, "none", period)


def select_top_three_subjects(path: str, period: str):
    return pick_subjects(path, "top3", period)


available = runs()
first_run_path = None
if available:
    first_run_path = available[0][1]

with gr.Blocks(title="Find out what your favorite podcasts talk about!") as demo:
    gr.HTML('<div style="text-align:right"><a href="/search/" target="_self">Search the transcripts</a> &nbsp;|&nbsp; '
            '<a href="/explorer/" target="_self">+ Add or update a podcast</a></div>')
    gr.Markdown("# Find out what your favorite podcast talks about!")
    no_runs_notice = gr.HTML()
    run_pick = gr.Dropdown(choices=available, value=first_run_path, label="Podcast")
    summary = gr.Markdown(elem_classes="lead")

    with gr.Tabs():
        with gr.Tab("Overview", render_children=True):
            gr.Markdown("The subjects and their share of conversation time throughout the set of podcast episodes.", elem_classes="lead")
            overview = gr.HTML()
        with gr.Tab("Subjects Over time", render_children=True):
            with gr.Row():
                with gr.Column(scale=3):
                    gr.Markdown("**Subjects to compare**")
                    with gr.Row():
                        all_btn = gr.Button("Select all", size="sm")
                        none_btn = gr.Button("Clear", size="sm")
                        top_btn = gr.Button("Top 3", size="sm")
                with gr.Column(scale=2):
                    period = gr.Radio(["Month", "Quarter", "Year"], value="Quarter", label="Group by",
                                      info="Each point on the chart is the average of all episodes released in this selected timeframe.")
            plot = gr.HTML()
            shown = gr.CheckboxGroup(label="Subjects", elem_classes="subjects")
        with gr.Tab("Subject Analysis", render_children=True):
            topic_pick = gr.Dropdown(label="Subject",
                                    info="The percentage is how much of the conversation is about the subject, across every episode combined.")
            topic_text = gr.Markdown()
            topic_chart = gr.HTML()
            gr.Markdown("### From the transcript")
            quote_count = gr.Slider(1, 3, value=DEFAULT_QUOTES, step=1, label="How many passages to show")
            quote_text = gr.Markdown()
        with gr.Tab("Episode Analysis", render_children=True):
            episode_pick = gr.Dropdown(label="Episode (type to search)")
            episode_view = gr.HTML()


    outputs = [summary, overview, topic_pick, topic_text, topic_chart, quote_text, quote_count, shown, plot,
               episode_pick, episode_view, period]
    demo.load(refresh_run_list, [run_pick], [run_pick, no_runs_notice]).then(show_run_if_any, [run_pick], outputs)
    run_pick.input(show_run_if_any, [run_pick], outputs)
    topic_pick.input(topic_view, [run_pick, topic_pick, quote_count], [topic_text, topic_chart, quote_text, quote_count])
    quote_count.input(show_quotes, [run_pick, topic_pick, quote_count], [quote_text])
    shown.input(over_time, [run_pick, shown, period], [plot])
    period.input(over_time, [run_pick, shown, period], [plot])
    all_btn.click(select_all_subjects, [run_pick, period], [shown, plot])
    none_btn.click(clear_subjects, [run_pick, period], [shown, plot])
    top_btn.click(select_top_three_subjects, [run_pick, period], [shown, plot])
    episode_pick.input(episode_html, [run_pick, episode_pick], [episode_view])
