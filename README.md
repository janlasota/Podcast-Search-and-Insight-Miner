# Podcast-Search-and-Insight-Miner

## Setup

```bash
python -m venv .venv
# Windows:      .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
```

## Data

Four shows - (show | source | episodes | dates | notes):

* [Lex Fridman Podcast](https://lexfridman.com/podcast/) | scraped from lexfridman.com | 124 | 2023-06 to 2026-09 | has real speaker names and host written chapters (ground truth for the chapter eval)

* Real Coffee with Scott Adams | [SPoRC](https://huggingface.co/datasets/blitt/SPoRC) | 54 | 2020-05 to 2020-06 | mostly solo and no chapters. The host is labeled `Scott Adams` and other speakers are `SPEAKER_NN`. SPoRC mostly has `SPEAKER_NN` labels so we use `--host` below to name the top speaker

* Business Addicts | [SPoRC](https://huggingface.co/datasets/blitt/SPoRC) | 55 | 2020-06 | interview show with guests and no chapters. The host is labeled `Lauren Bartley`. The co-host shows up under two spellings (`Fiona Renning` and `Fiona Reading`) and the guests are `SPEAKER_NN`

* The Sports Bash with Mike Gill & Hunter Brody | [SPoRC](https://huggingface.co/datasets/blitt/SPoRC) | 108 | 2020-05 to 2020-06 | sports radio panel with no chapters. The host is labeled `Mike Gill` and most other speakers are `SPEAKER_NN`

```bash
# These commands write to the data/raw/ and data/chunks/ folders
python data/scrape_lex.py
python data/pull_sporc.py 6650e083b36c coffee --host "Scott Adams" # needs the Hugging Face setup below
python data/pull_sporc.py 6add7f7373e2 business --host "Lauren Bartley"
python data/pull_sporc.py 5162e933efdb sports --host "Mike Gill"
python data/chunker.py
```

`pull_sporc.py` needs a Hugging Face login to be able to access the SPoRC metadata. To get set up you'll need to:

1) Accept the terms on the dataset [page](https://huggingface.co/datasets/blitt/SPoRC)
2) Run `hf auth login` after generating an access token via Settings > Access Tokens (`READ` permission)
3) Then `hf download blitt/SPoRC --repo-type dataset --include "metadata/*.parquet" --local-dir SPoRC` to get the files

Note: Other podcasts/shows work too! You just need to pass its `podcast_id` from `SPoRC/metadata/podcast_catalog.parquet`

If you want to skip this and start without running anything, you can use the sample data (`data/sample_chunks.jsonl`), which is 20 chunks from the first two shows listed above (2 Fridman episodes and 2 Adams episodes) with 5 consecutive chunks from each.

Generated data (`data/raw/`, `data/chunks/`, and `SPoRC/`) is gitignored.

## Chunks

`data/chunks/<show>.jsonl` - one chunk per line - (field | description):

* `show` | The name of the show
* `episode_id` | Unique id of the episode
* `episode_date` | The date of the episode -> `YYYY-MM-DD`
* `chunk_id` | Unique id of the chunk: `{episode_id}_{index}`, where index counts up from `00000` in transcript order
* `start_time`, `end_time` | Approximate seconds into the episode
* `speaker` | The person who spoke the most words in the chunk
* `speakers` | Everyone in the chunk in order of first appearance
* `speaker_words` | How many of the chunk's words each speaker said
* `text` | ~120-160 words

## Chapters

`data/chunks/lex_chapters.jsonl` - Lex's host written chapters (ground truth for the chapter eval), about 19 per episode:

* `episode_id` | Same id as in the chunks
* `start_time` | Seconds into the episode where the chapter starts
* `title` | The chapter title

Use the two scripts below to generate episode chapters and run chapter evaluations from the command line.

**Note:** Start the local model server with `ollama serve` before attempting to generate chapters or run an evaluation.

### Generate Chapters

Run `src/chapters.py` with the target podcast identifier and episode ID:

```bash
python src/chapters.py <podcast> <episode_id>
```

Example:

```bash
python src/chapters.py lex donald-trump
```

* **`<podcast>`**: The name of the podcast that matches the .jsonl file in `data/chunks`.
* **`<episode_id>`**: The target episode_id to process into chapters.

### Generate a Chapter Evaluation

To generate a chapter evaluation, run `src/chapters_eval.py` with the episode ID:

> **Note:** Chapter evaluation can only be performed on an episode within the `lex` podcast because that is the only podcast with ground truth available.

```bash
python src/chapters_eval.py <episode_id>
```

Example:

```bash
python src/chapters_eval.py ben-shapiro
```

* **`<episode_id>`**: The target episode_id to process into chapters and perform an evaluation on.

## Retrieval

`retrieval/` finds the chunks that best match a question. `engine.py` ranks them with either BM25 (`bm25`) or query likelihood with Dirichlet smoothing (`ql_dir`).

```python
from retrieval.engine import PodcastSearchEngine

engine = PodcastSearchEngine("data/chunks/lex.jsonl")
results = engine.search("how do false memories form?", model="bm25", top_k=10)
# add episode_id="adam-frank" to only search that episode
```

Each result is a chunk (fields above) plus `score` and `rank`. Words are lowercased and split on letters and numbers, with no stopword removal or stemming. `bm25` only returns chunks that have at least one of the query words. `ql_dir` scores are log probabilities, so they are negative and closer to 0 is better.

### Evaluating

`retrieval/labeled_queries.json` has hand labeled queries. Each one lists chunk ids with a score from 0 to 3 (3 = fully answers it, 2 = partly answers it, 1 = mentions the topic but doesn't answer, 0 = off topic). Chunks that are not listed count as 0.

Run these from the root repo folder:

```bash
python -m retrieval.evaluate         # mean nDCG@10 of both models over the labeled queries (needs data/chunks/lex.jsonl)
python -m retrieval.label_queries    # label more queries, see retrieval/label_queries.md
python -m retrieval.evaluate_sample  # quick check on data/sample_chunks.jsonl with 3 built-in queries
```

## Mining

`mining/` finds topics, tracks them over time and compares what the host and guests talk about. See `mining/README.md`.

```bash
cd mining
python app.py # http://127.0.0.1:9090
```

The same app has a search page at `http://127.0.0.1:9090/search/` that uses the retrieval engine above.
