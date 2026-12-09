# Podcast topic mining

Finds the topics a podcast talks about, how much each topic is discussed over time, and which speakers
talk about which topics. The input is a JSONL file of transcript chunks. The topics come from NMF (non-negative matrix factorization) over TF-IDF weights.
An LLM is only used right now for the optional topic names.

## Run it

Install packages: (`pip install -r ../requirements.txt`)
Make sure you have generated the chunk files you wish to mine from

From this folder `mining/`:

```bash
python app.py                                                          # to generate mining output via UI http://127.0.0.1:9090
python run.py ../data/chunks/lex.jsonl --topics 20 --out outputs/lex   # to generate mining output via the command line
python label_topics.py outputs/lex                                     # optional: when using command line, use LLM to rename topics (needs `ollama serve`)
```

## Using the app

**Explorer**

1. Pick a chunk file. The sidebar summarizes it, finds the host and warns about problems.
2. Set the number of topics and the passage length, then press **Run mining**.
3. Check the data to ensure it looks acceptable. Otherwise, try tweaking the settings and running again.
4. **Save** will save the run so you can visualize it in the viewer page.

**Viewer** Shows a saved run in a less technical way so anyone can use it

## Saved runs

**Save** - The explorer saves files to `outputs/explorer/<file>_K<topics>_window<words>/`.

- `topics.json` - each topic's name, top words, share, spread and example passages
- `prevalence.csv` - each topic's share in every episode, which the over-time charts use
- `speaker_assoc.csv` - each speaker's (or host's and guests') share and lift for every topic
- `settings.json` - the settings the run used

## How it works

1. **Windows:** Consecutive chunks of an episode are merged into passages of about `window` words (default 600)
2. **Topic model:** NMF over TF-IDF weights. (performed significantly better than LDA)
3. **Share and spread.** A topic's share is its estimated fraction of all words in the corpus. Spread is how evenly the topic is spread across episodes (1 = every episode equally).
4. **Speakers.** Words are credited to whoever said them (according to the `speaker_words` field). 
   **share** is how much a speaker talks about a topic. 
   **lift** is how much a speaker talks about a topic compared to everyone else (1.0 is average, 2.0 is twice as much). 
   **Numbered labels** such as `Speaker 1` restart in every episode and they are grouped as **Unnamed speakers** instead of being treated as returning speakers.
5. **Names (optional).** A local LLM can write a short logical name based on each topic's words.
6. **Intros / Outros / Ad Reads.** Intros, outros and ad reads are flagged and renamed. Removing them completely is tricky as it can remove real topics as well. A topic which has repeat wording heard in many other episodes is marked `recurring`. During renaming, the LLM names it "Recurring segment or ad".
