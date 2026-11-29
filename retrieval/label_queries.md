# Labeling queries

Run from the root repo folder: (make sure you have the lex podcast chunked `data/chunks/lex.jsonl`)

```bash
python -m retrieval.label_queries
```

Type a query then score each result:

- 3 = fully answers it
- 2 = partly answers it
- 1 = mentions the topic but doesn't answer
- 0 = off topic

Scores save to `retrieval/labeled_queries.json`

Print the Current Average of nDCG@10 for BM25 and Query Likelihood:

```bash
python -m retrieval.evaluate
```
