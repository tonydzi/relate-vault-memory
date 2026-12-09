# relate-vault-memory

Agent memory for an Obsidian-style markdown vault, stored in [Relate](https://relatedb.ai) (embedded graph database by Neo4j).
A wiki link inside a note becomes a typed graph edge that keeps the sentence it came from, so the memory can say **why** two notes are related and **which decision replaced which**.

Built for the [Relate by Neo4j Hackathon](https://relate.devpost.com). Work in progress: see [Status](#status).

## What it does

1. **Ingest.** Every `*.md` note becomes `(:Note {id, title, type, date, body})`. Every `[[link]]` in the body (`# heading` lines are skipped; underlined `===` / `---` headings are read as plain text) that points to another existing note becomes `(:Note)-[:LINKS {sentence}]->(:Note)`; links to missing notes or to the note itself are dropped. A note whose frontmatter says `superseded_by: "[[newer-note]]"` gets a `SUPERSEDES` edge from the newer note: the author said so, so there is no word list and no type check, and the value must be exactly one link ("not [[x]]" is ignored). Body text never creates a `SUPERSEDES` edge. An earlier version guessed replacements from words like "replaces"; four review rounds each found a new false edge in that guess, and it added nothing on the demo vault, so it was removed. A vault without `superseded_by` gets links but no replacement chain.
2. **Recall.** A question goes through four steps, all inside Relate:
   - vector `SEARCH` over the notes (multilingual-e5-base embeddings, local, no API key);
   - one graph hop from the top seeds, scored by seed score and neighbour similarity;
   - a typed hop: if the question names a note type (tool, project...), linked notes of that type come right after the seed;
   - time: "current / latest" and "originally / first" questions walk the `SUPERSEDES` chain and return its end.

No LLM is called anywhere. No key is needed to run it.

## Storage mode and why

The store is a Relate **directory store** committed in [`store/`](store/), built from the synthetic [`demo-vault/`](demo-vault/).
Why a directory store and not `:memory:`: judges can open the exact graph the numbers came from, and a rebuild is reproducible byte for byte (`.gitattributes` keeps the store binary).
One store mirrors one vault: re-ingest replaces the notes this tool wrote (tagged `src = relate-vault-memory`) and leaves other nodes alone.

## Relate features used

Embedded `relate.Database`, Cypher `MERGE` / `UNWIND`, `CREATE VECTOR INDEX` + `SEARCH ... IN (VECTOR INDEX ...) SCORE AS`, `vector.similarity.cosine`, variable-length paths `[:SUPERSEDES*0..10]` with `all(m IN nodes(p) ...)`, `OPTIONAL MATCH`, `DETACH DELETE`.

## Run

```bash
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install relate-db==1.6.0 sentence-transformers
python -c "from relate_vault_memory.ingest import ingest; print(ingest('demo-vault', 'store'))"
python -c "from relate_vault_memory.retrieve import Memory; m = Memory('store'); print(m.recall('What is the current deadline for Project Gannet?')); m.close()"
python tests/_test_relate_vault.py                  # 33 tests, fake embeddings, no download
```

## Numbers (read the caveats first)

Benchmark: memory-bench v0.1 from our earlier project [sqlite-graph-memory](https://github.com/tonydzi/sqlite-graph-memory) (202 synthetic notes, 91 questions). Adapter: [`bench_adapter/relate_vault.py`](bench_adapter/relate_vault.py), result: [`bench_adapter/result-relate-vault-memory.json`](bench_adapter/result-relate-vault-memory.json).

| system | R@5 | R@10 | answer | abstains when absent | false abstain (lower is better) |
|---|---:|---:|---:|---:|---:|
| **relate-vault-memory** | **0.98** | **0.99** | **0.48** | 0.36 | 0.16 |
| sqlite-graph-memory-vector | 0.88 | 0.92 | 0.33 | 0.45 | 0.26 |
| mem0-local | 0.87 | 0.92 | 0.36 | 0.14 | 0.13 |
| fidelis | 0.86 | 0.93 | 0.42 | 0.18 | 0.16 |
| bm25 | 0.77 | 0.79 | 0.42 | 0.36 | 0.04 |

Recall@5 on questions that need a paraphrase **and** a hop (`paraphrase_bridge`, n=6): 0.92 here, 0.25 for the best other system. On `temporal` questions the answer accuracy is 1.00 (10 of 10).

**Caveats, honestly:**
- **In-sample.** The typed hop was written after we had seen the benchmark's question classes. Replacement edges come only from the notes' own `superseded_by` field (10 in the demo vault, checked by a test against the files). These numbers show the design works on this data, not that it generalises. A held-out test on real notes is next.
- **Synthetic data only**, and the benchmark is our own.
- **Where it loses:** it abstains on unanswerable questions less often than sqlite-graph-memory (0.36 vs 0.45) and wrongly abstains more often than bm25 (0.16 vs 0.04).
- Only top-level `*.md` files are read; replacement chains exist only where notes carry `superseded_by`; links resolve by filename only (frontmatter `aliases` are not used).

## Prior work and tools (disclosure)

- This repository was started on 2026-12-08 for the hackathon. Reused from our earlier, public project sqlite-graph-memory: the benchmark and its answer extractor (`_extract.best_sentence`). The retrieval code here is new and written for Relate.
- Third party: [Relate](https://relatedb.ai) `relate-db` 1.6.0, [sentence-transformers](https://www.sbert.net) with `intfloat/multilingual-e5-base`.
- AI tools: code written with Claude Code; tests written by OpenAI Codex (a different model than the author, on purpose); each review round by several other models.

## Status

Not finished. 33 tests pass and 37 deliberate code mutations are all caught by them. The last external review round still has one open objection (store sharing contract, documented in `ingest()`). Next: `relate serve --mcp` demo with `as_of` / `contradictions` / `why_path` queries, held-out questions, video.

## License

MIT. Invented by Mycroft and Tony, Palo Alto AI Research Lab.
