# relate-vault-memory

**Your notes change. Your agent's memory should know which version is true today, and why.**

Team knowledge lives in markdown (Obsidian, wikis, runbooks). Decisions get replaced, but the runbook, the FAQ and the SDK comment that cite the old decision do not update themselves. An agent that reads that memory with vector search finds *a* matching note, not *the one in force*.

relate-vault-memory loads a markdown vault into [Relate](https://relatedb.ai) (Neo4j's embedded graph database) so the relationships do the work:

- every `[[wikilink]]` becomes a `LINKS` edge that **keeps the sentence it came from** (provenance: *why* two notes are related);
- every `superseded_by:` or `supersedes:` in frontmatter becomes a `SUPERSEDES` edge (a change history the author declared, not one a model guessed);
- six tools, available from the shell and as an **MCP server** for Claude Code, Codex, Cursor or any MCP client.

No LLM is called inside the tool. No API key is needed. Everything runs locally in one Python process.

Built for the [Relate by Neo4j Hackathon](https://relate.devpost.com) (Nov 11 - Dec 11, 2026).

## Demo in one minute

```bash
git clone https://github.com/tonydzi/relate-vault-memory && cd relate-vault-memory
python3 -m venv .venv && . .venv/bin/activate && pip install -U pip   # Windows: .venv\Scripts\activate
pip install -e .                                     # only dependency: relate-db 1.6.0
python -m relate_vault_memory ingest examples/ops-vault ops-store --no-embed
python -m relate_vault_memory stale ops-store
```

`examples/ops-vault` is 12 synthetic notes about an API rate limit that changed twice (100 -> 40 -> 60 req/s). `stale` answers: *which living notes still cite a replaced decision?*

```json
[
  {"note": "postmortem-2026-11-02-sdk-retries", "cites": "decision-2026-06-18-rate-limit",
   "replaced_by": "decision-2026-10-05-rate-limit",
   "sentence": "The SDK backs off at 40 requests per second because it was tuned to decision-2026-06-18-rate-limit."},
  {"note": "runbook-api-throttling", "cites": "decision-2026-06-18-rate-limit",
   "replaced_by": "decision-2026-10-05-rate-limit",
   "sentence": "Check the key's request rate against the limit in decision-2026-06-18-rate-limit."}
]
```

The meeting from April and the June incident also cite old decisions, but they were written *before* the change, so they are records of their time and are not flagged. The FAQ cites the newest decision and is not flagged either.

More:

```bash
python -m relate_vault_memory history ops-store decision-2026-03-02-rate-limit       # 100 -> 40 -> 60, oldest first
python -m relate_vault_memory as-of   ops-store decision-2026-10-05-rate-limit 2026-07-01   # -> 40 req/s was in force
python -m relate_vault_memory why     ops-store postmortem-2026-11-02-sdk-retries incident-2026-06-14-db-overload
```

`why` returns the shortest chain of links and the sentence behind each hop:
postmortem -> *"The SDK backs off at 40 requests per second because it was tuned to [the June decision]"* -> decision -> *"After the June database overload the limit dropped to 40 requests per second per key"* -> incident.

## Use it from an agent (MCP)

```bash
python -m relate_vault_memory mcp ops-store      # MCP over stdio, standard library only
```

Claude Code: `claude mcp add vault -- "$PWD/.venv/bin/python" -m relate_vault_memory mcp "$PWD/ops-store"` (after `pip install -e .`).

| tool | question it answers |
|---|---|
| `vault_stale` | which runbooks, FAQs or later notes still cite a replaced decision? |
| `vault_history` | how did this decision change, oldest first? |
| `vault_as_of` | what was in force on a given date? |
| `vault_links` | which notes cite this one, and which does it cite? (with the sentences) |
| `vault_why` | why are these two notes related? (path + sentences) |
| `vault_recall` | which notes answer this question? (vector SEARCH + graph hop; store built with embeddings) |

A real run (Claude Code, Sonnet, only these tools, recorded on 2026-12-09, shown in the video): asked *"A customer is throttled at 45 req/s; is our runbook's limit still in force?"*, the agent called `vault_stale`, `vault_history` and `vault_as_of` and answered that the runbook cites the 40 req/s decision, which was replaced on 2026-10-05 by 60 req/s with burst 120, that the SDK postmortem is also stale, and that the SDK backing off at 40 req/s may be why the customer is throttled at 45.

## Why a graph here, and where it does not help

We measured this before building, on our own private vault, to avoid selling the wrong thing:

- **Plain fact lookup: the graph does not help.** 920 real "find the note with this fact" questions, hybrid search (full text + e5 embeddings + reranker) top-12: 61.7%. Replacing 3 of the 12 results with link neighbours: 60.7%. Even a perfect choice of neighbours: 64.6% at most. (Our measurement, 2026-12-08; it used our existing search, not Relate.)
- **Relationships and change over time: only the graph can answer.** "Which notes are stale?", "what was in force on 1 July?", "why is the postmortem connected to the incident?" are not similarity questions. They are path and edge questions, which is what Relate's Cypher is for. That is what this project is built around.

So recall is there, but the graph tools are the point.

## Tested on our real vault: 1,098 questions, 12 model configurations

We then ran the product on **3,711 of our own real notes** (7,154 links, 24 declared replacements) and asked **1,098 questions** to **12 model configurations from 6 vendors** (Claude Haiku / Sonnet / Opus, GPT-6.2 Sol low / medium / high, Grok 4.7 low / medium / high, Cursor Composer, GLM, Gemini), each question twice: with our existing search only, and with search plus this project's graph tools. Scored by code, no LLM judge. Full method, table and caveats: **[BENCHMARK.md](BENCHMARK.md)**.

| question | search only | search + relate-vault-memory |
|---|---:|---:|
| "name a note linked with both A and B" (250) | 3-20% | 96-100% |
| "which note lies on the 3-hop path between A and B?" (150) | 1-57% | 99-100% |
| "which note links to X?" (350) | 5-90% | 99-100% |
| fill a blanked number from a note (300) | 38-49% | 40-50% (no real change) |

Ranges are over the 10 configurations that answered everything; GLM and Gemini answered 1,058 and 1,018 of 1,098 and agree with them. Even Claude Haiku at low effort goes from 3% to 100% on the relationship questions. Facts do not improve, which matches the 920-question result above.

## How it uses Relate

- **Mode: directory store** (embedded `relate.Database(path)`), no server.
- **Persistent store in this repo: [`store/`](store/)**, built from `demo-vault/` (202 notes, 930 `LINKS`, 10 `SUPERSEDES`) and committed, including Relate's two role files (`store/.relate.lock`, `store/wal/.relate.lock`) so it opens from a fresh clone. The one-minute demo builds its own `ops-store/` directory from `examples/ops-vault` in about a second.
- **Why directory mode:** judges can open the exact graph the numbers came from, and the store survives between agent sessions, which is the point of a memory. In-memory mode would lose the graph when the MCP server stops; a single file would hide the parts we want to be inspectable.

Look inside the committed graph with plain Cypher (no embeddings needed):

```bash
python -c "import relate; db = relate.Database('store'); print(db.execute('MATCH (n:Note) RETURN n.type AS type, count(*) AS notes ORDER BY notes DESC').data); print(db.execute('MATCH (new:Note)-[:SUPERSEDES]->(old:Note) RETURN old.title AS old, new.title AS new LIMIT 3').data)"
```

Expected: 50 person, 40 meeting, 32 decision, 25 project ... notes, and replacement pairs such as *Project Gannet deadline (2025-03-06)* -> *(2025-07-20)*.

## How it works

1. **Ingest** (`relate_vault_memory/ingest.py`). Each `*.md` note becomes `(:Note {id, title, type, date, body})`. Each body `[[link]]` to an existing note becomes `(:Note)-[:LINKS {sentence}]->(:Note)` (`# heading` lines skipped). A note with `superseded_by: "[[newer]]"` gets `(newer)-[:SUPERSEDES]->(note)`. Body text never creates `SUPERSEDES`: an earlier version guessed replacements from words like "replaces", review found a false edge in it four rounds in a row, so it was removed. Delete and reload run in one Relate transaction.
2. **Graph tools** (`relate_vault_memory/graph_tools.py`), each one or two Cypher queries:
   - `history`: `[:SUPERSEDES*0..10]` around the note, ordered by the edges (a misdated note cannot reorder history);
   - `as_of`: the newest chain member dated on or before the date;
   - `why`: variable-length `[:LINKS*1..4]` paths filtered so they never route through index notes such as `home.md`, shortest kept (plain `shortestPath` + `WHERE` filters after choosing, and missed clean paths);
   - `stale`: `(c)-[:LINKS]->(old)<-[:SUPERSEDES]-(new)` where `c` is living (undated, or dated on/after the replacement) and is not itself replaced.
3. **Recall** (`relate_vault_memory/retrieve.py`): vector `SEARCH` in Relate, one `LINKS` hop scored by similarity, a typed hop when the question names a note type, and the `SUPERSEDES` chain for "current / originally" questions.
4. **MCP server** (`relate_vault_memory/mcp_server.py`): newline-delimited JSON-RPC 2.0 over stdio (initialize, tools/list, tools/call, ping), standard library only, so Python 3.9 works.

**Relate features used:** embedded `relate.Database` (directory store), Cypher `MERGE` / `UNWIND` / `DETACH DELETE`, transactions, `CREATE VECTOR INDEX` + `SEARCH ... IN (VECTOR INDEX ...) SCORE AS`, `vector.similarity.cosine`, variable-length paths, list predicates `all()` / `none()`, `EXISTS {}` subqueries, `OPTIONAL MATCH`.

## Recall numbers (read the caveats first)

`store/` is a Relate directory store built from `demo-vault/` (202 synthetic notes), committed so judges can open the exact graph the numbers came from. Benchmark: memory-bench v0.1 from our earlier public project [sqlite-graph-memory](https://github.com/tonydzi/sqlite-graph-memory) (91 questions). Adapter: [`bench_adapter/relate_vault.py`](bench_adapter/relate_vault.py), result: [`bench_adapter/result-relate-vault-memory.json`](bench_adapter/result-relate-vault-memory.json).

| system | R@5 | R@10 | answer | abstains when absent | false abstain (lower is better) |
|---|---:|---:|---:|---:|---:|
| **relate-vault-memory** | **0.98** | **0.99** | **0.48** | 0.36 | 0.16 |
| sqlite-graph-memory-vector | 0.88 | 0.92 | 0.33 | 0.45 | 0.26 |
| mem0-local | 0.87 | 0.92 | 0.36 | 0.14 | 0.13 |
| fidelis | 0.86 | 0.93 | 0.42 | 0.18 | 0.16 |
| bm25 | 0.77 | 0.79 | 0.42 | 0.36 | 0.04 |

**Caveats:** in-sample (the typed hop was written after seeing the benchmark's question classes); synthetic data; our own benchmark. It abstains on unanswerable questions less often than sqlite-graph-memory and wrongly abstains more often than bm25. Read these as "the design works on this data", not as a general claim. The real-vault measurement above is the one that says what a graph is *not* for.

Recall needs embeddings (`pip install -e .[recall]`, downloads `intfloat/multilingual-e5-base`, about 1 GB, first run only):

```bash
python -m relate_vault_memory recall store "What is the current deadline for Project Gannet?"
```

## Compared with Graphiti / Zep

[Graphiti](https://github.com/getzep/graphiti) also keeps time on facts (valid time and record time on edges) and is the stronger choice for chat memory. The difference here: Graphiti extracts facts and decides contradictions with an LLM and runs against a Neo4j / FalkorDB server. relate-vault-memory reads what the author already wrote (wikilinks and `superseded_by`), calls no model, needs no server and no key, and keeps the exact source sentence on every edge. It is for teams whose memory is already a markdown vault and who want answers they can check line by line.

## Tests

```bash
python tests/_test_relate_vault.py   # ingest + recall, fake embeddings, no download
python tests/_test_graph_tools.py    # history / as_of / why / stale / MCP / CLI
python tests/_test_real_bench.py     # supersedes, links, vault_links, benchmark scoring rules
```

Tests were written by a different AI model (OpenAI Codex) than the code (Claude), on purpose. For the graph tools, MCP server and CLI: 23 tests; 18 of 19 deliberate code mutations make them fail (the survivor only changes the embedding path, which needs a 1 GB model download that unit tests skip on purpose). For the real-vault benchmark code (`supersedes`, `links`, scoring rules, answer cache): 26 tests; 26 of 27 mutations make them fail (the survivor changes the fallback distractor pool, used only when a note has fewer than 3 neighbours). Bugs found by an external review panel (OpenAI Codex, Google Gemini, Zhipu GLM; the benchmark code had three more rounds on 2026-12-09) were fixed with a test for each.

## Prior work and AI tools (disclosure)

- This repository was started on 2026-12-08, inside the Contest Period. See [PRIOR_WORK.md](PRIOR_WORK.md) for exactly what was reused: the benchmark and answer extractor from our earlier public project sqlite-graph-memory. All code in `relate_vault_memory/` was written for this hackathon.
- Third party: [Relate](https://relatedb.ai) `relate-db` 1.6.0 (Apache-2.0); optional [sentence-transformers](https://www.sbert.net) with `intfloat/multilingual-e5-base`.
- AI tools (significant use): code written with Claude Code (Anthropic Claude Opus); tests written by OpenAI Codex; review rounds by several other models (OpenAI Codex, Google Gemini, xAI Grok, Zhipu GLM, Mistral). A human (Anton Dziatkovskii) chose the problem, the scope and what to publish.
- All data in `demo-vault/` and `examples/` is synthetic (`synthetic: true` in every note). No personal data.

## Limits

Top-level `*.md` files only; links resolve by file name (no `aliases`); replacement chains exist only where notes declare `superseded_by` or `supersedes` with exactly one link (list values are skipped); `as_of` compares ISO dates as strings; one store mirrors one vault.

## License

MIT. Made by Anton Dziatkovskii (Palo Alto AI Research Lab) with Mycroft, his AI co-founder agent.
