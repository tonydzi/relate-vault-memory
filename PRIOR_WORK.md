# Prior work: what existed before the Contest Period and what was reused

Contest Period: 2026-11-11 18:00 PST to 2026-12-11 18:00 PST. Rule 3: new projects only; own earlier code may be reused if disclosed; only work done in the period is judged.

## This repository
- First commit: `b88b904`, 2026-12-08 17:45 UTC. Every commit in this repository is inside the Contest Period (`git log --reverse`).
- Git tag `v0.1.0` (`99dcef1`, 2026-12-09): recall-only version (ingest + vector/graph recall + benchmark adapter).
- Tag `v0.2.0` (2026-12-09): graph tools `history` / `as_of` / `why` / `stale`, MCP server, CLI, `examples/ops-vault`, store portability fix.

## Reused, written before 2026-11-11
| what | from | where here |
|---|---|---|
| memory-bench v0.1 (202 synthetic notes = `demo-vault/`, 91 questions) | [tonydzi/sqlite-graph-memory](https://github.com/tonydzi/sqlite-graph-memory), MIT, our own | `demo-vault/`, numbers in README |
| answer extractor `_extract.best_sentence` | same project | imported by `bench_adapter/relate_vault.py` when it runs inside that benchmark |
| comparison rows (sqlite-graph-memory, mem0-local, fidelis, bm25) | that benchmark's published leaderboard | README table |

## Not reused
No code from our private agent tooling ("Mycroft") is in this repository. The real-vault measurement quoted in the README (920 questions) was run with our existing private search on 2026-12-08; only its result is quoted, its code and data are not part of this submission.
