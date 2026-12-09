# Real-vault benchmark: does an agent answer better with relate-vault-memory?

Measured 2026-12-09 on our own private Obsidian vault, not on synthetic notes.
Code: [`bench/real_vault_eval.py`](bench/real_vault_eval.py). Aggregate counts: [`bench/result-real-vault-20261209.json`](bench/result-real-vault-20261209.json).
The questions and raw answers contain private note text and stay private; everything below is computed from them by code.

## Setup

- **Corpus:** 3,711 real notes (all of our `03-Insights`, `06-Concepts`, `00-System` folders, plus the 8 decision notes that take part in a replacement chain), loaded with `python -m relate_vault_memory ingest`: **7,154 LINKS edges, 24 SUPERSEDES edges**, 1.4 s, no embeddings.
- **1,098 questions**, built once with a fixed seed, scored by code (no LLM judge):

| family | n | question | truth comes from |
|---|---:|---|---|
| R1 | 350 | which of 4 notes links to note X? | the graph |
| R2 | 250 | name a note linked with both A and B (A and B not linked) | the graph (any common neighbour counts) |
| R3 | 150 | which of 4 notes lies on a shortest link chain between A and B (3 hops)? | breadth-first search; distractors are neighbours of A or B that are on no shortest path |
| T | 48 | which note replaced X / which note did X replace? | frontmatter `supersedes` / `superseded_by` |
| F | 300 | fill the blanked number in a sentence taken from a note | the note text |

- **Two modes, same questions, same models:**
  - **A, search only (plain RAG):** top hits of our existing hybrid search (full text + e5 embeddings + reranker) for the question.
  - **B, search + graph:** the same hits plus the output of this project's tools on the Relate store: `links` (R1, R2, F), `why` (R3), `history` (T).
- **12 model configurations, 6 vendor families, small and frontier models, low to high reasoning effort:** Claude Haiku 5.5 (low), Sonnet 5.5 (medium), Opus 5.5 (high); GPT-6.2 Sol (low, medium, high); Grok 4.7 (low, medium, high); Cursor Composer 2.5; Zhipu GLM; Google Gemini. Each model saw 40 questions per call, answered in JSON, no tools and no files.

## Result

Accuracy in mode A → mode B. `*` = paired McNemar test for that model and family, p < 0.01.

| model (effort) | R1 A→B | R2 A→B | R3 A→B | T A→B | F A→B | answered |
|---|---|---|---|---|---|---|
| claude-haiku-low | 19% → 100% * | 3% → 100% * | 3% → 100% * | 96% → 100% | 38% → 40% | all |
| claude-sonnet-med | 87% → 100% * | 12% → 96% * | 39% → 99% * | 100% → 100% | 46% → 47% | all |
| claude-opus-high | 90% → 100% * | 15% → 100% * | 56% → 100% * | 100% → 100% | 47% → 46% | all |
| gpt6.2-sol-low | 86% → 100% * | 16% → 100% * | 57% → 100% * | 100% → 100% | 48% → 49% | all |
| gpt6.2-sol-medium | 86% → 100% * | 20% → 100% * | 47% → 100% * | 100% → 100% | 49% → 49% | all |
| gpt6.2-sol-high | 87% → 100% * | 17% → 100% * | 46% → 100% * | 100% → 100% | 47% → 50% * | all |
| grok4.7-low | 5% → 100% * | 4% → 100% * | 3% → 100% * | 42% → 98% * | 42% → 42% | all |
| grok4.7-medium | 5% → 100% * | 4% → 100% * | 1% → 100% * | 42% → 100% * | 44% → 43% | all |
| grok4.7-high | 5% → 100% * | 3% → 100% * | 1% → 100% * | 42% → 100% * | 42% → 44% | all |
| composer2.5 | 57% → 99% * | 4% → 100% * | 32% → 100% * | 100% → 100% | 44% → 45% | all |
| glm | 68% → 89% * | 2% → 100% * | 29% → 100% * | 100% → 100% | 45% → 44% | partial: 1058 of 1098 |
| gemini-agy | 62% → 89% * | 7% → 100% * | 39% → 100% * | 100% → 100% | 44% → 44% | partial: 1018 of 1098 |

**10 configurations answered all 1,098 questions in both modes.** GLM and Gemini were rerun after their rate limit (HTTP 429) and daily quota reset and are nearly complete: GLM 1,058 and Gemini 1,018 of 1,098. One batch of 40 questions never reached either of them because our own model gateway refuses any prompt that contains a string shaped like an API key prefix (here a note name starting with `xai-`), and two Gemini calls timed out after 13 minutes. Unanswered questions count as wrong in the table. Their rows agree with the 10 complete ones: relationship questions jump to 89-100%, facts stay flat.

## What it says

1. **Relationship questions: search alone cannot answer them, the graph tools can.** Across the 10 complete configurations, "name a note linked with both A and B" goes from 3-20% to 96-100%; the 3-hop path question from 1-57% to 99-100%.
2. **It works for small and cheap models, not only frontier ones.** Claude Haiku at low effort: 19% → 100% (R1), 3% → 100% (R2, R3). The tool output is small and exact, so the model does not need to be strong to use it.
3. **Facts: no harm, no real gain.** Fill-the-blank accuracy changes by at most 3 points per model (38-49% → 40-50%); only GPT-6.2 Sol high reaches p < 0.01 (+3 points). This repeats our 2026-12-08 measurement (920 questions: graph hops do not improve fact lookup). The ceiling is retrieval: the right number is in the search hits for only 165 of 300 questions (171 of 300 with the graph context).
4. **Replacement questions (T): the graph lifts the models that refuse to guess.** Grok 42% → 98-100%; Claude, GPT and Composer were already at 96-100% from search alone, because a replacing note usually names the one it replaces.

## Caveats (read before quoting a number)

- **In mode B the relationship questions become look-ups:** the tool output contains the answer. That is the claim being tested (an agent with these tools answers questions it otherwise cannot), not a claim about reasoning.
- **R1 distractors are random notes with the same id prefix**, so strong models guess the citer by topic from search alone (86-90%), while Grok and Haiku mostly answer "don't know" (Grok 5%, below the 25% of a random guess, because it abstains). R2 and R3 have no such shortcut.
- **T has only 48 questions:** the real vault declares just 24 replacements in these folders. Two T questions had two correct options (a note with two successors); found by the review panel, both options now count, and the builder excludes the whole chain from distractors.
- The pooled McNemar numbers in the JSON treat model × question pairs as independent, which they are not (same questions for every model); only the per-model tests support claims.
- **The scoring code went through four more review rounds (Codex, Gemini, GLM) after the first publication.** They found real edges, each now fixed with a test: R2 accepted any answer that merely ended with the right name ("old-setup-guide" for "setup-guide"); F compared digits only ("125" passed for "12.5"), read "0,125" as 125, missed "25,000." at a sentence end and glued "1/2" into 12; the answer cache did not notice a changed context. All numbers were rescored from the same raw answers. Against the first published table only one cell moved: Claude Haiku on F, by 1 question of 300 in each mode. These bugs were real but did not inflate the result.
- One vault, one owner, Russian and English notes. A different vault with a different link density will give different numbers.

## What the real data changed in the product

- Our whole vault writes replacements in both directions: 246 frontmatter lines say `supersedes: "[[old]]"`, 202 say `superseded_by: "[[new]]"`. Ingest read only the second form; it now reads both (one edge per pair).
- "Which notes cite X?" was the most frequent relationship question and no tool answered it in one call: added `links` (`vault_links` in MCP).
- On 3,711 notes `why` (all paths up to 4 hops, filtered, shortest kept) answers in 0.04-0.13 s; `links` on the most-cited note (620 incoming) in 0.003 s.

Machine: MacStudioM4 · Agent: Claude Code (Opus 5.5) · S44866 · 2026-12-09
