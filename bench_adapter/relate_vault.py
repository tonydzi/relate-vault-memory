# -*- coding: utf-8 -*-
"""memory-bench adapter for relate-vault-memory (copy into bench/adapters/ of
github.com/tonydzi/sqlite-graph-memory, see scripts/run_bench.sh).

What it does
    setup(): builds a fresh Relate store from the bench vault with our ingest.
    ask():   hybrid recall (Relate vector SEARCH + typed graph hop), then the bench's
             shared extractive answer (_extract.best_sentence) over the top notes,
             so the answer column compares retrieval, not a reader.

Abstention rule, copied unchanged from the bench's bm25 reference row and fixed
before our first run: abstain if a capitalized word of the question occurs in no note.

updated: 2026-12-08
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _extract import best_sentence  # noqa: E402

SYSTEMS = {"relate-vault-memory": {}}
CAP_RX = re.compile(r"\b[A-Z][a-zA-Z'-]+")
QWORDS = {"In", "What", "Which", "Who", "When", "Where", "How", "Under", "Project"}


class Adapter:
    def info(self):
        import relate
        from relate_vault_memory import retrieve
        return {"version": "0.1.0 (relate-db %s)" % getattr(relate, "__version__", "?"),
                "url": "https://github.com/tonydzi/relate-vault-memory",
                "config": {"embed": retrieve.E5_MODEL, "seeds": retrieve.SEEDS,
                           "hop_weight": retrieve.HOP_WEIGHT,
                           "graph": "body [[wikilinks]] -> (:Note)-[:LINKS {sentence}]->(:Note)",
                           "answer": "extractive: bench _extract.best_sentence, top-3",
                           "abstain": "bm25 rule: capitalized question word found in no note"}}

    def setup(self, vault_dir, work_dir):
        from relate_vault_memory.ingest import ingest
        from relate_vault_memory.retrieve import Memory
        store = Path(work_dir) / "store"
        ingest(vault_dir, store)
        self.mem = Memory(store)
        self.raw = {p.stem.lower(): p.read_text(encoding="utf-8") for p in Path(vault_dir).glob("*.md")}
        self.blob = "\n".join(self.raw.values()).lower()

    def ask(self, question):
        r = self.mem.recall(question, k=10)
        ranked = r["ranked"]
        unknown = [w for w in CAP_RX.findall(question)
                   if w not in QWORDS and re.sub(r"'s$", "", w.lower()) not in self.blob]
        # When the graph resolved a time question, read the answer from that one note only.
        nid, sent, _ = best_sentence(question, ranked, self.raw.get, depth=1 if r.get("time") else 3)
        if unknown or not sent:
            return {"retrieved": ranked, "answer": None, "citations": []}
        return {"retrieved": ranked, "answer": sent, "citations": [{"note": nid, "quote": sent}]}


def make(**kwargs):
    return Adapter()
