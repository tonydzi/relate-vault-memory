# -*- coding: utf-8 -*-
"""retrieve.py: hybrid recall over a Relate vault graph (vector SEARCH + one graph hop).

What it does
    1. Vector index lookup inside Relate (Cypher SEARCH ... IN VECTOR INDEX) finds
       the notes whose meaning is closest to the question, even with zero shared words.
    2. One Cypher query walks LINKS from the best seeds and scores each neighbour
       by its own similarity to the question. This is how a question about
       "the tool behind the project that does X" reaches the tool note: the
       project matches by meaning, the tool only by the link.
    3. Returns note ids best first, plus the edge sentences that explain each hop.

Input / output
    Memory(store_dir).recall(question, k=10) -> {'ranked': [ids], 'hops': [...]}.

What it does not do
    It does not write answers or call an LLM. Answer extraction lives in the bench
    adapter, so retrieval quality is measured on its own.

updated: 2026-12-08
"""
import re

import relate

# Same owner tag ingest writes; every query below reads only our own :Note nodes.
from relate_vault_memory.ingest import SRC

E5_MODEL = "intfloat/multilingual-e5-base"
SEEDS = 3          # how many vector hits we expand through the graph
HOP_WEIGHT = 0.5   # share of the seed score a neighbour inherits; a round default, not tuned
# Time-intent words, matched as whole words (English only).
CURRENT_RX = re.compile(r"\b(current|currently|now|latest)\b")
ORIGINAL_RX = re.compile(r"\b(originally|original|initially)\b|\bfirst set\b")


class Memory:
    """Read side of the vault graph: one open Relate store plus the query embedder.

    model: anything with .encode(list, normalize_embeddings=True) (tests pass a fake);
    None loads multilingual-e5-base on first use.
    """

    def __init__(self, store_dir, model=None, db=None):
        # db: an already open relate.Database on the same store (the MCP server shares
        # one handle between GraphTools and Memory instead of opening the dir twice).
        self.db = db if db is not None else relate.Database(str(store_dir))
        # Index creation is idempotent: a reopened store keeps it.
        try:
            self.db.execute("CREATE VECTOR INDEX rvm_note_embed IF NOT EXISTS FOR (n:Note) ON n.rvm_embedding")
        except relate.RelateError:
            pass
        self._model = model

    def _embed(self, q):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(E5_MODEL)
        return self._model.encode(["query: " + q], normalize_embeddings=True)[0].tolist()

    def _rows(self, cypher, params):
        # QueryResult.data is already a list of {column: value} dicts.
        return self.db.execute(cypher, params).data

    def recall(self, question, k=10):
        """Rank note ids for a question: vector seeds, graph hop, typed hop, time chain.

        Returns {'ranked': [ids best first], 'hops': [edges that explain the top 3],
        'time': 'current' | 'original' | None}.
        """
        qv = self._embed(question)
        # Step 1: semantic seeds from Relate's vector index on rvm_embedding. The
        # {src: $src} pattern is applied BEFORE LIMIT k (checked live 09.12: three
        # closer foreign vectors did not take our two slots), so a foreign :Note that
        # happens to carry rvm_embedding is never returned and never crowds the limit
        # (panel round 15, Codex). updated: 2026-12-09
        seeds = self._rows(
            "MATCH (n:Note {src: $src}) SEARCH n IN (VECTOR INDEX rvm_note_embed FOR $q LIMIT $k) SCORE AS s "
            "RETURN n.id AS id, s ORDER BY s DESC", {"q": qv, "k": k, "src": SRC})
        score = {r["id"]: r["s"] for r in seeds}
        top = [r["id"] for r in seeds[:SEEDS]]
        # Step 2: one hop from the seeds, scored in the same engine.
        hops = self._rows(
            "MATCH (s:Note {src: $src})-[r:LINKS]-(n:Note {src: $src}) WHERE s.id IN $seeds "
            "RETURN s.id AS seed, n.id AS id, r.sentence AS why, "
            "vector.similarity.cosine(n.rvm_embedding, $q) AS sim", {"seeds": top, "q": qv, "src": SRC})
        for h in hops:
            via = HOP_WEIGHT * score.get(h["seed"], 0) + (1 - HOP_WEIGHT) * h["sim"]
            if via > score.get(h["id"], -1):
                score[h["id"]] = via
        ranked = sorted(score, key=lambda i: (-score[i], i))
        # Step 3: typed hop. If the question names a note type (tool, team, site...)
        # other than the best seed's own type, the answer most likely sits one LINK
        # away from that seed in a note of the named type: put those right after it.
        if top:
            wanted = self._wanted_types(question) - {self._type(top[0])}
            typed = sorted({h["id"] for h in hops if h["seed"] == top[0] and self._type(h["id"]) in wanted},
                           key=lambda i: -score[i])
            if typed:
                ranked = [top[0]] + typed + [i for i in ranked if i != top[0] and i not in typed]
        # Step 4: time. "current" / "originally" questions walk the SUPERSEDES chain
        # of the best seed inside Relate and put the end of the chain first.
        # "time" is reported only when a chain end was actually found, so callers
        # never narrow their answer search on a time word the graph could not resolve.
        when = self._time_intent(question)
        resolved = None
        if when and top:
            end = self._chain_end(top[0], when)
            if end:
                ranked = [end] + [i for i in ranked if i != end]
                resolved = when
        ranked = ranked[:k]
        return {"ranked": ranked, "hops": [h for h in hops if h["id"] in ranked[:3]], "time": resolved}

    @staticmethod
    def _time_intent(question):
        """'current' or 'original' when the question asks about a point in a change history."""
        # Whole words only: a substring test made "knows" a 'now' question (panel 2026-12-08).
        q = question.lower()
        if CURRENT_RX.search(q):
            return "current"
        if ORIGINAL_RX.search(q):
            return "original"
        return None

    def _chain_end(self, nid, when):
        """Newest (no incoming SUPERSEDES) or oldest (no outgoing) note in nid's chain, or None."""
        rows = self._rows(
            "MATCH p = (d:Note {id: $id, src: $src})-[:SUPERSEDES*0..10]-(x:Note {src: $src}) "
            # every node on the path is ours, and only edges between our notes count
            "WHERE all(m IN nodes(p) WHERE m.src = $src) "
            "OPTIONAL MATCH (x)<-[i:SUPERSEDES]-(:Note {src: $src}) "
            "OPTIONAL MATCH (x)-[o:SUPERSEDES]->(:Note {src: $src}) "
            "RETURN x.id AS id, count(DISTINCT i) AS ins, count(DISTINCT o) AS outs", {"id": nid, "src": SRC})
        if len(rows) < 2:
            return None
        pick = sorted({r["id"] for r in rows if (r["ins"] == 0 if when == "current" else r["outs"] == 0)})
        return pick[0] if len(pick) == 1 else None

    def _types(self):
        """note id -> type, read once from the graph (the label vocabulary of this vault)."""
        if not hasattr(self, "_tmap"):
            self._tmap = {r["id"]: r["t"] for r in self._rows("MATCH (n:Note {src: $src}) RETURN n.id AS id, n.type AS t", {"src": SRC})}
        return self._tmap

    def _type(self, nid):
        return self._types().get(nid, "")

    def _wanted_types(self, question):
        """Note types the question names as words, e.g. 'tool' in '...the tool written in...'."""
        # Split on any non-word character so "tool," or "(project)" still match a type.
        words = set(re.findall(r"\w+", question.lower()))
        return {t for t in set(self._types().values()) if t and t in words}

    def close(self):
        """Release the store so another process (or relate CLI) can open it for writing."""
        self.db.close()
