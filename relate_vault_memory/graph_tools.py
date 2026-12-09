# -*- coding: utf-8 -*-
"""graph_tools.py: questions about relationships and time that only the graph can answer.

What it does
    Five read-only tools over a store built by ingest.py, each one Cypher query (or two)
    inside Relate, no embeddings and no LLM:
      links(id)        who cites a note and what it cites, with the sentence of each link;
      history(id)      the replacement chain a note belongs to, oldest first;
      as_of(id, date)  which version of that chain was in force on a date;
      why(a, b)        the shortest chain of LINKS between two notes, with the sentence
                       that created every hop (provenance, not a similarity score);
      stale()          living notes that still cite a note which has been replaced.

Why it exists
    The 2026-12-08 measurement on 920 real questions showed that graph hops do not
    improve plain fact lookup over vector + keyword search (61.7% -> 60.7%). Where a
    graph does earn its place is relationships and change over time. These tools are
    that part, kept separate from recall() so each can be tested on its own.

Input / output
    GraphTools(store_dir) opens the store read side; every method returns plain dicts
    and lists (JSON-ready) so the MCP server and the CLI can print them unchanged.

What it does not do
    It never writes to the store or the vault. It does not guess replacements from
    text: a chain exists only where a note's frontmatter says superseded_by.
    Dates are compared as ISO strings (YYYY-MM-DD), the format ingest stores.

updated: 2026-12-09 (panel round 1 fixes)
"""
import relate

from relate_vault_memory.ingest import SRC

MAX_CHAIN = 50      # longest replacement chain walked; 10 silently cut a 12-version chain (panel 09.12, Codex)
MAX_LINKS = 50      # links(): per direction; a hub note can have hundreds
MAX_HOPS = 4        # why(): longer paths explain nothing a reader can follow
INDEX_TYPE = "index"  # hub notes such as home.md link to everything; why() never routes through them


class GraphTools:
    """Read-only relationship and time queries over one relate-vault-memory store."""

    def __init__(self, store_dir):
        self.db = relate.Database(str(store_dir))

    def _rows(self, cypher, params=None):
        p = dict(params or {})
        p["src"] = SRC
        return self.db.execute(cypher, p).data

    def note(self, nid):
        """One note's id, title, type and date, or None if the id is not in this store."""
        rows = self._rows("MATCH (n:Note {id: $id, src: $src}) "
                          "RETURN n.id AS id, n.title AS title, n.type AS type, n.date AS date",
                          {"id": nid.lower()})
        return rows[0] if rows else None

    def history(self, nid):
        """The SUPERSEDES chain that contains nid, oldest first.

        Each item: {id, title, date, replaced_by} (replaced_by None for the newest).
        A note outside any chain returns a one-item list; an unknown id returns [].
        Order comes from the edges (old has an incoming SUPERSEDES from new), not from
        the dates, so a misdated note cannot reorder the history.
        """
        rows = self._rows(
            "MATCH p = (d:Note {id: $id, src: $src})-[:SUPERSEDES*0.." + str(MAX_CHAIN) + "]-(x:Note {src: $src}) "
            "WHERE all(m IN nodes(p) WHERE m.src = $src) "
            "OPTIONAL MATCH (x)<-[:SUPERSEDES]-(newer:Note {src: $src}) "
            "RETURN DISTINCT x.id AS id, x.title AS title, x.date AS date, newer.id AS replaced_by",
            {"id": nid.lower()})
        by_id = {r["id"]: r for r in rows}
        if not by_id:
            return []
        # The oldest member is the one no other member names in replaced_by; walk
        # forward from it along replaced_by.
        replaced = {r["replaced_by"] for r in by_id.values() if r["replaced_by"]}
        heads = sorted(i for i in by_id if i not in replaced)
        if len(heads) != 1:
            # Branching or cyclic chain: return what we have in date order, flagged.
            return [dict(r, branch=True) for r in sorted(by_id.values(), key=lambda r: (r["date"] or "", r["id"]))]
        out, cur, seen = [], heads[0], set()
        while cur and cur in by_id and cur not in seen:
            seen.add(cur)
            out.append(by_id[cur])
            cur = by_id[cur]["replaced_by"]
        return out

    def as_of(self, nid, date):
        """The version of nid's chain in force on `date` (YYYY-MM-DD).

        In force = the newest chain member whose own date is on or before `date`.
        Returns {'in_force': item or None, 'chain': history}. None means every
        version is dated after `date` (nothing had been decided yet).
        """
        chain = self.history(nid)
        valid = [c for c in chain if c.get("date") and str(c["date"]) <= date]
        # chain is oldest-first, so the last valid one is the newest in force.
        return {"in_force": valid[-1] if valid else None, "chain": chain}

    def links(self, nid, limit=MAX_LINKS):
        """Direct links of one note: who cites it (incoming) and what it cites (outgoing).

        Returns {'id', 'incoming': [{id, sentence}], 'outgoing': [{id, sentence}]}, each
        list sorted by id and cut at `limit`, or None if nid is not in the store.
        Added 09.12 after the real-vault benchmark: "which note cites X?" was the most
        common relationship question and no other tool answered it in one call.
        """
        if self.note(nid) is None:
            return None
        lim = max(1, int(limit))
        out = {"id": nid.lower()}
        for key, pat in (("incoming", "(m:Note {src: $src})-[l:LINKS]->(n)"),
                         ("outgoing", "(n)-[l:LINKS]->(m:Note {src: $src})")):
            out[key] = self._rows(
                "MATCH (n:Note {id: $id, src: $src}) MATCH " + pat + " "
                "RETURN m.id AS id, l.sentence AS sentence ORDER BY id LIMIT $lim",
                {"id": nid.lower(), "lim": lim})
        return out

    def why(self, a, b, max_hops=MAX_HOPS):
        """Shortest LINKS path between notes a and b, with the sentence behind every hop.

        Returns {'path': [ids], 'because': [{from, to, sentence}]} or None if no path
        within max_hops. Index notes (type 'index', e.g. home.md) are never used as a
        middle step: a path through the table of contents explains nothing.
        Direction is ignored for finding the path; each hop reports the real direction.
        """
        hops = int(max_hops)
        # Not shortestPath(): Relate picks the one shortest path first and applies WHERE
        # after, so an index shortcut hid a longer clean path and why() returned None
        # (panel 09.12, Gemini + GLM). Instead enumerate paths up to `hops`, filter, and
        # keep the shortest; ties broken by the joined ids so the answer is stable.
        rows = self._rows(
            "MATCH p = (x:Note {id: $a, src: $src})-[:LINKS*1.." + str(hops) + "]-(y:Note {id: $b, src: $src}) "
            "WHERE all(m IN nodes(p) WHERE m.src = $src) "
            "AND none(m IN nodes(p)[1..-1] WHERE m.type = $idx) "
            "RETURN [n IN nodes(p) | n.id] AS ids, length(p) AS hops, "
            "[r IN relationships(p) | [startNode(r).id, endNode(r).id, r.sentence]] AS rels",
            {"a": a.lower(), "b": b.lower(), "idx": INDEX_TYPE})
        if not rows:
            return None
        r = min(rows, key=lambda x: (x["hops"], "/".join(x["ids"])))
        return {"path": r["ids"],
                "because": [{"from": s, "to": e, "sentence": t} for s, e, t in r["rels"]]}

    def stale(self):
        """Living notes that still link to a replaced note.

        A citing note is "living" when it has no date (a runbook, a project page) or
        its date is on or after the date of the note that first replaced the cited one.
        A dated note written before that is a record of its time and is not flagged.
        Never flagged: notes that are themselves replaced, and any note in the same
        replacement chain as the cited note (v3 mentioning v1 is history, not staleness).
        replaced_by is the version in force now, the END of the chain, not the next
        step: with v1 -> v2 -> v3 a note citing v1 is pointed to v3 (panel 09.12, Gemini).
        Returns a list of {note, cites, replaced_by, sentence}, sorted.
        """
        rows = self._rows(
            "MATCH (c:Note {src: $src})-[l:LINKS]->(old:Note {src: $src})<-[:SUPERSEDES]-(new:Note {src: $src}) "
            "WHERE NOT EXISTS { MATCH (c)<-[:SUPERSEDES]-(:Note {src: $src}) } "
            "RETURN c.id AS note, c.date AS cdate, old.id AS cites, "
            "new.date AS ndate, l.sentence AS sentence")
        chains, out = {}, []
        for r in rows:
            if r["cdate"] and r["ndate"] and str(r["cdate"]) < str(r["ndate"]):
                continue  # written before the change: historical, correct for its time
            if r["cites"] not in chains:
                chains[r["cites"]] = self.history(r["cites"])
            chain = chains[r["cites"]]
            if r["note"] in {x["id"] for x in chain}:
                continue  # a later version citing an earlier one of its own chain
            # newest = last item of a linear chain; a branching chain has no single
            # answer, so report the newest-dated item it returned (flagged branch).
            current = chain[-1]["id"] if chain else None
            out.append({"note": r["note"], "cites": r["cites"], "replaced_by": current,
                        "sentence": r["sentence"]})
        return sorted(out, key=lambda x: (x["note"], x["cites"]))

    def close(self):
        """Release the store."""
        self.db.close()
