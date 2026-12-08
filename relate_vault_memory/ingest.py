# -*- coding: utf-8 -*-
"""ingest.py: turn an Obsidian vault (body [[wikilinks]]) into a Relate graph.

What it does
    Reads every *.md note in a vault folder, and writes one Relate store where
    (:Note {id, title, type, date, body, src, rvm_embedding}) is a node and every
    [[wikilink]] found in the note BODY becomes (:Note)-[:LINKS {sentence}]->(:Note).
    The sentence that carries the link is kept on the edge, so an agent can see
    WHY two notes are connected, not only that they are.

Why it exists
    Relate's markdown codec turns only frontmatter link LISTS into relationships;
    links written in the body "stay text and never become relationships"
    (relatedb docs, guides/obsidian-vault.md). Real Obsidian vaults keep almost
    all their links in the body, so without this step the graph is empty.

Input / output
    ingest(vault_dir, store_dir, embed=True) -> dict with node and edge counts.
    store_dir is a Relate directory store that can be committed and inspected.

What it does not do
    It never writes into the vault. It does not resolve aliases beyond the
    filename (the [[target|label]] target part is used as the note id).

updated: 2026-12-08
"""
import re
import time
from pathlib import Path

import relate

LINK_RX = re.compile(r"\[\[([^\]|#]+)(?:#[^\]|]*)?(?:\|[^\]]*)?\]\]")
FM_RX = re.compile(r"^---\n(.*?)\n---\n", re.S)
SENT_RX = re.compile(r"(?<=[.!?])\s+")
E5_MODEL = "intfloat/multilingual-e5-base"
# Owner tag on every :Note this tool writes; re-ingest deletes only nodes with this tag.
SRC = "relate-vault-memory"
# Words that mark "this note replaces the linked one". Honest provenance: written by the
# author AFTER seeing the bench's temporal questions; English only; untested on other vaults.
SUPERSEDE_RX = re.compile(r"\b(replac(es|ing|ed)|supersed(es|ing|ed)|overrid(es|ing)|overridden)\b", re.I)
PASSIVE_RX = re.compile(r"\b(replaced|superseded|overridden)\s+by\b", re.I)
# The one link that is the NEW note in a passive sentence: the link right after "... by".
# Other links in that sentence are context ("After [[budget]] this was replaced by
# [[new]]"), not replacements (panel round 2 of 08.12, Grok). updated: 2026-12-08
PASSIVE_LINK_RX = re.compile(r"\b(?:replaced|superseded|overridden)\s+by\s+\[\[([^\]|#]+)", re.I)
# A frontmatter value counts only when it is exactly one wikilink, so prose such as
# "not [[new]]" or "see [[x]]" never becomes an edge (panel round 2, Codex).
FM_LINK_RX = re.compile(r"^\s*\[\[([^\]|#]+)(?:#[^\]|]*)?(?:\|[^\]]*)?\]\]\s*$")
# A negated sentence ("does not replace [[old]]") is not a replacement (panel round 8, 08.12).
NEGATION_RX = re.compile(r"\b(not|never|no longer)\b|n't\b", re.I)


def parse_note(path):
    """Split one note into frontmatter fields, plain body and link sentences.

    Returns (fields, body, links) where links is a list of (target_id, sentence,
    after_by): after_by is True when the link directly follows "replaced/superseded/
    overridden by" in its sentence, i.e. it names the NEW note in a passive sentence.
    Frontmatter parsing is deliberately tiny (key: value lines): the bench vault
    and most Obsidian notes need nothing more, and it keeps the tool stdlib-only.
    """
    text = path.read_text(encoding="utf-8")
    fields, body = {}, text
    m = FM_RX.match(text)
    if m:
        body = text[m.end():]
        for line in m.group(1).splitlines():
            if ":" in line and not line.startswith(" "):
                k, v = line.split(":", 1)
                fields[k.strip()] = v.strip().strip('"')
    links = []
    # Split by line first, so a "# Heading" never glues onto the next sentence.
    sents = [s for line in body.splitlines() if line.strip() and not line.startswith("#")
             for s in SENT_RX.split(line.strip())]
    for sent in sents:
        by_targets = {t.strip().lower() for t in PASSIVE_LINK_RX.findall(sent)}
        for target in LINK_RX.findall(sent):
            # The sentence is stored with [[x|label]] rendered as label, so it reads as prose.
            # [[t|label]] -> label; [[t#section]] -> t (no '#' noise in the stored sentence).
            clean = LINK_RX.sub(lambda mm: mm.group(0).strip("[]").split("|")[-1].split("#")[0], sent).strip()
            tid = target.strip().lower()
            links.append((tid, clean, tid in by_targets))
    return fields, body, links


def embed_texts(texts, prefix="passage: "):
    """Embed texts with multilingual-e5-base (normalized). Returns list of lists."""
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(E5_MODEL)
    vecs = model.encode([prefix + t for t in texts], normalize_embeddings=True, batch_size=32)
    return [v.tolist() for v in vecs]


def ingest(vault_dir, store_dir, embed=True, infer_supersedes=True):
    """Rebuild the Relate store from the vault: empties the store, then loads all notes and links.

    Only top-level *.md files of vault_dir are read (no subfolders yet).
    SUPERSEDES edges: every note with frontmatter `superseded_by: "[[new]]"` (valid
    target, not itself) gets new -> note. Notes without a valid field may still get an
    edge guessed from link sentences ("replaces [[old]]") unless infer_supersedes=False.
    Output counts both sources separately (supersedes_frontmatter / supersedes_inferred).
    Contract: one store mirrors ONE vault. Ingesting a second vault into the same
    store replaces the first one's notes (both carry the same src tag); use a
    separate store_dir per vault.
    """
    t0 = time.time()
    notes = {}
    for p in sorted(Path(vault_dir).glob("*.md")):
        fields, body, links = parse_note(p)
        notes[p.stem.lower()] = (fields, body, links)
    # Refuse before touching the store: a wrong or empty vault path would otherwise
    # pass an empty note list to the rebuild and wipe the graph (panel round 7, 08.12).
    if not notes:
        raise ValueError("no top-level *.md notes in %s; store left untouched" % vault_dir)
    ids = list(notes)
    vecs = embed_texts([notes[i][0].get("title", i) + ". " + notes[i][1] for i in ids]) if embed else None

    db = relate.Database(str(store_dir))
    # Full rebuild, not an upsert: a note or link deleted from the vault must also
    # disappear from the graph, so the store is emptied before loading.
    # Only nodes this tool wrote (src = SRC) are removed; other :Note nodes and any
    # other label in a shared store are left alone (panel 08.12: a bare :Note wipe
    # deleted foreign notes). updated: 2026-12-08
    # Known contract: DETACH also drops relationships that foreign nodes drew TO our
    # notes, because the notes themselves are recreated. A shared store that needs
    # such edges must re-create them after ingest; this tool does not track them.
    db.execute("MATCH (n:Note {src: $src}) DETACH DELETE n", {"src": SRC})
    rows = []
    for n, i in enumerate(ids):
        f, body, _ = notes[i]
        row = {"id": i, "title": f.get("title", i), "type": f.get("type", ""),
               "date": f.get("date", ""), "body": body, "src": SRC}
        if vecs:
            # Own property name: the vector index covers only nodes that have it, so
            # foreign :Note vectors in a shared store never take LIMIT k slots.
            row["rvm_embedding"] = vecs[n]
        rows.append(row)
    db.execute("UNWIND $rows AS r MERGE (n:Note {id: r.id, src: r.src}) SET n += r", {"rows": rows})
    edges = [{"a": i, "b": t, "s": s, "by": by} for i in ids for t, s, by in notes[i][2]
             if t in notes and t != i]
    db.execute("UNWIND $es AS e MATCH (a:Note {id: e.a, src: $src}), (b:Note {id: e.b, src: $src}) "
               "MERGE (a)-[r:LINKS]->(b) SET r.sentence = e.s", {"es": edges, "src": SRC})
    # A link whose own sentence says the note replaces its target is also a typed
    # SUPERSEDES edge (new -> old). This is what lets the graph answer "current" vs
    # "original" without an LLM: walk the chain, take the end.
    # Only between notes of the same type: the sentence "moved the deadline for
    # [[project-x]] ..., replacing [[the earlier decision]]" names the project too,
    # and a decision never replaces a project.
    ntype = {i: notes[i][0].get("type", "") for i in ids}
    sup = []
    # Explicit first: frontmatter `superseded_by: "[[new]]"` in the OLD note is the
    # author's own statement, so it needs no word list and no same-type check (the
    # author decided). A target that is missing or the note itself is ignored.
    # updated: 2026-12-08
    fm = {}
    for i in ids:
        m = FM_LINK_RX.match(notes[i][0].get("superseded_by", ""))
        new = m.group(1).strip().lower() if m else ""
        if new in notes and new != i:
            fm[i] = new
    sup = [{"a": new, "b": old, "s": "frontmatter superseded_by"} for old, new in fm.items()]
    # Text guess, per note: a sentence-based edge is dropped when its OLD note already
    # states its replacement in frontmatter (the note speaks for itself), and kept for
    # every other note. Panel 08.12 (Codex, Grok): a vault-wide on/off switch let one
    # explicit note silently erase all guessed replacements elsewhere.
    guessed = []
    for e in (edges if infer_supersedes else []):
        if not (SUPERSEDE_RX.search(e["s"]) and not NEGATION_RX.search(e["s"])
                and ntype[e["a"]] == ntype[e["b"]]):
            continue
        # Passive voice ("was replaced by [[new]]") is written in the OLD note,
        # so the edge must point the other way: new -> old. Only the link right after
        # "by" is the new note; any other link in that sentence makes no edge.
        if PASSIVE_RX.search(e["s"]):
            if not e["by"]:
                continue
            g = {"a": e["b"], "b": e["a"], "s": e["s"]}
        else:
            g = e
        if g["b"] not in fm:
            guessed.append(g)
    # One edge per (new, old) pair, so the reported count equals the edges in the graph
    # (a note can link the same target in two sentences).
    guessed = list({(e["a"], e["b"]): e for e in reversed(guessed)}.values())
    sup += guessed
    db.execute("UNWIND $es AS e MATCH (a:Note {id: e.a, src: $src}), (b:Note {id: e.b, src: $src}) "
               "MERGE (a)-[r:SUPERSEDES]->(b) SET r.sentence = e.s", {"es": sup, "src": SRC})
    db.flush()
    # Count only our own notes: node_count() would include foreign nodes in a shared store.
    n_ours = db.execute("MATCH (n:Note {src: $src}) RETURN count(n) AS c", {"src": SRC}).data[0]["c"]
    # links = distinct (from, to) pairs, i.e. LINKS relationships in the graph; a note
    # linking the same target twice is one relationship (MERGE), not two.
    out = {"notes": n_ours, "links": len({(e["a"], e["b"]) for e in edges}),
           "supersedes": len(sup), "supersedes_frontmatter": len(fm),
           "supersedes_inferred": len(guessed),
           "seconds": round(time.time() - t0, 2)}
    db.close()
    return out


if __name__ == "__main__":
    import argparse
    import json
    ap = argparse.ArgumentParser(description="Load an Obsidian vault into a Relate store")
    ap.add_argument("vault")
    ap.add_argument("store")
    ap.add_argument("--no-embed", action="store_true")
    a = ap.parse_args()
    print(json.dumps(ingest(a.vault, a.store, embed=not a.no_embed)))
