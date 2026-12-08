# -*- coding: utf-8 -*-
"""ingest.py: turn an Obsidian vault (body [[wikilinks]]) into a Relate graph.

What it does
    Reads every *.md note in a vault folder, and writes one Relate store where
    (:Note {id, title, type, date, body, embedding}) is a node and every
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
# Words that mark "this note replaces the linked one". Fixed list, chosen before the run.
SUPERSEDE_RX = re.compile(r"\b(replac(es|ing|ed)|supersed(es|ing|ed)|overrid(es|ing))\b", re.I)


def parse_note(path):
    """Split one note into frontmatter fields, plain body and link sentences.

    Returns (fields, body, links) where links is a list of (target_id, sentence).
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
        for target in LINK_RX.findall(sent):
            # The sentence is stored with [[x|label]] rendered as label, so it reads as prose.
            clean = LINK_RX.sub(lambda mm: mm.group(0).split("|")[-1].strip("[]"), sent).strip()
            links.append((target.strip().lower(), clean))
    return fields, body, links


def embed_texts(texts, prefix="passage: "):
    """Embed texts with multilingual-e5-base (normalized). Returns list of lists."""
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(E5_MODEL)
    vecs = model.encode([prefix + t for t in texts], normalize_embeddings=True, batch_size=32)
    return [v.tolist() for v in vecs]


def ingest(vault_dir, store_dir, embed=True):
    """Build (or rebuild) the Relate store from the vault. Idempotent: MERGE everywhere."""
    t0 = time.time()
    notes = {}
    for p in sorted(Path(vault_dir).glob("*.md")):
        fields, body, links = parse_note(p)
        notes[p.stem.lower()] = (fields, body, links)
    ids = list(notes)
    vecs = embed_texts([notes[i][0].get("title", i) + ". " + notes[i][1] for i in ids]) if embed else None

    db = relate.Database(str(store_dir))
    rows = []
    for n, i in enumerate(ids):
        f, body, _ = notes[i]
        row = {"id": i, "title": f.get("title", i), "type": f.get("type", ""),
               "date": f.get("date", ""), "body": body}
        if vecs:
            row["embedding"] = vecs[n]
        rows.append(row)
    db.execute("UNWIND $rows AS r MERGE (n:Note {id: r.id}) SET n += r", {"rows": rows})
    edges = [{"a": i, "b": t, "s": s} for i in ids for t, s in notes[i][2] if t in notes and t != i]
    db.execute("UNWIND $es AS e MATCH (a:Note {id: e.a}), (b:Note {id: e.b}) "
               "MERGE (a)-[r:LINKS]->(b) SET r.sentence = e.s", {"es": edges})
    # A link whose own sentence says the note replaces its target is also a typed
    # SUPERSEDES edge (new -> old). This is what lets the graph answer "current" vs
    # "original" without an LLM: walk the chain, take the end.
    # Only between notes of the same type: the sentence "moved the deadline for
    # [[project-x]] ..., replacing [[the earlier decision]]" names the project too,
    # and a decision never replaces a project.
    ntype = {i: notes[i][0].get("type", "") for i in ids}
    sup = [e for e in edges if SUPERSEDE_RX.search(e["s"]) and ntype[e["a"]] == ntype[e["b"]]]
    db.execute("UNWIND $es AS e MATCH (a:Note {id: e.a}), (b:Note {id: e.b}) "
               "MERGE (a)-[r:SUPERSEDES]->(b) SET r.sentence = e.s", {"es": sup})
    db.flush()
    out = {"notes": db.node_count(), "links": len(edges), "supersedes": len(sup),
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
