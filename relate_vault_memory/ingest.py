# -*- coding: utf-8 -*-
"""ingest.py: turn an Obsidian vault (body [[wikilinks]]) into a Relate graph.

What it does
    Reads the top-level *.md notes of a vault folder (no subfolders) and writes one
    Relate store where (:Note {id, title, type, date, body, src, rvm_embedding}) is a
    node. A [[wikilink]] in the note BODY that points to another existing note becomes
    (:Note)-[:LINKS {sentence}]->(:Note). "# heading" lines (CommonMark ATX) are skipped;
    underlined "===" / "---" headings are read as plain text. Links to missing notes
    or to the note itself are dropped. A note whose frontmatter has
    superseded_by: "[[new]]" gets (new)-[:SUPERSEDES]->(note); a note whose frontmatter
    has supersedes: "[[old]]" gets (note)-[:SUPERSEDES]->(old).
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
# A frontmatter value counts only when it is exactly one wikilink, so prose such as
# "not [[new]]" or "see [[x]]" never becomes an edge (panel round 2, Codex).
FM_LINK_RX = re.compile(r"^\s*\[\[([^\]|#]+)(?:#[^\]|]*)?(?:\|[^\]]*)?\]\]\s*$")
# A Markdown heading: up to 3 spaces, 1-6 "#", then a space or line end. "#work" at the
# start of a line is an Obsidian tag, and its links are kept (panel round 9, Codex).
HEADING_RX = re.compile(r"^ {0,3}#{1,6}(\s|$)")
# Same shape as LINK_RX but with the label captured: [[target#section|label]].
# Rendering uses the groups, so a label keeps its own "#" ([[t|C#]] -> "C#"); the
# old split("|")/split("#") chain cut it to "C" (panel round 11, Codex).
RENDER_RX = re.compile(r"\[\[([^\]|#]+)(?:#[^\]|]*)?(?:\|([^\]]*))?\]\]")


def split_sentences(line):
    """Split one body line into sentences at ". ", "! " or "? ", never inside [[...]].

    Input: one line of text. Output: list of non-empty sentences (stripped).
    A label such as [[target|Dr. Smith]] contains ". " but is one link; cutting there
    left two halves that no longer matched LINK_RX and the link was lost (panel round 12,
    Codex). A cut is never made inside the span of a real link (a LINK_RX match); a
    bracket count was fooled by a stray "]]" earlier in the line (round 13, Codex, Grok).
    updated: 2026-12-09
    """
    spans = [(m.start(), m.end()) for m in LINK_RX.finditer(line)]
    out, start = [], 0
    for m in SENT_RX.finditer(line):
        # The gap lies inside a link such as [[t|Dr. Smith]]: not a sentence end.
        if any(a < m.start() < b for a, b in spans):
            continue
        out.append(line[start:m.start()])
        start = m.end()
    out.append(line[start:])
    return [x.strip() for x in out if x.strip()]


def parse_note(path):
    """Split one note into frontmatter fields, plain body and link sentences.

    Returns (fields, body, links) where links is a list of (target_id, sentence).
    Frontmatter parsing is deliberately tiny (key: value lines, not full YAML): the
    bench vault and most Obsidian notes need nothing more, and it keeps the tool
    stdlib-only. A value wrapped in a matching pair of '...' or "..." loses that pair;
    an unpaired quote is kept, so a broken value never looks like a clean link.
    """
    text = path.read_text(encoding="utf-8")
    fields, body = {}, text
    m = FM_RX.match(text)
    if m:
        body = text[m.end():]
        for line in m.group(1).splitlines():
            if ":" in line and not line.startswith(" "):
                k, v = line.split(":", 1)
                v = v.strip()
                # Strip one MATCHING quote pair only (panel round 8, Codex): '[[x]]' and
                # "[[x]]" both mean [[x]]; '"[[x]]' stays as is and fails the link check.
                if len(v) >= 2 and v[0] == v[-1] and v[0] in "'\"":
                    v = v[1:-1]
                fields[k.strip()] = v
    links = []
    # Split by line first, so a "# Heading" never glues onto the next sentence.
    sents = [s for line in body.splitlines() if line.strip() and not HEADING_RX.match(line)
             for s in split_sentences(line.strip())]
    for sent in sents:
        for target in LINK_RX.findall(sent):
            # The sentence is stored with [[x|label]] rendered as label, so it reads as prose.
            # [[t|label]] -> label; [[t#section]] -> t (no '#' noise in the stored sentence).
            clean = RENDER_RX.sub(lambda mm: (mm.group(2) or mm.group(1)).strip(), sent).strip()
            links.append((target.strip().lower(), clean))
    return fields, body, links


def embed_texts(texts, prefix="passage: "):
    """Embed texts with multilingual-e5-base (normalized). Returns list of lists."""
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(E5_MODEL)
    vecs = model.encode([prefix + t for t in texts], normalize_embeddings=True, batch_size=32)
    return [v.tolist() for v in vecs]


def ingest(vault_dir, store_dir, embed=True):
    """Rebuild the Relate store from the vault: empties the store, then loads all notes and links.

    Only top-level *.md files of vault_dir are read (no subfolders yet).
    SUPERSEDES edges come ONLY from frontmatter: a note with `superseded_by: "[[new]]"`
    gets new -> note, a note with `supersedes: "[[old]]"` gets note -> old (exactly one
    link, existing target, not itself). Link sentences
    are never read for replacement words: that guess was removed on 08.12 after four
    review rounds each found a new false edge in it, and on the demo vault it found
    the same 10 pairs the frontmatter already states, so it added no new edge.
    Contract: one store mirrors ONE vault. Ingesting a second vault into the same
    store replaces the first one's notes (both carry the same src tag); use a
    separate store_dir per vault.
    """
    t0 = time.time()
    notes = {}
    for p in sorted(Path(vault_dir).glob("*.md")):
        fields, body, links = parse_note(p)
        # Note ids are lowercased because [[links]] are case-insensitive. Two files that
        # differ only in case (Plan.md, plan.md on a case-sensitive disk) would collide
        # and one would silently vanish, so refuse before the store is touched (panel r5).
        if p.stem.lower() in notes:
            raise ValueError("two notes differ only in case: %s; store left untouched" % p.stem)
        notes[p.stem.lower()] = (fields, body, links)
    # Refuse before touching the store: a wrong or empty vault path would otherwise
    # pass an empty note list to the rebuild and wipe the graph (panel round 7, 08.12).
    if not notes:
        raise ValueError("no top-level *.md notes in %s; store left untouched" % vault_dir)
    ids = list(notes)
    vecs = embed_texts([notes[i][0].get("title", i) + ". " + notes[i][1] for i in ids]) if embed else None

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
    edges = [{"a": i, "b": t, "s": s} for i in ids for t, s in notes[i][2] if t in notes and t != i]
    # SUPERSEDES (new -> old) lets the graph answer "current" vs "original" without
    # an LLM: walk the chain, take the end. Source: the OLD note's own frontmatter
    # `superseded_by`, i.e. the author's statement; no type check (the author decided).
    # A missing target or a self-reference is ignored. updated: 2026-12-08
    # Both directions are read: the OLD note's `superseded_by: "[[new]]"` and the NEW
    # note's `supersedes: "[[old]]"`. On the real vault (09.12) 246 notes used the second
    # form and only 202 the first, so reading one side lost half the chains. A pair
    # stated on both sides is one edge (seen set). updated: 2026-12-09
    sup, seen = [], set()
    for i in ids:
        for key, old_side in (("superseded_by", True), ("supersedes", False)):
            m = FM_LINK_RX.match(notes[i][0].get(key, ""))
            other = m.group(1).strip().lower() if m else ""
            if other not in notes or other == i:
                continue
            new, old = (other, i) if old_side else (i, other)
            if (new, old) not in seen:
                seen.add((new, old))
                sup.append({"a": new, "b": old, "s": "frontmatter " + key})

    db = relate.Database(str(store_dir))
    # Full rebuild, not an upsert: a note or link deleted from the vault must also
    # disappear from the graph, so our notes are deleted before loading.
    # Only nodes this tool wrote (src = SRC) are removed; other :Note nodes and any
    # other label in a shared store are left alone (panel 08.12: a bare :Note wipe
    # deleted foreign notes). updated: 2026-12-08
    # Known contract: DETACH also drops relationships that foreign nodes drew TO our
    # notes, because the notes themselves are recreated. A shared store that needs
    # such edges must re-create them after ingest; this tool does not track them.
    # Delete and load are ONE transaction: if any write fails, rollback restores the
    # previous graph instead of leaving it empty or half-built (panel round 14, Codex).
    # updated: 2026-12-09
    db.begin_transaction()
    try:
        db.execute("MATCH (n:Note {src: $src}) DETACH DELETE n", {"src": SRC})
        db.execute("UNWIND $rows AS r MERGE (n:Note {id: r.id, src: r.src}) SET n += r", {"rows": rows})
        db.execute("UNWIND $es AS e MATCH (a:Note {id: e.a, src: $src}), (b:Note {id: e.b, src: $src}) "
                   "MERGE (a)-[r:LINKS]->(b) SET r.sentence = e.s", {"es": edges, "src": SRC})
        db.execute("UNWIND $es AS e MATCH (a:Note {id: e.a, src: $src}), (b:Note {id: e.b, src: $src}) "
                   "MERGE (a)-[r:SUPERSEDES]->(b) SET r.sentence = e.s", {"es": sup, "src": SRC})
        db.commit_transaction()
    except BaseException:
        db.rollback_transaction()
        db.close()
        raise
    db.flush()
    # Count only our own notes: node_count() would include foreign nodes in a shared store.
    n_ours = db.execute("MATCH (n:Note {src: $src}) RETURN count(n) AS c", {"src": SRC}).data[0]["c"]
    # links = distinct (from, to) pairs, i.e. LINKS relationships in the graph; a note
    # linking the same target twice is one relationship (MERGE), not two.
    out = {"notes": n_ours, "links": len({(e["a"], e["b"]) for e in edges}),
           "supersedes": len(sup),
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
