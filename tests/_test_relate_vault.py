"""Test relate_vault_memory ingestion and retrieval with deterministic fake embeddings.

Written by OpenAI GPT, a different model from the code author.
Covers relate_vault_memory.ingest and relate_vault_memory.retrieve.
Updated: 2026-12-08.
"""
import hashlib
import importlib
import math
from pathlib import Path
import re
import sys
import tempfile
import traceback

import relate

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

ingest_module = importlib.import_module("relate_vault_memory.ingest")
from relate_vault_memory.retrieve import Memory


def vector(text):
    """Create a stable, normalized eight-dimensional vector from words."""
    values = [0.0] * 8
    for word in re.findall(r"\w+", text.lower()):
        digest = hashlib.sha256(word.encode("utf-8")).digest()
        values[digest[0] % 8] += 1.0 if digest[1] % 2 else -1.0
    norm = math.sqrt(sum(value * value for value in values))
    return [value / norm for value in values] if norm else [1.0] + [0.0] * 7


def fake_embed_texts(texts, prefix="passage: "):
    """Replace the embedding model with deterministic vectors."""
    return [vector(prefix + text) for text in texts]


class FakeVector:
    """Provide the small part of an array's interface used by Memory."""

    def __init__(self, values):
        self.values = values

    def tolist(self):
        return list(self.values)


class FakeModel:
    """Provide deterministic embeddings without importing an embedding model."""

    def encode(self, texts, normalize_embeddings=True):
        assert normalize_embeddings is True
        return [FakeVector(vector(text)) for text in texts]


def test_parse_note(context):
    """Lowercase targets, render aliases, and mark only links directly after by."""
    path = context["vault"] / "parse-case.txt"
    path.write_text(
        "---\ntype: project\n---\n"
        "# Heading [[Hidden|heading label]]\n"
        "Built on [[Tool-X|X]].\n",
        encoding="utf-8",
    )
    fields, body, links = ingest_module.parse_note(path)
    assert fields["type"] == "project"
    assert "# Heading" in body
    assert links == [("tool-x", "Built on X.", False)], links

    path.write_text(
        "It was replaced by [[New-One]] after [[Budget]].\n",
        encoding="utf-8",
    )
    _, _, links = ingest_module.parse_note(path)
    assert links == [
        ("new-one", "It was replaced by New-One after Budget.", True),
        ("budget", "It was replaced by New-One after Budget.", False),
    ], links


def test_ingest(context):
    """Store exactly four notes and only the decision-to-decision replacement."""
    result = context["result"]
    assert result["notes"] == 4, result
    assert result["supersedes"] == 1, result

    db = context["memory"].db
    count = db.execute(
        "MATCH ()-[r:SUPERSEDES]->() RETURN count(r) AS count"
    ).data
    assert count == [{"count": 1}], count
    endpoints = db.execute(
        "MATCH (a:Note)-[r:SUPERSEDES]->(b:Note) "
        "RETURN a.id AS source, b.id AS target"
    ).data
    assert endpoints == [{"source": "decision-new", "target": "decision-old"}], endpoints


def test_reingest_after_delete(context):
    """Remove deleted notes and their replacement edges on reingestion."""
    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        vault = root / "vault"
        vault.mkdir()
        for source in context["vault"].glob("*.md"):
            (vault / source.name).write_text(
                source.read_text(encoding="utf-8"), encoding="utf-8"
            )
        store = root / "store"
        ingest_module.ingest(vault, store)
        (vault / "decision-new.md").unlink()
        ingest_module.ingest(vault, store)

        memory = Memory(store, model=FakeModel())
        try:
            nodes = memory.db.execute(
                "MATCH (n:Note) RETURN count(n) AS count"
            ).data
            supersedes = memory.db.execute(
                "MATCH ()-[r:SUPERSEDES]->() RETURN count(r) AS count"
            ).data
            assert nodes == [{"count": 3}], nodes
            assert supersedes == [{"count": 0}], supersedes
        finally:
            memory.close()


def test_section_link_render(context):
    """Store the note name without the section in a link sentence."""
    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        vault = root / "vault"
        vault.mkdir()
        (vault / "source.md").write_text(
            "See [[tool-x#setup]].", encoding="utf-8"
        )
        (vault / "tool-x.md").write_text("Tool.", encoding="utf-8")
        store = root / "store"
        ingest_module.ingest(vault, store)

        memory = Memory(store, model=FakeModel())
        try:
            sentences = memory.db.execute(
                "MATCH (a:Note)-[r:LINKS]->(b:Note) "
                "RETURN r.sentence AS sentence"
            ).data
            assert sentences == [{"sentence": "See tool-x."}], sentences
        finally:
            memory.close()


def test_passive_voice_direction(context):
    """Point a passive replacement edge from the new decision to the old one."""
    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        vault = root / "vault"
        vault.mkdir()
        (vault / "decision-a.md").write_text(
            "---\ntype: decision\n---\n"
            "Set the budget to 5. This was replaced by [[decision-b]].\n",
            encoding="utf-8",
        )
        (vault / "decision-b.md").write_text(
            "---\ntype: decision\n---\nSet the budget to 9.\n",
            encoding="utf-8",
        )
        store = root / "store"
        ingest_module.ingest(vault, store)

        memory = Memory(store, model=FakeModel())
        try:
            endpoints = memory.db.execute(
                "MATCH (a)-[r:SUPERSEDES]->(b) "
                "RETURN a.id AS source, b.id AS target"
            ).data
            assert endpoints == [
                {"source": "decision-b", "target": "decision-a"}
            ], endpoints
            assert memory._chain_end("decision-a", "current") == "decision-b"
        finally:
            memory.close()


def test_wipe_keeps_foreign_nodes(context):
    """Preserve nodes outside the Note label when rebuilding a shared store."""
    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        store = root / "store"
        db = relate.Database(str(store))
        try:
            db.execute("CREATE (:Other {k: 1})")
            db.flush()
        finally:
            db.close()

        ingest_module.ingest(context["vault"], store)

        db = relate.Database(str(store))
        try:
            count = db.execute(
                "MATCH (o:Other) RETURN count(o) AS count"
            ).data
            assert count == [{"count": 1}], count
        finally:
            db.close()


def test_time_intent(context):
    """Recognize current and original questions and leave unrelated ones alone."""
    memory = context["memory"]
    assert memory._time_intent("What is the current deadline?") == "current"
    assert memory._time_intent("What was originally set?") == "original"
    assert memory._time_intent("Who leads it?") is None


def test_time_intent_whole_words(context):
    """Match time intent only when its keywords are whole words."""
    memory = context["memory"]
    assert memory._time_intent("Who knows this?") is None
    assert memory._time_intent("Is this concurrent?") is None
    assert memory._time_intent("What is unknown?") is None
    assert memory._time_intent("What is the deadline now?") == "current"


def test_chain_end(context):
    """Walk both directions of a replacement chain and reject isolated notes."""
    memory = context["memory"]
    assert memory._chain_end("decision-old", "current") == "decision-new"
    assert memory._chain_end("decision-new", "original") == "decision-old"
    assert memory._chain_end("tool-x", "current") is None
    assert memory._chain_end("tool-x", "original") is None


def test_wanted_types(context):
    """Find both note types named as words in a question."""
    wanted = context["memory"]._wanted_types("which tool powers project a")
    assert {"tool", "project"} <= wanted, wanted


def test_supersede_regex(context):
    """Match replacement verbs without matching unrelated word fragments."""
    regex = ingest_module.SUPERSEDE_RX
    for word in ("replacing", "supersedes", "overrides"):
        assert regex.search(word), word
    for word in ("replica", "place"):
        assert not regex.search(word), word


def test_recall_end_to_end(context):
    """Expand a typed neighbor and resolve the current end of a replacement chain."""
    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        vault = root / "vault"
        vault.mkdir()
        notes = {
            "project-a": ("project", "Built on [[tool-x]]."),
            "tool-x": ("tool", "A tool."),
            "decision-old": ("decision", "The old decision."),
            "decision-new": ("decision", "This replaces [[decision-old]]."),
        }
        for name, (note_type, body) in notes.items():
            (vault / (name + ".md")).write_text(
                f"---\ntitle: {name}\ntype: {note_type}\n---\n{body}\n",
                encoding="utf-8",
            )

        vectors = {
            "project-a": [1.0, 0.0, 0.0],
            "tool-x": [0.0, 1.0, 0.0],
            "decision-old": [0.0, 0.0, 1.0],
            "decision-new": [-1.0, 0.0, 0.0],
        }

        class QueryModel(FakeModel):
            """Return vectors that select the intended seed for each question."""

            def encode(self, texts, normalize_embeddings=True):
                assert normalize_embeddings is True
                return [
                    FakeVector(
                        vectors["decision-old"]
                        if "current" in text
                        else vectors["project-a"]
                    )
                    for text in texts
                ]

        original_embed = ingest_module.embed_texts
        try:
            ingest_module.embed_texts = lambda texts, prefix="passage: ": [
                vectors[text.split(".", 1)[0]] for text in texts
            ]
            store = root / "store"
            ingest_module.ingest(vault, store, embed=True)
        finally:
            ingest_module.embed_texts = original_embed

        memory = Memory(store, model=QueryModel())
        try:
            typed = memory.recall("Which tool powers this project?", k=2)
            assert typed["ranked"][:2] == ["project-a", "tool-x"], typed
            assert typed["time"] is None, typed
            assert any(
                hop["seed"] == "project-a" and hop["id"] == "tool-x"
                for hop in typed["hops"]
            ), typed

            current = memory.recall("What is the current decision?", k=2)
            assert current["ranked"][0] == "decision-new", current
            assert current["time"] == "current", current
        finally:
            memory.close()


def test_recall_time_none_without_chain(context):
    """Leave time unresolved when the top seed has no replacement chain."""
    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        vault = root / "vault"
        vault.mkdir()
        (vault / "alone.md").write_text(
            "---\ntitle: alone\ntype: project\n---\nA standalone note.\n",
            encoding="utf-8",
        )
        original_embed = ingest_module.embed_texts
        try:
            ingest_module.embed_texts = fake_embed_texts
            store = root / "store"
            ingest_module.ingest(vault, store, embed=True)
        finally:
            ingest_module.embed_texts = original_embed

        memory = Memory(store, model=FakeModel())
        try:
            result = memory.recall("What is currently happening?", k=1)
            assert result["ranked"] == ["alone"], result
            assert result["time"] is None, result
        finally:
            memory.close()


def test_wipe_keeps_foreign_note(context):
    """Keep an unowned Note and its foreign relationship across re-ingestion."""
    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        vault = root / "vault"
        vault.mkdir()
        (vault / "ours.md").write_text(
            "---\ntitle: ours\ntype: project\n---\nOur note.\n",
            encoding="utf-8",
        )
        store = root / "store"
        db = relate.Database(str(store))
        try:
            db.execute(
                "CREATE (o:Other {id: 'foreign-owner'})"
                "-[:KEEPS]->(n:Note {id: 'foreign-note'})"
            )
            db.flush()
        finally:
            db.close()

        ingest_module.ingest(vault, store, embed=False)
        result = ingest_module.ingest(vault, store, embed=False)
        assert result["notes"] == 1, result

        db = relate.Database(str(store))
        try:
            foreign = db.execute(
                "MATCH (o:Other {id: 'foreign-owner'})-[:KEEPS]->"
                "(n:Note {id: 'foreign-note'}) "
                "RETURN o.id AS owner, n.id AS note"
            ).data
            assert foreign == [
                {"owner": "foreign-owner", "note": "foreign-note"}
            ], foreign
            notes = db.execute(
                "MATCH (n:Note) RETURN count(n) AS count"
            ).data
            assert notes == [{"count": 2}], notes
        finally:
            db.close()


def test_foreign_note_isolated(context):
    """Keep foreign notes out of ingestion edges and both recall paths."""
    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        vault = root / "vault"
        vault.mkdir()
        (vault / "project-a.md").write_text(
            "---\ntitle: project-a\ntype: project\n---\n"
            "Built on [[tool-x]] and [[tool-y]].\n",
            encoding="utf-8",
        )
        (vault / "tool-y.md").write_text(
            "---\ntitle: tool-y\ntype: tool\n---\nA tool.\n",
            encoding="utf-8",
        )
        vectors = {
            "project-a": [1.0, 0.0, 0.0],
            "tool-y": [0.0, 1.0, 0.0],
            "foreign": [0.0, 0.0, 1.0],
        }
        store = root / "store"
        db = relate.Database(str(store))
        try:
            db.execute(
                "CREATE (:Note {id: 'tool-x', type: 'tool', embedding: $v})",
                {"v": vectors["foreign"]},
            )
            # Duplicate both endpoints to exercise each side of the edge MATCH.
            db.execute("CREATE (:Note {id: 'project-a', type: 'project'})")
            db.execute("CREATE (:Note {id: 'tool-y', type: 'tool'})")
            db.flush()
        finally:
            db.close()

        original_embed = ingest_module.embed_texts
        try:
            ingest_module.embed_texts = lambda texts, prefix="passage: ": [
                vectors[text.split(".", 1)[0]] for text in texts
            ]
            ingest_module.ingest(vault, store, embed=True)
        finally:
            ingest_module.embed_texts = original_embed

        class QueryModel(FakeModel):
            """Select the foreign vector or the project for a typed question."""

            def encode(self, texts, normalize_embeddings=True):
                assert normalize_embeddings is True
                return [
                    FakeVector(
                        vectors["project-a"]
                        if "tool" in text.lower()
                        else vectors["foreign"]
                    )
                    for text in texts
                ]

        memory = Memory(store, model=QueryModel())
        try:
            foreign = memory.db.execute(
                "MATCH (n:Note {id: 'tool-x'}) "
                "WHERE n.src IS NULL RETURN count(n) AS count"
            ).data
            assert foreign == [{"count": 1}], foreign

            foreign_edges = memory.db.execute(
                "MATCH (a:Note)-[r:LINKS]->(b:Note) "
                "WHERE a.src IS NULL OR b.src IS NULL "
                "RETURN a.id AS source, b.id AS target"
            ).data
            assert foreign_edges == [], foreign_edges

            owned_edges = memory.db.execute(
                "MATCH (a:Note {src: $src})-[:LINKS]->(b:Note {src: $src}) "
                "RETURN a.id AS source, b.id AS target",
                {"src": ingest_module.SRC},
            ).data
            assert owned_edges == [{"source": "project-a", "target": "tool-y"}], owned_edges

            vector_result = memory.recall("Find the foreign vector", k=10)
            assert "tool-x" not in vector_result["ranked"], vector_result

            # A shared store can already contain cross-owner edges independently
            # of ingestion; recall must filter the neighbor on its own.
            memory.db.execute(
                "MATCH (a:Note {id: 'project-a', src: $src}), "
                "(b:Note {id: 'tool-x'}) "
                "WHERE b.src IS NULL "
                "CREATE (a)-[:LINKS {sentence: 'Foreign link.'}]->(b)",
                {"src": ingest_module.SRC},
            )
            typed = memory.recall("Which tool powers this project?", k=10)
            assert typed["ranked"][0] == "project-a", typed
            assert "tool-y" in typed["ranked"], typed
            assert "tool-x" not in typed["ranked"], typed
        finally:
            memory.close()


def test_foreign_vectors_do_not_crowd_limit(context):
    """Foreign embedding properties must not occupy owned vector search slots."""
    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        vault = root / "vault"
        vault.mkdir()
        (vault / "ours.md").write_text("Our note.\n", encoding="utf-8")
        store = root / "store"
        query_vector = [1.0, 0.0, 0.0]

        db = relate.Database(str(store))
        try:
            for i in range(5):
                db.execute(
                    "CREATE (:Note {id: $id, embedding: $embedding})",
                    {"id": f"foreign-{i}", "embedding": query_vector},
                )
            db.flush()
        finally:
            db.close()

        original_embed = ingest_module.embed_texts
        try:
            ingest_module.embed_texts = lambda texts, prefix="passage: ": [
                [0.0, 1.0, 0.0] for _ in texts
            ]
            ingest_module.ingest(vault, store, embed=True)
        finally:
            ingest_module.embed_texts = original_embed

        class QueryModel(FakeModel):
            """Return the exact vector stored on each foreign note."""

            def encode(self, texts, normalize_embeddings=True):
                assert normalize_embeddings is True
                return [FakeVector(query_vector) for _ in texts]

        memory = Memory(store, model=QueryModel())
        try:
            result = memory.recall("Find our note", k=1)
            assert result["ranked"] == ["ours"], result
        finally:
            memory.close()


def test_chain_ignores_foreign_supersedes(context):
    """Ignore foreign edges and paths when finding owned chain endpoints."""
    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        vault = root / "vault"
        vault.mkdir()
        for name, body in (
            ("decision-old", "The old decision."),
            ("decision-new", "This replaces [[decision-old]]."),
            ("decision-detached", "An unrelated decision."),
        ):
            (vault / f"{name}.md").write_text(
                f"---\ntitle: {name}\ntype: decision\n---\n{body}\n",
                encoding="utf-8",
            )

        store = root / "store"
        original_embed = ingest_module.embed_texts
        try:
            ingest_module.embed_texts = lambda texts, prefix="passage: ": [
                [1.0, 0.0, 0.0] for _ in texts
            ]
            ingest_module.ingest(vault, store, embed=True)
        finally:
            ingest_module.embed_texts = original_embed

        memory = Memory(store, model=FakeModel())
        try:
            memory.db.execute(
                "MATCH (old:Note {id: 'decision-old', src: $src}), "
                "(new:Note {id: 'decision-new', src: $src}), "
                "(detached:Note {id: 'decision-detached', src: $src}) "
                "CREATE (foreign:Note {id: 'foreign-newer', type: 'decision'}), "
                "(foreign)-[:SUPERSEDES]->(new), "
                "(old)-[:SUPERSEDES]->(foreign), "
                "(foreign)-[:SUPERSEDES]->(detached)",
                {"src": ingest_module.SRC},
            )
            assert memory._chain_end("decision-old", "current") == "decision-new"
            assert memory._chain_end("decision-new", "original") == "decision-old"
        finally:
            memory.close()


def test_empty_vault_keeps_store(context):
    """Reject empty and missing vaults without deleting the existing note."""
    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        vault = root / "vault"
        vault.mkdir()
        (vault / "ours.md").write_text("Our note.\n", encoding="utf-8")
        store = root / "store"
        ingest_module.ingest(vault, store, embed=False)

        empty = root / "empty"
        empty.mkdir()
        for path in (empty, root / "missing"):
            try:
                ingest_module.ingest(path, store, embed=False)
            except ValueError:
                pass
            else:
                raise AssertionError(f"Expected ValueError for {path}")

            db = relate.Database(str(store))
            try:
                notes = db.execute(
                    "MATCH (n:Note {id: 'ours', src: $src}) "
                    "RETURN count(n) AS count",
                    {"src": ingest_module.SRC},
                ).data
                assert notes == [{"count": 1}], notes
            finally:
                db.close()


def test_negated_replace_no_supersedes(context):
    """Create a replacement edge only for the affirmative decision."""
    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        vault = root / "vault"
        vault.mkdir()
        notes = {
            "decision-old": "The old decision.",
            "decision-a": "This never replaces [[decision-old]].",
            "decision-b": "It hasn't superseded [[decision-old]].",
            "decision-c": "This replaces [[decision-old]].",
        }
        for name, body in notes.items():
            (vault / f"{name}.md").write_text(
                f"---\ntype: decision\n---\n{body}\n",
                encoding="utf-8",
            )

        store = root / "store"
        result = ingest_module.ingest(vault, store, embed=False)
        assert result["supersedes"] == 1, result

        db = relate.Database(str(store))
        try:
            edges = db.execute(
                "MATCH (a)-[r:SUPERSEDES]->(b) "
                "RETURN a.id AS source, b.id AS target"
            ).data
            assert edges == [
                {"source": "decision-c", "target": "decision-old"}
            ], edges
        finally:
            db.close()


def test_negation_each_form(context):
    """Reject each negated replacement while accepting an affirmative control."""
    sentences = (
        "This is not overriding [[decision-old]].",
        "This never replaces [[decision-old]].",
        "It hasn't superseded [[decision-old]].",
        "This no longer replaces [[decision-old]].",
    )
    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        for index, sentence in enumerate(
            (*sentences, "This replaces [[decision-old]].")
        ):
            vault = root / f"vault-{index}"
            vault.mkdir()
            (vault / "decision-old.md").write_text(
                "---\ntype: decision\n---\nThe old decision.\n",
                encoding="utf-8",
            )
            (vault / "decision-x.md").write_text(
                f"---\ntype: decision\n---\n{sentence}\n",
                encoding="utf-8",
            )
            result = ingest_module.ingest(
                vault, root / f"store-{index}", embed=False
            )
            expected = 0 if index < len(sentences) else 1
            assert result["supersedes"] == expected, (sentence, result)
            assert ingest_module.SUPERSEDE_RX.search(sentence), sentence


def test_wanted_types_punctuation(context):
    """Recognize a note type followed by punctuation."""
    wanted = context["memory"]._wanted_types(
        "Which tool, exactly, does it use?"
    )
    assert "tool" in wanted, wanted


def test_frontmatter_superseded_by(context):
    """Create a new-to-old edge from frontmatter without replacement words."""
    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        vault = root / "vault"
        vault.mkdir()
        (vault / "old.md").write_text(
            '---\ntype: decision\nsuperseded_by: "[[new]]"\n---\nOld.\n',
            encoding="utf-8",
        )
        (vault / "new.md").write_text(
            "---\ntype: decision\n---\nNew.\n", encoding="utf-8"
        )
        store = root / "store"
        result = ingest_module.ingest(vault, store, embed=False)
        assert result["supersedes"] == 1, result
        assert result["supersedes_frontmatter"] == 1, result
        assert result["supersedes_inferred"] == 0, result

        db = relate.Database(str(store))
        try:
            edges = db.execute(
                "MATCH (a)-[:SUPERSEDES]->(b) "
                "RETURN a.id AS source, b.id AS target"
            ).data
            assert edges == [{"source": "new", "target": "old"}], edges
        finally:
            db.close()


def test_mixed_vault_per_note(context):
    """Keep text inference for other notes when one note has frontmatter."""
    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        vault = root / "vault"
        vault.mkdir()
        notes = {
            "old-fm": '---\ntype: decision\nsuperseded_by: "[[new-fm]]"\n---\nOld.\n',
            "new-fm": "---\ntype: decision\n---\nNew.\n",
            "old-text": "---\ntype: decision\n---\nOld.\n",
            "new-text": "---\ntype: decision\n---\nThis replaces [[old-text]].\n",
        }
        for name, text in notes.items():
            (vault / f"{name}.md").write_text(text, encoding="utf-8")

        store = root / "store"
        result = ingest_module.ingest(vault, store, embed=False)
        assert result["supersedes"] == 2, result
        assert result["supersedes_frontmatter"] == 1, result
        assert result["supersedes_inferred"] == 1, result

        db = relate.Database(str(store))
        try:
            edges = db.execute(
                "MATCH (a)-[:SUPERSEDES]->(b) "
                "RETURN a.id AS source, b.id AS target"
            ).data
            assert len(edges) == 2, edges
            assert {(e["source"], e["target"]) for e in edges} == {
                ("new-fm", "old-fm"),
                ("new-text", "old-text"),
            }, edges
        finally:
            db.close()


def test_text_dropped_for_explicit_note(context):
    """Prefer the old note's explicit replacement over a conflicting text guess."""
    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        vault = root / "vault"
        vault.mkdir()
        notes = {
            "old": '---\ntype: decision\nsuperseded_by: "[[a]]"\n---\nOld.\n',
            "a": "---\ntype: decision\n---\nA.\n",
            "b": "---\ntype: decision\n---\nThis replaces [[old]].\n",
        }
        for name, text in notes.items():
            (vault / f"{name}.md").write_text(text, encoding="utf-8")

        store = root / "store"
        result = ingest_module.ingest(vault, store, embed=False)
        assert result["supersedes"] == 1, result
        assert result["supersedes_frontmatter"] == 1, result
        assert result["supersedes_inferred"] == 0, result

        db = relate.Database(str(store))
        try:
            edges = db.execute(
                "MATCH (a)-[:SUPERSEDES]->(b) "
                "RETURN a.id AS source, b.id AS target"
            ).data
            assert edges == [{"source": "a", "target": "old"}], edges
        finally:
            db.close()


def test_frontmatter_missing_target_ignored(context):
    """Ignore missing and self targets while retaining a separate text edge."""
    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        vault = root / "vault"
        vault.mkdir()
        notes = {
            "missing": '---\ntype: decision\nsuperseded_by: "[[absent]]"\n---\nOld.\n',
            "self": '---\ntype: decision\nsuperseded_by: "[[self]]"\n---\nSelf.\n',
            "old": "---\ntype: decision\n---\nOld.\n",
            "new": "---\ntype: decision\n---\nThis replaces [[old]].\n",
        }
        for name, text in notes.items():
            (vault / f"{name}.md").write_text(text, encoding="utf-8")

        store = root / "store"
        result = ingest_module.ingest(vault, store, embed=False)
        assert result["supersedes"] == 1, result
        assert result["supersedes_frontmatter"] == 0, result
        assert result["supersedes_inferred"] == 1, result

        db = relate.Database(str(store))
        try:
            edges = db.execute(
                "MATCH (a)-[:SUPERSEDES]->(b) "
                "RETURN a.id AS source, b.id AS target"
            ).data
            assert edges == [{"source": "new", "target": "old"}], edges
        finally:
            db.close()


def test_force_frontmatter_only(context):
    """Disable text inference while retaining valid frontmatter edges."""
    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        vault = root / "vault"
        vault.mkdir()
        notes = {
            "old-fm": '---\ntype: decision\nsuperseded_by: "[[new-fm]]"\n---\nOld.\n',
            "new-fm": "---\ntype: decision\n---\nNew.\n",
            "old-text": "---\ntype: decision\n---\nOld.\n",
            "new-text": "---\ntype: decision\n---\nThis replaces [[old-text]].\n",
        }
        for name, text in notes.items():
            (vault / f"{name}.md").write_text(text, encoding="utf-8")

        store = root / "store"
        result = ingest_module.ingest(
            vault, store, embed=False, infer_supersedes=False
        )
        assert result["supersedes"] == 1, result
        assert result["supersedes_frontmatter"] == 1, result
        assert result["supersedes_inferred"] == 0, result

        db = relate.Database(str(store))
        try:
            edges = db.execute(
                "MATCH (a)-[:SUPERSEDES]->(b) "
                "RETURN a.id AS source, b.id AS target"
            ).data
            assert edges == [{"source": "new-fm", "target": "old-fm"}], edges
        finally:
            db.close()


def test_frontmatter_ignores_type(context):
    """Create an explicit frontmatter edge even when note types differ."""
    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        vault = root / "vault"
        vault.mkdir()
        (vault / "old.md").write_text(
            '---\ntype: decision\nsuperseded_by: "[[new]]"\n---\nOld.\n',
            encoding="utf-8",
        )
        (vault / "new.md").write_text(
            "---\ntype: project\n---\nNew.\n", encoding="utf-8"
        )

        store = root / "store"
        result = ingest_module.ingest(vault, store, embed=False)
        assert result["supersedes"] == 1, result
        assert result["supersedes_frontmatter"] == 1, result
        assert result["supersedes_inferred"] == 0, result

        db = relate.Database(str(store))
        try:
            edges = db.execute(
                "MATCH (a)-[:SUPERSEDES]->(b) "
                "RETURN a.id AS source, b.id AS target"
            ).data
            assert edges == [{"source": "new", "target": "old"}], edges
        finally:
            db.close()


def test_links_count_unique(context):
    """Count repeated links to the same target as one graph relationship."""
    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        vault = root / "vault"
        vault.mkdir()
        (vault / "source.md").write_text(
            "First see [[target]]. Then see [[target]] again.\n",
            encoding="utf-8",
        )
        (vault / "target.md").write_text("Target.\n", encoding="utf-8")

        store = root / "store"
        result = ingest_module.ingest(vault, store, embed=False)
        assert result["links"] == 1, result

        db = relate.Database(str(store))
        try:
            edges = db.execute(
                "MATCH (a)-[:LINKS]->(b) "
                "RETURN a.id AS source, b.id AS target"
            ).data
            assert edges == [{"source": "source", "target": "target"}], edges
        finally:
            db.close()


def test_demo_vault_all_frontmatter(context):
    """Match demo supersession edges to the frontmatter in the source files."""
    vault = Path(__file__).resolve().parent.parent / "demo-vault"
    expected = set()
    for path in vault.glob("*.md"):
        text = path.read_text(encoding="utf-8")
        frontmatter = re.match(r"\A---\r?\n(.*?)\r?\n---\r?\n", text, re.S)
        if frontmatter:
            field = re.search(
                r'(?m)^superseded_by:\s*"?\[\[([^\]|#]+)'
                r'(?:#[^\]|]*)?(?:\|[^\]]*)?\]\]"?\s*$',
                frontmatter.group(1),
            )
            if field:
                expected.add((field.group(1).strip().lower(), path.stem.lower()))

    assert len(expected) == 10, expected
    with tempfile.TemporaryDirectory() as temp_dir:
        store = Path(temp_dir) / "store"
        result = ingest_module.ingest(vault, store, embed=False)
        assert result["notes"] == 202, result
        assert result["supersedes"] == 10, result
        assert result["supersedes_frontmatter"] == 10, result
        assert result["supersedes_inferred"] == 0, result

        db = relate.Database(str(store))
        try:
            edges = db.execute(
                "MATCH (a)-[:SUPERSEDES]->(b) "
                "RETURN a.id AS source, b.id AS target"
            ).data
            assert len(edges) == 10, edges
            assert {(e["source"], e["target"]) for e in edges} == expected, edges
        finally:
            db.close()


def test_guessed_pair_counted_once(context):
    """Count repeated inferred replacements of the same note only once."""
    import tempfile
    from pathlib import Path

    import relate

    from relate_vault_memory.ingest import ingest

    with tempfile.TemporaryDirectory() as tmp:
        vault = Path(tmp) / "vault"
        store = Path(tmp) / "store"
        vault.mkdir()
        (vault / "decision-old.md").write_text(
            "---\ntype: decision\n---\nOld decision.\n", encoding="utf-8"
        )
        (vault / "decision-new.md").write_text(
            "---\ntype: decision\n---\n"
            "This replaces [[decision-old]]. "
            "It also supersedes [[decision-old]].\n",
            encoding="utf-8",
        )

        result = ingest(vault, store, embed=False)

        assert result["supersedes"] == 1
        assert result["supersedes_inferred"] == 1

        db = relate.Database(str(store))
        try:
            count = db.execute(
                "MATCH ()-[r:SUPERSEDES]->() RETURN count(r) AS c"
            ).data[0]["c"]
            assert count == 1
        finally:
            db.close()


def test_fm_value_must_be_single_link(context):
    """Only a single wikilink in superseded_by creates a frontmatter edge."""
    cases = [
        ("not [[decision-new]]", 0),
        ("see [[decision-new]] later", 0),
        ("[[decision-new]] and [[decision-x]]", 0),
        ("[[decision-new]]", 1),
        ("[[decision-new|label]]", 1),
    ]
    for value, expected in cases:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            vault = root / "vault"
            vault.mkdir()
            (vault / "decision-old.md").write_text(
                "---\ntype: decision\nsuperseded_by: " + value + "\n---\nOld.\n",
                encoding="utf-8",
            )
            for name in ("decision-new", "decision-x"):
                (vault / (name + ".md")).write_text(
                    "---\ntype: decision\n---\nNote.\n",
                    encoding="utf-8",
                )
            result = ingest_module.ingest(vault, root / "store", embed=False)
            assert result["supersedes_frontmatter"] == expected, (value, result)


def test_passive_only_link_after_by(context):
    """A passive replacement links only the note immediately after by."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        vault = root / "vault"
        vault.mkdir()
        (vault / "decision-old.md").write_text(
            "---\ntype: decision\n---\n"
            "After [[decision-budget]] this was replaced by [[decision-new]].\n",
            encoding="utf-8",
        )
        for name in ("decision-budget", "decision-new"):
            (vault / (name + ".md")).write_text(
                "---\ntype: decision\n---\nNote.\n",
                encoding="utf-8",
            )
        store = root / "store"
        result = ingest_module.ingest(vault, store, embed=False)
        assert result["supersedes"] == 1, result

        db = relate.Database(str(store))
        try:
            rows = db.execute(
                "MATCH (a:Note)-[:SUPERSEDES]->(b:Note) "
                "RETURN a.id AS source, b.id AS target"
            ).data
            edges = [(row["source"], row["target"]) for row in rows]
            assert edges == [("decision-new", "decision-old")], edges
            assert all("decision-budget" not in edge for edge in edges), edges
        finally:
            db.close()


def main():
    """Build the isolated vault, run every case, and return a failure status."""
    cases = (
        test_parse_note,
        test_ingest,
        test_reingest_after_delete,
        test_section_link_render,
        test_passive_voice_direction,
        test_wipe_keeps_foreign_nodes,
        test_time_intent,
        test_time_intent_whole_words,
        test_chain_end,
        test_wanted_types,
        test_supersede_regex,
        test_recall_end_to_end,
        test_recall_time_none_without_chain,
        test_wipe_keeps_foreign_note,
        test_foreign_note_isolated,
        test_foreign_vectors_do_not_crowd_limit,
        test_chain_ignores_foreign_supersedes,
        test_empty_vault_keeps_store,
        test_negated_replace_no_supersedes,
        test_negation_each_form,
        test_wanted_types_punctuation,
        test_fm_value_must_be_single_link,
        test_passive_only_link_after_by,
        test_guessed_pair_counted_once,
        test_frontmatter_superseded_by,
        test_mixed_vault_per_note,
        test_text_dropped_for_explicit_note,
        test_frontmatter_missing_target_ignored,
        test_force_frontmatter_only,
        test_frontmatter_ignores_type,
        test_links_count_unique,
        test_demo_vault_all_frontmatter,
    )
    failures = 0
    original_embed_texts = ingest_module.embed_texts
    memory = None
    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        vault = root / "vault"
        vault.mkdir()
        notes = {
            "project-a": (
                "project",
                "The goal is to deliver the project. It is built on [[tool-x|X]].",
            ),
            "tool-x": ("tool", "The tool is written in Rust."),
            "decision-old": (
                "decision",
                "We set the deadline for [[project-a|A]] to 1 May.",
            ),
            "decision-new": (
                "decision",
                "We moved the deadline for [[project-a|A]] to 9 June, "
                "replacing [[decision-old|the earlier decision]].",
            ),
        }
        try:
            for name, (note_type, body) in notes.items():
                (vault / (name + ".md")).write_text(
                    f"---\ntitle: {name}\ntype: {note_type}\n---\n{body}\n",
                    encoding="utf-8",
                )
            ingest_module.embed_texts = fake_embed_texts
            store = root / "store"
            result = ingest_module.ingest(vault, store)
            memory = Memory(store, model=FakeModel())
            context = {"vault": vault, "result": result, "memory": memory}
            for case in cases:
                try:
                    case(context)
                    print(f"PASS {case.__name__}")
                except Exception:
                    failures += 1
                    print(f"FAIL {case.__name__}")
                    traceback.print_exc()
        except Exception:
            failures += 1
            print("FAIL setup")
            traceback.print_exc()
        finally:
            ingest_module.embed_texts = original_embed_texts
            if memory is not None:
                memory.close()
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
