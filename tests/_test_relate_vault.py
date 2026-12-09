"""Test relate_vault_memory ingestion and retrieval with deterministic fake embeddings.

Written by OpenAI GPT/Codex, a different model from the code author.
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
    """Lowercase targets, render aliases, and ignore links in headings."""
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
    assert links == [("tool-x", "Built on X.")], links

    path.write_text(
        "It was replaced by [[New-One]] after [[Budget]].\n",
        encoding="utf-8",
    )
    _, _, links = ingest_module.parse_note(path)
    assert links == [
        ("new-one", "It was replaced by New-One after Budget."),
        ("budget", "It was replaced by New-One after Budget."),
    ], links


def test_ingest(context):
    """Store four notes and the frontmatter replacement in the correct direction."""
    result = context["result"]
    assert set(result) == {"notes", "links", "supersedes", "seconds"}, result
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
    assert endpoints == [
        {"source": "decision-new", "target": "decision-old"}
    ], endpoints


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


def test_wanted_types_punctuation(context):
    """Recognize a note type followed by punctuation."""
    wanted = context["memory"]._wanted_types(
        "Which tool, exactly, does it use?"
    )
    assert "tool" in wanted, wanted


def test_recall_end_to_end(context):
    """Expand a typed neighbor and resolve the current end of a replacement chain."""
    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        vault = root / "vault"
        vault.mkdir()
        notes = {
            "project-a": ("project", "", "Built on [[tool-x]]."),
            "tool-x": ("tool", "", "A tool."),
            "decision-old": (
                "decision",
                'superseded_by: "[[decision-new]]"\n',
                "The old decision.",
            ),
            "decision-new": (
                "decision",
                "",
                "This replaces [[decision-old]].",
            ),
        }
        for name, (note_type, extra_fm, body) in notes.items():
            (vault / (name + ".md")).write_text(
                f"---\ntitle: {name}\ntype: {note_type}\n"
                f"{extra_fm}---\n{body}\n",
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
            assert owned_edges == [
                {"source": "project-a", "target": "tool-y"}
            ], owned_edges

            vector_result = memory.recall("Find the foreign vector", k=10)
            assert "tool-x" not in vector_result["ranked"], vector_result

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
        notes = {
            "decision-old": (
                'superseded_by: "[[decision-new]]"\n',
                "The old decision.",
            ),
            "decision-new": ("", "This replaces [[decision-old]]."),
            "decision-detached": ("", "An unrelated decision."),
        }
        for name, (extra_fm, body) in notes.items():
            (vault / f"{name}.md").write_text(
                f"---\ntitle: {name}\ntype: decision\n"
                f"{extra_fm}---\n{body}\n",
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


def test_text_never_makes_supersedes(context):
    """Ignore replacement wording and replacement-like filenames in note bodies."""
    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        vault = root / "vault"
        vault.mkdir()
        notes = {
            "decision-old": "Old decision.",
            "decision-new": "This replaces [[decision-old]].",
            "passive-old": "This was replaced by [[decision-new]].",
            "old-replaced": "A note with replacement wording in its name.",
            "another": "See [[old-replaced]].",
        }
        for name, body in notes.items():
            (vault / f"{name}.md").write_text(
                f"---\ntype: decision\n---\n{body}\n",
                encoding="utf-8",
            )

        store = root / "store"
        result = ingest_module.ingest(vault, store, embed=False)
        assert result["supersedes"] == 0, result
        assert result["links"] == 3, result

        db = relate.Database(str(store))
        try:
            count = db.execute(
                "MATCH ()-[r:SUPERSEDES]->() RETURN count(r) AS count"
            ).data
            assert count == [{"count": 0}], count
        finally:
            db.close()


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

        db = relate.Database(str(store))
        try:
            edges = db.execute(
                "MATCH (a)-[r:SUPERSEDES]->(b) "
                "RETURN a.id AS source, b.id AS target, r.sentence AS sentence"
            ).data
            assert edges == [{
                "source": "new",
                "target": "old",
                "sentence": "frontmatter superseded_by",
            }], edges
        finally:
            db.close()


def test_frontmatter_missing_target_ignored(context):
    """Ignore missing and self targets while retaining a valid separate edge."""
    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        vault = root / "vault"
        vault.mkdir()
        notes = {
            "missing": (
                '---\ntype: decision\n'
                'superseded_by: "[[absent]]"\n---\nOld.\n'
            ),
            "self": (
                '---\ntype: decision\n'
                'superseded_by: "[[self]]"\n---\nSelf.\n'
            ),
            "old": (
                '---\ntype: decision\n'
                'superseded_by: "[[new]]"\n---\nOld.\n'
            ),
            "new": "---\ntype: decision\n---\nNew.\n",
        }
        for name, text in notes.items():
            (vault / f"{name}.md").write_text(text, encoding="utf-8")

        store = root / "store"
        result = ingest_module.ingest(vault, store, embed=False)
        assert result["supersedes"] == 1, result

        db = relate.Database(str(store))
        try:
            edges = db.execute(
                "MATCH (a)-[:SUPERSEDES]->(b) "
                "RETURN a.id AS source, b.id AS target"
            ).data
            assert edges == [{"source": "new", "target": "old"}], edges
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

        db = relate.Database(str(store))
        try:
            edges = db.execute(
                "MATCH (a)-[:SUPERSEDES]->(b) "
                "RETURN a.id AS source, b.id AS target"
            ).data
            assert edges == [{"source": "new", "target": "old"}], edges
        finally:
            db.close()


def test_fm_value_must_be_single_link(context):
    """Only exactly one wikilink in superseded_by creates a replacement edge."""
    cases = [
        ("not [[decision-new]]", 0),
        ("see [[decision-new]] later", 0),
        ("[[decision-new]] and [[decision-x]]", 0),
        ("[[decision-new]]", 1),
        ("[[decision-new|label]]", 1),
    ]
    for value, expected in cases:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            vault = root / "vault"
            vault.mkdir()
            (vault / "decision-old.md").write_text(
                "---\ntype: decision\nsuperseded_by: "
                + value
                + "\n---\nOld.\n",
                encoding="utf-8",
            )
            for name in ("decision-new", "decision-x"):
                (vault / (name + ".md")).write_text(
                    "---\ntype: decision\n---\nNote.\n",
                    encoding="utf-8",
                )
            store = root / "store"
            result = ingest_module.ingest(vault, store, embed=False)
            assert result["supersedes"] == expected, (value, result)

            db = relate.Database(str(store))
            try:
                edges = db.execute(
                    "MATCH (a)-[:SUPERSEDES]->(b) "
                    "RETURN a.id AS source, b.id AS target"
                ).data
                expected_edges = (
                    [{"source": "decision-new", "target": "decision-old"}]
                    if expected else []
                )
                assert edges == expected_edges, (value, edges)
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
    """Match demo replacement edges to the frontmatter in the source files."""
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
                expected.add(
                    (field.group(1).strip().lower(), path.stem.lower())
                )

    assert len(expected) == 10, expected
    with tempfile.TemporaryDirectory() as temp_dir:
        store = Path(temp_dir) / "store"
        result = ingest_module.ingest(vault, store, embed=False)
        assert result["notes"] == 202, result
        assert result["supersedes"] == 10, result
        assert result["links"] == 930, result

        db = relate.Database(str(store))
        try:
            edges = db.execute(
                "MATCH (a)-[:SUPERSEDES]->(b) "
                "RETURN a.id AS source, b.id AS target"
            ).data
            assert len(edges) == 10, edges
            assert {(e["source"], e["target"]) for e in edges} == expected, edges
            links = db.execute(
                "MATCH ()-[r:LINKS]->() RETURN count(r) AS count"
            ).data
            assert links == [{"count": 930}], links
        finally:
            db.close()


def test_crlf_note_frontmatter(context):
    """CRLF frontmatter is parsed and produces a new-to-old SUPERSEDES edge."""
    with tempfile.TemporaryDirectory() as tmp:
        vault = Path(tmp) / "vault"
        store = Path(tmp) / "store"
        vault.mkdir()

        old = vault / "decision-old.md"
        old.write_bytes(
            b'---\r\ntype: decision\r\nsuperseded_by: "[[decision-new]]"\r\n'
            b'---\r\nOld decision.\r\n'
        )
        (vault / "decision-new.md").write_bytes(
            b"---\r\ntype: decision\r\n---\r\nNew decision.\r\n"
        )

        fields, _, _ = ingest_module.parse_note(old)
        assert fields["type"] == "decision"
        assert fields["superseded_by"] == "[[decision-new]]"

        result = ingest_module.ingest(vault, store, embed=False)
        assert result["supersedes"] == 1

        db = relate.Database(str(store))
        try:
            edges = db.execute(
                "MATCH (a:Note)-[:SUPERSEDES]->(b:Note) "
                "RETURN a.id AS source, b.id AS target"
            ).data
            assert len(edges) == 1
            assert edges[0]["source"] == "decision-new"
            assert edges[0]["target"] == "decision-old"
        finally:
            db.close()


def test_case_collision_refused(context):
    """Case-colliding note names must leave the existing store untouched."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        first = root / "first"
        colliding = root / "colliding"
        store = root / "store"
        first.mkdir()
        colliding.mkdir()
        (first / "original.md").write_text("Original note.", encoding="utf-8")
        (colliding / "plan-a.md").write_text("First plan.", encoding="utf-8")
        (colliding / "plan-b.md").write_text("Second plan.", encoding="utf-8")

        ingest_module.ingest(first, store, embed=False)

        class NotePath:
            def __init__(self, path, stem):
                self.path = path
                self.stem = stem

            def read_text(self, encoding):
                return self.path.read_text(encoding=encoding)

            def __lt__(self, other):
                return self.path.name < other.path.name

        class VaultPath:
            def __init__(self, path):
                self.path = Path(path)

            def glob(self, pattern):
                assert pattern == "*.md"
                return [
                    NotePath(self.path / "plan-a.md", "Plan"),
                    NotePath(self.path / "plan-b.md", "plan"),
                ]

        original_path = ingest_module.Path
        try:
            ingest_module.Path = VaultPath
            try:
                ingest_module.ingest(colliding, store, embed=False)
            except ValueError:
                pass
            else:
                raise AssertionError("case-colliding note names were accepted")
        finally:
            ingest_module.Path = original_path

        db = relate.Database(str(store))
        try:
            rows = db.execute(
                "MATCH (n:Note {src: $src}) RETURN n.id AS id",
                {"src": ingest_module.SRC},
            ).data
            assert len(rows) == 1
            assert rows[0]["id"] == "original"
        finally:
            db.close()


def test_indented_heading_skipped(context):
    """Indented headings do not create links, but ordinary text does."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        vault = root / "vault"
        vault.mkdir()
        note = vault / "source.md"
        note.write_text("  # See [[target]]\nPlain [[other]] text.\n", encoding="utf-8")
        (vault / "target.md").write_text("Target.\n", encoding="utf-8")
        (vault / "other.md").write_text("Other.\n", encoding="utf-8")

        _, _, links = ingest_module.parse_note(note)
        assert links == [("other", "Plain other text.")]

        store = root / "store"
        result = ingest_module.ingest(vault, store, embed=False)
        assert result["links"] == 1

        db = relate.Database(str(store))
        try:
            edges = db.execute(
                "MATCH (a:Note)-[r:LINKS]->(b:Note) "
                "RETURN a.id AS source, b.id AS target, r.sentence AS sentence"
            ).data
            assert len(edges) == 1
            assert edges[0]["source"] == "source"
            assert edges[0]["target"] == "other"
            assert edges[0]["sentence"] == "Plain other text."
        finally:
            db.close()


def test_frontmatter_quotes(context):
    """Only matching quote pairs around a frontmatter wikilink are removed."""
    cases = [
        ('"[[decision-new]]"', 1),
        ("'[[decision-new]]'", 1),
        ("[[decision-new]]", 1),
        ('"[[decision-new]]', 0),
        ("'[[decision-new]]\"", 0),
    ]

    for raw, expected in cases:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            vault = root / "vault"
            vault.mkdir()
            old = vault / "decision-old.md"
            old.write_text(
                f"---\ntype: decision\nsuperseded_by: {raw}\n---\n",
                encoding="utf-8",
            )
            (vault / "decision-new.md").write_text(
                "---\ntype: decision\n---\n",
                encoding="utf-8",
            )

            if raw == "'[[decision-new]]'":
                fields, _, _ = ingest_module.parse_note(old)
                assert fields["superseded_by"] == "[[decision-new]]"

            result = ingest_module.ingest(vault, root / "store", embed=False)
            assert result["supersedes"] == expected, raw


def test_tag_line_keeps_links(context):
    """Keep links on tag and seven-hash lines while skipping headings."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "note.md"
        path.write_text(
            "#work see [[target]].\n"
            "## Heading [[hidden]]\n"
            "#### Deep [[deep]]\n"
            "####### seven [[seven]]\n",
            encoding="utf-8",
        )
        _, _, links = ingest_module.parse_note(path)
        assert [target for target, _ in links] == ["target", "seven"]


def test_link_label_render(context):
    """Render labels and omit sections while preserving link targets."""
    with tempfile.TemporaryDirectory() as tmp:
        note = Path(tmp) / "note.md"
        note.write_text(
            "Uses [[lang-x|C#]] and [[tool-y#setup]] and "
            "[[tool-z#part|Z tool]] and [[tool-w|]].",
            encoding="utf-8",
        )
        _, _, links = ingest_module.parse_note(note)

    assert [target for target, _ in links] == [
        "lang-x", "tool-y", "tool-z", "tool-w"
    ]
    assert all(
        sentence == "Uses C# and tool-y and Z tool and tool-w."
        for _, sentence in links
    )


def test_split_inside_link(context):
    """Keep punctuation inside wikilinks and retain the final sentence."""
    assert ingest_module.split_sentences(
        "See [[target|Dr. Smith]]. Next one! Last? [[a]] end."
    ) == ["See [[target|Dr. Smith]].", "Next one!", "Last?", "[[a]] end."]

    with tempfile.TemporaryDirectory() as tmp:
        note = Path(tmp) / "note.md"
        note.write_text("See [[target|Dr. Smith]]. Then [[other]].", encoding="utf-8")
        _, _, links = ingest_module.parse_note(note)
        assert links == [
            ("target", "See Dr. Smith."),
            ("other", "Then other."),
        ]


def test_split_stray_brackets(context):
    """Stray closing brackets must not split sentences inside wikilinks."""
    assert ingest_module.split_sentences(
        "Use ]] carefully. See [[target|Dr. Smith]] today."
    ) == ["Use ]] carefully.", "See [[target|Dr. Smith]] today."]

    assert ingest_module.split_sentences(
        "]] See [[target|Dr. Smith]]. Next."
    ) == ["]] See [[target|Dr. Smith]].", "Next."]

    with tempfile.TemporaryDirectory() as tmp:
        note = Path(tmp) / "note.md"
        note.write_text(
            "Use ]] carefully. See [[target|Dr. Smith]] today.\n",
            encoding="utf-8",
        )
        _, _, links = ingest_module.parse_note(note)
        assert links == [("target", "See Dr. Smith today.")]


def test_failed_load_rolls_back(context):
    """A failed rebuild restores the previous notes and their link."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        vault_a = root / "vault-a"
        vault_b = root / "vault-b"
        store = root / "store"
        vault_a.mkdir()
        vault_b.mkdir()
        (vault_a / "note-a.md").write_text("See [[note-b]].", encoding="utf-8")
        (vault_a / "note-b.md").write_text("Note B.", encoding="utf-8")
        (vault_b / "note-c.md").write_text("Note C.", encoding="utf-8")

        ingest_module.ingest(vault_a, store, embed=False)
        real_database = relate.Database

        class FailingDatabase:
            def __init__(self, *args, **kwargs):
                self.db = real_database(*args, **kwargs)

            def execute(self, query, *args, **kwargs):
                if "MERGE (a)-[r:LINKS]" in query:
                    raise RuntimeError("injected link load failure")
                return self.db.execute(query, *args, **kwargs)

            def __getattr__(self, name):
                return getattr(self.db, name)

        try:
            ingest_module.relate.Database = FailingDatabase
            try:
                ingest_module.ingest(vault_b, store, embed=False)
            except RuntimeError as exc:
                assert str(exc) == "injected link load failure"
            else:
                raise AssertionError("Expected the rebuild to fail")
        finally:
            ingest_module.relate.Database = real_database

        db = real_database(str(store))
        try:
            ids = {row["id"] for row in db.execute(
                "MATCH (n:Note) RETURN n.id AS id"
            ).data}
            links = {(row["a"], row["b"]) for row in db.execute(
                "MATCH (a:Note)-[:LINKS]->(b:Note) RETURN a.id AS a, b.id AS b"
            ).data}
            assert ids == {"note-a", "note-b"}
            assert ("note-a", "note-b") in links
        finally:
            db.close()


def test_foreign_rvm_embedding_excluded(context):
    """Foreign vectors must not crowd owned notes out of recall results."""
    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        vault = root / "vault"
        vault.mkdir()
        (vault / "ours-1.md").write_text("First note.\n", encoding="utf-8")
        (vault / "ours-2.md").write_text("Second note.\n", encoding="utf-8")
        store = root / "store"
        question = "Find our notes"
        query_vector = vector("query: " + question)

        ingest_module.ingest(vault, store, embed=False)

        db = relate.Database(str(store))
        try:
            db.execute(
                "MATCH (n:Note) SET n.rvm_embedding = $embedding",
                {"embedding": [-value for value in query_vector]},
            )
            for i in range(1, 4):
                db.execute(
                    "CREATE (:Note {id: $id, src: $src, rvm_embedding: $embedding})",
                    {
                        "id": f"foreign-{i}",
                        "src": "someone-else",
                        "embedding": query_vector,
                    },
                )
            db.flush()
        finally:
            db.close()

        memory = Memory(store, model=FakeModel())
        try:
            result = memory.recall(question, k=2)
            assert not any(nid.startswith("foreign") for nid in result["ranked"]), result
            assert set(result["ranked"]) == {"ours-1", "ours-2"}, result
        finally:
            memory.close()


def main():
    """Build the isolated vault, run every case, and return a failure status."""
    cases = (
        test_parse_note,
        test_ingest,
        test_reingest_after_delete,
        test_section_link_render,
        test_wipe_keeps_foreign_nodes,
        test_time_intent,
        test_time_intent_whole_words,
        test_chain_end,
        test_wanted_types,
        test_wanted_types_punctuation,
        test_foreign_rvm_embedding_excluded,
        test_failed_load_rolls_back,
        test_split_stray_brackets,
        test_split_inside_link,
        test_link_label_render,
        test_tag_line_keeps_links,
        test_frontmatter_quotes,
        test_indented_heading_skipped,
        test_case_collision_refused,
        test_crlf_note_frontmatter,
        test_recall_end_to_end,
        test_recall_time_none_without_chain,
        test_wipe_keeps_foreign_note,
        test_foreign_note_isolated,
        test_foreign_vectors_do_not_crowd_limit,
        test_chain_ignores_foreign_supersedes,
        test_empty_vault_keeps_store,
        test_text_never_makes_supersedes,
        test_frontmatter_superseded_by,
        test_frontmatter_missing_target_ignored,
        test_frontmatter_ignores_type,
        test_fm_value_must_be_single_link,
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
                "",
                "The goal is to deliver the project. It is built on [[tool-x|X]].",
            ),
            "tool-x": ("tool", "", "The tool is written in Rust."),
            "decision-old": (
                "decision",
                'superseded_by: "[[decision-new]]"\n',
                "We set the deadline for [[project-a|A]] to 1 May.",
            ),
            "decision-new": (
                "decision",
                "",
                "We moved the deadline for [[project-a|A]] to 9 June, "
                "replacing [[decision-old|the earlier decision]].",
            ),
        }
        try:
            for name, (note_type, extra_fm, body) in notes.items():
                (vault / (name + ".md")).write_text(
                    f"---\ntitle: {name}\ntype: {note_type}\n"
                    f"{extra_fm}---\n{body}\n",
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
