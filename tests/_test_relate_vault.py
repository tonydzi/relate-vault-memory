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
    """Lowercase targets, render aliases, and exclude heading link sentences."""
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
