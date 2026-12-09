"""Exercise the vault graph, JSON-RPC server, and CLI without downloading an embedding model.

Machine: MacStudioM4 · Agent: Codex
"""

from array import array
from contextlib import closing, contextmanager, redirect_stdout
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

import relate

# Running this file directly puts tests/, rather than the repo root, on sys.path.
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from relate_vault_memory.__main__ import main as cli_main
from relate_vault_memory.graph_tools import GraphTools
from relate_vault_memory.ingest import ingest
from relate_vault_memory.mcp_server import Server, serve
from relate_vault_memory.retrieve import Memory


MARCH = "decision-2026-03-02-rate-limit"
JUNE = "decision-2026-06-18-rate-limit"
OCTOBER = "decision-2026-10-05-rate-limit"
INCIDENT = "incident-2026-06-14-db-overload"
RUNBOOK = "runbook-api-throttling"
STALE_REFERENCES = [
    {
        "note": "postmortem-2026-11-02-sdk-retries",
        "cites": JUNE,
        "replaced_by": OCTOBER,
        "sentence": f"The SDK backs off at 40 requests per second because it was tuned to {JUNE}.",
    },
    {
        "note": RUNBOOK,
        "cites": JUNE,
        "replaced_by": OCTOBER,
        "sentence": f"Check the key's request rate against the limit in {JUNE}.",
    },
]


@contextmanager
def temporary_graph(notes, *, embed=False):
    """Write a small vault and open its temporary Relate store."""
    with tempfile.TemporaryDirectory() as tmp:
        vault = Path(tmp) / "vault"
        vault.mkdir()
        for name, markdown in notes.items():
            (vault / f"{name}.md").write_text(markdown, encoding="utf-8")
        store = Path(tmp) / "store"
        ingest(vault, store, embed=embed)
        with closing(GraphTools(store)) as graph:
            yield graph


def test_history_follows_replacement_edges():
    """Replacement history follows the edges even when dates run backward."""
    notes = {
        "Original": '---\ndate: 2026-05-01\nsuperseded_by: "[[Replacement]]"\n---\nFirst policy.\n',
        "Replacement": "---\ndate: 2026-04-01\n---\nRevised policy.\n",
    }
    expected = [
        ("original", "2026-05-01", "replacement"),
        ("replacement", "2026-04-01", None),
    ]
    with temporary_graph(notes) as graph:
        for query in ("ORIGINAL", "RePlAcEmEnT"):
            history = graph.history(query)
            actual = [(row["id"], row["date"], row["replaced_by"]) for row in history]
            assert actual == expected, (query, actual)


def test_history_standalone_and_unknown(store):
    """A standalone note has one history row and an unknown ID has none."""
    with closing(GraphTools(store)) as graph:
        history = graph.history("PERSON-TOMAS-REYES")
        assert history == [{
            "id": "person-tomas-reyes",
            "title": "Tomas Reyes",
            "date": "",
            "replaced_by": None,
        }], history
        history = graph.history("unknown-note")
        assert history == [], history


def twelve_version_notes():
    """Build a policy fixture with eleven successive replacements."""
    versions = [f"v{number}" for number in range(1, 13)]
    notes = {}
    for number, version in enumerate(versions, start=1):
        frontmatter = f"date: 2026-01-{number:02d}\n"
        if number < len(versions):
            frontmatter += f'superseded_by: "[[{versions[number]}]]"\n'
        notes[version] = f"---\n{frontmatter}---\nPolicy version {number}.\n"
    return notes


def test_history_and_as_of_twelve_versions():
    """History returns all twelve versions in order and the latest is in force afterward."""
    notes = twelve_version_notes()
    with temporary_graph(notes) as graph:
        history = graph.history("v1")
        result = graph.as_of("v1", "2026-01-13")
    assert [row["id"] for row in history] == list(notes), history
    active = result["in_force"]
    assert active is not None and active["id"] == "v12", result


def test_recall_current_across_twelve_versions():
    """Current recall promotes v12 when the closest vector belongs to v1."""
    query_vector = [1.0, 0.0, 0.0]
    other_vector = [0.0, 1.0, 0.0]

    def embed_notes(texts):
        return [query_vector if text.startswith("v1. ") else other_vector for text in texts]

    class QueryModel:
        def encode(self, texts, normalize_embeddings=True):
            return [array("d", query_vector) for _ in texts]

    with patch("relate_vault_memory.ingest.embed_texts", side_effect=embed_notes):
        with temporary_graph(twelve_version_notes(), embed=True) as graph:
            memory = Memory(None, model=QueryModel(), db=graph.db)
            seed = memory.recall("What is the policy?", k=1)
            assert seed["ranked"] == ["v1"], seed
            current = memory.recall("What is the current policy?", k=1)
    assert current["ranked"] == ["v12"], current
    assert current["time"] == "current", current


def test_note_metadata_and_unknown(store):
    """Note lookup returns stored metadata for mixed-case IDs and None for missing IDs."""
    with closing(GraphTools(store)) as graph:
        note = graph.note(INCIDENT.upper())
        assert note == {
            "id": INCIDENT,
            "title": "Incident: database overload (2026-06-14)",
            "type": "incident",
            "date": "2026-06-14",
        }, note
        note = graph.note("unknown-note")
        assert note is None, note


def test_as_of_date_boundaries(store):
    """A version takes effect on its date and stays in force until replaced."""
    dates = [
        ("2026-03-01", None),
        ("2026-03-02", MARCH),
        ("2026-06-17", MARCH),
        ("2026-06-18", JUNE),
        ("2026-10-04", JUNE),
        ("2026-10-05", OCTOBER),
        ("2026-11-02", OCTOBER),
    ]
    with closing(GraphTools(store)) as graph:
        for date, expected_id in dates:
            result = graph.as_of(JUNE, date)
            assert [row["id"] for row in result["chain"]] == [MARCH, JUNE, OCTOBER], result
            active = result["in_force"]
            if expected_id is None:
                assert active is None, (date, result)
            else:
                assert active is not None and active["id"] == expected_id, (date, result)


def test_why_sentences_and_direction(store):
    """The real path gives each sentence and preserves link direction against traversal."""
    with closing(GraphTools(store)) as graph:
        result = graph.why(INCIDENT, RUNBOOK, max_hops=2)
        reverse = graph.why(RUNBOOK, INCIDENT, max_hops=2)
    assert result == {
        "path": [INCIDENT, JUNE, RUNBOOK],
        "because": [
            {
                "from": JUNE,
                "to": INCIDENT,
                "sentence": "After the June database overload the limit dropped to 40 requests per second per key.",
            },
            {
                "from": RUNBOOK,
                "to": JUNE,
                "sentence": f"Check the key's request rate against the limit in {JUNE}.",
            },
        ],
    }, result
    assert reverse == {
        "path": [RUNBOOK, JUNE, INCIDENT],
        "because": list(reversed(result["because"])),
    }, reverse


def test_why_hop_limit(store):
    """A two-link path cannot be returned with a one-link budget."""
    with closing(GraphTools(store)) as graph:
        result = graph.why(INCIDENT, RUNBOOK, max_hops=1)
    assert result is None, result


def test_why_skips_index_shortcut():
    """Skip the index shortcut and return the expected clean path even with a tie."""
    notes = {
        "source": "See [[first-step]].\n",
        "contents": "---\ntype: index\n---\nSee [[source]] and [[target]].\n",
        "first-step": "See [[second-step]].\n",
        "second-step": "See [[target]].\n",
        "target": "The destination.\n",
    }
    expected = ["source", "first-step", "second-step", "target"]
    with temporary_graph(notes) as graph:
        result = graph.why("source", "target", max_hops=2)
        assert result is None, result
        result = graph.why("source", "target", max_hops=3)
    assert result is not None, result
    assert result["path"] == expected, result

    # A second clean route leaves the first route first in lexicographic order.
    notes["source"] += "Alternatively see [[third-step]].\n"
    notes["third-step"] = "See [[fourth-step]].\n"
    notes["fourth-step"] = "See [[target]].\n"
    with temporary_graph(notes) as graph:
        result = graph.why("source", "target", max_hops=3)
    assert result is not None, result
    assert result["path"] == expected, result


def test_stale_ops_vault(store):
    """Flag only the runbook and postmortem among the operations notes."""
    with closing(GraphTools(store)) as graph:
        result = graph.stale()
    # Exact equality also excludes the historical notes, FAQ, and replacing decisions.
    assert result == STALE_REFERENCES, result


def test_stale_undated_reference():
    """An undated note that still cites an old decision is flagged."""
    notes = {
        "old": '---\ndate: 2026-01-01\nsuperseded_by: "[[new]]"\n---\nOld policy.\n',
        "new": "---\ndate: 2026-02-01\n---\nReplaces [[old]].\n",
        "checklist": "Follow [[old|the original policy]].\n",
    }
    with temporary_graph(notes) as graph:
        result = graph.stale()
    assert result == [{
        "note": "checklist",
        "cites": "old",
        "replaced_by": "new",
        "sentence": "Follow the original policy.",
    }], result


def test_stale_ignores_replaced_citing_note():
    """Only a living undated note is flagged for citing a replaced policy."""
    notes = {
        "policy-old": '---\nsuperseded_by: "[[policy-new]]"\n---\nOld policy.\n',
        "policy-new": "New policy.\n",
        "draft-old": '---\nsuperseded_by: "[[draft-new]]"\n---\nFollow [[policy-old]].\n',
        "draft-new": "Follow [[policy-new]].\n",
    }
    with tempfile.TemporaryDirectory() as tmp:
        vault = Path(tmp) / "vault"
        vault.mkdir()
        for name, markdown in notes.items():
            (vault / f"{name}.md").write_text(markdown, encoding="utf-8")
        store = Path(tmp) / "store"
        ingest(vault, store, embed=False)
        with closing(GraphTools(store)) as graph:
            result = graph.stale()
        assert result == [], result

        (vault / "checklist.md").write_text("Follow [[policy-old]].\n", encoding="utf-8")
        ingest(vault, store, embed=False)
        with closing(GraphTools(store)) as graph:
            result = graph.stale()
        assert result == [{
            "note": "checklist",
            "cites": "policy-old",
            "replaced_by": "policy-new",
            "sentence": "Follow policy-old.",
        }], result


def test_stale_uses_latest_replacement_and_ignores_same_chain():
    """Only the undated checklist is flagged, with the third version as its replacement."""
    notes = {
        "v1": '---\ndate: 2026-01-01\nsuperseded_by: "[[v2]]"\n---\nFirst policy.\n',
        "v2": '---\ndate: 2026-02-01\nsuperseded_by: "[[v3]]"\n---\nSecond policy.\n',
        "v3": "---\ndate: 2026-03-01\n---\nCompare with [[v1]].\n",
        "checklist": "Follow [[v1]].\n",
    }
    with temporary_graph(notes) as graph:
        result = graph.stale()
    assert result == [{
        "note": "checklist",
        "cites": "v1",
        "replaced_by": "v3",
        "sentence": "Follow v1.",
    }], result


def test_mcp_initialize_and_list(store):
    """Initialization reports the protocol and server identity and lists all five tools."""
    server = Server(store)
    with closing(server.tools):
        response = server.handle({"jsonrpc": "2.0", "id": 0, "method": "initialize"})
        assert response["jsonrpc"] == "2.0" and response["id"] == 0, response
        result = response["result"]
        assert result["protocolVersion"] == "2025-06-18", result
        assert result["serverInfo"]["name"] == "relate-vault-memory", result
        assert result["serverInfo"]["version"], result
        response = server.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
        names = sorted(tool["name"] for tool in response["result"]["tools"])
    assert names == ["vault_as_of", "vault_history", "vault_links", "vault_recall", "vault_stale", "vault_why"], names


def test_mcp_initialize_negotiates_protocol(store):
    """Initialization echoes a supported version and offers the current version otherwise."""
    server = Server(store)
    with closing(server.tools):
        for requested, expected in (("2024-11-05", "2024-11-05"), ("2099-01-01", "2025-06-18")):
            response = server.handle({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"protocolVersion": requested},
            })
            assert response["result"]["protocolVersion"] == expected, (requested, response)


def test_mcp_bad_arguments(store):
    """Missing required tool arguments produce a tool error inside a successful RPC reply."""
    server = Server(store)
    with closing(server.tools):
        response = server.handle({
            "jsonrpc": "2.0",
            "id": "bad-args",
            "method": "tools/call",
            "params": {"name": "vault_as_of", "arguments": {"id": JUNE}},
        })
    assert response["jsonrpc"] == "2.0" and response["id"] == "bad-args", response
    assert "error" not in response and response["result"]["isError"] is True, response


def test_mcp_serve_json_lines(store):
    """The stdio loop suppresses notifications and continues after parse and method errors."""
    stdin = io.StringIO(
        '{"jsonrpc":"2.0","method":"notifications/initialized"}\n'
        'not json\n'
        '{"jsonrpc":"2.0","id":4,"method":"unknown-method"}\n'
        '{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"vault_stale"}}\n'
    )
    stdout = io.StringIO()
    serve(store, stdin=stdin, stdout=stdout)
    replies = [json.loads(line) for line in stdout.getvalue().splitlines()]
    assert [reply["id"] for reply in replies] == [None, 4, 5], replies
    assert all(reply["jsonrpc"] == "2.0" for reply in replies), replies
    assert replies[0]["error"]["code"] == -32700, replies[0]
    assert replies[1]["error"]["code"] == -32601, replies[1]
    result = replies[2]["result"]
    assert result["isError"] is False, result
    content, = result["content"]
    assert content["type"] == "text", content
    assert json.loads(content["text"]) == STALE_REFERENCES, content


def test_mcp_serve_rejects_non_object_requests(store):
    """Each non-object JSON line gets an invalid-request error and ping still succeeds."""
    stdin = io.StringIO('[]\nnull\n3\n{"jsonrpc":"2.0","id":4,"method":"ping"}\n')
    stdout = io.StringIO()
    serve(store, stdin=stdin, stdout=stdout)
    replies = [json.loads(line) for line in stdout.getvalue().splitlines()]
    assert [reply["id"] for reply in replies] == [None, None, None, 4], replies
    assert all(reply["jsonrpc"] == "2.0" for reply in replies), replies
    assert [reply["error"]["code"] for reply in replies[:3]] == [-32600] * 3, replies
    assert replies[3] == {"jsonrpc": "2.0", "id": 4, "result": {}}, replies


def test_mcp_serve_handles_non_object_params(store):
    """Malformed params leave the stdio loop alive through the following ping."""
    stdin = io.StringIO(
        '{"jsonrpc":"2.0","id":1,"method":"initialize","params":[1]}\n'
        '{"jsonrpc":"2.0","id":2,"method":"tools/call","params":"x"}\n'
        '{"jsonrpc":"2.0","id":3,"method":"ping"}\n'
    )
    stdout = io.StringIO()
    serve(store, stdin=stdin, stdout=stdout)
    replies = [json.loads(line) for line in stdout.getvalue().splitlines()]
    assert [reply["id"] for reply in replies] == [1, 2, 3], replies
    assert all(reply["jsonrpc"] == "2.0" and "error" not in reply for reply in replies), replies
    assert replies[0]["result"]["protocolVersion"] == "2025-06-18", replies[0]
    assert replies[1]["result"]["isError"] is True, replies[1]
    assert replies[2] == {"jsonrpc": "2.0", "id": 3, "result": {}}, replies[2]


def test_cli_stale(store):
    """The stale CLI command exits successfully and writes the expected JSON."""
    stdout = io.StringIO()
    with redirect_stdout(stdout):
        status = cli_main(["stale", str(store)])
    assert status == 0, status
    assert json.loads(stdout.getvalue()) == STALE_REFERENCES, stdout.getvalue()


def test_cli_wrong_arg_count(store):
    """The CLI returns status 2 for missing and extra arguments."""
    for args in (["stale"], ["stale", str(store), "extra"]):
        with redirect_stdout(io.StringIO()):
            status = cli_main(args)
        assert status == 2, (args, status)


def test_cli_ingest_requires_store():
    """The no-embed flag cannot stand in for the required store directory."""
    with tempfile.TemporaryDirectory() as tmp:
        vault = Path(tmp) / "vault"
        vault.mkdir()
        (vault / "policy.md").write_text("Example policy.\n", encoding="utf-8")
        store = Path(tmp) / "store"
        # Isolate any relative store path the CLI accidentally accepts.
        original_dir = Path.cwd()
        try:
            os.chdir(tmp)
            with redirect_stdout(io.StringIO()):
                missing_status = cli_main(["ingest", str(vault), "--no-embed"])
                valid_status = cli_main(["ingest", str(vault), str(store), "--no-embed"])
            flag_path_exists = Path("--no-embed").exists()
        finally:
            os.chdir(original_dir)
        assert (missing_status, flag_path_exists) == (2, False), (missing_status, flag_path_exists)
        assert valid_status == 0, valid_status


def test_cli_ingest_validates_flags_and_skips_embedding():
    """Reject an unknown flag and a missing vault, then ingest without embeddings."""
    with tempfile.TemporaryDirectory() as tmp:
        vault = Path(tmp) / "vault"
        vault.mkdir()
        (vault / "policy.md").write_text("Example policy.\n", encoding="utf-8")
        store = Path(tmp) / "store"
        # A regression that enables embedding still runs offline and writes a real vector.
        with patch("relate_vault_memory.ingest.embed_texts", return_value=[[1.0, 0.0, 0.0]]):
            with redirect_stdout(io.StringIO()):
                for args in (
                    ["ingest", str(vault), str(store), "--bogus"],
                    ["ingest", "--no-embed", str(store)],
                ):
                    status = cli_main(args)
                    assert status == 2, (args, status)
                    assert not store.exists(), store
                status = cli_main(["ingest", str(vault), str(store), "--no-embed"])
        assert status == 0, status
        assert store.is_dir(), store
        with closing(relate.Database(str(store))) as db:
            notes = db.execute("MATCH (n:Note) RETURN n.id AS id").data
            embedded = db.execute(
                "MATCH (n:Note) WHERE n.rvm_embedding IS NOT NULL RETURN count(n) AS count"
            ).data
        assert notes == [{"id": "policy"}], notes
        assert embedded == [{"count": 0}], embedded


def main():
    """Build the fixture store, run every case, and report a failing exit status."""
    failures = 0
    with tempfile.TemporaryDirectory() as tmp:
        store = Path(tmp) / "store"
        try:
            ingest(ROOT / "examples" / "ops-vault", store, embed=False)
        except Exception as exc:
            print(f"FAIL setup: {type(exc).__name__}: {exc}")
            return 1

        # Each case receives only the fixture it needs; small vaults build their own stores.
        cases = [
            (test_history_follows_replacement_edges, ()),
            (test_history_standalone_and_unknown, (store,)),
            (test_history_and_as_of_twelve_versions, ()),
            (test_recall_current_across_twelve_versions, ()),
            (test_note_metadata_and_unknown, (store,)),
            (test_as_of_date_boundaries, (store,)),
            (test_why_sentences_and_direction, (store,)),
            (test_why_hop_limit, (store,)),
            (test_why_skips_index_shortcut, ()),
            (test_stale_ops_vault, (store,)),
            (test_stale_undated_reference, ()),
            (test_stale_ignores_replaced_citing_note, ()),
            (test_stale_uses_latest_replacement_and_ignores_same_chain, ()),
            (test_mcp_initialize_and_list, (store,)),
            (test_mcp_initialize_negotiates_protocol, (store,)),
            (test_mcp_bad_arguments, (store,)),
            (test_mcp_serve_json_lines, (store,)),
            (test_mcp_serve_rejects_non_object_requests, (store,)),
            (test_mcp_serve_handles_non_object_params, (store,)),
            (test_cli_stale, (store,)),
            (test_cli_wrong_arg_count, (store,)),
            (test_cli_ingest_requires_store, ()),
            (test_cli_ingest_validates_flags_and_skips_embedding, ()),
        ]
        for case, args in cases:
            try:
                case(*args)
            except Exception as exc:
                failures += 1
                print(f"FAIL {case.__name__}: {type(exc).__name__}: {exc}")
            else:
                print(f"PASS {case.__name__}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
