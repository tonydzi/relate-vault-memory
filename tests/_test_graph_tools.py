"""Exercise the vault graph, JSON-RPC server, and CLI without embeddings.

Machine: MacStudioM4 · Agent: Codex
"""

from contextlib import closing, contextmanager, redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile

# Running this file directly puts tests/, rather than the repo root, on sys.path.
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from relate_vault_memory.__main__ import main as cli_main
from relate_vault_memory.graph_tools import GraphTools
from relate_vault_memory.ingest import ingest
from relate_vault_memory.mcp_server import Server, serve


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
def temporary_graph(notes):
    """Write a small vault and open its temporary Relate store."""
    with tempfile.TemporaryDirectory() as tmp:
        vault = Path(tmp) / "vault"
        vault.mkdir()
        for name, markdown in notes.items():
            (vault / f"{name}.md").write_text(markdown, encoding="utf-8")
        store = Path(tmp) / "store"
        ingest(vault, store, embed=False)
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
    """An index cannot connect the endpoints, even when it supplies the shortest path."""
    notes = {
        "source": "See [[first-step]].\n",
        "contents": "---\ntype: index\n---\nSee [[source]] and [[target]].\n",
        "first-step": "See [[second-step]].\n",
        "second-step": "See [[target]].\n",
        "target": "The destination.\n",
    }
    with temporary_graph(notes) as graph:
        result = graph.why("source", "target", max_hops=2)
        assert result is None, result
        result = graph.why("source", "target", max_hops=3)
        if result is not None:
            assert result["path"] == ["source", "first-step", "second-step", "target"], result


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
    assert names == ["vault_as_of", "vault_history", "vault_recall", "vault_stale", "vault_why"], names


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
            (test_note_metadata_and_unknown, (store,)),
            (test_as_of_date_boundaries, (store,)),
            (test_why_sentences_and_direction, (store,)),
            (test_why_hop_limit, (store,)),
            (test_why_skips_index_shortcut, ()),
            (test_stale_ops_vault, (store,)),
            (test_stale_undated_reference, ()),
            (test_stale_ignores_replaced_citing_note, ()),
            (test_mcp_initialize_and_list, (store,)),
            (test_mcp_bad_arguments, (store,)),
            (test_mcp_serve_json_lines, (store,)),
            (test_cli_stale, (store,)),
            (test_cli_wrong_arg_count, (store,)),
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
