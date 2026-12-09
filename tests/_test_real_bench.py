"""Exercise replacement edges, links, and benchmark helpers with offline fixtures.

Machine: MacStudioM4 · Agent: Codex
"""

from contextlib import closing, contextmanager, redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch

import relate

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench import real_vault_eval as bench
from bench.real_vault_eval import bfs, cloze, correct, mcnemar, parse
from relate_vault_memory.graph_tools import GraphTools
from relate_vault_memory.ingest import ingest
from relate_vault_memory.mcp_server import serve


LINK_NOTES = {
    "Guide": "See [[zeta|the runbook]]. Compare [[alpha|the policy]].\n",
    "zulu": "Begin with [[Guide|the guide]].\n",
    "bravo": "Read [[Guide#Setup|the setup guide]] first. Then run the checks.\n",
    "alpha": "Policy.\n",
    "zeta": "Runbook.\n",
}
EXPECTED_LINKS = {
    "id": "guide",
    "incoming": [
        {"id": "bravo", "sentence": "Read the setup guide first."},
        {"id": "zulu", "sentence": "Begin with the guide."},
    ],
    "outgoing": [
        {"id": "alpha", "sentence": "Compare the policy."},
        {"id": "zeta", "sentence": "See the runbook."},
    ],
}


@contextmanager
def temporary_store(notes):
    with tempfile.TemporaryDirectory() as tmp:
        vault = Path(tmp) / "vault"
        vault.mkdir()
        for name, markdown in notes.items():
            (vault / f"{name}.md").write_text(markdown, encoding="utf-8")
        store = Path(tmp) / "store"
        ingest(vault, store, embed=False)
        yield store


def supersedes_edges(notes):
    with temporary_store(notes) as store, closing(relate.Database(str(store))) as db:
        return db.execute(
            "MATCH (new:Note)-[:SUPERSEDES]->(old:Note) RETURN new.id AS newer, old.id AS older"
        ).data


def test_supersedes_from_new_note():
    # A single supersedes field creates one directed edge from the new note to the old one.
    edges = supersedes_edges({
        "new": '---\nsupersedes: "[[old]]"\n---\nNew policy.\n',
        "old": "Old policy.\n",
    })
    assert edges == [{"newer": "new", "older": "old"}], edges


def test_supersedes_deduplicates_both_fields():
    # Two notes declaring the same replacement produce one edge.
    edges = supersedes_edges({
        "new": '---\nsupersedes: "[[old]]"\n---\nNew policy.\n',
        "old": '---\nsuperseded_by: "[[new]]"\n---\nOld policy.\n',
    })
    assert edges == [{"newer": "new", "older": "old"}], edges


def test_supersedes_ignores_invalid_targets():
    # Missing targets, self-links, and list values produce no replacement edges.
    edges = supersedes_edges({
        "missing-target": '---\nsupersedes: "[[absent]]"\n---\nDraft.\n',
        "self-target": '---\nsupersedes: "[[self-target]]"\n---\nDraft.\n',
        "list-target": '---\nsupersedes: ["[[a]]","[[b]]"]\n---\nDraft.\n',
        "a": "First policy.\n",
        "b": "Second policy.\n",
    })
    assert edges == [], edges


def test_links_direction_sentences_and_order():
    # Both link directions return rendered sentences in ID order, even for mixed-case lookup.
    with temporary_store(LINK_NOTES) as store, closing(GraphTools(store)) as graph:
        result = graph.links("gUiDe")
    assert result == EXPECTED_LINKS, result


def test_links_limit_and_unknown():
    # The limit applies to each direction, and a missing note returns None.
    with temporary_store(LINK_NOTES) as store, closing(GraphTools(store)) as graph:
        result = graph.links("guide", limit=1)
        assert graph.links("unknown-note") is None
    assert result == {
        "id": "guide",
        "incoming": EXPECTED_LINKS["incoming"][:1],
        "outgoing": EXPECTED_LINKS["outgoing"][:1],
    }, result


def test_mcp_lists_and_calls_vault_links():
    # MCP clients can discover vault_links and receive both directions over JSON-RPC.
    stdin = io.StringIO(
        '{"jsonrpc":"2.0","id":1,"method":"tools/list"}\n'
        '{"jsonrpc":"2.0","id":2,"method":"tools/call",'
        '"params":{"name":"vault_links","arguments":{"id":"Guide"}}}\n'
    )
    stdout = io.StringIO()
    with temporary_store(LINK_NOTES) as store:
        serve(store, stdin=stdin, stdout=stdout)
    listed, called = (json.loads(line) for line in stdout.getvalue().splitlines())
    assert [listed["id"], called["id"]] == [1, 2], (listed, called)
    assert "vault_links" in {tool["name"] for tool in listed["result"]["tools"]}, listed
    result = called["result"]
    assert result["isError"] is False, result
    content, = result["content"]
    assert content["type"] == "text", content
    assert json.loads(content["text"]) == EXPECTED_LINKS, content


def test_correct_multiple_choice():
    # R1, R3, and T score the leading option letter and reject wrong or missing answers.
    for family, letter in (("R1", "B"), ("R3", "C"), ("T", "D")):
        question = {"fam": family, "truth": [letter]}
        assert correct(question, f" {letter.lower()}) chosen note "), family
        assert not correct(question, f"A) {letter}"), family
        assert not correct(question, None), family


def test_correct_accepts_every_truth_letter():
    """Check both listed answers in each multiple-choice family."""
    # Every listed letter counts, including the second one in the truth list.
    for family in ("R1", "R3", "T"):
        question = {"fam": family, "truth": ["B", "D"]}
        assert correct(question, "B"), family
        assert correct(question, " d) another correct note"), family
        assert not correct(question, "C"), family


def test_correct_bridge():
    # R2 accepts a matching note ID or a path ending in it, with case and .md normalized.
    question = {"fam": "R2", "truth": ["shared-runbook", "setup-guide"]}
    assert correct(question, "shared-runbook")
    assert correct(question, "Notes/SETUP-GUIDE.md")
    assert not correct(question, "Notes/other-guide.md")
    assert not correct(question, "shared-runbook-draft")


def test_correct_number():
    # F rejects partial integers and accepts grouping separators and optional units.
    question = {"fam": "F", "truth": ["120ms"]}
    for answer in ("120", "120 ms"):
        assert correct(question, answer), answer
    for answer in ("12", "1200"):
        assert not correct(question, answer), answer
    assert correct({"fam": "F", "truth": ["1 200"]}, "1,200")


def test_correct_number_preserves_decimal_and_version_boundaries():
    # Thousands commas and trailing zeros are formatting; decimal and version dots matter.
    cases = (
        ("12.5 ms", "125 ms", False),
        ("25,000", "25 000", True),
        ("25,000", "25000", True),
        ("1,234.5", "1234.5", True),
        ("1,234.5", "12345", False),
        ("25,000.0", "25,000", True),
        ("25,000.0", "25000", True),
        ("37,5 млн", "37.5", True),
        ("0,40", "0.4", True),
        # A zero before a comma keeps a three-digit fraction decimal.
        ("0.125", "0,125", True),
        # Treating the comma as grouping would turn this fraction into 125.
        ("125", "0,125", False),
        # Stripping the comma and leading zeros would turn this fraction into 5.
        ("5", "0,005", False),
        # Strip the sentence period before recognizing the thousands group.
        ("25000", "25,000.", True),
        # A sentence period must not turn a thousands comma into a decimal mark.
        ("25", "25,000.", False),
        # Strip the final period while keeping the decimal point.
        ("1234.5", "1,234.5.", True),
        # A decimal point can start a number without a leading zero.
        ("0.5", ".5", True),
        ("0.3.28", "0.3.28", True),
        ("0.3.28", "0328", False),
        ("120", "12", False),
    )
    for truth, answer, expected in cases:
        assert (bench.num_key(truth) == bench.num_key(answer)) is expected, (truth, answer)
        assert correct({"fam": "F", "truth": [truth]}, answer) is expected, (truth, answer)


def test_correct_number_matches_answer_tokens():
    cases = (
        # A later sample number must not get glued to the first number.
        ("25000", "25,000. Sample 7", True),
        # Joining the digits across a slash would turn a fraction into 12.
        ("12", "1/2", False),
        # The period in an abbreviation must not become a decimal point.
        ("0.25", "approx. 25", False),
        # An approximation prefix must not hide a matching integer.
        ("25", "approx. 25", True),
        # Dropping the minus sign would falsely match the positive value.
        ("12.5", "-12.5", False),
        # An answer without a number must not count as zero.
        ("0", "unknown", False),
    )
    for truth, answer, expected in cases:
        assert correct({"fam": "F", "truth": [truth]}, answer) is expected, (truth, answer)


def test_correct_bridge_requires_whole_basename():
    # Suffix matching can accept a longer note ID or a list of guesses.
    question = {"fam": "R2", "truth": ["setup-guide"]}
    assert correct(question, "02-Decisions/setup-guide.md")
    assert not correct(question, "old-setup-guide")
    assert not correct(question, "alpha, setup-guide")


def test_parse_last_answer_object():
    # The last answer object wins, even with malformed or unrelated objects after it.
    output = (
        'Draft: {"R1-1":"A"}\n'
        'Final: {"R1-1":"B","F-2":"120 ms"}\n'
        'Malformed: {"R1-1":}\n'
        'Metadata: {"R1-not-a-question":"D","status":"done"}'
    )
    assert parse(output) == {"R1-1": "B", "F-2": "120 ms"}
    assert parse('Metadata: {"status":"done"}') == {}


def test_covered_requires_every_batch_id():
    # A parsed answer object can still omit questions from the batch.
    want = {"R1-0", "R1-1"}
    assert not bench.covered(parse('{"R1-0":"A","R1-2":"B"}'), want)
    assert bench.covered(parse('{"R1-0":"A","R1-1":"?"}'), want)


def test_run_reasks_partial_cached_batch():
    # Reusing partial JSON would silently lose the answers to omitted questions.
    questions = [
        {"id": f"R1-{i}", "q": f"Pick an option for question {i}.", "A": [], "B_graph": {}}
        for i in range(2)
    ]
    partial = '{"R1-0":"A"}'
    refreshed = '{"R1-0":"A","R1-1":"B"}'
    complete = '{"R1-0":"C","R1-1":"D"}'
    with (
        tempfile.TemporaryDirectory() as tmp,
        patch.object(bench, "OUT", tmp),
        patch.object(bench, "BATCH", 2),
        patch.object(bench, "call", return_value=refreshed) as call,
        redirect_stdout(io.StringIO()),
    ):
        (Path(tmp) / "questions.json").write_text(json.dumps(questions), encoding="utf-8")
        raw = Path(bench.guard_raw(questions))
        cache_a = raw / "fixture-A-0.txt"
        cache_b = raw / "fixture-B-0.txt"
        cache_a.write_text(partial, encoding="utf-8")
        cache_b.write_text(complete, encoding="utf-8")
        bench.run("fixture")
        call.assert_called_once_with("fixture", bench.prompt(questions, "A"))
        assert cache_a.read_text(encoding="utf-8") == refreshed
        assert cache_b.read_text(encoding="utf-8") == complete


def test_mcnemar_known_values():
    # No discordant pairs give no p-value, and ten in either direction give the same exact p.
    assert mcnemar(0, 0) is None
    assert mcnemar(10, 0) == 0.001953
    assert mcnemar(0, 10) == 0.001953


def test_guard_raw_keeps_cache_after_truth_edit():
    """Create a cache marker and read it back after changing the answer key."""
    # Editing truth preserves the raw/QIDS marker and the cached answer.
    questions = [{"id": "R1-0", "q": "Which note links to «Guide»?", "truth": ["A"]}]
    with tempfile.TemporaryDirectory() as tmp, patch.object(bench, "OUT", tmp):
        raw = Path(bench.guard_raw(questions))
        assert raw == Path(tmp) / "raw", raw
        marker = raw / "QIDS"
        fingerprint = marker.read_text(encoding="utf-8")
        assert fingerprint.strip(), fingerprint
        answer = raw / "fixture-A-0.txt"
        answer.write_text('{"R1-0":"A"}', encoding="utf-8")
        questions[0]["truth"] = ["B", "D"]
        assert Path(bench.guard_raw(questions)) == raw
        assert marker.read_text(encoding="utf-8") == fingerprint
        assert answer.read_text(encoding="utf-8") == '{"R1-0":"A"}'


def test_guard_raw_rejects_context_changes():
    # Keeping IDs and question text fixed can hide stale search or graph context.
    question = {"id": "R1-0", "q": "Which note links to «Guide»?", "A": [], "B_graph": {}}
    with tempfile.TemporaryDirectory() as tmp, patch.object(bench, "OUT", tmp):
        marker = Path(bench.guard_raw([question])) / "QIDS"
        fingerprint = marker.read_text(encoding="utf-8")
        for change in ({"A": [["note", "Note", "Snippet."]]}, {"B_graph": {"incoming": ["note"]}}):
            try:
                bench.guard_raw([question | change])
            except SystemExit as exc:
                assert "different question set" in str(exc), exc
            else:
                raise AssertionError(f"guard_raw accepted changed context: {change}")
            assert marker.read_text(encoding="utf-8") == fingerprint


def test_guard_raw_rejects_legacy_marker():
    # A legacy hash can match IDs and text even when cached answers used different context.
    question = {
        "id": "R1-0", "q": "Which note links to «Guide»?",
        "A": [["note", "Note", "Snippet."]], "B_graph": {"incoming": ["note"]},
    }
    ids_and_text = [question["id"], question["q"]]
    legacy = hashlib.sha256(json.dumps([ids_and_text], ensure_ascii=False).encode("utf-8")).hexdigest()
    with tempfile.TemporaryDirectory() as tmp, patch.object(bench, "OUT", tmp):
        raw = Path(tmp) / "raw"
        raw.mkdir()
        marker = raw / "QIDS"
        marker.write_text(legacy, encoding="utf-8")
        try:
            bench.guard_raw([question])
        except SystemExit as exc:
            assert "different question set" in str(exc), exc
        else:
            raise AssertionError("guard_raw accepted a legacy marker")
        assert marker.read_text(encoding="utf-8") == legacy


def test_run_and_score_reject_changed_questions():
    """Exercise both entry points against a cache created for an earlier question set."""
    # Changing either the question ID or its text makes run and score exit before using raw answers.
    question = {
        "id": "R1-0", "q": "Which note links to «Guide»?", "fam": "R1", "truth": ["A"],
        "A": [], "B_graph": {},
    }
    with (
        tempfile.TemporaryDirectory() as tmp,
        patch.object(bench, "OUT", tmp),
        patch.object(bench, "call", side_effect=AssertionError("unexpected model call")),
    ):
        raw = Path(bench.guard_raw([question]))
        for mode in ("A", "B"):
            (raw / f"fixture-{mode}-0.txt").write_text('{"R1-0":"A"}', encoding="utf-8")
        marker = raw / "QIDS"
        fingerprint = marker.read_text(encoding="utf-8")
        path = Path(tmp) / "questions.json"
        for change in ({"id": "R1-1"}, {"q": "Which note links to «Runbook»?"}):
            path.write_text(json.dumps([question | change]), encoding="utf-8")
            for entry_point, args in ((bench.run, ("fixture",)), (bench.score, ())):
                try:
                    entry_point(*args)
                except SystemExit as exc:
                    assert "different question set" in str(exc), exc
                else:
                    raise AssertionError(f"{entry_point.__name__} accepted changed questions: {change}")
                assert marker.read_text(encoding="utf-8") == fingerprint
                assert not (Path(tmp) / "result.json").exists()


def test_build_excludes_direct_supersedes_neighbors():
    """Build replacement questions for a note with incoming and outgoing replacement edges."""
    # Every direct SUPERSEDES neighbor stays out of the three distractor slots.
    neighbors = {"policy-old", "policy-next", "policy-other"}
    distractors = {"policy-draft", "policy-archive", "policy-reference"}
    links = " ".join(f"[[{name}]]" for name in sorted(neighbors | distractors))
    notes = {
        "policy-current": f'---\nsupersedes: "[[policy-old]]"\n---\n{links}\n',
        "policy-old": "Old policy.\n",
        "policy-next": '---\nsupersedes: "[[policy-current]]"\n---\nNext policy.\n',
        "policy-other": '---\nsupersedes: "[[policy-current]]"\n---\nOther policy.\n',
    }
    notes.update(dict.fromkeys(distractors, "Related note.\n"))
    with temporary_store(notes) as store, tempfile.TemporaryDirectory() as tmp:
        with (
            patch.multiple(bench, STORE=str(store), FLAT=str(store.parent / "vault"), OUT=tmp,
                           COUNTS=dict.fromkeys(bench.FAMS, 0) | {"T": 6}),
            patch.object(bench, "search", return_value=[]),
            redirect_stdout(io.StringIO()),
        ):
            bench.build()
        questions = json.loads((Path(tmp) / "questions.json").read_text(encoding="utf-8"))
    central = [q for q in questions if q["fam"] == "T" and "«policy-current»" in q["q"]]
    assert len(central) == 3, questions
    correct_notes = set()
    for question in central:
        options = question["q"].split(" Options: ", 1)[1].split(". Answer:", 1)[0]
        choices = dict(option.split(") ", 1) for option in options.split("; "))
        letter, = question["truth"]
        correct_notes.add(choices.pop(letter))
        assert set(choices.values()) == distractors, question
    assert correct_notes == neighbors, correct_notes


def test_score_reports_paired_mcnemar_by_family():
    """Read the persisted model and pooled results for one model and two families."""
    # Missing answers affect coverage but only answers present in both modes count for McNemar.
    answers = [
        ("R1", "B", "A"), ("R1", "B", "A"), ("R1", "B", "A"), ("R1", "B", "A"),
        ("R1", "A", "B"), ("R1", "A", "A"), ("R1", "A", None), ("R1", None, "A"),
        ("T", "B", "B"),
    ]
    questions = [
        {"id": f"{family}-{i}", "fam": family, "q": f"Pick an option for question {i}.", "truth": ["A"]}
        for i, (family, _, _) in enumerate(answers)
    ]
    with tempfile.TemporaryDirectory() as tmp, patch.multiple(bench, OUT=tmp, MODELS={"fixture": ()}):
        out = Path(tmp)
        (out / "questions.json").write_text(json.dumps(questions), encoding="utf-8")
        raw = out / "raw"
        raw.mkdir()
        for mode, column in (("A", 1), ("B", 2)):
            response = {q["id"]: row[column] for q, row in zip(questions, answers) if row[column] is not None}
            (raw / f"fixture-{mode}-0.txt").write_text(json.dumps(response), encoding="utf-8")
        with redirect_stdout(io.StringIO()):
            bench.score()
        result = json.loads((out / "result.json").read_text(encoding="utf-8"))

    r1_pairs = {"graph_helped": 4, "graph_hurt": 1, "mcnemar_p": 0.375}
    t_pairs = {"graph_helped": 0, "graph_hurt": 0, "mcnemar_p": None}
    model = result["models"]["fixture"]
    assert model["R1"] == dict(r1_pairs, n=8, A=3, B=6, answered_A=7, answered_B=7, both_answered=6), model
    assert model["T"] == dict(t_pairs, n=1, A=0, B=0, answered_A=1, answered_B=1, both_answered=1), model
    pooled = result["mcnemar_pooled_descriptive_only"]
    assert pooled["R1"] == r1_pairs and pooled["T"] == t_pairs, pooled


def test_make_report_handles_empty_family():
    # A benchmark with no replacement questions used to divide by zero in the T column.
    row = {}
    for family in bench.FAMS:
        n = 0 if family == "T" else 1
        row[family] = dict(n=n, A=0, B=n, answered_A=n, answered_B=n, both_answered=n)
    result = {"models": {"fixture": row}, "n_questions": sum(cell["n"] for cell in row.values())}
    script = Path(__file__).resolve().parents[1] / "bench" / "make_report.py"
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "result.json"
        path.write_text(json.dumps(result), encoding="utf-8")
        report = subprocess.run([sys.executable, str(script), str(path)], capture_output=True, text=True)
    assert report.returncode == 0, report.stderr
    header, _, model = report.stdout.splitlines()
    t_column = header.split("|").index(" T A→B ")
    assert model.split("|")[t_column].strip() == "n/a", report.stdout


def test_cloze_number_selection():
    # Cloze keeps a valid number and skips dates, years, URLs, and two-number sentences.
    eligible = "Under sustained load the service kept its median response time below 120 ms for the full run."
    lines = [
        "The team set the queue limit to 42 requests on 2025-03-08 after the rollout.",
        "The team set the queue limit to 42 requests on 08.03 after the rollout.",
        "The team finished migrating the last production workloads in 2025 after the final audit.",
        "The service at https://example.org/status returned 42 successful reports during the run.",
        "The primary worker handled 42 requests while the backup worker handled 37 during the run.",
        eligible,
    ]
    result = cloze("\n".join(lines))
    assert result == [(eligible, "120 ms")], result


def test_bfs_does_not_expand_index_notes():
    # An index can be reached but cannot reveal new notes or shorten a regular path.
    adjacency = {
        "start": {"index", "first"},
        "index": {"start", "end", "index-only"},
        "index-only": {"index"},
        "first": {"start", "second"},
        "second": {"first", "end"},
        "end": {"second", "index"},
    }
    distances = bfs(adjacency, "start", {"index"})
    assert distances == {"start": 0, "index": 1, "first": 1, "second": 2, "end": 3}, distances


def main():
    cases = (
        test_supersedes_from_new_note,
        test_supersedes_deduplicates_both_fields,
        test_supersedes_ignores_invalid_targets,
        test_links_direction_sentences_and_order,
        test_links_limit_and_unknown,
        test_mcp_lists_and_calls_vault_links,
        test_correct_multiple_choice,
        test_correct_accepts_every_truth_letter,
        test_correct_bridge,
        test_correct_number,
        test_correct_number_preserves_decimal_and_version_boundaries,
        test_correct_number_matches_answer_tokens,
        test_correct_bridge_requires_whole_basename,
        test_parse_last_answer_object,
        test_covered_requires_every_batch_id,
        test_run_reasks_partial_cached_batch,
        test_mcnemar_known_values,
        test_guard_raw_keeps_cache_after_truth_edit,
        test_guard_raw_rejects_context_changes,
        test_guard_raw_rejects_legacy_marker,
        test_run_and_score_reject_changed_questions,
        test_build_excludes_direct_supersedes_neighbors,
        test_score_reports_paired_mcnemar_by_family,
        test_make_report_handles_empty_family,
        test_cloze_number_selection,
        test_bfs_does_not_expand_index_notes,
    )
    failures = 0
    for case in cases:
        try:
            case()
        except Exception as exc:
            failures += 1
            print(f"FAIL {case.__name__}: {type(exc).__name__}: {exc}")
        else:
            print(f"PASS {case.__name__}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
