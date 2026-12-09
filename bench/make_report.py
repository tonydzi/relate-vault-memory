# -*- coding: utf-8 -*-
"""make_report.py: turn the aggregate result.json of real_vault_eval.py into the markdown table of BENCHMARK.md.

Input: path to result.json (counts only, no note text). Output: markdown on stdout.
A model is "complete" when it answered every question in both modes; others are listed as partial.
Machine: MacStudioM4 · Agent: Claude Code (Opus 5.5) · S44866 · 2026-12-09
"""
import json
import sys

FAMS = ("R1", "R2", "R3", "T", "F")
d = json.load(open(sys.argv[1], encoding="utf-8"))
print("| model (effort) | " + " | ".join(f"{f} A→B" for f in FAMS) + " | answered |")
print("|---|" + "---|" * (len(FAMS) + 1))
for key, r in d["models"].items():
    full = all(r[f]["answered_A"] == r[f]["n"] and r[f]["answered_B"] == r[f]["n"] for f in FAMS)
    cells = []
    for f in FAMS:
        x = r[f]
        p = x.get("mcnemar_p")
        star = "" if p is None or p >= 0.01 else " *"
        if not x["n"]:  # a family with no questions (e.g. a store without SUPERSEDES): no division (Codex panel)
            cells.append("n/a")
            continue
        # share of ALL questions of the family: an unanswered question counts as wrong, so a partial
        # model is visibly low; mcnemar_p in result.json uses only questions answered in both modes
        cells.append(f"{100 * x['A'] / x['n']:.0f}% → {100 * x['B'] / x['n']:.0f}%{star}")
    got = sum(r[f]["both_answered"] for f in FAMS)
    ans = "all" if full else "partial: %d of %d" % (got, d["n_questions"])
    print(f"| {key} | " + " | ".join(cells) + f" | {ans} |")
