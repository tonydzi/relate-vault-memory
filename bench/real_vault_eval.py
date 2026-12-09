# -*- coding: utf-8 -*-
"""real_vault_eval.py: does relate-vault-memory help an LLM agent answer questions about a REAL vault?

What it measures
    One question set (>= 1000 questions, built once with a fixed seed) is answered by many
    models in two modes, and every answer is scored by code (no LLM judge):
      mode A  "search only": the top hits of the owner's existing search (FTS5 + e5 + reranker,
              HTTP API), i.e. plain RAG;
      mode B  "search + graph": the same hits plus the output of relate-vault-memory's
              graph tools (GraphTools.links / why / history) run on a Relate store of the vault.
    Question families (truth comes from the graph or from the note text, never from a model):
      R1  who cites X: 4 options, exactly one note links to X;
      R2  bridge: name a note that links with both A and B (A, B not linked directly);
      R3  path: 4 options, exactly one lies on a shortest link chain between A and B (distance 3);
      T   time: which note replaced X / which note X replaced (frontmatter supersedes chains);
      F   fact: fill the blank (a number) in a sentence taken from a note.
    R*/T are the questions the graph exists for; F checks that graph context does not hurt facts.

Why it exists
    The 08.12 measurement (920 questions) showed graph hops do not improve fact retrieval.
    This bench tests the product where it claims value, on 3711 of the owner's real notes,
    with >= 10 model configurations (frontier and small, low to high reasoning effort).

Steps
    build              -> OUT/questions.json (seed fixed, every model sees the same questions)
    run <model-key>    -> OUT/raw/<key>-<A|B>-<batch>.txt (resumable: parsed batches are kept)
    score              -> OUT/result.json + a table; per family accuracy A vs B, paired McNemar.

Configuration (environment)
    RVM_STORE   Relate store built by `python -m relate_vault_memory ingest FLAT STORE --no-embed`
    RVM_FLAT    the folder that was ingested (note files, read for sentences and snippets)
    RVM_OUT     private output folder (questions and raw answers contain note text: keep private)
    RVM_SEARCH  search API prefix returning {"hits": [{path,title,snippet}]} (default Studio :8770)

What it does not do
    It never writes to the vault or the store (store opened read-only by GraphTools).
    It does not judge style or speed. Model CLIs are the owner's subscriptions (claude, codex,
    cursor-agent, llm_ask.py); another machine needs its own `call()` for its models.

Machine: MacStudioM4 · Agent: Claude Code (Opus 5.5) · S44866 · 2026-12-09
"""
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request
from collections import Counter, deque

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
STORE = os.environ.get("RVM_STORE", "")
FLAT = os.environ.get("RVM_FLAT", "")
OUT = os.environ.get("RVM_OUT", "")
API = os.environ.get("RVM_SEARCH", "http://127.0.0.1:8770/api?q=")
SEED = 20261209
COUNTS = {"R1": 350, "R2": 250, "R3": 150, "T": 60, "F": 300}  # T is capped by the chains that exist
BATCH = 40
FAMS = ("R1", "R2", "R3", "T", "F")

# >= 10 configurations, 6 vendor families, small and frontier, low..high effort. kind = how to call.
MODELS = {
    "claude-haiku-low":  ("claude", "claude-haiku-5-5", "low"),
    "claude-sonnet-med": ("claude", "claude-sonnet-5-5", "medium"),
    "claude-opus-high":  ("claude", "claude-opus-5-5", "high"),
    "gpt6.2-sol-low":    ("codex", "gpt-6.2-sol", "low"),
    "gpt6.2-sol-medium": ("codex", "gpt-6.2-sol", "medium"),
    "gpt6.2-sol-high":   ("codex", "gpt-6.2-sol", "high"),
    "grok4.7-low":       ("cursor", "grok-4.7-low", ""),
    "grok4.7-medium":    ("cursor", "grok-4.7-medium", ""),
    "grok4.7-high":      ("cursor", "grok-4.7-high", ""),
    "composer2.5":       ("cursor", "composer-2.5", ""),
    "glm":               ("llm_ask", "glm", ""),
    "gemini-agy":        ("llm_ask", "agy", ""),
}


def tools():
    """GraphTools on the store (the product under test)."""
    from relate_vault_memory.graph_tools import GraphTools
    return GraphTools(STORE)


def file_map():
    """lowercase note id -> file path in FLAT (ids in the store are lowercased stems)."""
    return {f[:-3].lower(): os.path.join(FLAT, f) for f in os.listdir(FLAT) if f.endswith(".md")}


def body(path):
    """Note text without frontmatter; unreadable file = ''."""
    try:
        t = open(path, encoding="utf-8", errors="replace").read()
    except OSError:
        return ""
    return re.sub(r"^---\n.*?\n---\n", "", t, flags=re.S)


def search(q, k=5):
    """Owner's search API: [(note id, title, snippet<=260)]; any network error = []."""
    try:
        with urllib.request.urlopen(API + urllib.parse.quote(q[:300]), timeout=120) as r:
            hits = json.load(r).get("hits", [])
    except Exception:
        return []
    out = []
    for h in hits[:k]:
        stem = os.path.basename(h.get("path", ""))
        rid = (stem[:-3] if stem.endswith(".md") else stem).lower()
        out.append((rid, h.get("title", "")[:120], re.sub(r"\s+", " ", h.get("snippet", ""))[:260]))
    return out


def graph_lists(g):
    """Whole LINKS adjacency as python sets (undirected + incoming) for building truths fast.

    Index notes (type 'index') are excluded as middles, the same rule GraphTools.why() uses."""
    rows = g._rows("MATCH (a:Note {src: $src})-[:LINKS]->(b:Note {src: $src}) RETURN a.id AS a, b.id AS b")
    und, inc = {}, {}
    for r in rows:
        und.setdefault(r["a"], set()).add(r["b"])
        und.setdefault(r["b"], set()).add(r["a"])
        inc.setdefault(r["b"], set()).add(r["a"])
    idx = {r["id"] for r in g._rows("MATCH (n:Note {src: $src}) WHERE n.type = 'index' RETURN n.id AS id")}
    return und, inc, idx


def bfs(und, s, idx, cap=3):
    """Distances from s up to cap hops; index notes are reached but never expanded."""
    d, q = {s: 0}, deque([s])
    while q:
        x = q.popleft()
        if d[x] >= cap or (x in idx and x != s):
            continue
        for y in und.get(x, ()):
            if y not in d:
                d[y] = d[x] + 1
                q.append(y)
    return d


def prefix(nid):
    """First token of an id ('insight', 'concept', '2026'...): distractors share it so the
    option format never gives the answer away."""
    return re.split(r"[-_ ]", nid, 1)[0]


def options(rnd, good, pool, n=3):
    """Shuffle good + n distractors; returns (options, letter of good)."""
    opts = rnd.sample(pool, n) + [good]
    rnd.shuffle(opts)
    return opts, "ABCD"[opts.index(good)]


def mc(opts):
    return "; ".join(f"{'ABCD'[i]}) {o}" for i, o in enumerate(opts))


NUM_RX = re.compile(r"(?<![\w.,:/-])(\d[\d\s.,]*\d|\d)(\s?(?:%|\$|€|ms|мс|сек|s|ч|h|k|K|M|GB|ГБ|MB|МБ|млн|тыс|x|×))?(?![\w.,:/-])")
# Numbers inside a model ANSWER (panel round 5): same shape as NUM_RX, but a sentence-final "." or ","
# may follow ("25,000. Sample 7" yields 25,000 and 7) and a bare ".5" is a number. NUM_RX itself stays unchanged: it picks the cloze
# numbers when questions are built, and changing it would change the question set.
ANS_NUM_RX = re.compile(r"(?<![\w.,:/-])(\.?\d[\d\s.,]*\d|\.?\d)(\s?(?:%|\$|€|ms|мс|сек|s|ч|h|k|K|M|GB|ГБ|MB|МБ|млн|тыс|x|×))?(?![\w:/-]|[.,]\d)")


def cloze(text):
    """Sentences 50..220 chars with one non-date number of >= 2 digits; returns [(sentence, atom)]."""
    out = []
    for line in text.splitlines():
        line = re.sub(r"\[\[([^\]|#]+)(?:#[^\]|]*)?(?:\|([^\]]*))?\]\]", lambda m: m.group(2) or m.group(1), line).strip(" -*>#\t")
        for s in re.split(r"(?<=[.!?])\s+", line):
            if not 50 <= len(s) <= 220 or "http" in s or re.search(r"\d{4}-\d\d|\d\d\.\d\d", s):
                continue
            ms = [m for m in NUM_RX.finditer(s) if len(re.sub(r"\D", "", m.group(1))) >= 2
                  and not re.fullmatch(r"(19|20)\d\d", m.group(1))]
            if len(ms) == 1:
                out.append((s, ms[0].group(0).strip()))
    return out


def build():
    """Builds all questions and both contexts; writes OUT/questions.json. Read-only."""
    rnd = random.Random(SEED)
    g = tools()
    fm = file_map()
    und, inc, idx = graph_lists(g)
    ids = sorted(fm)
    by_pre = {}
    for i in ids:
        by_pre.setdefault(prefix(i), []).append(i)
    qs = []

    def add(fam, truth, q, ctx_a, ctx_b):
        qs.append({"id": f"{fam}-{len(qs)}", "fam": fam, "truth": truth, "q": q, "A": ctx_a, "B_graph": ctx_b})

    def ids_only(lk):
        return {"cites it (incoming)": [x["id"] for x in lk["incoming"]],
                "it cites (outgoing)": [x["id"] for x in lk["outgoing"]]}

    order = ids[:]
    rnd.shuffle(order)
    # R1: X has 2..25 incoming; one correct citer + 3 same-prefix notes that do not link to X.
    for x in order:
        if sum(q["fam"] == "R1" for q in qs) >= COUNTS["R1"]:
            break
        src = sorted(inc.get(x, ()))
        if not 2 <= len(src) <= 25:
            continue
        good = rnd.choice(src)
        pool = [c for c in by_pre.get(prefix(good), []) if c not in src and c != x]
        if len(pool) < 3:
            pool = [c for c in ids if c not in src and c != x]
        opts, letter = options(rnd, good, pool)
        add("R1", [letter], f"Which note links to (contains a [[link]] to) the note «{x}»? Options: {mc(opts)}. Answer: one letter.",
            search(x.replace("-", " ")), ids_only(g.links(x)))
    # R2: A and B not linked, 1..10 common neighbours, both degrees <= 40.
    tries = 0
    while sum(q["fam"] == "R2" for q in qs) < COUNTS["R2"] and tries < 20000:
        tries += 1
        a = rnd.choice(order)
        na = und.get(a, set())
        if not 2 <= len(na) <= 40:
            continue
        mid = rnd.choice(sorted(na))
        cand = sorted(z for z in und.get(mid, ()) if z != a and z not in na and 2 <= len(und.get(z, ())) <= 40)
        if not cand:
            continue
        b = rnd.choice(cand)
        common = sorted(na & und[b] - idx)
        if not 1 <= len(common) <= 10 or any(q["fam"] == "R2" and q["pair"] == [a, b] for q in qs if "pair" in q):
            continue
        add("R2", common, f"Name one note (its id as shown) that is linked by a [[link]] with both «{a}» and «{b}».",
            search(a.replace("-", " "), 3) + search(b.replace("-", " "), 3),
            {f"links of {a}": ids_only(g.links(a)), f"links of {b}": ids_only(g.links(b))})
        qs[-1]["pair"] = [a, b]
    # R3: distance exactly 3; truth = every note on some shortest path; distractors = neighbours of A or B
    # that are on no shortest path (hard: they are one hop from an endpoint too).
    tries = 0
    while sum(q["fam"] == "R3" for q in qs) < COUNTS["R3"] and tries < 20000:
        tries += 1
        a = rnd.choice(order)
        if not 1 <= len(und.get(a, ())) <= 40:
            continue
        da = bfs(und, a, idx)
        far = sorted(z for z, d in da.items() if d == 3 and z not in idx and len(und.get(z, ())) <= 40)
        if not far:
            continue
        b = rnd.choice(far)
        db = bfs(und, b, idx)
        on = {m for m in da if m not in (a, b) and m in db and da[m] + db[m] == 3}
        w = g.why(a, b, max_hops=3)
        if not w or len(w["path"]) != 4:
            continue
        good = rnd.choice(w["path"][1:3])
        pool = sorted((und.get(a, set()) | und.get(b, set())) - on - {a, b} - idx)
        if len(pool) < 3 or good not in on:
            continue
        opts, letter = options(rnd, good, pool)
        add("R3", [letter], f"Which note lies on a shortest chain of [[links]] between «{a}» and «{b}»? Options: {mc(opts)}. Answer: one letter.",
            search(a.replace("-", " "), 3) + search(b.replace("-", " "), 3),
            {"why(a, b)": w})
    # T: replacement chains (frontmatter supersedes / superseded_by).
    chains = g._rows("MATCH (n:Note {src: $src})-[:SUPERSEDES]->(o:Note {src: $src}) RETURN n.id AS new, o.id AS old ORDER BY new, old")
    for e in chains:
        for ask_new in (True, False):
            if sum(q["fam"] == "T" for q in qs) >= COUNTS["T"]:
                break
            x, good = (e["old"], e["new"]) if ask_new else (e["new"], e["old"])
            # Every direct chain neighbour of x is excluded from distractors, not only this
            # edge's pair: with two successors the other one would be a second right option.
            chain = {r["id"] for r in g._rows("MATCH (:Note {id: $id, src: $src})-[:SUPERSEDES]-(m:Note {src: $src}) "
                                               "RETURN m.id AS id", {"id": x})} | {e["new"], e["old"]}
            near = sorted(und.get(x, set()) - chain)
            pool = near if len(near) >= 3 else [c for c in by_pre.get(prefix(good), ids) if c not in chain]
            if len(pool) < 3:
                pool = [c for c in ids if c not in chain]
            opts, letter = options(rnd, good, pool)
            text = (f"Which note replaced (superseded) the note «{x}»?" if ask_new
                    else f"Which older note did the note «{x}» replace (supersede)?")
            add("T", [letter], f"{text} Options: {mc(opts)}. Answer: one letter.",
                search(x.replace("-", " ")), {"history(x)": g.history(x)})
    # F: one numeric cloze per sampled note.
    for x in order:
        if sum(q["fam"] == "F" for q in qs) >= COUNTS["F"]:
            break
        cz = cloze(body(fm[x]))
        if not cz:
            continue
        sent, atom = rnd.choice(cz)
        query = sent.replace(atom, "___", 1)
        hits = search(query)
        extra = {}
        for rid, _t, _s in hits[:2]:
            lk = g.links(rid) if rid in fm else None
            for nb in ([y["id"] for y in lk["incoming"] + lk["outgoing"]] if lk else [])[:3]:
                extra[nb] = re.sub(r"\s+", " ", body(fm[nb]))[:200]
        add("F", [atom], f"Fill the blank ___ with one number (with its unit if any): {query}",
            hits, {"linked notes of the first two hits": [f"{k}: {v}" for k, v in extra.items()]})
    g.close()
    os.makedirs(OUT, exist_ok=True)
    json.dump(qs, open(os.path.join(OUT, "questions.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("questions", len(qs), dict(Counter(q["fam"] for q in qs)),
          "empty search A:", sum(1 for q in qs if not q["A"]))


def prompt(batch, mode):
    """Prompt for one batch: instruction + per question its mode context + question. Answer = one JSON object."""
    head = ("You are an agent over a notes database. Answer ONLY from the given context, no tools, no files. "
            "Return exactly one JSON object {\"<question id>\": \"<answer>\"} covering all questions, no explanations. "
            "If you do not know: \"?\".\n\n")
    parts = []
    for q in batch:
        ctx = "Search:\n" + "\n".join(f"- {r} | {t} | {s}" for r, t, s in q["A"])
        if mode == "B":
            ctx += "\nGraph tools (relate-vault-memory):\n" + "\n".join(
                f"- {k}: {json.dumps(v, ensure_ascii=False)}" for k, v in q["B_graph"].items())
        parts.append(f"### {q['id']}\n{ctx}\nQuestion: {q['q']}")
    return head + "\n\n".join(parts)


def call(key, text, timeout=900):
    """One model call on the owner's subscription; returns raw stdout. Empty cwd: the agent sees no project."""
    kind, model, effort = MODELS[key]
    cwd = tempfile.mkdtemp(prefix="rvm-eval-")
    if kind == "claude":
        cmd = ["claude", "-p", "--model", model, "--effort", effort, "--tools", "",
               "--system-prompt", "You answer strictly in JSON from the given context."]
        r = subprocess.run(cmd, input=text, capture_output=True, text=True, timeout=timeout, cwd=cwd)
    elif kind == "codex":
        cmd = ["codex", "exec", "--skip-git-repo-check", "-s", "read-only", "-m", model,
               "-c", f"model_reasoning_effort={effort}", "-"]
        r = subprocess.run(cmd, input=text, capture_output=True, text=True, timeout=timeout, cwd=cwd)
    elif kind == "cursor":
        cmd = ["cursor-agent", "-p", "--plan", "--trust", "--model", model, "--output-format", "text", text]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=cwd, stdin=subprocess.DEVNULL)
    else:
        cmd = [sys.executable, os.path.expanduser("~/.claude/scripts/llm_ask.py"), "--rails", model, "--no-principles",
               "--timeout", str(timeout - 30), "-"]
        r = subprocess.run(cmd, input=text, capture_output=True, text=True, timeout=timeout, cwd=cwd,
                           env={**os.environ, "LLM_ASK_SUB_ONLY": "1"})
    return r.stdout + ("\n[stderr]\n" + r.stderr[-800:] if r.returncode else "")


ID_RX = re.compile(r"^(R1|R2|R3|T|F)-\d+$")


def parse(out):
    """The last JSON object in raw output whose keys look like question ids; none = {}."""
    for m in reversed(list(re.finditer(r"\{[^{}]*\}", out, re.S))):
        try:
            d = json.loads(m.group(0))
        except ValueError:
            continue
        if isinstance(d, dict) and any(ID_RX.match(str(k)) for k in d):
            return d
    return {}


def covered(d, want):
    """True when parsed answers d hold a key for every question id in want."""
    return bool(d) and want <= set(d)


def guard_raw(qs):
    """Cached answers belong to ONE question set: raw/QIDS stores the question ids+text hash.
    A rebuilt set with recycled ids would otherwise be scored with old answers (Codex panel 09.12).
    The hash covers everything the model sees: id, question text and both mode contexts (A search
    hits, B graph output), because a changed context with the same text also makes old answers stale
    (Codex panel round 2, 09.12). Truth corrections do not change the hash. A QIDS from the first
    version (ids+text only) is refused too: it cannot prove the contexts were the same (panel round 3)."""
    import hashlib
    raw = os.path.join(OUT, "raw")
    os.makedirs(raw, exist_ok=True)
    sha = lambda o: hashlib.sha256(json.dumps(o, ensure_ascii=False).encode()).hexdigest()
    h = "v2:" + sha([[q["id"], q["q"], q.get("A"), q.get("B_graph")] for q in qs])
    f = os.path.join(raw, "QIDS")
    if os.path.exists(f) and open(f).read().strip() != h:
        sys.exit("raw/ holds answers to a different question set; use a new RVM_OUT")
    open(f, "w").write(h)
    return raw


def run(key):
    """All batches of one model in modes A and B; a parsed batch is never re-asked; one retry on no JSON."""
    qs = json.load(open(os.path.join(OUT, "questions.json"), encoding="utf-8"))
    raw = guard_raw(qs)
    for i in range(0, len(qs), BATCH):
        for mode in ("A", "B"):
            f = os.path.join(raw, f"{key}-{mode}-{i // BATCH}.txt")
            want = {q["id"] for q in qs[i:i + BATCH]}
            # a cached batch counts only when its JSON covers every id of the batch: a model that
            # printed one object per question would otherwise lose 39 of 40 answers silently (Gemini panel)
            if os.path.exists(f) and covered(parse(open(f, encoding="utf-8").read()), want):
                continue
            for attempt in (1, 2):
                t = time.time()
                try:
                    out = call(key, prompt(qs[i:i + BATCH], mode))
                except subprocess.TimeoutExpired:
                    out = "[timeout]"
                open(f, "w", encoding="utf-8").write(out)
                ok = covered(parse(out), want)
                print(key, mode, i // BATCH, attempt, f"{time.time() - t:.0f}s", "parsed" if ok else "NO-JSON", flush=True)
                if ok:
                    break


def norm(s):
    """Lowercase, drop .md, spaces and punctuation; comma and dot inside numbers are dropped too."""
    s = re.sub(r"\.md$", "", str(s).lower().strip())
    return re.sub(r"[\s\W_]+", "", s)


def correct(q, ans):
    """Scoring rule per family. Letters for R1/R3/T; R2: answer equals (or ends with) a common neighbour;
    F: the number's digits match exactly (unit optional), so 12 never counts for 120."""
    if ans is None or str(ans).strip() in ("", "?"):
        return False
    if q["fam"] in ("R1", "R3", "T"):
        # truth is a list of letters: a T question can have two right options when a note
        # has two successors (2 of 48 on 09.12, found by the Codex panel); any of them counts.
        return str(ans).strip().upper()[:1] in q["truth"]
    if q["fam"] == "R2":
        # a folder prefix is allowed ("02-Decisions/x" = "x"), a longer name is not: plain endswith
        # took "old-setup-guide" for "setup-guide" and "alpha, setup-guide" as a hit (Gemini panel)
        a = norm(re.split(r"[/\\]", str(ans).strip())[-1])
        return any(a == norm(t) for t in q["truth"])
    # only real number tokens count; no fallback that glues all digits of the answer together
    # ("1/2" -> 12, "approx. 25" -> 0.25 were false hits, panel round 5)
    nums = [num_key(m.group(1)) for m in ANS_NUM_RX.finditer(str(ans))]
    return num_key(q["truth"][0]) in nums


def num_key(s):
    """Canonical form of one number. Spaces and comma thousand groups go ("25,000" = "25 000" = "25000");
    a decimal comma becomes a point ("37,5" = "37.5"); one decimal point compares by value ("0,40" = "0.4");
    versions keep their dots ("0.3.28"). Digits alone are NOT enough: "125" must not match "12.5" (Gemini panel)."""
    s = re.sub(r"\s", "", str(s))
    # sentence punctuation goes first: "25,000." ends a sentence, it is not 25.000 (panel round 4)
    s = re.sub(r"[^\d.,]", "", s).rstrip(".,")
    # thousand groups need a non-zero lead digit: "0,125" is a decimal comma, not 125 (panel round 4)
    if re.fullmatch(r"[1-9]\d{0,2}(,\d{3})+(\.\d+)?", s):  # "1,234.5" = 1234.5 (panel round 3)
        s = s.replace(",", "")
    s = s.replace(",", ".")
    if s.count(".") == 1:
        whole, frac = s.split(".")
        frac = frac.rstrip("0")
        s = (whole.lstrip("0") or "0") + ("." + frac if frac else "")
    elif "." not in s:
        s = s.lstrip("0") or ("0" if s else "")
    return s


def mcnemar(b, c):
    """Exact two-sided McNemar p for b (graph helped) vs c (graph hurt) discordant pairs."""
    from math import comb
    n, k = b + c, min(b, c)
    return round(min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n), 6) if n else None


def score():
    """Accuracy per model x mode x family, pooled paired McNemar; writes OUT/result.json (aggregates only)."""
    qs = json.load(open(os.path.join(OUT, "questions.json"), encoding="utf-8"))
    raw = guard_raw(qs)
    res, pairs = {}, {}
    for key in MODELS:
        ans = {"A": {}, "B": {}}
        for mode in ("A", "B"):
            for i in range(0, len(qs), BATCH):
                f = os.path.join(raw, f"{key}-{mode}-{i // BATCH}.txt")
                if os.path.exists(f):
                    ans[mode].update(parse(open(f, encoding="utf-8").read()))
        if not ans["A"] and not ans["B"]:
            continue
        row = {}
        for fam in FAMS:
            fq = [q for q in qs if q["fam"] == fam]
            ca = [correct(q, ans["A"].get(q["id"])) for q in fq]
            cb = [correct(q, ans["B"].get(q["id"])) for q in fq]
            row[fam] = {"n": len(fq), "A": sum(ca), "B": sum(cb),
                        "answered_A": sum(q["id"] in ans["A"] for q in fq), "answered_B": sum(q["id"] in ans["B"] for q in fq)}
            # Paired test only on questions this model answered in BOTH modes: a batch lost to a
            # rate limit (GLM, Gemini on 09.12) is missing data, not a wrong answer.
            both = [(x, y) for q, x, y in zip(fq, ca, cb) if q["id"] in ans["A"] and q["id"] in ans["B"]]
            p = pairs.setdefault(fam, [0, 0])
            hb, hc = sum(1 for x, y in both if y and not x), sum(1 for x, y in both if x and not y)
            p[0] += hb
            p[1] += hc
            row[fam]["both_answered"] = len(both)
            # Per-model test is the claim; the pooled one below treats model x question pairs as
            # independent, which they are not (same questions), so it only describes (Codex panel).
            row[fam]["graph_helped"], row[fam]["graph_hurt"], row[fam]["mcnemar_p"] = hb, hc, mcnemar(hb, hc)
        res[key] = row
    mcn = {fam: {"graph_helped": b, "graph_hurt": c, "mcnemar_p": mcnemar(b, c)} for fam, (b, c) in pairs.items()}
    out = {"models": res, "mcnemar_pooled_descriptive_only": mcn, "n_questions": len(qs),
           "families": dict(Counter(q["fam"] for q in qs)), "seed": SEED}
    json.dump(out, open(os.path.join(OUT, "result.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"{'model':20} " + " ".join(f"{f} A/B (n)".ljust(15) for f in FAMS))
    for key, row in res.items():
        print(f"{key:20} " + " ".join(f"{row[f]['A']}/{row[f]['B']} ({row[f]['n']})".ljust(15) for f in FAMS))
    print("pooled McNemar:", json.dumps(mcn))
    return out


if __name__ == "__main__":
    if not (STORE and FLAT and OUT):
        sys.exit("set RVM_STORE, RVM_FLAT and RVM_OUT (see the docstring)")
    cmd = sys.argv[1] if len(sys.argv) > 1 else "score"
    if cmd == "build":
        build()
    elif cmd == "run":
        run(sys.argv[2])
    else:
        score()
