# -*- coding: utf-8 -*-
"""mcp_server.py: the vault graph as MCP tools for any agent (Claude Code, Codex, Cursor...).

What it does
    Speaks the Model Context Protocol over stdio (newline-delimited JSON-RPC 2.0) and
    exposes six tools on one Relate store:
      vault_links     who cites a note and what it cites, with the sentences;
      vault_recall    vector SEARCH + graph hop (needs a store built with embeddings);
      vault_history   replacement chain of a note, oldest first;
      vault_as_of     which version of a decision was in force on a date;
      vault_why       shortest chain of links between two notes, with the sentences;
      vault_stale     living notes that still cite a replaced note.

Why hand-written
    The official MCP Python SDK needs Python 3.10+; this file needs only the standard
    library, so the judge's Python 3.9+ and relate-db are enough. It implements the
    three methods a tools-only server needs: initialize, tools/list, tools/call
    (plus ping). Notifications (no "id") get no reply, as the spec requires.

Input / output
    python -m relate_vault_memory.mcp_server STORE_DIR
    stdin: one JSON-RPC message per line; stdout: one response per line.
    Tool results come back as one text content block holding JSON.

What it does not do
    No resources, prompts, sampling or HTTP transport. Never writes to the store.

updated: 2026-12-09
"""
import json
import sys

PROTOCOL = "2025-06-18"
# Versions this tools-only server can speak; initialize echoes the client's choice
# when it is one of these, otherwise offers ours (MCP version negotiation, panel GLM).
SUPPORTED = ("2024-11-05", "2025-03-26", "2025-06-18")
NAME, VERSION = "relate-vault-memory", "0.3.0"

_ID = {"type": "string", "description": "note id = file name without .md, e.g. decision-2026-06-18-rate-limit"}
TOOLS = [
    {"name": "vault_recall",
     "description": "Find the notes that answer a question (vector search plus one graph hop). Needs a store built with embeddings.",
     "inputSchema": {"type": "object", "properties": {"question": {"type": "string"}, "k": {"type": "integer", "default": 5}},
                     "required": ["question"]}},
    {"name": "vault_history",
     "description": "Replacement chain of a note (decision, policy...), oldest first, from frontmatter superseded_by.",
     "inputSchema": {"type": "object", "properties": {"id": _ID}, "required": ["id"]}},
    {"name": "vault_as_of",
     "description": "Which version of a note's replacement chain was in force on a date (YYYY-MM-DD).",
     "inputSchema": {"type": "object", "properties": {"id": _ID, "date": {"type": "string"}}, "required": ["id", "date"]}},
    {"name": "vault_links",
     "description": "Direct links of a note: which notes cite it (incoming) and which it cites (outgoing), with the sentence of each link.",
     "inputSchema": {"type": "object", "properties": {"id": _ID}, "required": ["id"]}},
    {"name": "vault_why",
     "description": "Why are two notes related? Shortest chain of links between them with the sentence behind each hop.",
     "inputSchema": {"type": "object", "properties": {"a": _ID, "b": _ID}, "required": ["a", "b"]}},
    {"name": "vault_stale",
     "description": "Living notes (runbooks, FAQs, later notes) that still cite a decision which has been replaced.",
     "inputSchema": {"type": "object", "properties": {}}},
]


class Server:
    """Dispatches JSON-RPC messages to GraphTools / Memory on one store."""

    def __init__(self, store_dir):
        from relate_vault_memory.graph_tools import GraphTools
        self.store_dir = store_dir
        self.tools = GraphTools(store_dir)
        self._memory = None

    def call(self, name, args):
        """Run one tool; returns a JSON-ready result. Raises KeyError/ValueError on bad input."""
        t = self.tools
        if name == "vault_history":
            return t.history(args["id"])
        if name == "vault_as_of":
            return t.as_of(args["id"], args["date"])
        if name == "vault_links":
            return t.links(args["id"])
        if name == "vault_why":
            return t.why(args["a"], args["b"])
        if name == "vault_stale":
            return t.stale()
        if name == "vault_recall":
            if self._memory is None:
                from relate_vault_memory.retrieve import Memory
                self._memory = Memory(self.store_dir, db=t.db)
            r = self._memory.recall(args["question"], k=int(args.get("k", 5)))
            return {"ranked": [dict(t.note(i) or {"id": i}) for i in r["ranked"]], "hops": r["hops"], "time": r["time"]}
        raise KeyError("unknown tool: %s" % name)

    def handle(self, msg):
        """One parsed message in, one response dict out (None for notifications)."""
        if not isinstance(msg, dict):
            # Valid JSON that is not an object ([], null, 3): JSON-RPC "invalid request".
            # It used to crash serve() with AttributeError (panel 09.12, Codex/Gemini/GLM).
            return {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "invalid request"}}
        mid, method = msg.get("id"), msg.get("method")
        # params must be an object; a list or a scalar is treated as "no params" so a
        # bad client can never crash the loop (panel round 2: params=[1] killed serve()).
        params = msg.get("params") if isinstance(msg.get("params"), dict) else {}
        if mid is None:
            return None  # notification, e.g. notifications/initialized
        if method == "initialize":
            asked = params.get("protocolVersion")
            res = {"protocolVersion": asked if asked in SUPPORTED else PROTOCOL, "capabilities": {"tools": {}},
                   "serverInfo": {"name": NAME, "version": VERSION}}
        elif method == "ping":
            res = {}
        elif method == "tools/list":
            res = {"tools": TOOLS}
        elif method == "tools/call":
            p = params
            try:
                out = self.call(p.get("name"), p.get("arguments") or {})
                res = {"content": [{"type": "text", "text": json.dumps(out, ensure_ascii=False)}], "isError": False}
            except Exception as e:  # tool errors are results, not protocol errors (MCP spec)
                res = {"content": [{"type": "text", "text": "%s: %s" % (type(e).__name__, e)}], "isError": True}
        else:
            return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": "method not found: %s" % method}}
        return {"jsonrpc": "2.0", "id": mid, "result": res}


def serve(store_dir, stdin=sys.stdin, stdout=sys.stdout):
    """Read messages line by line until EOF; a malformed line gets a parse error reply."""
    srv = Server(store_dir)
    try:
        for line in stdin:
            if not line.strip():
                continue
            try:
                msg = json.loads(line)
            except ValueError:
                reply = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "parse error"}}
            else:
                reply = srv.handle(msg)
            if reply is not None:
                stdout.write(json.dumps(reply, ensure_ascii=False) + "\n")
                stdout.flush()
    finally:
        srv.tools.close()  # release the store even if a reply could not be written


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python -m relate_vault_memory.mcp_server STORE_DIR")
    serve(sys.argv[1])
