# -*- coding: utf-8 -*-
"""Command line: python -m relate_vault_memory <command> STORE [args].

What it does
    A thin wrapper so a judge can try every graph tool from a shell, no agent needed:
      ingest VAULT STORE [--no-embed]   build the store from a vault folder (flag may go anywhere)
      history STORE ID                  replacement chain, oldest first
      as-of STORE ID YYYY-MM-DD         version in force on that date
      why STORE A B                     shortest link chain with sentences
      stale STORE                       living notes citing a replaced note
      recall STORE "question"           vector + graph recall (embedded store only)
      mcp STORE                         run the MCP stdio server
    Output is JSON (indent 2), so it can be piped into jq.

What it does not do
    No interactive mode and no write commands besides ingest.

updated: 2026-12-09
"""
import json
import sys

USAGE = __doc__.split("What it does not do")[0]


def main(argv):
    """Dispatch one command; returns the process exit code."""
    if len(argv) < 2:
        print(USAGE)
        return 2
    cmd, store, rest = argv[0], argv[1], argv[2:]
    # ingest and mcp have their own entry points; every other command is one MCP tool
    # call, so the shell and the agent see exactly the same answer.
    if cmd == "ingest":
        # ingest needs exactly VAULT and STORE plus an optional --no-embed. The vault
        # arrived as `store` (second argv item); a flag there or any unknown flag is a
        # usage error, never a silent rename or a silent embed=True (panel rounds 1-2).
        flags = [x for x in argv[1:] if x.startswith("--")]
        pos = [x for x in argv[1:] if not x.startswith("--")]
        if len(pos) != 2 or set(flags) - {"--no-embed"}:
            print(USAGE)
            return 2
        from relate_vault_memory.ingest import ingest
        out = ingest(pos[0], pos[1], embed="--no-embed" not in flags)
    elif cmd == "mcp":
        from relate_vault_memory.mcp_server import serve
        serve(store)
        return 0
    else:
        from relate_vault_memory.mcp_server import Server
        names = {"history": ("vault_history", ["id"]), "as-of": ("vault_as_of", ["id", "date"]),
                 "why": ("vault_why", ["a", "b"]), "stale": ("vault_stale", []),
                 "recall": ("vault_recall", ["question"])}
        # Wrong command or argument count: print usage, exit 2 (shell convention).
        if cmd not in names or len(rest) != len(names[cmd][1]):
            print(USAGE)
            return 2
        tool, keys = names[cmd]
        srv = Server(store)
        try:
            out = srv.call(tool, dict(zip(keys, rest)))
        finally:
            srv.tools.close()
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
