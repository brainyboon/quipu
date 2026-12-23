#!/usr/bin/env python3
"""
install.py - connect this memory to Codex or Cursor.

Claude Code installs it as a plugin and does not need this. The other two read a
hooks.json, and this adds our lines to it and touches nothing else in the file.

  python3 install.py codex            then open Codex and approve them in /hooks
  python3 install.py cursor
  python3 install.py codex --remove
  python3 install.py status
"""

import json
import os
import shlex
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
MARK = os.path.join(HERE, "hooks") + os.sep
HOOKS = {
    "start": ("memory-session-start.py", 10),
    "prompt": ("memory-recall.py", 10),
    "tool": ("memory-tool.py", 5),
    "compact": ("memory-precompact.py", 15),
    "end": ("memory-session-end.py", 3),
}
EVENTS = {
    "codex": {"SessionStart": "start", "UserPromptSubmit": "prompt", "PostToolUse": "tool",
              "PreCompact": "compact", "SessionEnd": "end"},
    "cursor": {"sessionStart": "start", "beforeSubmitPrompt": "prompt", "postToolUse": "tool",
               "preCompact": "compact", "sessionEnd": "end"},
}


def config(agent):
    home = os.environ.get("CODEX_HOME") if agent == "codex" else None
    return os.path.join(home or os.path.expanduser("~/." + agent), "hooks.json")


def ours(entry):
    return MARK in json.dumps(entry).replace("\\\\", "\\")


def entry(agent, what):
    script, seconds = HOOKS[what]
    command = "%s %s" % (shlex.quote(sys.executable), shlex.quote(MARK + script))
    if agent == "cursor":
        return {"command": command, "timeout": seconds}
    return {"hooks": [{"type": "command", "command": command, "timeout": seconds}]}


def load(path):
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)              # a broken file stops here, unchanged


def change(agent, remove=False):
    path = config(agent)
    data = load(path)
    hooks = data.setdefault("hooks", {})
    for event, what in EVENTS[agent].items():
        kept = [e for e in hooks.get(event, []) if not ours(e)]
        hooks[event] = kept if remove else kept + [entry(agent, what)]
        if not hooks[event]:
            del hooks[event]
    if agent == "cursor":
        data.setdefault("version", 1)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if os.path.exists(path):
        with open(path, "rb") as src, open("%s.before-memory-%d" % (path, time.time()), "wb") as dst:
            dst.write(src.read())
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)
        fh.write("\n")
    os.replace(tmp, path)
    print("%s %s: %s" % (agent, "disconnected" if remove else "connected", path))
    if agent == "codex" and not remove:
        print("One step left: open Codex, type /hooks and approve the five new entries.")


def main():
    args = sys.argv[1:]
    if args[:1] == ["status"]:
        for agent in EVENTS:
            on = any(ours(e) for es in load(config(agent)).get("hooks", {}).values() for e in es)
            print("%-7s %s" % (agent, "connected" if on else "not connected"))
    elif args and args[0] in EVENTS:
        change(args[0], "--remove" in args)
    else:
        print(__doc__.strip())


if __name__ == "__main__":
    main()
