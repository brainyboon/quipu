#!/usr/bin/env python3
"""
PostToolUse hook: recall in the middle of the work. See src/deliver.py for when
it speaks. Silent on almost every call, and any error here is swallowed: a memory
problem must never get in the way of a tool call.
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("CLAUDE_PLUGIN_ROOT") or os.path.dirname(HERE)
SRC = os.path.join(ROOT, "src")
if not os.path.isdir(SRC):
    SRC = os.path.normpath(os.path.join(HERE, "..", "..", "system", "memory"))


def main():
    headless = (os.environ.get("CLAUDE_CODE_ENTRYPOINT", "").startswith("sdk")
                and not os.environ.get("QUIPU_HEADLESS"))
    if os.environ.get("QUIPU_CHILD") or headless:
        return
    sys.path.insert(0, SRC)
    import hosts
    payload = hosts.read_event()
    # A subagent works on a slice of the task and has its own window.
    if payload.get("agent_id") or not payload.get("session_id"):
        return
    hosts.project_dir(payload)
    import deliver
    text = deliver.after_tool(payload["session_id"], payload.get("tool_name") or "",
                              payload.get("tool_input") or {}, payload.get("cwd") or "")
    if text:
        print(hosts.answer(payload["host"], "PostToolUse", text[:8000]))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        pass
    sys.exit(0)
