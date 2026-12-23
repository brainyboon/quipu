#!/usr/bin/env python3
"""
hosts.py - one memory, three coding agents.

Claude Code, Codex and Cursor all run hooks: a command that gets an event as JSON
and may answer with text for the model. The events mean the same and are spelled
differently, so everything host-specific lives here and nowhere else.

  Claude Code  the shape everything else in this project speaks
  Codex        the same events and the same answer; edits arrive as one patch,
               and the session log has its own format
  Cursor       other names, and its prompt hook cannot speak to the model at all.
               What recall found is parked for the first tool call instead, which
               is where a picked memory is delivered anyway (deliver.py)

All three share one store per project folder. A decision made in one agent is
known in the others.
"""

import json
import os
import re
import sys

CURSOR_TOOLS = {"Shell": "Bash", "Terminal": "Bash", "ReadFile": "Read", "StrReplace": "Edit",
                "EditFile": "Edit", "WriteFile": "Write"}
PATCHED = re.compile(r"(?m)^\*\*\* (?:Update|Add|Delete) File: (.+)$")
# What a host writes into the log as if the user had typed it.
NOT_TYPED = ("<environment_context", "# AGENTS.md", "<user_instructions", "<permissions",
             "<INSTRUCTIONS", "<turn_aborted", "<recalled-memory", "<skill")
WRAPPERS = re.compile(r"</?(?:user_query|user_message)>")


def host_of(payload):
    if "conversation_id" in payload or "cursor_version" in payload:
        return "cursor"
    if "turn_id" in payload or os.environ.get("PLUGIN_ROOT") or "/.codex/" in str(
            payload.get("transcript_path") or ""):
        return "codex"
    return "claude"


def read_event(raw=None):
    """The event in Claude Code's words, plus `host`."""
    payload = json.loads(raw if raw is not None else sys.stdin.read())
    host = host_of(payload)
    p = dict(payload, host=host)
    args = p.get("tool_input")
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            args = {"command": args}
    args = dict(args) if isinstance(args, dict) else {}
    tool = p.get("tool_name") or ""
    if host == "cursor":
        p["session_id"] = p.get("session_id") or p.get("conversation_id")
        p["cwd"] = p.get("cwd") or (p.get("workspace_roots") or [""])[0]
        tool = CURSOR_TOOLS.get(tool, tool)
        args.setdefault("file_path", args.get("path") or args.get("target_file") or "")
    if isinstance(args.get("command"), list):
        args["command"] = " ".join(str(x) for x in args["command"])
    if tool == "apply_patch":
        patch = str(args.get("command") or args.get("input") or args.get("patch") or "")
        args = {"file_paths": PATCHED.findall(patch), "new_string": patch[:2000]}
        tool = "Edit"
    p["tool_name"], p["tool_input"] = tool, args
    return p


def project_dir(payload):
    """Which project's memory this is. Only Claude Code sets the variable itself."""
    if payload.get("host") != "claude" and payload.get("cwd"):
        os.environ.setdefault("CLAUDE_PROJECT_DIR", project_root(payload["cwd"]))


def project_root(cwd):
    """The folder with .git above cwd, so a session started deeper finds the same store."""
    d = os.path.abspath(cwd)
    while d != os.path.dirname(d):
        if os.path.exists(os.path.join(d, ".git")):
            return d
        d = os.path.dirname(d)
    return os.path.abspath(cwd)


def answer(host, event, text):
    """What to print so that `text` reaches the model."""
    if host == "cursor":
        return json.dumps({"additional_context": text})
    return json.dumps({"hookSpecificOutput": {"hookEventName": event, "additionalContext": text}})


def turn_of(row):
    """(role, text) of one session log line from any of the three, or None."""
    if row.get("type") == "response_item":                       # Codex
        row = row.get("payload") or {}
        if row.get("type") != "message":
            return None
        role, content = row.get("role"), row.get("content")
    elif row.get("type") in ("user", "assistant"):               # Claude Code
        role, content = row["type"], (row.get("message") or {}).get("content")
    elif row.get("role") and isinstance(row.get("message"), dict):   # Cursor
        role, content = row["role"], row["message"].get("content")
    else:
        return None
    if role not in ("user", "assistant"):
        return None
    if isinstance(content, list):
        content = " ".join(c.get("text", "") for c in content if isinstance(c, dict)
                           and c.get("type") in ("text", "input_text", "output_text"))
    if not isinstance(content, str) or content.lstrip().startswith(NOT_TYPED):
        return None
    return role, WRAPPERS.sub(" ", content)
