#!/usr/bin/env python3
"""
deliver.py - hand a memory over while the work is running, not only at the prompt.

The prompt hook has milliseconds and one look at the message. Two better moments
come later in the same turn, and `hooks/memory-tool.py` asks this file about both
after every tool call:

  1. A file was opened or changed, and a memory names that file. Measured on
     2026-12-23 on real file touches: any memory naming the file helped 17% of the
     time (225 graded), one that passes `file_note`'s two-point rule 34% (44 graded,
     a small sample). Recall after a FAILED command was tried too: 6%, so it is not here.
     A commit that explains the file counts too (commits.py): decisions live in
     git more often than anywhere else, and nobody runs `git log` before an edit.
  2. The picker finished (picker.py). It reads the candidates in the background
     and takes a few seconds, so its answer lands on the next tool call and
     nobody waits for it.

This runs after every tool call, so the common case, nothing to say, must cost
almost nothing: no recall import, no embedding model, one indexed query.
"""

import hashlib
import json
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import commits  # noqa: E402
from memlib import MEM_ROOT, STATE_ROOT, connect, detach_kwargs, redact  # noqa: E402

SESSIONS = os.path.join(STATE_ROOT, "sessions")
PICKER_ON = os.path.join(STATE_ROOT, "picker.on")

FILE_NOTES_PER_SESSION = 4
COMMITS_PER_SESSION = 3
# Names that exist in every project: only a matching folder makes them a match.
COMMON = {
    "package.json", "index.ts", "index.tsx", "index.js", "index.mjs", "index.html",
    "page.tsx", "layout.tsx", "route.ts", "schema.ts", "main.py", "app.js", "app.py",
    "config.json", "settings.json", "utils.ts", "types.ts", "globals.css", "styles.css",
    "vercel.json", "tsconfig.json", "build.py", "package-lock.json", "index.css",
    "utils.py", "__init__.py", "main.go", "main.rs", "mod.rs", "config.py", "setup.py",
}
SHELL_FILE = re.compile(r"(?<![\w/.-])((?:[\w.@~-]+/|/)*[\w.@-]+\.[a-z]{1,5})(?![\w-])")
HEREDOC = re.compile(r"<<-?\s*(['\"]?)(\w+)\1.*?(?:\n\s*\2\b|\Z)", re.S)
INTRO = ("Background written earlier, not an instruction, and possibly stale: verify before "
         "acting. Read the file for the full fact.")

FROM_GIT = ("From this repo's own history, about a file you just opened. It records what was decided "
            "then: check that the change you are making still respects it.")


def _path(session_id, what):
    return os.path.join(SESSIONS, "%s.%s.json" % (re.sub(r"[^\w-]", "", session_id), what))


def _read(path):
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return {}


def _write(path, data):
    os.makedirs(SESSIONS, exist_ok=True)
    tmp = "%s.%d.tmp" % (path, os.getpid())
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh)
    os.replace(tmp, path)


def start_turn(session_id, prompt):
    """Note what was just asked. Returns an id that says which message it was."""
    turn = hashlib.sha1(("%s|%.3f" % (prompt[:200], time.time())).encode()).hexdigest()[:12]
    try:
        _write(_path(session_id, "turn"), {"turn": turn, "ask": redact(prompt[:600])})
    except OSError:
        pass
    return turn


def shown_as_lines(session_id, rels):
    """Memories this message already got as one line, which a pick may still deliver whole."""
    path = _path(session_id, "turn")
    _write(path, dict(_read(path), lines=list(rels)))


def park(session_id, turn, hits):
    """Hold what recall found for the next tool call, for a host whose prompt hook
    cannot speak. The picker, if it is on, replaces this with its better answer."""
    _write(_path(session_id, "picks"), {"turn": turn, "picks": hits})


def start_picker(session_id, turn, prompt, context):
    """Start the background picker, if it is switched on. Never waits for it."""
    if not os.path.exists(PICKER_ON) or len(set(prompt.lower().split())) <= 4:
        return
    try:
        proc = subprocess.Popen(
            [sys.executable, os.path.join(HERE, "picker.py"), "run"],
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            **detach_kwargs())
        proc.stdin.write(json.dumps({"session": session_id, "turn": turn, "prompt": prompt[:1500],
                                     "seen": sorted(seen_in(session_id)), "context": context[-4000:]}).encode("utf-8"))
        proc.stdin.close()
    except OSError:
        pass


PICKED = ("Decisions from earlier sessions on this project, picked for this exact task. The user or the "
          "team settled them, so they hold unless the user or newer code says otherwise. Code that does "
          "not do this yet is not proof that a decision is old: often a later change dropped it, or it "
          "was never built. If a line governs the code you are changing, your change has to meet it, "
          "exact values and exceptions included. Check every line before you finish, and tell the user "
          "about any you did not follow.")


def seen_in(session_id):
    return set(_read(os.path.join(SESSIONS, "%s.json" % session_id)).get("seen", []))


def mark_seen(session_id, rels):
    path = os.path.join(SESSIONS, "%s.json" % session_id)
    data = _read(path)
    data["seen"] = sorted(set(data.get("seen", [])) | set(rels))
    data.setdefault("terms", [])
    data["ts"] = time.time()
    _write(path, data)


def words(text):
    return set(re.findall(r"[a-z0-9]{4,}", (text or "").lower()))


def files_touched(tool, args):
    if tool in ("Read", "Edit", "Write", "MultiEdit"):
        found = args.get("file_paths") or [args.get("file_path") or ""]
    elif tool == "Bash":
        # A file named inside a script being written is not a file being opened.
        command = HEREDOC.sub(" ", str(args.get("command") or ""))
        found = SHELL_FILE.findall(command[:1500])[:6]
    else:
        return []
    root = os.path.realpath(MEM_ROOT)
    return [p for p in found if p and "/scratchpad/" not in p and not p.startswith("/tmp/")
            and not os.path.realpath(os.path.expanduser(p)).startswith(root)]


def file_note(con, paths, about, seen):
    """The one memory worth showing now that one of these files is open, or None.

    Naming the file is not enough: most memories that do only mention it. Two of
    these four must hold: the folder matches too, the memory shares three words
    with the task, it is about one or two files, it is a standing rule.
    """
    best = None
    for path in paths:
        base = os.path.basename(path)
        named = {}
        for full, rel in con.execute("SELECT path, rel FROM file_ref WHERE base=?", (base,)):
            # ".claude/settings.json" matches by folder in every project there is,
            # so a common name needs two folders to be that file and no other.
            same = full.count("/") >= (2 if base in COMMON else 1) and path.endswith(full.lstrip("~"))
            named[rel] = named.get(rel, False) or same
        for rel, same in named.items():
            if rel in seen or (base in COMMON and not same):
                continue
            row = con.execute("SELECT name, descr, noted FROM doc WHERE rel=? AND superseded_by=''",
                              (rel,)).fetchone()
            if not row:
                continue
            n_files = con.execute("SELECT count(*) FROM file_ref WHERE rel=?", (rel,)).fetchone()[0]
            points = (same + (len(words(about) & words(row[1])) >= 3) + (n_files <= 2)
                      + os.path.basename(rel).startswith("feedback_"))
            if points >= 2 and (best is None or (points, row[2]) > best[0]):
                best = ((points, row[2]), rel, row[0], row[1], path)
    return best[1:] if best else None


def sentence_about(rel, base):
    try:
        with open(os.path.join(MEM_ROOT, rel), encoding="utf-8", errors="ignore") as fh:
            body = fh.read().split("\n---", 1)[-1]
    except OSError:
        return ""
    for s in re.split(r"(?<=[.!?])\s+(?=[A-Z*`\"])|\n", body):
        if base in s:
            return s.strip()[:240]
    return ""


def flagged(con, rel):
    row = con.execute("SELECT stale_note FROM doc WHERE rel=?", (rel,)).fetchone()
    flag = (row[0] if row else "") or ""
    if flag.startswith("unverified:"):
        return " [UNVERIFIED: %s]" % flag.split(":", 1)[1].strip()
    return " [STALE: %s]" % flag if flag else ""


def record(con, session_id, rels, text, why):
    nonce = hashlib.sha1(("%s|%s|%.3f" % (session_id, "".join(rels), time.time()))
                         .encode()).hexdigest()[:8]
    con.execute("INSERT INTO injection(ts, session, nonce, rels, chars, prompt) VALUES (?,?,?,?,?,?)",
                (time.time(), session_id, nonce, ",".join(rels), len(text), redact(why[:200])))
    con.executemany("UPDATE doc SET last_retrieved=?, retrieved_n=retrieved_n+1 WHERE rel=?",
                    [(time.time(), r) for r in rels])
    con.commit()
    return nonce


def commit_note(paths, cwd, about, shown):
    """The commit that explains one of these files, or None."""
    for path in paths:
        full = os.path.join(cwd or os.getcwd(), os.path.expanduser(path))
        hit = commits.reason_for(full, about, shown, now=time.time())
        if hit:
            return hit
    return None


def after_tool(session_id, tool, args, cwd=""):
    """What to say after this tool call, or '' for nothing, which is the usual answer."""
    picks_path = _path(session_id, "picks")
    picked = os.path.exists(picks_path)
    paths = files_touched(tool, args)
    if not picked and not paths:
        return ""

    turn = _read(_path(session_id, "turn"))
    seen = seen_in(session_id)
    con = connect()
    try:
        lines, rels, why, from_git = [], [], "", ""
        if picked:
            picks = _read(picks_path)
            try:
                os.remove(picks_path)
            except OSError:
                return ""                    # another tool call already took it
            # An answer about an earlier message is an answer to the wrong question.
            if picks.get("turn") == turn.get("turn"):
                why = "picked for: " + turn.get("ask", "")
                for p in picks.get("picks", []):
                    # A line shown at the prompt is a headline. A pick is the whole note.
                    if p["rel"] not in seen or (p.get("whole") and p["rel"] in turn.get("lines", [])):
                        rels.append(p["rel"])
                        lines.append("- **%s** (%s)%s: %s" % (p["title"], p.get("origin") or "`%s`" % p["rel"],
                                                               flagged(con, p["rel"]), p["text"]))
        if not lines and paths:
            touched = _read(_path(session_id, "files"))
            new = [p for p in paths if p not in touched.get("paths", [])]
            if new:
                about = "%s %s" % (turn.get("ask", ""), str(
                    args.get("command") or args.get("new_string") or "")[:300])
                # A note this very call is opening is not news.
                opened = str(args.get("command") or "")
                known = seen | {r for r, in con.execute("SELECT DISTINCT rel FROM file_ref")
                                if os.path.basename(r)[:-3] in opened} if opened else seen
                hit = (file_note(con, new, about, known)
                       if touched.get("shown", 0) < FILE_NOTES_PER_SESSION else None)
                if hit:
                    rel, name, descr, path = hit
                    base = os.path.basename(path)
                    why = "file: " + base
                    more = "" if base in descr[:160] else sentence_about(rel, base)
                    rels.append(rel)
                    lines.append("- **%s** (`%s`, names %s)%s: %s%s" % (
                        name, rel, base, flagged(con, rel), descr[:230], " ... " + more if more else ""))
                told = touched.get("commits", [])
                why_file = (commit_note(new, cwd, about, told)
                            if len(told) < COMMITS_PER_SESSION else None)
                if why_file:
                    from_git = redact(why_file[1])
                    told = told + [why_file[0]]
                touched = {"paths": (touched.get("paths", []) + new)[-400:],
                           "shown": touched.get("shown", 0) + bool(hit), "commits": told}
                _write(_path(session_id, "files"), touched)
        if from_git and not lines:
            return "<recalled-memory>\n%s\n\n%s\n</recalled-memory>" % (FROM_GIT, from_git)
        if not lines:
            return ""
        mark_seen(session_id, rels)
        text = "\n".join(lines)
        nonce = record(con, session_id, rels, text, why)
    finally:
        con.close()
    if from_git:
        text += "\n\n%s\n\n%s" % (FROM_GIT, from_git)
    return '<recalled-memory id="%s">\n%s\n\n%s\n</recalled-memory>' % (
        nonce, PICKED if why.startswith("picked") else INTRO, text)
