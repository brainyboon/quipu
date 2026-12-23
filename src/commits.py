#!/usr/bin/env python3
"""
commits.py - the reason a file is the way it is, from the repo's own history.

Teams write decisions down in one place without being asked: the body of a commit
message. "Half-cents round DOWN because the bank does" is in no document and in no
conversation, and an agent about to change the rounding never runs `git log` first.
So when a file is opened, this looks for a commit on that file whose message
explains something, and hands over the one that fits the task.

It also checks whether that commit still holds. If most of the lines it added are
gone, a later change may have undone the decision without meaning to, which is
exactly the bug someone is usually there to fix.

No model, no index, nothing stored: one `git log` on one file, with a time limit.
"""

import os
import re
import subprocess

SCAN = 40                # commits on this file, newest first
TIME_LIMIT = 1.0         # a huge repo gets silence, not a wait
MIN_BODY = 80
SHOW = 1500
FRESH_HOURS = 6          # younger than this is this session's own work

TRAILER = re.compile(r"(?im)^\s*(co-authored-by|signed-off-by|reviewed-by|acked-by|tested-by|change-id|"
                     r"cc|generated with|\W*generated with|refs?|fixes|closes|cherry picked from|claude-session).*$")
# Words that carry a reason or a rule rather than a list of what changed.
REASON = re.compile(r"(?i)\b(because|since|so that|otherwise|instead of|rather than|never|always|only|must|"
                    r"exactly|not allowed|on purpose|intentional\w*|invariant|breaks?|broke|decided|agreed|"
                    r"the reason|do not|don't|cannot|requires?|rejects?|limit)\b")
SEP, END = "\x1f", "\x1e"


def git(folder, *args):
    try:
        out = subprocess.run(["git", "-C", folder, *args], capture_output=True, timeout=TIME_LIMIT,
                             env=dict(os.environ, GIT_OPTIONAL_LOCKS="0", GIT_TERMINAL_PROMPT="0"))
    except (OSError, subprocess.SubprocessError):
        return ""
    return out.stdout.decode("utf-8", "ignore") if out.returncode == 0 else ""


def words(text):
    return {w[:7] for w in re.findall(r"[a-z0-9]{4,}", (text or "").lower())}


def undone(folder, base, sha):
    """True when most of what this commit added to the file is no longer there."""
    try:
        with open(os.path.join(folder, base), encoding="utf-8", errors="ignore") as fh:
            now = {line.strip() for line in fh}
    except OSError:
        return False
    diff = git(folder, "show", "--no-ext-diff", "--no-textconv", "--format=", "--unified=0", sha, "--", base)
    added = [line[1:].strip() for line in diff.split("\n") if line.startswith("+") and not line.startswith("+++")]
    added = [a for a in added if len(a) >= 8]
    return len(added) >= 2 and sum(a not in now for a in added) >= 0.5 * len(added)


def reason_for(path, about, shown=(), now=None, until=""):
    """(sha, text) of the commit worth reading before touching this file, or None."""
    folder, base = os.path.split(path)
    if not os.path.isfile(path):
        return None
    out = git(folder, "log", "-n", str(SCAN), "--no-merges", *(["--until=" + until] if until else []),
              "--format=%h" + SEP + "%at" + SEP + "%as" + SEP + "%s" + SEP + "%b" + END, "--", base)
    task, best = words(about), None
    for age, row in enumerate(out.split(END)):
        parts = row.strip().split(SEP)
        if len(parts) != 5 or parts[0] in shown:
            continue
        sha, at, day, subject, body = parts
        if now and now - int(at or 0) < FRESH_HOURS * 3600:
            continue
        body = re.sub(r"\s+", " ", TRAILER.sub("", body)).strip()
        if len(body) < MIN_BODY:
            continue
        shared = len(task & words(subject + " " + body))
        reasons = len(set(m.lower() for m in REASON.findall(body)))
        if shared < 2 or not reasons:
            continue
        rank = (shared + min(reasons, 3), -age)
        if best is None or rank > best[0]:
            best = (rank, sha, day, subject, body)
    if not best:
        return None
    _, sha, day, subject, body = best
    text = "- **%s** (commit `%s`, %s, changed %s): %s" % (
        subject[:120], sha, day, base, body[:SHOW] + ("..." if len(body) > SHOW else ""))
    if undone(folder, base, sha):
        text += " [Most lines this commit added are gone from the file: a later change may have undone it.]"
    return sha, text
