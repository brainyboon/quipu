#!/usr/bin/env python3
"""
memlib - shared core for Quipu.

Paths, schema, frontmatter, locking, and the offline LLM call. Everything else
in this directory imports from here.

Design rule that shapes the whole system: the LLM never runs in the prompt path.
A `claude -p` round trip measured 8.6s wall clock, and the recall hook blocks
the user's prompt. So all model work happens offline (enrichment, curation, capture)
and writes into the index; retrieval at prompt time is pure SQLite and stays
under 100ms.
"""

import hashlib
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time

try:                       # POSIX
    import fcntl
except ImportError:        # Windows: Claude Code runs natively there too
    fcntl = None
    import msvcrt


def flock_nb(fh):
    """Take an exclusive, non-blocking lock on an open file. Raises IOError if held.

    fcntl does not exist on Windows, and importing it at the top of this module
    took the whole memory system down there. msvcrt locks a byte range instead
    of the file, which is enough for a lock file nobody reads.
    """
    if fcntl is not None:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return
    fh.seek(0)
    try:
        msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError as exc:
        raise IOError(str(exc))


def funlock(fh):
    if fcntl is not None:
        fcntl.flock(fh, fcntl.LOCK_UN)
        return
    try:
        fh.seek(0)
        msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
    except OSError:
        pass


def detach_kwargs():
    """Popen kwargs for a child that must outlive the hook that started it.

    Claude Code kills a hook's process group when the hook exits. On POSIX a new
    session escapes that; on Windows the equivalent is a detached process in its
    own group, and start_new_session is silently ignored there.
    """
    if os.name == "nt":
        # CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP. Not DETACHED_PROCESS: a
        # detached child has no console, so every git and claude it starts
        # would open a window of its own on the desktop.
        return {"creationflags": 0x08000000 | 0x00000200}
    return {"start_new_session": True}


def quiet_windows_children():
    """Under pythonw (Task Scheduler), stop each child console app flashing a window."""
    if os.name != "nt" or not sys.executable.lower().endswith("pythonw.exe"):
        return
    real_init = subprocess.Popen.__init__

    def init(self, *a, **kw):
        kw["creationflags"] = kw.get("creationflags", 0) | 0x08000000
        real_init(self, *a, **kw)
    subprocess.Popen.__init__ = init


quiet_windows_children()


# ---------------------------------------------------------------- people
# Optional multi-user mode. QUIPU_PERSON names who is at this machine (default
# "me"); QUIPU_ROLE=primary runs the store-wide jobs (curation, verification,
# skill detection), any other role only its own share (index, capture).
PERSON = (os.environ.get("QUIPU_PERSON") or "me").strip().lower()
ROLE = (os.environ.get("QUIPU_ROLE") or "primary").strip().lower()


def author_of(meta):
    """Who a memory was written with. A note without an author tag belongs to the default person."""
    return (meta.get("metadata_author") or meta.get("author") or "me").strip().lower()


def user_md_name(pinned=False):
    """The default person's profile is USER.md; others get USER.<name>.md."""
    suffix = ".pinned.md" if pinned else ".md"
    return ("USER" if PERSON == "me" else "USER.%s" % PERSON) + suffix


# ---------------------------------------------------------------- paths

def _project_slug(cwd=None):
    """Claude Code's own naming for a project directory: /home/me/my_app -> -home-me-my-app."""
    cwd = cwd or os.environ.get("CLAUDE_PROJECT_DIR") or os.getcwd()
    # Every character that is not a letter or digit becomes "-". Replacing only
    # "/" matched on a Mac and missed on Windows, where C:\work\my_app is
    # stored as C--work-my-app.
    return re.sub(r"[^A-Za-z0-9]", "-", os.path.abspath(cwd))


def _default_root():
    """Where this project's auto-memory lives.

    Derived, not hardcoded, so the whole system installs into any project as a
    plugin. Falls back to this project's slug even before the directory exists.
    """
    env = os.environ.get("QUIPU_ROOT")
    if env:
        return os.path.expanduser(env)
    base = os.path.expanduser("~/.claude/projects")
    guess = os.path.join(base, _project_slug(), "memory")
    if os.path.isdir(guess):
        return guess
    # Older Claude Code versions replaced only "/", so "_" and "." survived.
    cwd = os.environ.get("CLAUDE_PROJECT_DIR") or os.getcwd()
    legacy = os.path.join(base, os.path.abspath(cwd).replace("/", "-"), "memory")
    if os.path.isdir(legacy):
        return legacy
    return guess


MEM_ROOT = _default_root()
STATE_ROOT = os.environ.get(
    "QUIPU_STATE",
    os.path.join(os.path.dirname(MEM_ROOT), ".memory-state"),
)
DB_PATH = os.path.join(STATE_ROOT, "memory.db")
LOCK_PATH = os.path.join(STATE_ROOT, "write.lock")
LOG_DIR = os.path.expanduser(os.environ.get(
    "QUIPU_LOGS", "~/.claude/quipu/logs"))

MEMORY_MD = os.path.join(MEM_ROOT, "MEMORY.md")

# Claude Code's auto-memory loader caps MEMORY.md at whichever comes first.
# Undocumented; confirmed by anthropics/claude-code#57574 and #25006.
MEMORY_MD_MAX_LINES = 200
MEMORY_MD_MAX_BYTES = 25000

SKIP_NAMES = {"MEMORY.md", "README.md", "AGENTS.md", "CLAUDE.md"}
SKIP_PREFIX = ("MEMORY.", ".")

# A rule does not get less true with age; a project status does. Half-life in
# days, per memory type, applied to the ranking score at read time. `None`
# means the memory never decays.
HALF_LIFE_DAYS = {
    "feedback": None,
    "user": None,
    "reference": 540.0,
    "project": 150.0,
    "index": 150.0,
    "note": 240.0,
    # A fact note carries its own history: the current value on top, every
    # earlier value below it with the date it stopped being true. Currency is
    # recorded inside the file, so the file itself must never fade.
    "fact": None,
}

# Rules outrank status reports when both match a prompt.
# A tiebreaker, not a thumb on the scale. Set too high, a weakly-matching rule
# outranks a memory that actually answers the question.
TYPE_WEIGHT = {
    "feedback": 1.15,
    "user": 1.12,
    "reference": 1.06,
    "project": 1.0,
    "index": 0.95,
    "note": 1.0,
    "fact": 1.10,
}


# ---------------------------------------------------------------- schema

SCHEMA = """
PRAGMA journal_mode=WAL;

CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v TEXT);

CREATE TABLE IF NOT EXISTS doc (
  id       INTEGER PRIMARY KEY,
  rel      TEXT NOT NULL UNIQUE,
  path     TEXT NOT NULL,
  name     TEXT NOT NULL,
  descr    TEXT NOT NULL DEFAULT '',
  kind     TEXT NOT NULL DEFAULT 'note',
  hash     TEXT NOT NULL,
  mtime    REAL NOT NULL,
  bytes    INTEGER NOT NULL DEFAULT 0,
  status   TEXT NOT NULL DEFAULT 'live',
  supersedes   TEXT NOT NULL DEFAULT '',
  superseded_by TEXT NOT NULL DEFAULT '',
  stale_note   TEXT NOT NULL DEFAULT '',
  -- Last time this memory was actually put in front of the model. A memory
  -- never retrieved across hundreds of sessions is the only honest argument
  -- for deleting it; write-time tells you nothing.
  last_retrieved REAL NOT NULL DEFAULT 0,
  retrieved_n    INTEGER NOT NULL DEFAULT 0
);

-- LLM-derived retrieval aids, keyed by content hash so a re-run is free
-- for unchanged files.
CREATE TABLE IF NOT EXISTS enrich (
  hash     TEXT PRIMARY KEY,
  rel      TEXT NOT NULL,
  topics   TEXT NOT NULL DEFAULT '',
  aliases  TEXT NOT NULL DEFAULT '',
  triggers TEXT NOT NULL DEFAULT '',
  entities TEXT NOT NULL DEFAULT '',
  summary  TEXT NOT NULL DEFAULT '',
  model    TEXT NOT NULL DEFAULT '',
  ts       REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS chunk (
  id      INTEGER PRIMARY KEY,
  doc_id  INTEGER NOT NULL,
  rel     TEXT NOT NULL,
  title   TEXT NOT NULL,
  descr   TEXT NOT NULL,
  kind    TEXT NOT NULL,
  body    TEXT NOT NULL,
  aids    TEXT NOT NULL DEFAULT '',
  mtime   REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS chunk_doc ON chunk(doc_id);
CREATE INDEX IF NOT EXISTS chunk_rel ON chunk(rel);

CREATE VIRTUAL TABLE IF NOT EXISTS fts USING fts5(
  title, descr, aids, body,
  content='chunk', content_rowid='id',
  tokenize='porter unicode61'
);
CREATE TRIGGER IF NOT EXISTS chunk_ai AFTER INSERT ON chunk BEGIN
  INSERT INTO fts(rowid, title, descr, aids, body)
  VALUES (new.id, new.title, new.descr, new.aids, new.body);
END;
CREATE TRIGGER IF NOT EXISTS chunk_ad AFTER DELETE ON chunk BEGIN
  INSERT INTO fts(fts, rowid, title, descr, aids, body)
  VALUES ('delete', old.id, old.title, old.descr, old.aids, old.body);
END;

-- Every control-plane mutation is recorded. A losing fact is never deleted
-- silently; the audit row is how a bad merge gets found later.
CREATE TABLE IF NOT EXISTS audit (
  id     INTEGER PRIMARY KEY,
  ts     REAL NOT NULL,
  action TEXT NOT NULL,
  target TEXT NOT NULL,
  detail TEXT NOT NULL DEFAULT '',
  actor  TEXT NOT NULL DEFAULT ''
);

-- Checkable assertions extracted from memories, one row per claim. `plane`
-- decides what a failure is allowed to mean: a control-plane probe (does this
-- file/branch/secret/instance exist) is authoritative, a data-plane probe
-- (does this URL respond) can prove life but never death, because unreachable
-- from this machine is not the same as down.
CREATE TABLE IF NOT EXISTS claim (
  id      INTEGER PRIMARY KEY,
  rel     TEXT NOT NULL,
  hash    TEXT NOT NULL,
  probe   TEXT NOT NULL,
  args    TEXT NOT NULL DEFAULT '{}',
  expect  TEXT NOT NULL DEFAULT '',
  quote   TEXT NOT NULL DEFAULT '',
  plane   TEXT NOT NULL DEFAULT 'control',
  status  TEXT NOT NULL DEFAULT 'unchecked',
  detail  TEXT NOT NULL DEFAULT '',
  checked REAL NOT NULL DEFAULT 0,
  created REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS claim_rel  ON claim(rel);
CREATE UNIQUE INDEX IF NOT EXISTS claim_uniq ON claim(hash, probe, args);

-- Every injection, so "why did it do that" is a lookup instead of an
-- investigation. Two silent-failure modes sit on this path: plugin-delivered
-- UserPromptSubmit output can be discarded while reporting success
-- (anthropics/claude-code#12151), and a single hook's output is replaced by a
-- stub past ~10,000 chars with no error. A nonce written here and echoed in the
-- block is the only way to know the context actually landed.
-- Which files a memory names. Opening one of them is a moment to recall it.
CREATE TABLE IF NOT EXISTS file_ref (
  base TEXT NOT NULL,
  path TEXT NOT NULL,
  rel  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS file_ref_base ON file_ref(base);
CREATE INDEX IF NOT EXISTS file_ref_rel ON file_ref(rel);

CREATE TABLE IF NOT EXISTS injection (
  id      INTEGER PRIMARY KEY,
  ts      REAL NOT NULL,
  session TEXT NOT NULL,
  nonce   TEXT NOT NULL,
  rels    TEXT NOT NULL DEFAULT '',
  chars   INTEGER NOT NULL DEFAULT 0,
  prompt  TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS injection_ts ON injection(ts);

-- Things the curator wants a human to look at rather than decide alone.
CREATE TABLE IF NOT EXISTS review (
  id      INTEGER PRIMARY KEY,
  ts      REAL NOT NULL,
  kind    TEXT NOT NULL,
  rels    TEXT NOT NULL,
  detail  TEXT NOT NULL,
  status  TEXT NOT NULL DEFAULT 'open'
);
"""


# CREATE TABLE IF NOT EXISTS is a no-op on an existing table, so a new column
# needs an explicit migration or it silently never appears.
MIGRATIONS = [
    ("doc", "last_retrieved", "REAL NOT NULL DEFAULT 0"),
    ("doc", "retrieved_n", "INTEGER NOT NULL DEFAULT 0"),
    ("doc", "sig", "TEXT NOT NULL DEFAULT ''"),
    ("doc", "noted", "REAL NOT NULL DEFAULT 0"),
    ("doc", "updates", "TEXT NOT NULL DEFAULT ''"),
]


def connect():
    os.makedirs(STATE_ROOT, exist_ok=True)
    con = sqlite3.connect(DB_PATH, timeout=15.0)
    con.executescript(SCHEMA)
    for table, column, decl in MIGRATIONS:
        cols = [r[1] for r in con.execute("PRAGMA table_info(%s)" % table)]
        if column not in cols:
            con.execute("ALTER TABLE %s ADD COLUMN %s %s" % (table, column, decl))
    con.commit()
    return con


def get_meta(con, key, default=None):
    row = con.execute("SELECT v FROM meta WHERE k=?", (key,)).fetchone()
    return row[0] if row else default


def set_meta(con, key, value):
    con.execute(
        "INSERT INTO meta(k,v) VALUES(?,?) "
        "ON CONFLICT(k) DO UPDATE SET v=excluded.v",
        (key, str(value)),
    )


def audit(con, action, target, detail="", actor="curator"):
    con.execute(
        "INSERT INTO audit(ts, action, target, detail, actor) VALUES (?,?,?,?,?)",
        (time.time(), action, target, detail, actor),
    )


# ---------------------------------------------------------------- locking


class MemoryLock(object):
    """Advisory lock around any write to the memory store.

    Several Claude sessions can run at once and they all share this
    directory. Without this, two session-end captures can interleave a
    read-modify-write of MEMORY.md and one loses.
    """

    def __init__(self, timeout=20.0):
        self.timeout = timeout
        self.fh = None

    def __enter__(self):
        os.makedirs(STATE_ROOT, exist_ok=True)
        self.fh = open(LOCK_PATH, "w")
        deadline = time.time() + self.timeout
        while True:
            try:
                flock_nb(self.fh)
                return self
            except IOError:
                if time.time() > deadline:
                    self.fh.close()
                    self.fh = None
                    raise RuntimeError("memory store busy: could not lock in %.0fs" % self.timeout)
                time.sleep(0.15)

    def __exit__(self, *exc):
        if self.fh:
            funlock(self.fh)
            self.fh.close()
            self.fh = None
        return False


# ---------------------------------------------------------------- files


def parse_frontmatter(text):
    """Return (meta, body). Tolerates malformed or absent frontmatter."""
    if not text.startswith("---"):
        return {}, text
    end = text.find("\n---", 3)
    if end == -1:
        return {}, text
    raw = text[3:end]
    body = text[end + 4:].lstrip("\n")
    meta = {}
    for line in raw.splitlines():
        line = line.rstrip()
        if not line or line.lstrip().startswith("#") or ":" not in line:
            continue
        k, _, v = line.partition(":")
        v = v.strip().strip("\"'")
        if v:
            meta.setdefault(k.strip(), v)   # `metadata:` nests `type:`; flatten
    return meta, body


def walk_memory():
    """Yield (abspath, rel, mtime) for every indexable memory file."""
    for dirpath, dirnames, filenames in os.walk(MEM_ROOT):
        dirnames[:] = [d for d in dirnames if not d.startswith(".") and d != "archive"]
        for fn in sorted(filenames):
            if not fn.endswith(".md") or fn in SKIP_NAMES or fn.startswith(SKIP_PREFIX):
                continue
            p = os.path.join(dirpath, fn)
            try:
                yield p, os.path.relpath(p, MEM_ROOT), os.path.getmtime(p)
            except OSError:
                continue


UPDATES_HEAD = "## Updates"
UPDATE_LINE = re.compile(r"^- (20\d\d-\d\d-\d\d) \(auto\): (.+)$", re.M)
MAX_UPDATES = 8


UPDATE_CHARS = 1000        # room for every part of a changed rule, not just its headline


def split_updates(raw):
    """(the note as written, [(day, text)] newest first) for one memory file."""
    i = raw.find("\n" + UPDATES_HEAD + "\n")
    if i < 0:
        return raw, []
    return raw[:i].rstrip("\n") + "\n", UPDATE_LINE.findall(raw[i:])


def add_update(rel, text, day=None):
    """Put a dated line under a memory without touching a word of the memory.

    A correction used to go to a review queue, and by 2026-12-23 there were
    1,494 of them that nobody had opened: the store knew a note was out of date
    and kept serving it. Rewriting notes automatically did damage in September,
    so nothing is rewritten here. The line is added, dated and marked (auto),
    recall shows it beside the note, and git holds every version.
    """
    text = re.sub(r"\s+", " ", redact(text or "")).strip()
    if len(text) > UPDATE_CHARS:         # end on a whole statement, never mid-word
        text = text[:UPDATE_CHARS]
        text = text[:max(text.rfind(". ") + 1, text.rfind(" "))]
    path = os.path.realpath(os.path.join(MEM_ROOT, rel or ""))
    if not text or not rel or not path.startswith(os.path.realpath(MEM_ROOT) + os.sep):
        return "nothing to add"
    if forgotten(text):
        return "forgotten (forget.txt)"
    try:
        with open(path, encoding="utf-8", errors="ignore") as fh:
            note, updates = split_updates(fh.read())
    except OSError:
        return "no such memory"
    words = _content_words(text)
    # "Cap it at 30s, not 60s" is all old words around one new number, and that
    # number is the whole correction.
    news = _numbers(text) - _numbers(note)
    if not news and len(words & _content_words(note)) >= 0.8 * len(words):
        return "already says it"
    # A later line on the same point replaces the earlier one.
    kept = [(d, t) for d, t in updates
            if len(words & _content_words(t)) < 0.6 * max(1, min(len(words), len(_content_words(t))))]
    kept = sorted(kept + [(day or time.strftime("%Y-%m-%d"), text)], reverse=True)[:MAX_UPDATES]
    write_atomic(path, note.rstrip("\n") + "\n\n" + UPDATES_HEAD + "\n\n"
                 + "\n".join("- %s (auto): %s" % u for u in kept) + "\n")
    return "added"


def _numbers(text):
    return set(re.findall(r"\d+(?:[.:]\d+)*", re.sub(r"\b\d{4}-\d\d-\d\d\b", "", text)))


def _content_words(text):
    return set(re.findall(r"[a-z0-9]{4,}", text.lower()))


def read_doc(path):
    """Return (meta, body, sha1, raw) for one memory file.

    The hash covers the note as written, not the lines added under it, so an
    update does not send the note back through the model for new search words.
    """
    with open(path, encoding="utf-8", errors="ignore") as fh:
        raw = fh.read()
    meta, body = parse_frontmatter(raw)
    return meta, body, hashlib.sha1(split_updates(raw)[0].encode("utf-8")).hexdigest(), raw


def doc_kind(meta, rel):
    kind = meta.get("metadata_type") or meta.get("type")
    if kind in HALF_LIFE_DAYS:
        return kind
    if rel.startswith("_index"):
        return "index"
    base = os.path.basename(rel)
    for prefix in ("feedback", "project", "reference", "user", "fact"):
        if base.startswith(prefix + "_"):
            return prefix
    return "note"


def split_sections(body, max_chars=2200):
    """Big files split on headings so a hit points at the relevant section."""
    if len(body) <= max_chars:
        return [("", body)]
    parts = re.split(r"\n(?=#{1,3} )", body)
    out, buf, head_of_buf = [], [], ""
    for part in parts:
        m = re.match(r"#{1,3} (.+)", part)
        head = m.group(1).strip() if m else ""
        if len(part) > max_chars:
            if buf:
                out.append((head_of_buf, "\n".join(buf)))
                buf, head_of_buf = [], ""
            for i in range(0, len(part), max_chars):
                out.append((head, part[i:i + max_chars]))
            continue
        if buf and sum(len(b) for b in buf) + len(part) > max_chars:
            out.append((head_of_buf, "\n".join(buf)))
            buf, head_of_buf = [], ""
        if not buf:
            head_of_buf = head
        buf.append(part)
    if buf:
        out.append((head_of_buf, "\n".join(buf)))
    return out or [("", body)]


def write_atomic(path, text):
    tmp = path + ".tmp.%d" % os.getpid()
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(text)
    shutil.move(tmp, path)


# ---------------------------------------------------------------- the model


class LLMError(Exception):
    pass


# The benchmark's fairness contract gives every provider the SAME internal
# model (qwen3.5-4b on vllm-gen). A Claude subscription is not available to a
# container and would not be fair anyway, so setting QUIPU_LLM_BASE_URL swaps the
# offline passes onto any OpenAI-compatible endpoint. Unset, nothing changes.
LLM_BASE_URL = os.environ.get("QUIPU_LLM_BASE_URL", "")
LLM_MODEL = os.environ.get("QUIPU_LLM_MODEL", "qwen3.5-4b")
LLM_API_KEY = os.environ.get("QUIPU_LLM_API_KEY", "EMPTY")


# 1,500 is ample: five facts and three memories are about a thousand. A small
# model at temperature 0 can fall into a repetition loop and write until the cap,
# and on the benchmark that cost 100 seconds per conversation on one persona
# (8,192 tokens at single-stream speed, every session) where others took two.
LLM_MAX_TOKENS = int(os.environ.get("QUIPU_LLM_MAX_TOKENS", "1500"))
# Offline extraction wants a JSON answer, not an essay about one. On a reasoning
# model the private think block shares the token budget, so a long think can
# truncate the JSON it was supposed to produce. Off by default for these calls;
# the benchmark's pinned answer and judge settings are separate and untouched.
LLM_THINKING = os.environ.get("QUIPU_LLM_THINKING", "0") in ("1", "true", "yes")


def _openai_chat(prompt, system=None, timeout=300, max_tokens=None):
    import json as _json
    import urllib.request as _u
    msgs = ([{"role": "system", "content": system}] if system else []) + \
           [{"role": "user", "content": prompt}]
    payload = {
        "model": LLM_MODEL, "messages": msgs,
        "temperature": 0.0, "max_tokens": max_tokens or LLM_MAX_TOKENS,
    }
    if not LLM_THINKING:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    body = _json.dumps(payload).encode()
    req = _u.Request(LLM_BASE_URL.rstrip("/") + "/chat/completions", data=body,
                     headers={"Content-Type": "application/json",
                              "Authorization": "Bearer " + LLM_API_KEY})
    try:
        with _u.urlopen(req, timeout=timeout) as r:
            d = _json.loads(r.read().decode())
    except Exception as exc:
        raise LLMError("%s: %s" % (type(exc).__name__, str(exc)[:200]))
    try:
        return (d["choices"][0]["message"]["content"] or "").strip()
    except (KeyError, IndexError):
        raise LLMError("unexpected response shape: %s" % str(d)[:200])


# Whose subscription the offline passes run on: "claude", "codex", or empty for
# whichever is installed, Claude first.
LLM_AGENT = os.environ.get("QUIPU_LLM_AGENT", "").strip().lower()


def _codex(prompt, system, timeout, env):
    """The same question through a Codex subscription: no hooks, no tools to write
    with, no session file left behind."""
    fd, out = tempfile.mkstemp(prefix="mem-codex-")
    os.close(fd)
    try:
        proc = subprocess.run(
            [shutil.which("codex") or "codex", "exec", "--ephemeral", "--skip-git-repo-check",
             "--ignore-user-config", "--ignore-rules", "--disable", "hooks", "-s", "read-only",
             "-c", "model_reasoning_effort=low", "-o", out, "-"],
            input=("%s\n\n%s" % (system, prompt) if system else prompt), capture_output=True,
            text=True, timeout=timeout, env=env, cwd=tempfile.gettempdir())
        if proc.returncode != 0:
            raise LLMError("codex exec exit %s: %s" % (proc.returncode, (proc.stderr or "")[-300:]))
        with open(out, encoding="utf-8") as fh:
            return fh.read().strip()
    except subprocess.TimeoutExpired:
        raise LLMError("codex exec timed out after %ss" % timeout)
    finally:
        os.unlink(out)


def claude(prompt, model="haiku", timeout=300, system=None):
    """Run a prompt through `claude -p`, billed to whatever your Claude CLI uses.

    Never call this from a hook that blocks the prompt: a round trip is
    seconds, not milliseconds. Offline paths only.

    QUIPU_CHILD guards the recursion: `claude -p` fires this machine's own
    SessionStart/UserPromptSubmit/SessionEnd hooks, so without the flag a
    capture run would spawn a capture run.
    """
    if LLM_BASE_URL:
        return _openai_chat(prompt, system=system, timeout=timeout)

    env = dict(os.environ)
    env["QUIPU_CHILD"] = "1"
    if LLM_AGENT == "codex" or not (LLM_AGENT or shutil.which("claude")) and shutil.which("codex"):
        return _codex(prompt, system, timeout, env)
    cmd = [
        shutil.which("claude") or "claude", "-p",
        "--model", model,
        "--output-format", "text",
        # No tools and no MCP servers. The prompt carries transcript text, and
        # anything pasted into a session can carry instructions. The old flags,
        # bypassPermissions plus an empty --allowed-tools, left every tool live:
        # on 2026-09-15 a test prompt through them wrote a file to disk. `--tools ""`
        # alone still left MCP tools that can run code, so both flags are needed.
        "--tools", "",
        "--strict-mcp-config",
        # No settings and no skills either: the user's own rules file was read on
        # every call, 6,000 tokens that had nothing to do with the question.
        "--setting-sources", "", "--disable-slash-commands", "--no-session-persistence",
    ]
    if system:
        cmd += ["--append-system-prompt", system]
    try:
        proc = subprocess.run(
            cmd, input=prompt, capture_output=True, text=True,
            timeout=timeout, env=env,
        )
    except subprocess.TimeoutExpired:
        raise LLMError("claude -p timed out after %ss" % timeout)
    if proc.returncode != 0:
        raise LLMError("claude -p exit %s: %s" % (proc.returncode, (proc.stderr or "")[:300]))
    return (proc.stdout or "").strip()


JSON_BLOCK = re.compile(r"```(?:json)?\s*(.*?)```", re.S)


def claude_json(prompt, model="haiku", timeout=300, system=None, retries=1):
    """claude() that must return JSON. Strips fences, retries once on garbage."""
    last = None
    for attempt in range(retries + 1):
        out = claude(prompt, model=model, timeout=timeout, system=system)
        text = out
        m = JSON_BLOCK.search(out)
        if m:
            text = m.group(1)
        text = text.strip()
        start = min([i for i in (text.find("["), text.find("{")) if i != -1] or [0])
        text = text[start:]
        try:
            return json.loads(text)
        except ValueError as exc:
            last = exc
            prompt = prompt + "\n\nYour previous reply was not valid JSON. Reply with JSON only, no prose, no fences."
    raise LLMError("model did not return JSON: %s" % last)


def rebind(root, state=None):
    """Point the whole system at a different store, in-process.

    The benchmark runs 30 isolated personas in one process, so the store path
    has to move without a restart. Modules that did `from memlib import
    MEM_ROOT` captured a VALUE, not a reference, so this patches them too
    rather than only rebinding here and silently leaving half the system
    pointed at the old directory.
    """
    global MEM_ROOT, STATE_ROOT, DB_PATH, LOCK_PATH, MEMORY_MD
    MEM_ROOT = os.path.abspath(os.path.expanduser(root))
    STATE_ROOT = os.path.abspath(os.path.expanduser(
        state or os.path.join(os.path.dirname(MEM_ROOT), ".memory-state")))
    DB_PATH = os.path.join(STATE_ROOT, "memory.db")
    LOCK_PATH = os.path.join(STATE_ROOT, "write.lock")
    MEMORY_MD = os.path.join(MEM_ROOT, "MEMORY.md")
    os.makedirs(MEM_ROOT, exist_ok=True)
    os.makedirs(STATE_ROOT, exist_ok=True)

    import sys as _sys
    mine = {"recall", "enrich", "curate", "capture", "verify", "sessions",
            "profile", "skills"}
    for name, mod in list(_sys.modules.items()):
        if name.split(".")[-1] not in mine or mod is None:
            continue
        for attr, val in (("MEM_ROOT", MEM_ROOT), ("STATE_ROOT", STATE_ROOT),
                          ("DB_PATH", DB_PATH), ("MEMORY_MD", MEMORY_MD)):
            if hasattr(mod, attr):
                setattr(mod, attr, val)
        if hasattr(mod, "USER_MD"):
            mod.USER_MD = os.path.join(MEM_ROOT, user_md_name())
    return MEM_ROOT, STATE_ROOT


# --- credentials ---------------------------------------------------------------

# Live credentials. A hit here means the push is refused.
BLOCKING = [
    ("AWS secret access key", r"(?i)aws.{0,20}secret.{0,20}[=:]\s*['\"]?[A-Za-z0-9/+=]{40}"),
    ("GitHub token",          r"gh[pousr]_[A-Za-z0-9]{30,}"),
    ("GitHub fine-grained",   r"github_pat_[A-Za-z0-9_]{50,}"),
    # The three `sk`/`rk` patterns carry a left boundary because nothing else
    # gives them one: English ends words in "sk" constantly, so `sk-[\w-]{32,}`
    # matched "never-a[sk-clarifying-questions-before-starting]" and blocked
    # every commit to a memory store whose whole subject is asking and tasks.
    # Same bug class as "mini" inside "gemini" and "synthes" inside
    # "synthesised": a substring match with no anchor.
    ("OpenAI key",            r"(?<![A-Za-z0-9])sk-(?:proj-)?[A-Za-z0-9_-]{32,}"),
    ("Anthropic key",         r"(?<![A-Za-z0-9])sk-ant-[A-Za-z0-9_-]{20,}"),
    ("Slack token",           r"xox[baprs]-[A-Za-z0-9-]{10,}"),
    ("Stripe key",            r"(?<![A-Za-z0-9])(?:sk|rk)_live_[A-Za-z0-9]{20,}"),
    ("Doppler token",         r"dp\.(?:st|sa|ct)\.[A-Za-z0-9_-]{30,}"),
    ("Private key block",     r"-----BEGIN (?:RSA |EC |OPENSSH |PGP )?PRIVATE KEY-----"),
    ("Google API key",        r"AIza[0-9A-Za-z_-]{35}"),
    ("Convex deploy key",     r"(?:prod|dev):[a-z-]+-[a-z]+-\d+\|[A-Za-z0-9]{30,}"),
    ("JWT with payload",      r"eyJ[A-Za-z0-9_-]{20,}\.eyJ[A-Za-z0-9_-]{20,}\.[A-Za-z0-9_-]{10,}"),
]

# Only for redaction: shapes too loose to refuse a commit over, and safe to blank.
REDACT_ALSO = [
    ("AWS key id",      r"\bAKIA[0-9A-Z]{16}\b"),
    ("Telegram token",  r"\b\d{8,10}:AA[A-Za-z0-9_-]{30,}"),
    ("Stripe test key", r"(?<![A-Za-z0-9])(?:sk|rk)_test_[A-Za-z0-9]{20,}"),
    ("Doppler token",   r"dp\.(?:st|sa|ct|pt|scim|audit)\.[A-Za-z0-9._-]{30,}"),
    ("token",           r"\beyJ[A-Za-z0-9_-]{15,}\.[A-Za-z0-9_-]{15,}\.[A-Za-z0-9_-]{10,}"),
    ("password in URL", r"(?<=://)[^/\s:@]+:[^/\s@]{6,}(?=@)"),
]
# password = "x", api_key: x. Only the value goes, and only when it looks random:
# letters and digits mixed, so prose like "token: see-doppler-core" survives.
ASSIGNED = re.compile(
    r"(?i)(\b(?:password|passwd|secret|api[_-]?key|access[_-]?key|token)\b[\"']?\s*[:=]\s*[\"']?)"
    r"(?=[A-Za-z0-9_\-./+]*\d)(?=[A-Za-z0-9_\-./+]*[A-Za-z])([A-Za-z0-9_\-./+]{16,})")
_REDACT = None


def redact(text):
    """Blank anything shaped like a live credential before it is stored.

    People paste keys into conversations, and an index makes them searchable
    forever and injects them back into later sessions. The scan in backup.py
    stops a key leaving the machine; this stops it being written down at all.
    """
    global _REDACT
    if not text:
        return text
    if _REDACT is None:
        _REDACT = [(n, re.compile(p)) for n, p in BLOCKING + REDACT_ALSO]
    for name, pat in _REDACT:
        text = pat.sub("[redacted %s]" % name, text)
    return ASSIGNED.sub(lambda m: m.group(1) + "[redacted]", text)


def log_line(name, *fields):
    try:
        os.makedirs(LOG_DIR, exist_ok=True)
        with open(os.path.join(LOG_DIR, name), "a") as fh:
            fh.write(
                "\t".join(
                    [time.strftime("%Y-%m-%d %H:%M:%S")]
                    + [str(f).replace("\t", " ").replace("\n", " ") for f in fields]
                )
                + "\n"
            )
    except Exception:
        pass


# Subjects the user asked never to be remembered. One regex per line in
# forget.txt in the memory directory, case ignored. capture.py never writes a
# memory or fact that matches, and sessions.py never indexes a turn that matches.
_FORGET = None
def forgotten(*parts):
    global _FORGET
    if _FORGET is None:
        path = os.path.join(MEM_ROOT, "forget.txt")
        try:
            _FORGET = [re.compile(l.strip(), re.I) for l in open(path, encoding="utf-8") if l.strip() and not l.startswith("#")]
        except OSError:
            _FORGET = []
    text = " ".join(str(p or "") for p in parts)
    return any(p.search(text) for p in _FORGET)
