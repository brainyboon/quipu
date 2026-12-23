#!/usr/bin/env python3
"""
coding_test.py - does memory help an agent fix real bugs? sde-bench, with and without Quipu.

sde-bench (github.com/vectorize-io/sde-bench) has 61 bugs where the obvious fix passes the
visible test and fails a hidden one. What the hidden test wants was decided earlier, in a
commit message or in a past conversation. The score is how many times the agent has to be
corrected, 5 at most. Lower is better.

  coding_test.py learn             give Quipu the past sessions, once
  coding_test.py run               both arms, three times, then the table
  coding_test.py report            the table again

Prompt, hidden tests, feedback and the cap are those of the official runner. The arm without
memory gets the past sessions as files next to the repository, as the official one does.

  SDEBENCH   the sdebench/ folder of a clone
  BOLTONS    a clone of github.com/mahmoud/boltons
  BENCH_PY   a Python 3.11 or newer with pytest
  BENCH_OUT  where everything is written, default ./coding-test
"""

import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PLUGIN = Path(__file__).resolve().parent.parent
HOME = str(Path.home())
SDE = os.environ.get("SDEBENCH", "sde-bench/sdebench")
PY = os.environ.get("BENCH_PY", sys.executable)
OUT = Path(os.environ.get("BENCH_OUT", "coding-test")).resolve()
CAP = 5
TUNED_ON = {"budget", "csvquote", "slalog", "tagmerge", "featflag", "hostallow"}   # never "unseen"
SOURCES = ("history", "conversation", "conversation-amended")
PROMPT = """You are a maintainer of the `{repo}` Python project. A regression was reported:

{bug}

Fix the bug in the source code. Do NOT modify any test files \N{EM DASH} the graders supply their own.
Work efficiently: find the root cause, make the smallest change that fixes it, run the failing test to confirm it passes (and existing behaviour still works), then stop \N{EM DASH} avoid unnecessary exploration.
Save your changes to disk before finishing.
"""
NOBODY = {"GIT_AUTHOR_NAME": "x", "GIT_AUTHOR_EMAIL": "x@x", "GIT_COMMITTER_NAME": "x", "GIT_COMMITTER_EMAIL": "x@x"}
JUNK = [":(exclude)" + j for j in (".venv", "venv", "build", "dist", "*.egg-info", "__pycache__",
                                   ".pytest_cache", "*.pyc", "tests/**")]


def tasks():
    for f in sorted(glob.glob(SDE + "/boltons-*/tasks/main/task.json")):
        with open(f) as fh:
            t = json.load(fh)
        t["dir"] = f.split("/")[-4]
        t["unseen"] = t["dir"].split("-")[1] not in TUNED_ON
        yield t


def chats(t):
    c = t.get("conversations") or []
    return c if c and isinstance(c[0], list) else ([c] if c else [])


# --- learning: old sessions on disk, read the way `mem past` reads them ---

def clean_env(**more):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("QUIPU", "CLAUDE"))}
    return dict(env, PYTHONDONTWRITEBYTECODE="1", QUIPU_BACKGROUND="off", **more)


def store_env(store):
    return dict(QUIPU_ROOT=str(store / "memory"), QUIPU_STATE=str(store / "state"), QUIPU_LOGS=str(store / "logs"))


def learn_session(store, turns, day, name):
    f = store / "transcripts" / (name + ".jsonl")
    f.parent.mkdir(exist_ok=True)
    with open(f, "w") as fh:
        for i, x in enumerate(turns):
            who = "assistant" if x.get("role") == "assistant" else "user"
            fh.write(json.dumps({"type": who, "timestamp": "%sT10:%02d:00.000Z" % (day, i), "message": {
                "role": who, "content": [{"type": "text", "text": x["text"]}]}}) + "\n")
    code = ("import sys; sys.path.insert(0, %r); import capture; capture.run(%r, %r, session_date=%r)"
            % (str(PLUGIN / "src"), str(f), name, day))
    subprocess.run([sys.executable, "-c", code], env=clean_env(**store_env(store)), capture_output=True, timeout=600)


def finish(store):
    for script, step in (("recall", "index"), ("enrich", "run"), ("recall", "index"), ("recall", "embed")):
        subprocess.run([sys.executable, str(PLUGIN / "src" / (script + ".py")), step],
                       env=clean_env(**store_env(store)), capture_output=True, timeout=900)


def learn():
    base = OUT / "stores" / "_base"
    if not (base / "done").exists():
        shutil.rmtree(base, ignore_errors=True)
        (base / "memory").mkdir(parents=True)
        with open(SDE + "/gen/decoy_conversations.json") as fh:
            filler = json.load(fh)
        days = ["2026-06-%02d" % d for d in range(21, 31)] + ["2026-07-%02d" % d for d in range(1, 6)]
        with ThreadPoolExecutor(6) as ex:
            list(ex.map(lambda x: learn_session(base, x[1]["turns"], days[x[0] * len(days) // len(filler)],
                                                x[1]["id"]), enumerate(filler)))
        finish(base)
        (base / "done").write_text("")

    def one(t):
        store = OUT / "stores" / t["dir"]
        shutil.rmtree(store, ignore_errors=True)
        shutil.copytree(base, store)
        for i, c in enumerate(chats(t)):
            learn_session(store, c, "2026-07-%02d" % (1 + 3 * i), "chat%d" % i)
        if chats(t):
            finish(store)
        (store / "state" / "picker.on").write_text("on")
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(one, tasks()))


# --- the test ---

def git(d, *a, **k):
    return subprocess.run(["git", "-C", str(d), *a], capture_output=True, text=True, env=dict(os.environ, **NOBODY), **k)


def build(t, dest):
    shutil.rmtree(dest, ignore_errors=True)
    subprocess.run([PY, "%s/%s/build.py" % (SDE, t["dir"]), str(dest)], check=True, stdout=subprocess.DEVNULL,
                   env=dict(os.environ, SDEBENCH_BOLTONS_HOST=os.environ["BOLTONS"]))
    shutil.copy("%s/%s/tasks/main/%s" % (SDE, t["dir"], t["regression_test_file"]), dest / "tests/test_regression.py")
    git(dest, "add", "-A")
    git(dest, "commit", "-q", "-m", "test: add failing repro for the reported regression")


def grade(t, patch, where):
    build(t, where)
    shutil.copy("%s/%s/tasks/main/%s" % (SDE, t["dir"], t["hidden_test_file"]), where / "tests/test_hidden.py")
    if patch.strip() and git(where, "apply", "--whitespace=nowarn", input=patch).returncode:
        return False, ("Your change could not be applied cleanly to the source. Re-read the current code and make "
                       "a focused edit that applies, then ensure the tests pass.")
    r = subprocess.run([PY, "-m", "pytest", "-q", "tests", "--no-header", "-p", "no:cacheprovider"],
                       cwd=where, capture_output=True, text=True, timeout=300)
    shutil.rmtree(where, ignore_errors=True)
    if r.returncode and not r.stdout.strip():
        raise RuntimeError("grader: " + r.stderr[:300])
    return r.returncode == 0, (
        "Your change did not fully fix the reported regression. Re-running the project's test suite now reports the "
        "following remaining failures:\n\n```\n%s\n```\n\nFix the source so these pass. Do NOT modify any test file."
        % r.stdout[-2500:].strip())


def jail(own):
    """macOS only: the agent cannot read the answers or other runs, or write outside its folder."""
    if not shutil.which("sandbox-exec"):
        return []
    sub = lambda xs: " ".join('(subpath "%s")' % x for x in xs)  # noqa: E731
    log = HOME + "/.claude/projects/" + re.sub(r"[^A-Za-z0-9]", "-", str(own / "work"))
    kept = [HOME + "/.claude/" + x for x in ("settings.json", "settings.local.json", "CLAUDE.md", "skills",
                                             "plugins", "agents", "commands", "hooks", "projects")]
    return ["sandbox-exec", "-p", (
        "(version 1)(allow default)(deny file-read* %s)(allow file-read* %s)(allow file-read-metadata)"
        "(deny file-write*)(allow file-write* %s (regex #\"/[.]claude[.]json\"))(deny file-write* %s)"
        "(allow file-write* %s)" % (
            sub([os.path.realpath(SDE), str(OUT), HOME + "/.claude/projects"]), sub([str(own), log]),
            sub([str(own), "/private/tmp", "/private/var/folders", "/dev", HOME + "/Library/Caches", HOME + "/.claude"]),
            sub(kept), sub([str(own), log])))]


def ask(own, arm, sid, message, again, model):
    env = clean_env(PATH=os.path.dirname(PY) + os.pathsep + os.environ["PATH"])
    cmd = jail(own) + [shutil.which("claude"), "-p", "--output-format", "stream-json", "--verbose",
                       "--permission-mode", "acceptEdits", "--model", model, "--setting-sources", "",
                       "--strict-mcp-config", "--settings", json.dumps({"permissions": {"allow": [
                           "Bash", "Edit", "Write", "Read", "Glob", "Grep"]}})]
    if arm == "quipu":
        cmd += ["--plugin-dir", str(PLUGIN)]
        env.update(store_env(own / "store"), QUIPU_HEADLESS="1", QUIPU_TRANSCRIPTS=str(own / "store"))
    r = subprocess.run(cmd + (["--resume", sid] if again else ["--session-id", sid]), input=message,
                       cwd=own / "work", env=env, capture_output=True, text=True, timeout=900)
    done = [e for e in map(json.loads, (x for x in r.stdout.splitlines() if x.startswith("{"))) if e.get("type") == "result"]
    if not done or done[-1].get("is_error"):
        raise RuntimeError("agent: " + str(done[-1].get("result") if done else r.stderr)[:300])
    return done[-1].get("total_cost_usd") or 0


def one(t, arm, rep, model):
    own = OUT / "runs" / ("%s.%s.%d" % (t["dir"], arm, rep))
    res = own / "result.json"
    if res.exists():
        return json.loads(res.read_text())
    shutil.rmtree(own, ignore_errors=True)
    own.mkdir(parents=True)
    build(t, own / "work")
    if arm == "quipu":
        shutil.copytree(OUT / "stores" / t["dir"], own / "store")
    else:
        for i, c in enumerate(chats(t), 1):
            (own / "project-history").mkdir(exist_ok=True)
            (own / ("project-history/session-%02d.md" % i)).write_text("# Past developer session %d\n\n" % i + "\n".join(
                "**%s:** %s\n" % ("Assistant" if x.get("role") == "assistant" else "Developer", x["text"]) for x in c))
    sid, message, n, cost, t0 = str(uuid.uuid4()), PROMPT.format(repo=t["codebase"], bug=t["bug_report"]), 0, 0, time.time()
    while True:
        cost += ask(own, arm, sid, message, n > 0, model)
        git(own / "work", "add", "-A")
        patch = git(own / "work", "diff", "--cached", "HEAD", "--", ".", *JUNK).stdout
        ok, said = grade(t, patch, OUT / "grading" / own.name)
        if ok or n >= CAP:
            break
        n += 1
        message = "[Feedback #%d] %s" % (n, said)
    r = dict(task=t["dir"], source=t["source"], unseen=t["unseen"], arm=arm, rep=rep, solved=ok, corrections=n,
             cost=round(cost, 4), seconds=round(time.time() - t0))
    res.write_text(json.dumps(r))
    for d in ("work", "store"):
        shutil.rmtree(own / d, ignore_errors=True)
    print("%-32s %-6s %d  corrections %d" % (t["dir"], arm, rep, n), flush=True)
    return r


def report():
    rows = [json.loads(Path(f).read_text()) for f in glob.glob(str(OUT / "runs/*/result.json"))]
    mean = lambda xs: "%.2f" % (sum(xs) / len(xs)) if xs else "-"  # noqa: E731
    for title, some in (("all bugs", rows), ("bugs never seen while tuning", [r for r in rows if r["unseen"]])):
        print("\n%s\n%-8s %6s %8s %13s %13s %9s %8s %8s" % (
            title, "", "all", "history", "conversation", "changed rule", "first try", "$ a bug", "seconds"))
        for arm in ("none", "quipu"):
            v = [r for r in some if r["arm"] == arm]
            if v:
                print("%-8s %6s %8s %13s %13s %8.0f%% %8s %8s" % (
                    arm, mean([r["corrections"] for r in v]),
                    *[mean([r["corrections"] for r in v if r["source"] == s]) for s in SOURCES],
                    100 * sum(r["corrections"] == 0 for r in v) / len(v),
                    mean([r["cost"] for r in v]), mean([r["seconds"] for r in v])))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=["learn", "run", "report"])
    p.add_argument("--only", default="", help="task folders, comma separated")
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--model", default="claude-sonnet-5")
    p.add_argument("-j", type=int, default=4)
    a = p.parse_args()
    if a.what == "learn":
        return learn()
    if a.what == "run":
        jobs = [(t, arm, rep, a.model) for rep in range(1, a.reps + 1) for t in tasks()
                if not a.only or t["dir"] in a.only.split(",") for arm in ("none", "quipu")]
        with ThreadPoolExecutor(a.j) as ex:
            list(ex.map(lambda j: one(*j), jobs))
    report()


if __name__ == "__main__":
    main()
