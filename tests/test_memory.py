#!/usr/bin/env python3
"""Behaviour the store depends on. No model, no network, a throwaway home.

  python3 tests/test_memory.py
"""
import json
import os
import sys
import tempfile
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TMP = tempfile.mkdtemp(prefix="memtest-")
os.environ["QUIPU_TRANSCRIPTS"] = os.path.join(TMP, "logs")
os.makedirs(os.environ["QUIPU_TRANSCRIPTS"])
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import capture, curate, deliver, maintain, memlib, picker, recall, sessions  # noqa: E402,E401

ROOT, _ = memlib.rebind(os.path.join(TMP, "memory"), os.path.join(TMP, "state"))
deliver.MEM_ROOT, deliver.SESSIONS = ROOT, os.path.join(TMP, "state", "sessions")
deliver.PICKER_ON = os.path.join(TMP, "state", "picker.on")
maintain.STAMPS = os.path.join(TMP, "state", "maintain")
LOG = os.path.join(os.environ["QUIPU_TRANSCRIPTS"], "s1.jsonl")


def note(rel, descr, body="Body text."):
    path = os.path.join(ROOT, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        fh.write("---\nname: %s\ndescription: %s\n---\n\n%s\n" % (rel[:-3], descr, body))
    return path


def row(role, text):
    return json.dumps({"type": role, "timestamp": "2026-12-01T10:00:00Z",
                       "message": {"content": text}}) + "\n"


def turns():
    con = memlib.connect()
    out = [r[0] for r in con.execute("SELECT text FROM turn WHERE sid='s1' ORDER BY seq")]
    con.close()
    return out


def bump(path):
    t = os.path.getmtime(path) + 5
    os.utime(path, (t, t))


class Sessions(unittest.TestCase):
    def test_reads_only_what_was_added(self):
        with open(LOG, "w") as fh:
            fh.write(row("user", "first message, long enough to be kept"))
            fh.write(row("assistant", "second message, long enough to be kept"))
        sessions.index(verbose=False)
        self.assertEqual(len(turns()), 2)
        with open(LOG, "a") as fh:
            fh.write(row("user", "third message, long enough to be kept"))
            fh.write('{"type":"user","message":{"content":"half written')
        bump(LOG)
        seen = []
        real = sessions.read_turns
        sessions.read_turns = lambda p, o=0: seen.append(o) or real(p, o)
        try:
            self.assertEqual(sessions.index(verbose=False), 1)
        finally:
            sessions.read_turns = real
        self.assertGreater(seen[0], 0, "resumed from an offset, not from the start")
        self.assertEqual([t.split()[0] for t in turns()], ["first", "second", "third"])
        # A rewritten file is read whole again, with nothing doubled.
        with open(LOG, "w") as fh:
            fh.write(row("user", "rewritten message, long enough to be kept") * 2)
        bump(LOG); bump(LOG)
        sessions.index(verbose=False)
        self.assertEqual([t.split()[0] for t in turns()], ["rewritten", "rewritten"])


class Secrets(unittest.TestCase):
    def test_blanked(self):
        for s in ("ghp_" + "a1B2" * 9, "AKIA" + "ABCD1234" * 2, "sk-ant-" + "x9Y8" * 8,
                  "postgres://bob:hunter2" + "secret@" + "dbhost/x", 'password = "Tr0ubador4AndThree99"'):
            self.assertIn("[redacted", memlib.redact("here it is " + s), s)

    def test_prose_survives(self):
        for s in ("commit 93a96c7d1b116d26663328172205474e80ef05c9 fixed it",
                  "never-ask-clarifying-questions-before-starting-the-work",
                  "token: see the doppler project", "https://example.com/a/b?c=d"):
            self.assertEqual(memlib.redact(s), s)


class Updates(unittest.TestCase):
    def test_added_under_the_note_never_into_it(self):
        path = note("reference_port.md", "The api listens on port 8000", "It listens on 8000.")
        before = open(path).read()
        sha = memlib.read_doc(path)[2]
        self.assertEqual(memlib.add_update("reference_port.md", "Moved to port 8200 behind nginx",
                                           "2026-12-02"), "added")
        self.assertTrue(open(path).read().startswith(before.rstrip("\n")))
        self.assertEqual(memlib.read_doc(path)[2], sha, "the note itself did not change")
        self.assertEqual(memlib.add_update("reference_port.md", "It listens on port 8000"),
                         "already says it")
        self.assertEqual(memlib.add_update("../outside.md", "Something new entirely"), "nothing to add")
        recall.build_index()
        self.assertIn("8200", recall.relevant_update("reference_port.md", ["nginx", "port"]))
        self.assertEqual(recall.relevant_update("reference_port.md", ["giraffe"]), "")

    def test_fact_history_keeps_them(self):
        f = {"entity": "acme", "attribute": "city", "value": "Lisbon"}
        rel = capture.write_fact(f, "2026-11-01")[0]
        memlib.add_update(rel, "Warehouse lease there ends in March", "2026-11-05")
        self.assertEqual(capture.write_fact(dict(f, value="Porto"), "2026-12-01")[1], "changed")
        text = open(os.path.join(ROOT, rel)).read()
        self.assertIn("Current: Porto", text)
        self.assertIn("(auto): Warehouse lease", text)
        self.assertEqual(text.count("Warehouse"), 1)


class Index(unittest.TestCase):
    def test_incremental_equals_full(self):
        def snap():
            con = memlib.connect()
            out = con.execute("SELECT rel,title,descr,body FROM chunk ORDER BY rel,title,body").fetchall()
            con.close()
            return out
        a = note("project_a.md", "Alpha launch plan")
        note("project_b.md", "Beta launch plan")
        recall.build_index()
        note("project_c.md", "Gamma launch plan")
        os.remove(a)
        recall.build_index()
        got = snap()
        recall.build_index(force=True)
        self.assertEqual(got, snap())
        self.assertNotIn("project_a.md", [r[0] for r in got])


class MidWork(unittest.TestCase):
    """Recall after a tool call: a file was opened, or the picker answered."""

    def setUp(self):
        note("feedback_checkout.md", "Checkout totals are rounded once, at the end",
             "The rounding lives in `web/cart/totals.ts`.")
        note("project_many.md", "Release notes for the spring launch",
             "Touched a.ts, b.ts, c.ts, web/cart/other.ts and d.ts.")
        recall.build_index()

    def say(self, sid, tool, **args):
        return deliver.after_tool(sid, tool, args)

    def test_opening_a_named_file(self):
        deliver.start_turn("f1", "fix the rounding in checkout")
        self.assertEqual(self.say("f1", "Read", file_path="/repo/web/cart/nothing.ts"), "")
        self.assertEqual(self.say("f1", "Read", file_path="/repo/b.ts"), "", "a mention is not enough")
        out = self.say("f1", "Edit", file_path="/repo/web/cart/totals.ts")
        self.assertIn("feedback_checkout.md", out)
        self.assertEqual(self.say("f1", "Read", file_path="/other/web/cart/totals.ts"), "", "once a session")
        self.assertEqual(self.say("f3", "Bash", command="cat web/cart/totals.ts m/feedback_checkout.md"), "",
                         "already opening that note")
        self.assertIn("feedback_checkout.md", self.say("f2", "Bash", command="cat web/cart/totals.ts | head"))

    def test_only_files_really_opened_count(self):
        touched = lambda c: deliver.files_touched("Bash", {"command": c})  # noqa: E731
        self.assertEqual(touched("python3 - <<'E'\nopen('web/cart/totals.ts')\nE\ncat web/a.ts"), ["web/a.ts"])
        note("feedback_settings.md", "Never edit the checkout settings by hand", "See `.claude/settings.json`.")
        recall.build_index()
        self.assertEqual(self.say("f4", "Read", file_path="/repo/.claude/settings.json"), "")

    def test_picks_arrive_once_and_only_for_their_message(self):
        job = {"session": "p1", "prompt": "please round the checkout totals properly", "context": ""}
        cands = [c["rel"] for c in recall.candidates(job["prompt"])]
        k = cands.index("feedback_checkout.md")
        job["turn"] = deliver.start_turn("p1", job["prompt"])
        asked = []
        picker.run(job, model=lambda q: asked.append(q) or 'Sure: {"pick": [%d, 99, "x", %d]}' % (k, k))
        self.assertIn("feedback_checkout.md", asked[0])
        out = self.say("p1", "Grep", pattern="x")
        self.assertEqual(out.count("feedback_checkout.md"), 1)
        self.assertEqual(self.say("p1", "Grep", pattern="x"), "")
        job["session"], job["turn"] = "p2", deliver.start_turn("p2", job["prompt"])
        picker.run(job, model=lambda q: '{"pick": [%d]}' % k)
        deliver.start_turn("p2", "something else entirely")
        self.assertEqual(self.say("p2", "Grep", pattern="x"), "", "an answer to an older message")

    def test_picker_stays_off_and_stays_capped(self):
        real, started = deliver.subprocess.Popen, []
        deliver.subprocess.Popen = lambda *a, **k: started.append(a)
        try:
            deliver.start_picker("p3", "t", "a message with plenty of words in it", "")
        finally:
            deliver.subprocess.Popen = real
        self.assertEqual(started, [], "off until someone switches it on")
        cap, picker.DAILY_CAP = picker.DAILY_CAP, 0
        try:
            self.assertFalse(picker.spend())
        finally:
            picker.DAILY_CAP = cap
        for junk in ("", "no json", '{"pick": "all"}', '{"pick": [true, -1, 50]}'):
            self.assertEqual(picker.parse(junk, 5), [])


class Background(unittest.TestCase):
    def test_upkeep_starts_itself_once(self):
        real, started = maintain.subprocess.Popen, []
        maintain.subprocess.Popen = lambda *a, **k: started.append(k["env"])
        key = "QUIPU_BACKGROUND"
        try:
            os.environ[key] = "off"
            self.assertFalse(maintain.start_if_idle())
            del os.environ[key]
            self.assertTrue(maintain.start_if_idle())
            self.assertFalse(maintain.start_if_idle(), "a recent pass means nothing to start")
        finally:
            maintain.subprocess.Popen = real
            os.environ.pop(key, None)
        self.assertEqual(len(started), 1)


class PastSessions(unittest.TestCase):
    def test_an_old_session_never_overrides_a_newer_fact(self):
        fact = {"entity": "Globex", "attribute": "plan", "value": "the yearly plan"}
        rel, status = capture.write_fact(fact, session_date="2026-05-01")
        self.assertEqual(status, "new")
        old = capture.write_fact(dict(fact, value="the monthly plan"), session_date="2026-02-01")
        self.assertEqual(old[1], "older than what is known")
        self.assertIn("yearly", open(os.path.join(ROOT, rel)).read())

    def test_picks_real_unlearned_sessions(self):
        folder = os.path.join(TMP, "transcripts")
        os.makedirs(folder)
        for i, (name, entry) in enumerate((("a", "cli"), ("b", "sdk-cli"), ("c", "cli"))):
            with open(os.path.join(folder, name + ".jsonl"), "w") as fh:
                for k in range(6):
                    fh.write(json.dumps({"type": "user", "entrypoint": entry, "message": {
                        "content": "a long enough line of real conversation " * 8}}) + "\n")
            os.utime(fh.name, (1000 + i, 1000 + i))
        got = [os.path.basename(p) for p in capture.past_sessions(folder, {"c"}, 5)]
        self.assertEqual(got, ["a.jsonl"])


class IndexFile(unittest.TestCase):
    def test_never_left_over_the_loader_cap(self):
        for i in range(230):
            note("feedback_r%d.md" % i, "Rule %d" % i)
        lines = ["# Memory Index", "## Always-on rules"]
        lines += ["- [Rule %d](feedback_r%d.md)%s" % (i, i, " - HARD: never" if i % 10 == 0 else "")
                  for i in range(230)]
        with open(memlib.MEMORY_MD, "w") as fh:
            fh.write("\n".join(lines))
        curate.compact_memory_md(verbose=False)
        text = open(memlib.MEMORY_MD).read()
        moved = open(os.path.join(ROOT, curate.MORE_RULES)).read()
        self.assertTrue(curate.check_memory_md()[0])
        self.assertEqual(text.count("HARD"), 23, "hard rules stay loaded")
        for i in range(230):
            self.assertIn("feedback_r%d.md" % i, text + moved)
        again = curate.compact_memory_md(verbose=False)
        self.assertEqual(open(memlib.MEMORY_MD).read(), text, "a second run changes nothing")


if __name__ == "__main__":
    unittest.main()
