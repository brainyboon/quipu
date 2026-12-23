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
import capture, curate, memlib, recall, sessions  # noqa: E402,E401

ROOT, _ = memlib.rebind(os.path.join(TMP, "memory"), os.path.join(TMP, "state"))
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
