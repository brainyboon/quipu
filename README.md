# Quipu

**Your coding agent forgets what you decided. Quipu remembers, and brings it back at the moment it matters.**

On a public test of 61 bugs whose right fix was decided earlier, Claude Code had to be corrected
**0.84 times per bug with nothing saved and 0.08 with Quipu and its [picker](#the-picker) on**, or 0.42 with
the picker off, which is how it installs. It also beat
[Claude Code's own memory](#on-61-bugs). [The test](#on-61-bugs) and the code to repeat it are here.

Works in Claude Code and Codex, and in Cursor as a beta.

![Session 1: the user says money is rounded once, at the end. Session 2, a new session: Claude opens the cart file and the rule is recalled.](assets/demo.gif)

<sub>Drawn from a real run of two sessions, shortened.</sub>

## Install

```
/plugin marketplace add brainyron/quipu
/plugin install quipu@brainyron
```

That is the whole setup. No account, no API key, no server, no database to run. It
needs `python3`.

<details>
<summary><b>Codex</b></summary>

```
codex plugin marketplace add brainyron/quipu
codex plugin add quipu@brainyron
```

Then open Codex, type `/hooks`, and approve Quipu's five entries. Codex runs no hook you have
not approved.
</details>

<details>
<summary><b>Cursor</b> (beta)</summary>

```
git clone https://github.com/brainyron/quipu ~/.quipu
python3 ~/.quipu/install.py cursor
```

It adds five lines to `~/.cursor/hooks.json`, keeps a copy of the old file, and
`install.py cursor --remove` takes them out. Built to Cursor's documented hook format and
tested against it, but not yet inside Cursor itself. If something is off, please open an issue.
</details>

All three share one memory per project: decide it in one, the others know.

**Turn on the picker.** It takes the result above from 0.42 to 0.08, and it is off until you
say so, because it makes one small model call per message. Ask your agent to "run Quipu's
`mem picker on`". [What it costs](#the-picker).

**Start with a memory instead of an empty one.** Your old sessions are already on your
disk. Ask Claude to "run Quipu's `mem past 10`" in your project and it learns from the
last ten, one model call each.

**What it uses.** Saving and tidying notes are model calls through `claude -p`, or
`codex exec` if you only have Codex, after a session ends and in the background. On a Claude subscription that is plan
usage. On an API key it is metered. `QUIPU_BACKGROUND=off` stops the background
part. There is no telemetry.

## What you get

- **You say it once.** When a session ends, the decisions, traps and standing rules
  in it become short notes. Most sessions write nothing.
- **It comes back by itself.** The right notes appear with your message, and again
  when the agent opens a file one of them is about.
- **It reads your git history.** When a file opens, the commit that explains why it is the
  way it is comes with it, and Quipu says so if a later change undid it.
- **It keeps up when things change.** A new value goes on top with its date, the old
  one stays below as history.
- **You never wait for it.** No model runs between you and the answer. Recall takes
  about a tenth of a second.
- **It knows when to stay quiet.** "ok, go ahead" gets nothing.
- **Your notes are plain Markdown on your disk**, in the folder Claude Code already
  uses. Remove the plugin and they are still there.

## How it compares

The big ones all have a Claude Code plugin now, so the difference is what comes with it.

| | Quipu | [claude-mem](https://github.com/thedotmack/claude-mem) | [mem0](https://github.com/mem0ai/mem0) plugin | [Hindsight](https://github.com/hindsightai/hindsight) plugin |
| --- | --- | --- | --- | --- |
| account or key needed | none | none | Mem0 Platform key | depends where memory lives |
| what runs beside Claude | nothing between jobs | a local worker service | a background worker | their cloud, your server, or a local daemon |
| where your memory lives | Markdown files on your disk | a SQLite file on your disk | their cloud | their cloud, your server, or your machine |
| when it saves | session end | through the session | every five exchanges | in the background, and from git history |
| other agents | Codex, Cursor (beta) | yes, many | yes | yes, many |

From their own repositories, December 2026. They have far more users, and they work in
more places. If you want plain files, no service, no account, and the best published
result we know of on that test, this is for you.

## The picker

Finding the right note is the easy half. Choosing it is where memory systems lose. On
98 real messages, with 14 candidate notes each:

| who chooses | notes shown | useful | messages helped |
| --- | --- | --- | --- |
| arithmetic, what runs by default | 252 | 58 (23%) | 39 |
| **the picker** | 247 | **86 (35%)** | **52** |
| a perfect choice | 108 | 108 | 54 |

It is off by default because it is one small model call per message, about 2,300 tokens and 2 to 6
seconds, in the background. `src/mem picker on` starts it, `off` stops it, and it never
goes past 300 calls a day (`QUIPU_PICKER_CAP`). One person's notes, graded by one model
from the same family as the picker, so treat it as a strong hint and not a law.

What we tried and left out: recall after a failed command helped 6% of the time, and
scoring by names, topics or note type changed nothing.

## How it works

```
session start      a short profile of you, always loaded
your message       recall: up to 4 notes, no model
a file opens       recall: the note about that file, and the commit that explains it
session end        a model writes down what was worth keeping
in the background  index, enrich, resolve contradictions, check claims are still true
```

- **Capture** ([`src/capture.py`](src/capture.py)). At session end a model reads
  the conversation and writes a memory only when something is worth keeping: a
  trap, a decision and its reason, a standing rule. Most sessions write nothing.
- **Facts that track change** ([`src/capture.py`](src/capture.py)). A durable
  fact about a person or organisation is written once and updated when it
  changes. The new value goes on top with the day it started, and every old
  value stays below with its dates. By default it keeps to work: where someone
  is based, their role, their standing preferences. The prompt keeps health,
  family and money out unless you set `QUIPU_FACTS_SCOPE=personal`.
- **Enrichment** ([`src/enrich.py`](src/enrich.py)). An offline pass writes the
  words someone would actually type to reach each memory, so "am I about to
  break production" finds a note about deploy safety.
- **Recall** ([`hooks/memory-recall.py`](hooks/memory-recall.py)). Searches the
  prompt, sharpened by the last few turns. Keywords decide whether to speak at
  all; keywords and meaning together decide which memories come first. Once a
  store passes 200 notes, a message longer than a dozen words goes through one
  more step: a small arithmetic score, no model, for whether each note would
  actually help, which also weighs how old it is. Stays silent on "ok, go ahead",
  skips scripts and machine-generated turns, and never serves the same topic
  twice in a session.
- **Recall when a file is opened** ([`src/deliver.py`](src/deliver.py)). When
  Claude opens or edits a file that a note names, the note appears right there. At
  most one per file and four per session, and only when the note is really about
  that file. About one in three helped in our test (44 graded, one person's notes),
  against one in six without that rule. Costs about 40 ms per tool call.
- **Commits that explain a file** ([`src/commits.py`](src/commits.py)). Among the last 40
  commits on the file, the one whose message gives a reason and shares words with the task.
  At most three per session, about 30 ms, no model. In 27 real sessions of ours, 21 of the
  52 it showed were useful.
- **The picker, off by default** ([`src/picker.py`](src/picker.py)). A small model
  reads the 14 best candidates in the background and its picks arrive with the
  next tool call, so you never wait for it. A picked note arrives whole, one rule per line,
  with the day it was decided. See [above](#the-picker).
- **Corrections** ([`src/memlib.py`](src/memlib.py)). When a session learns that
  a note is out of date, a dated line is added under it and recall shows it beside
  the note. The note itself is never rewritten. Until 1.2.0 these went to a review
  queue. Ours reached 1,494 with none acted on.
- **Secrets** ([`src/memlib.py`](src/memlib.py)). Anything shaped like a live key,
  token or password is blanked before a turn or a memory is stored.
- **Conversation search** ([`src/sessions.py`](src/sessions.py),
  [`src/embed.py`](src/embed.py)). Every past turn is indexed. Candidates come
  from keywords and from meaning, gathered wide, fused by rank and cut late.
- **The 200-line limit** ([`src/curate.py`](src/curate.py)). Claude Code loads only
  the first 200 lines or 25 KB of `MEMORY.md`, and what falls off is the newest
  part. When the file gets close, plain pointers that recall already brings up by
  itself move to `_index/more-rules.md`. Lines marked HARD stay.
- **Curation** ([`src/curate.py`](src/curate.py)). Contradictions are resolved by
  superseding, never deleting. Every decision is logged and one command undoes it.
- **Verification** ([`src/verify.py`](src/verify.py)). A memory is a set of
  claims. The paths, branches, pull requests and cloud resources it names get
  probed, and a memory that stopped being true is labelled when it surfaces. A
  URL that times out can never mark a memory false.
- **Profile** ([`src/profile.py`](src/profile.py)). A short `USER.md` with the
  rules that matter on most tasks, always in context. When it overflows, the
  weakest line moves into searchable memory instead of the write failing.
- **Skills** ([`src/skills.py`](src/skills.py)). A procedure that recurs across
  sessions is drafted as a skill and stays inert until you promote it.

## Results

### On 61 bugs

[sde-bench](https://github.com/vectorize-io/sde-bench) is 61 bugs where the obvious fix passes the
test you can see and fails a hidden one. What the hidden test wants was decided earlier: in a
commit message, in a past conversation, or in a past conversation that was later corrected.
The score is how many times the agent has to be corrected per bug, 5 at most. Lower is better.

| corrections per bug | all 61 | from commits (28) | from conversations (27) | from corrected conversations (6) | the 47 never seen |
| --- | --- | --- | --- | --- | --- |
| Claude Code, no memory | 0.84 | 0.17 | 1.42 | 1.33 | 0.82 |
| no memory, as published | 0.85 to 0.92 | | | | |
| Hindsight, as published | 0.36 to 0.39 | | | | |
| Hindsight, its newest version, as published | 0.26 | 0.29 | 0.22 | 0.33 | |
| Quipu, picker off (as installed) | 0.42 | 0.04 | 0.75 | 0.72 | 0.35 |
| **Quipu, picker on** | **0.08** | **0.05** | **0.10** | **0.17** | **0.04** |

Fixed right the first time: 40% without memory, 64% with the picker off, 92% with it on. With
it on, one bug took 29 seconds instead of 72, and $0.15 of model use instead of $0.36, because an agent that knows the
answer does not go looking for it. Claude Sonnet 5, three runs of everything, 549 in all.

**Against Claude Code's own memory.** Claude Code can save notes by itself, and in the rows above
it had nothing saved. So on the 33 bugs that came from conversations, we first let Claude have
the conversation, message by message, with only its own memory on, and gave it the bug in a new
session. One round each:

| corrections per bug, 33 conversation bugs | | right first time |
| --- | --- | --- |
| nothing saved | 1.42 | 0% |
| Claude Code's own memory | 1.21 | 18% |
| Quipu, picker off (as installed) | 0.70 | 36% |
| **Quipu, picker on** | **0.09** | **91%** |

Its own memory works when it saves something: 0.38 on those bugs. It saved something in 8 of 33.
When you state a rule plainly it does better than that. In a small check with a shop's three rules
for answering customers, it remembered in 4 of 5 tries, and Quipu in 5 of 5.

Read it honestly:

- **It was made by the people behind Hindsight.** Their rows are the numbers they published,
  ours are three full runs on our own machine with the same model, prompt, hidden tests and
  limit. Our no-memory row lands close to theirs, which is the check that the setup matches.
- **We tuned on 14 of the 61 bugs** and froze the version before the other 47 were opened.
  Both numbers are above.
- **One bug got worse with memory.** Its old commit message says "case-insensitive" and the
  hidden test wants the opposite. Quipu repeated the message, and the agent believed it.
- **It moves a little between runs:** 0.07, 0.08 and 0.10, against 0.85, 0.80 and 0.85.
- **The picker matters.** Without it Quipu shows one line per note, and one line misses the
  exception that the hidden test is about. For what was decided in a commit it makes no difference.
- **It is one kind of work:** small repositories, bugs planted for the test, one at a time, and the answer is always
  somewhere in the past. Real days are messier. The next section is ours.

What moved the number most was not search. The agent found the right note, saw that the code
did not do that, and decided the note was old. Now each note says when it was decided and that
code which lacks it is not proof against it.

Repeat it: [`bench/coding_test.py`](bench/coding_test.py).

### On a public benchmark for facts

Graded on [MemConflict](https://github.com/EngTurtle/hermes-memconflict), a
benchmark of simulated users whose facts change over time, where a wrong answer
scores minus one. Every competitor's published answers were re-graded with the
same judge as ours: same 5 users, same 616 questions, same GPU.

| system | score | per question | evidence in top 5 | filing one conversation | context per question |
| --- | --- | --- | --- | --- | --- |
| mem0 | 0.520 | 0.477 | 69.4% | 31.6 s | 2,759 chars |
| **quipu** | **0.520** | **0.480** | 64.0% | **1.6 s** | **1,507 chars** |
| Supermemory | 0.483 | 0.429 | 61.1% | | 2,140 chars |
| RetainDB | 0.401 | | | | 1,825 chars |

Read it honestly:

- **These five users are kind to everyone.** mem0 publishes 0.392 over all 30
  users and scores 0.520 here, so nothing in this table converts back to the
  public leaderboard.
- **Honcho and Hindsight are missing.** They hand the model 114,804 and 40,606
  characters per question, and grading that on one GPU crawled. Honcho leads the
  public table and very likely leads here too.
- **Tuning never touched these users.** Every change was tuned on two other
  users and graded once on these five, by a rule fixed before any result came in.
- **A tie is a tie.** Two near-identical runs of ours, judged independently,
  differed by 0.007.

Method, what each change was worth, and how to reproduce it: [bench/](bench/README.md).
That run is from September 2026, before 1.2.0.

### On real work

A benchmark is not your terminal, so 1.2.0 was measured on the store it was built
for: 4,200 notes, 198 messages the operator really typed, and every note shown
graded by a model as "would change what the assistant does" or not. Each message
was matched only with notes that already existed when it was typed.

| | 1.1.0 | 1.2.0 |
| --- | --- | --- |
| notes shown | 755 | 606 |
| notes that helped | 95 (12.6%) | 110 (18.2%) |
| messages that got at least one useful note | 74 | 82 |

The 1.2.0 column is cross-validated: each message was scored by weights that never
saw it. It is still one person's store and one judge, and four notes in five still
do not help. Two mistakes we made on the way, so you can check for them in anyone's
numbers, including ours:

- Notes written *after* a conversation match that conversation perfectly. Leaving
  them in doubled the score.
- Our first sample was 57% lines written by the app, not by a person.

Upkeep, on the same laptop:

| | 1.1.0 | 1.2.0 |
| --- | --- | --- |
| reading new conversation, per run | 43 s | about 1 s |
| re-indexing notes, per run | 62 s | 0.1 s |
| checking for notes to embed, per run | 41 s | 0.1 s |
| reading context before each prompt, 1.8 GB session | 1.9 s and 1.2 GB of memory | 0.02 s |

## Commands

`src/mem` is the one entry point.

```
mem ask "deploy to production"   what recall would inject for that prompt
mem why "deploy to production"   the same, with scores and reasons
mem said "the pricing model"     search everything ever said, in every session
mem find "where did we land"     the same, ranked by meaning as well as words
mem facts                        every recorded fact, since when, what it replaced
mem who                          the always-loaded profile
mem stats | mem health           store size, enrichment coverage, index integrity
mem review                       what needs a human decision
mem verify                       check every claim against the real world
mem past 10                      learn from the last ten sessions already on disk
mem picker on|off|status         the background picker
mem undo <file>                  revert a supersession or a stale flag
mem maintain                     when each background job last ran
```

## Configuration

| variable | default | what it does |
| --- | --- | --- |
| `QUIPU_ROOT` | `~/.claude/projects/<project>/memory` | the memory directory |
| `QUIPU_STATE` | `<project>/.memory-state` | index database and job stamps |
| `QUIPU_TRANSCRIPTS` | `~/.claude/projects/<project>` | where session transcripts are read from |
| `QUIPU_LOGS` | `~/.claude/quipu/logs` | logs |
| `QUIPU_LLM_BASE_URL` | unset, uses `claude -p` | OpenAI-compatible endpoint for the offline passes |
| `QUIPU_LLM_MODEL` | `qwen3.5-4b` | model name at that endpoint |
| `QUIPU_LLM_AGENT` | `claude` when installed | `codex` runs the offline passes through `codex exec` |
| `QUIPU_BACKGROUND` | `on` | `off` stops upkeep from starting itself; use it if you prefer a scheduler |
| `QUIPU_PICKER_CAP` | `300` | most picker calls in one day |
| `QUIPU_PICKER_MODEL` | `haiku` | model the picker uses |
| `QUIPU_FACTS_SCOPE` | `work` | what fact notes may record; `personal` adds family, health and money |
| `QUIPU_EMBED_MODEL` | `potion-base-8M` | static embedding model for meaning search |
| `QUIPU_FIND_POOL` | `200` | candidates gathered before ranking |
| `QUIPU_PYTHON` | `python3` | interpreter `mem` uses; on Windows point it at the real Python, not the Store stub |
| `QUIPU_PERSON` | `me` | multi-user only: who is at this machine. Leave unset on a single-user install; changing it starts a new profile and labels older notes as the default user's |
| `QUIPU_ROLE` | `primary` | multi-user only: `primary` runs curation, verification and skill detection; any other value runs only indexing, capture and its own profile |

`numpy` is optional. With it, search also ranks by meaning: the background job
downloads a 30 MB embedding model once. Without it, search uses keywords.

Upkeep starts itself from a hook when none has run for 15 minutes. If you would rather
use launchd or cron, see [`launchd.plist.example`](launchd.plist.example).

## Making it forget

Put one pattern per line in `forget.txt` in the memory directory. New memories,
facts and indexed turns that match are never saved. It does not remove what is
already stored; delete those notes yourself.

## Tests

`python3 tests/test_memory.py` runs in under a second, with no model and no
network, in a throwaway folder.

## Design rules

1. **No model on the prompt path.** A model round trip from a hook took 8.6
   seconds. A full-text search takes milliseconds.
2. **Fetch wide, cut late.** On the benchmark, the sentence that answered the
   question was in the top 5 keyword hits 48% of the time and in the top 50 85%
   of the time.
3. **One store never fills the window.** Uncapped, fact notes took accuracy on
   conditional questions from 0.70 to 0.06.
4. **Never delete.** Supersede with a label, an audit log and an undo.
5. **A probe can prove life, never death.**
6. **A queue nobody reads is a bug.** Settle it safely or do not raise it.

## License

Named after the quipu, the Andean knotted cords that held a record without writing a
word.

MIT. Made by [Brainy Ron](https://github.com/brainyron) at [Brainy](https://brainy.ink). The full story of how it was built and
measured: [brainy.ink/paper/claude-code-memory-system](https://brainy.ink/paper/claude-code-memory-system).
