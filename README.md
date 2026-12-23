# Quipu

Memory for Claude Code that keeps up when things change.

Claude Code starts every session knowing nothing you told it last week. This
plugin fixes that without slowing the prompt down. It captures what each session
learned, keeps facts about people and organisations current with a dated
history, and puts the right memory in front of the model before it answers.

No model runs on the prompt path. Recall is SQLite full-text search plus a small
static embedding table, so typing stays instant.

Named after the quipu, the Andean knotted cords that held a record without
writing a word.

## Results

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

## Install

```
/plugin marketplace add brainyboon/quipu
/plugin install quipu@brainyboon
```

- `python3` on your `PATH` is the only hard requirement; the core is standard
  library only.
- `numpy` is optional. Install it for that same `python3` and both recall and
  conversation search also rank by meaning once the background job has run: it downloads a
  30 MB static embedding model once and builds the vectors, never inside a
  prompt. Until then, or without numpy, search uses keywords.
- The offline passes are model calls through `claude -p`, or any
  OpenAI-compatible endpoint you point `QUIPU_LLM_BASE_URL` at. They run at each
  session end, as new memories arrive, and in a daily curation sweep of up to a
  few dozen calls. On a Claude subscription that is plan usage; on an API key it
  is metered spend.

Memories live where Claude Code already keeps them:
`~/.claude/projects/<project>/memory/`.

Background jobs run from launchd or cron every ten minutes, never from a hook,
because Claude Code kills a hook's process group when the hook exits. Each job
decides for itself whether it is due. See [`launchd.plist.example`](launchd.plist.example).

## How it works

```
                  OFFLINE (a model is allowed)          EVERY PROMPT (no model)
session start ->  small always-loaded user profile
session end   ->  capture memories and fact notes       recall: up to 4 memories,
every 10 min  ->  enrich, embed, curate, verify                 at most 2 fact notes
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
- **Corrections** ([`src/memlib.py`](src/memlib.py)). When a session learns that
  a note is out of date, a dated line is added under it and recall shows it beside
  the note. The note itself is never rewritten. Until 1.2.0 these went to a review
  queue. Ours reached 1,494 and nobody had opened it.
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
| `QUIPU_FACTS_SCOPE` | `work` | what fact notes may record; `personal` adds family, health and money |
| `QUIPU_EMBED_MODEL` | `potion-base-8M` | static embedding model for meaning search |
| `QUIPU_FIND_POOL` | `200` | candidates gathered before ranking |
| `QUIPU_PYTHON` | `python3` | interpreter `mem` uses; on Windows point it at the real Python, not the Store stub |
| `QUIPU_PERSON` | `me` | multi-user only: who is at this machine. Leave unset on a single-user install; changing it starts a new profile and labels older notes as the default user's |
| `QUIPU_ROLE` | `primary` | multi-user only: `primary` runs curation, verification and skill detection; any other value runs only indexing, capture and its own profile |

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

MIT. Made at [Brainy](https://brainy.ink). The full story of how it was built and
measured: [brainy.ink/paper/claude-code-memory-system](https://brainy.ink/paper/claude-code-memory-system).
