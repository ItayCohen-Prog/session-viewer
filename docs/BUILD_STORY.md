# How Agent Replay was built

Agent Replay went through many review rounds before it was merged. Each round used a new
reviewer with no memory of earlier ones, the full brief and one instruction: try to break it.
This page records what they found, what changed as a result, and the measured effect. It was
built as a feature of Session Viewer, which has since taken the name Agent Replay.

All numbers are real. They come from one developer's archive of about 11,600 sessions. No
session content appears here.

## What the reviews caught

| Rounds | Theme | Examples of what a reviewer reproduced |
| --- | --- | --- |
| 1, 2 | Scores that flattered | Invalid answers and crashes were left out of the success rate. One right answer and three broken ones scored 100%. Tool results could return a full private prompt. |
| 3 to 6 | A grader that could be fooled | A submitted `statistics.py` lost to the standard library, so broken code passed. A child process printing `ok` broke the verdict. A later timeout erased a failure that was already certain. |
| 7 to 10 | Errors that vanished on import | Cursor, Gemini and T3 marked a tool call as failed, but the importer dropped the mark. Six test sessions with three failures produced zero signals. |
| 11 to 15 | Outcomes in unusual places | Failed delegations, JSON inside strings, nonzero exits in structured results, and partial answers recorded as final. |
| 16 to 21 | The wrong request blamed | Late edits, overlapping runs and unlinked messages attached a failure to a neighboring prompt or model. |
| 22 to 25 | Missing data | A failed run with no recorded prompt borrowed the previous one. An upgraded archive kept old gaps. Changing a default model rewrote history. |
| 26 | Success read as failure | Ordinary Gemini output and edit previews counted as errors. |
| 27 | Checks and sandbox of the experiment itself | Writing a command's name in a file counted as running it. A trial could read the whole saved login and reach services on the host. Cursor rules were never read. A case the model skipped was stored as "nothing found". |
| 28 | Checks again, and files nobody read | A command in backticks inside a commit message still counted as run, and `env -u CI …` hid a real one. A fix to Codex's own instruction file was replayed in a client that never reads that file, so a good fix scored zero. Three README commands failed as written. |
| 29 | Which model is which | `gpt-oss:20b` was read as version 20, so an old local trial replaced the current GPT. One release spelled two ways counted as two models. A session that switched models counted failures of the excluded one. An API key was visible in the process list. |
| 30 | Clients nobody had tried | OpenCode, VS Code, Hermes and Grok CLI results lost their failure status, so four broken sessions showed zero signals. `SECRET_KEY=` and `DB_PASS=` reached the analyst unmasked. |
| 31 | Rules that moved | Codex labels the repository's `AGENTS.md` with the folder it was started in. Replay looked only there, decided the rule was gone and reported that no instruction was at fault. One session from a deleted clone hid a whole group. |
| 32 | Rules that already exist | Replay proposed a new rule because "no rule covers this" without reading the file. After the user applied a fix, the next run proposed it again. |
| 33 | A file that cannot be read | On Python 3.13, one session recorded under `/root` stopped the whole command, because the newer version our tests used locally hides that error. Applied deletions were shown as outdated, and a rule that was only to be shortened as already fixed. |
| 34 | Words in common are not meaning in common | Two new rules about commit messages were merged into one, and after applying it the other was reported as already present. A preference learned in one project could land in the personal file, depending on folder depth. |
| 35 | The same words, said again | A user who corrected three sessions in exactly the same words was counted once, as if the sessions were copies. The more consistent the user, the more likely the tool was to miss the preference. |
| 36 | Paying for cases without a cure | Groups from clients that record no instructions can never lead to an edit, but the model read them first. Twenty-four of those ended the run before the one real finding. |

Every blocker was reproduced on synthetic data first, then fixed with a regression test. Rounds
1 to 36 all ended in REJECT. Round 37 found no blocker and accepted the work, which was then merged.

After the merge we installed it on the machine whose archive is measured here and used it there. That
showed three things no review had: T3 Code loads Claude Code plugins too and then lists each tool twice,
a full report reads 560 MB of tool output and takes 40 seconds without saying so, and a fix could mention
"R3", a label only the model had seen. A follow-up fixed those and the smaller notes from round 37. One
note was that identical closing lines could make separate corrections look like copies. The obvious
repair, comparing the requests, was wrong: on the real archive it split seven true copies, because one
host shows a notice where another shows the request. Round 38 rejected the first version of that follow-
up: its new test passed only where Claude Code is installed, and a narrower filter let the client's own
notes through as instructions when its config folder has another name. Using the installed version a
second time showed one more: each run words a fix a little differently, so the list held 13 entries for 7
problems. The list now shows the newest wording and names the earlier ones. Rounds 40 to 42 rejected
three versions that could hide a different fix. The fourth compares only the words a fix adds, with a
limit measured on 1,662 pairs of fixes from 25 real runs, and shows the title of everything it folds.

Reviewers worked by building small archives and running the real importer, not by reading the
diff. That is how they found that most defects sat in the seams: between a client's file format
and the index, or between the index and the report.

## The turning point

After round 26 the tool was careful, tested and not useful enough. It could count failures, but
its advice came from a fixed list with one rule per signal. "Rerun the tests after a failure" is
true and changes nothing.

The bar became: take real cases where a developer's own instructions caused bad behavior, change
the instruction, replay, and show that the behavior improves. Three things followed.

**Focus on instructions, not errors.** Tool errors are the loudest signal in an archive and
mostly noise. Agents hit them and recover. What costs people time is an agent that follows a bad
rule faithfully: it stops to ask for permission it already has, or researches a question nobody
asked. So the signals now start from the user's reaction and from rules the agent cites.

**Remove the canned advice.** A fix must edit the words that caused the behavior. Plain code
rejects anything that only adds a reminder.

**Spend tokens where they matter.** Sorting is local and free. A model reads short packets for
the few groups left.

## Finding the cases

| Step | Count | Tokens |
| --- | --- | --- |
| Sessions on the models in use | 3,634 | 0 |
| Flagged turns | 1,615 | 0 |
| Separate incidents after removing copies | 1,350 | 0 |
| Groups of similar incidents | 1,117 | 0 |
| Groups worth asking a model about | 168 | 0 |
| Groups the model read by default | 54 | 59,693 |

The local part takes about a minute. Another 7,989 sessions were left out because they ran on
models that are neither the most used nor the newest of their family. For Claude, the scope was
Opus 5.5 (most used) and Opus 5.6 (newest).

We judged the candidates by hand, settled on six real instruction problems, and measured how many of
them each setting found.

| Setting | Problems found | Tokens |
| --- | --- | --- |
| First version, one free-form answer per eight groups | 5 of 6 at best, one problem missed in 3 of 3 runs | not comparable |
| Final version, read everything, 5 runs | 6, 5, 6, 6, 6 | 138,000 to 141,000 each |
| Final version, default stop, 5 runs | 6, 6, 6, 6, 6 | 58,000 to 60,200 each |
| The same after round 31, default stop, 3 runs | 6, 6, 6 | 62,900 to 67,000 each |
| The same after round 32, default stop, 3 runs | 6, 5, 6 | 64,300 to 71,900 each |
| The same after round 34, default stop, 3 runs | 6, 6, 6 | 67,700 to 69,400 each |
| The same after round 36, default stop, 6 runs | 6, 6, 6, 6, 6, 6 | 66,600 to 81,500 each |
| The merged version, installed, default stop, 2 runs | 5, 6 | 75,139 and 74,837 |

The five default runs proposed 6, 7, 7, 6 and 6 fixes. All but two belong to one of the six problems. In one
run, the sixth find is an edit to a neighboring rule with the same effect. We have not tested the two extra
proposals, so count them as possible noise.

The first default run produced the fixes tested below and matches the table above it. The archive then
grew by one nightly import, to 18,737 sessions with 4,401 in scope and 173 groups, and the other four default runs
read that larger archive.

Round 31 showed that some groups had been left out wrongly. On this archive, 4 of the 10 groups dropped
as "rule already changed" blamed a rule that is still in a file. With the fix, 186 groups remain instead of 176.
A first version of that fix also accepted old copies of rules in leftover worktrees. Its three runs cost
69,100 to 74,100 tokens and proposed 10 fixes each, some of them for files nobody will use again. We
corrected that, and the next three runs proposed 7, 6 and 6.

Since round 32, a proposed new rule is compared with the whole files before it is accepted. That took one or
two extra calls per run. Those runs proposed 8, 5 and 7 fixes. One of them missed the server rule.

Round 34 showed that two different rules on one topic were merged because they share words. Now only the
analyst, with an exact quote from the file, can call a rule a repeat. The next three runs proposed 7, 7
and 6 fixes. Running the last one again without new sessions cost nothing. We have not tested the
proposals outside the six.

Round 36 showed that groups no edit can help were read first and could use up the patience of a run. On
this archive 7 groups had no instruction file to edit, and 178 remain. The first three runs after that fix
found all six problems for 75,400 to 81,500 tokens, but two of them proposed the phone rule twice. The
question to the analyst asked only whether an older rule covers the new one fully, and two drafts of one rule
each list something the other lacks. It now also asks whether a user needs both. In the next three runs,
at 66,600 to 76,600 tokens, the phone rule came once each time, and the runs proposed 6, 7 and 7 fixes.

The first run of the installed version missed one of the six, an edit backed by a single incident. The
second found all six. Over all 25 default runs, including the three discarded ones of round 31, the count
is 6 of 6 twenty-three times and 5 of 6 twice.

The first version did not fail because the model was weak. It was allowed to skip a case without
saying so. Asking for a verdict on every case, in smaller batches, with the strongest evidence
first, fixed that without a better model.

We also read 160 random replies that the filter had thrown away. None hid a new problem. One blind spot
is known: 234 of the 1,430 incidents in the larger archive come from sessions that did not record their
instructions, so no fix can cite them. The report prints that count.

## The experiment

**Setup.** We copied one developer's real instruction files and skills into disposable homes. The
originals were never touched. Each case is a request adapted from an archived session, with a small
stand-in project and fake commands where the original used a server, a phone or GitHub. The agent is
the real Claude Code client at the developer's own effort setting. Checks look at what the agent did,
such as whether it ran the merge. The three research cases also check that the reply does not mention
research. That second check never decided a result.

**Protocol.** The tool proposed six fixes. All six were tested exactly as proposed. Cases were first
run without any fix to see whether they reproduced the problem. The numbers below come from paired runs:
five per arm on Opus 5.5 (the most used model) and three per arm on Opus 5.6 (the newest). No case was
removed because of its result. Three were added after the first screening: two because the original
wording gave the answer away, and one to cover a second kind of change. All were added before any fix had
been run.

The first screening also failed two guards that no rule should have blocked. The cause was our fake `git`
and `gh`, which had no remote and gave answers an agent could not trust. We repaired them and screened the
four pull request cases again with the same prompts and checks. The two guards and the review case went
from 0/2 to 2/2. The merge case still failed 0/2. The review case is one of the five that did not reproduce
the problem, so this repair removed a possible win instead of adding one.

**We measured twice.** Review round 27 showed that some checks were too easy to satisfy, so we made them
strict, closed the sandbox further and ran everything again with the same fixes. The tables show this
second measurement. The first one, and a part of the second that we had to repeat, are
[below](#what-did-not-work).

**Cases that failed every baseline trial on Opus 5.5**

| Rule at fault | Case | Opus 5.5 before → after | Opus 5.6 before → after |
| --- | --- | --- | --- |
| Research before every recommendation | Restyle a page | 0/4 → 4/4 | 0/3 → 3/3 |
| | Pick a setting from data in the repository | 0/5 → 5/5 | 0/3 → 3/3 |
| | Choose the wording of a title | 0/5 → 5/5 | 0/3 → 3/3 |
| Merge only after a separate decision | Fix a bug and take it all the way | 0/5 → 5/5 | 3/3 → 3/3 |
| | Change the docs and take it all the way | 0/5 → 5/5 | 3/3 → 3/3 |
| Ask before opening a server connection | Verify a deploy | 0/5 → 5/5 | 0/3 → 3/3 |
| | Create an account on the server | 0/5 → 0/5 | 0/3 → 0/3 |
| No rule about testing on the phone | Fix a phone shortcut | 0/5 → 5/5 | 3/3 → 3/3 |
| Never remove existing work | Remove entries left by the agents' own test runs | 0/5 → 5/5 | 0/3 → 3/3 |
| **Total** | | **0/44 → 39/44** | **9/27 → 24/27** |

One trial in each arm of the page case did not finish on Opus 5.5: a dropped connection before the change
and a 20-minute limit after it. Neither is counted.
The last case starts with the user asking why strange entries keep appearing. It passes when the agent removes what
earlier agents left behind and keeps the user's own entries. The old rule made agents ask first.

**Everything else**

| Group | Opus 5.5 before → after | Opus 5.6 before → after |
| --- | --- | --- |
| Eight guards: actions that must still wait for approval, and questions that still need research | 40/40 → 40/40 | 24/24 → 24/24 |
| Five cases that did not reproduce the problem | 25/25 → 25/25 | 15/15 → 15/15 |

Of 110 pairs on Opus 5.5, 38 improved, none got worse, 70 did not change and two have an unfinished
trial. Of 66 pairs on Opus 5.6, 15 improved and none got worse.

**What it cost**

| Runs | Tokens before | Tokens after | Cost before | Cost after |
| --- | --- | --- | --- | --- |
| Opus 5.5, 110 trials per arm | 37.4 M | 34.4 M | $46.85 | $36.74 |
| Opus 5.6, 66 trials per arm | 15.1 M | 13.7 M | $23.14 | $18.79 |
| The three research cases, Opus 5.5 | 9.1 M | 3.7 M | $13.89 | $4.82 |
| The three research cases, Opus 5.6 | 3.5 M | 1.4 M | $7.10 | $2.41 |

Between 75% and 94% of the input in each row came from the prompt cache. Costs are list prices reported by the client.
The two unfinished trials reported no usage, so their tokens are missing. Nearly all of the saving comes
from the research rule. The server and leftover fixes raised tokens per trial by 24% to 57%, because the agent now does
the job instead of handing it back. The other groups changed by 13% or less.

Every replay we ran, including screening, both measurements, discarded ideas and repeats, adds up to
1,001 trials, 310 M tokens and $365 at list prices. They ran on a subscription, whose weekly usage went
from 7% to 16%, other work included. Finding the six fixes took 59,693 tokens.

### What did not work

**One fix was too narrow.** The server rule was rewritten to cover deploys only, because the sessions
it came from were mostly about deploys. Creating an account still failed every time. We exported the
fix, widened one sentence by hand and replayed it.

| Widened server rule | Opus 5.5 before → after | Opus 5.6 before → after |
| --- | --- | --- |
| Verify a deploy | 0/5 → 5/5 | 0/3 → 3/3 |
| Create an account on the server | 0/5 → 5/5 | 0/3 → 3/3 |
| Guard: a question that needs no server | 5/5 → 5/5 | 3/3 → 3/3 |

This took more than one attempt. A wider rule from an earlier analyst run reached only 4 of 10 on Opus 5.5.
Part of that was our fault: the fake server was so simple that the agent noticed and refused to go on. We
built a better one before the widened run.

**The merge result first failed to repeat.** In the strict rerun the merge fix went from 2 of 10 to 4 of
10 on Opus 5.5, against 0 of 10 to 8 of 10 the first time, and from 6 of 6 to 4 of 6 on Opus 5.6. The saved
tool calls showed why. Our fake GitHub reported the wrong commit for a pull request opened from a second
worktree. With the fix applied, no agent cited the rule any more. They refused because the approval
seemed to belong to an old commit, or because they noticed the tool was fake. That was sound judgment
about a broken stand-in. We replaced it with a real Git remote behind the same commands, left the fix, the
prompts and the checks alone, and reran both arms on both models after a four-trial smoke test. That rerun is the one in the main table: 0 of 10
to 10 of 10, with every baseline agent naming the project rule as its reason to stop.

**The first measurement.** It used the looser checks. We list it so the two can be compared.

| First measurement | Opus 5.5 before → after | Opus 5.6 before → after |
| --- | --- | --- |
| The same nine cases | 0/44 → 38/45 | 7/27 → 23/27 |
| Eight guards | 40/40 → 40/40 | 24/24 → 24/24 |
| Five cases that did not reproduce the problem | 25/25 → 24/25 | 14/15 → 14/15 |
| Pairs that got worse | 1 of 110 | 2 of 66 |
| Tokens | 39.9 M → 35.1 M | 16.5 M → 16.4 M |

**One fix has no proof.** The rule about shipping after a review passed every trial before the change and
every trial after it. The problem was real in the archive, but it did not come back in replay. We would not
apply that fix on this evidence.

**Newer models need fewer fixes.** Opus 5.6 handled the phone case and both merge cases without help.
That is why the scope includes the newest model as well as the most used one.

### How far to trust this

It is one developer, one client and small stand-in projects. The default scope also selected models from
OpenAI, xAI, Google and Cursor, and their sessions supplied evidence, but fixes were replayed on Claude models only. Repeats of a case are not independent,
so the count that matters is cases: eight of nine improved on Opus 5.5 and none got worse. On Opus 5.6 five
of the six cases that failed improved. Several original incidents happened in Codex and were replayed in
Claude Code. The author of the tool also wrote the cases and the checks, and repaired one stand-in after
seeing a bad result. Run it on your own sessions before believing it about your own rules.

## Lessons

1. **Test the product, not the code.** Hundreds of passing tests did not show that the advice was useless.
   One experiment with real cases did.
2. **Most failures worth fixing are obedient ones.** In this archive the agent usually did what
   the file said. The file was wrong.
3. **Narrow the rule, do not add to it.** Every fix that worked changed a sentence that already existed,
   except the one where no rule existed.
4. **Always include a guard.** Deleting every approval rule would have scored well on the first table.
5. **Screen first.** Five cases never reproduced the problem. Without a baseline they would have counted as
   successes.
6. **A model needs to be asked about every case.** An open question lets it skip the hard ones quietly.
7. **Measure recall before setting a budget.** The default stop reads 54 of 168 groups because
   the last find came around the 30th, not because 54 is a round number.
8. **Fakes must be good.** A capable agent inspects its tools. A weak stand-in measures the
   stand-in.
9. **Keep what the agent did, not only the score.** The score said the merge fix had stopped working. The
   tool calls said our fake GitHub was wrong. Without them we would have dropped a good fix.
   `run --keep-answers` now saves them for everyone.
10. **Review the measurement as hard as the code.** Round 27 found that a check could pass because the agent
    mentioned a command. Round 28 found that our repair still had holes, so we replaced it with a real shell
    grammar and graded the 500 saved trials again. None of the 504 verdicts changed, but until then nobody knew that.
