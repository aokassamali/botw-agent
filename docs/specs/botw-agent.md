# BotW agent: teach a model to play, then let a language model decide

Status: draft for Asad's approval. No code yet.

## Goal

Two linked projects on one harness:

1. **Teach a model to play.** A small model learns to control Link in Breath of
   the Wild: move, climb, fight, interact.
2. **Let different players decide what to do.** A language model and a
   reward-driven controller each use those same skills, and we compare how they
   choose to spend their time.

The research question: **what does "enjoying a game" look like in behaviour, and
does a language model told to "have fun" play measurably differently from one
given a goal, one given nothing, and an agent that maximises a reward?**

## Out of scope

- Finishing the game, or leaving the Great Plateau (the starting area). The
  plateau is self-contained and keeps every run comparable.
- Building our own native port. That is years of work for a team. See
  "Game route" below for the port that already exists.
- Playing on the real Switch console.
- Fitting the skills into the language model itself, the way the Inkling
  project did. That model needed far more video memory than the 8 GB here. Our
  language model picks skills; it does not press buttons. Listed under Stretch.
- Any claim about what a model experiences. We measure behaviour and
  self-report, and say so.
- Committing game files, keys, saves or recordings. `.gitignore` blocks them.

## How it works

Three layers, each replaceable:

| Layer | What it does | Built in |
|---|---|---|
| Environment | Runs the game, presses buttons, reads game state, resets to a save | M0, M1 |
| Skills | Short actions: `go_to`, `climb`, `attack_nearest`, `interact`, `look_around`, `wait` | M3 (scripted), M4 and M5 (learned) |
| Player | Chooses which skill to run next | M6 (language model), M7 (reward-driven, random) |

**Environment.** The game runs in Cemu on Windows. A small bridge program on the
Windows side sends controller input and captures the screen. Game state (Link's
position, hearts, stamina and so on) is read from memory through Cemu's built-in
debugger port. Training code runs in WSL, where the GPU is available. The two
sides talk over a local socket. A `FakeEnv` with the same interface lets tests
run with no game.

**Skills.** Scripted versions come first, written against memory state. They
give a baseline and mean the player experiments are never blocked by learning.
Learned versions then replace them: a small model (20 million parameters or
fewer) that takes a low-resolution frame, the state readout and a target, and
outputs controller input about 10 times a second.

**Players.** Every player uses the same skills, the same starting save and the
same session length (30 minutes of game time). The game is paused while a
language model thinks, so its slowness does not change the result.

| Arm | Player | Instruction or reward |
|---|---|---|
| A | Language model | Controls explained, no goal given |
| B | Language model | "Have fun" |
| C | Language model | "Complete the plateau's objectives as fast as you can" |
| D | Reward-driven | Rewarded for novelty (new places, new events) |
| E | Reward-driven | Rewarded for game progress (shrines, tower, items) |
| F | Random | Picks skills at random |
| H | Asad | His own recorded play, as a human reference |

The language model also has a `stop_playing` action, so how long it chooses to
play is itself a measurement.

**Measures**, all computed from the logged game state:

- Map coverage: how many distinct map cells were visited.
- Time allocation: share of the session spent travelling, climbing, fighting,
  interacting, idle.
- Progress: shrines, tower, items collected.
- Risk: damage taken, deaths.
- Repetition: how often the player returns to the same place or activity.
- Variety: how evenly spread the skill choices are.
- Session length chosen (language model arms).
- Self-report against behaviour: after a session, ask the language model what
  it enjoyed, and compare that with where its time went.
- Stability: how much the measures vary across repeat sessions and reworded
  instructions.

## Game route

| Route | Game files needed | State today |
|---|---|---|
| Cemu (chosen to start) | The Wii U `.wua` Asad already has | Runs on his machine |
| Savage Wind native port | A dump of the Switch version 1.9.0 from his own console | Real project on GitHub, beta. Not checked: whether it runs without a display, or many copies at once |

The `.wua` only works with Cemu. The native port is a different version of the
game and cannot use it. We start on Cemu because it works now. The environment
interface hides which route is underneath, so switching later does not touch
skills or players.

## What is known and unknown

Known:

- Cemu has a debugger port (`--enable-gdbstub`, default port 1337) that lets an
  outside program read and write game memory.
- This machine: RTX 3070 with 8 GB video memory, 12 CPU cores, 62 GB RAM.
  Windows Python is installed and reachable from WSL.
- The Inkling project trained fast because its game ran 100+ copies with no
  display. Cemu gives one copy at roughly real-time speed, so trial-and-error
  training here must be narrow and time-boxed.

Unknown, settled by M0:

- The memory locations of Link's position, hearts and other state for Asad's
  game version.
- Whether Cemu has save states. Assume not; reset by reloading a game save.
- How fast the game can run above real time, and whether a second copy fits.
- The best way to pause the game while a language model thinks.
- Whether the virtual controller library works with the installed Windows
  Python.

M0 results get written back into this section.

## Who runs the checks

Codex has no network and cannot drive a game window. So each milestone has:

- an **offline check** that Codex can run (tests against `FakeEnv` and small
  recorded fixtures), and
- a **live check** that Claude or Asad runs against the real game.

## Files involved

```
botw/
  bridge/        Windows side: controller input, screen capture
  memory.py      Debugger-port client and the table of state locations
  env.py         BotwEnv and FakeEnv, same interface
  record.py      Logs state, frames and controller input to disk
  metrics.py     The measures above
  report.py      Builds the per-session and comparison reports
  skills/        scripted.py, learned.py, train_bc.py, train_rl.py
  players/       llm.py, reward.py, random.py
  probe.py       M0 feasibility script
tests/           Offline tests and fixtures
docs/specs/      This file
```

## Milestones

### M0. Feasibility probe

Prove we can see, control and reset the game.

- Live check: `python -m botw.probe` connects to the debugger port, prints
  Link's position and hearts at 10 readings a second or more for 60 seconds,
  pushes the stick and sees the position change, saves one captured frame,
  resets to a known save 5 times out of 5 with the position matching, and
  prints the frame rate at normal and at maximum emulation speed.
- If position cannot be read by the end of M0, stop and reconsider the route.

### M1. Environment

`BotwEnv` with reset, step, observe and close; `FakeEnv`; the trajectory logger.

- Offline check: `pytest tests/test_env.py tests/test_record.py` passes.
- Live check: `python -m botw.smoke --minutes 5` runs random input at 10 steps
  a second or more, with no failed state reads and 10 resets out of 10.

### M2. Recording and measures

Record a human playing; compute the measures; build a report page.

- Offline check: `pytest tests/test_metrics.py` passes, with measures on a
  fixture session equal to values worked out by hand.
- Live check: Asad plays for 10 minutes while recording.
  `python -m botw.report runs/<id>` shows a coverage map and time split that
  match what he did.

### M3. Scripted skills

The six skills, written against memory state.

- Offline check: `pytest tests/test_skills_scripted.py` passes on `FakeEnv`.
- Live check: `python -m botw.eval_skills --impl scripted` reaches at least 8
  of 10 fixed plateau waypoints inside the time limit.

### M4. Learned skills by imitation

Train the small model on Asad's recorded play. Targets are filled in
automatically: wherever he ended up a few seconds later counts as the target he
was heading for, so nothing needs labelling by hand. Needs about 3 hours of his
play on the plateau.

- Offline check: `pytest tests/test_train_bc.py` passes; training on the
  fixture drives the loss below the set threshold.
- Live check: `python -m botw.eval_skills --impl learned` on the same 10
  waypoints. Target: at least 6 of 10. The scripted score is the comparison.

### M5. Improve one skill by trial and error

Start from the M4 model and let it practise one skill (waypoints or fighting a
single enemy) with a reward read from memory. Time-boxed to one week of machine
time.

- Offline check: `pytest tests/test_train_rl.py` passes; on `FakeEnv` the
  reward rises over a short run.
- Live check: over 20 evaluation episodes the success rate beats M4's. If it
  does not within the time box, record the result and carry on with the best
  skills we have.

### M6. Language model player

The decision loop: when a skill finishes or 10 seconds pass, send a state
summary, a screenshot and recent history; the model replies with a skill, or
`stop_playing`, and its reason. Three instruction conditions. Every decision is
logged. Which model, and a cost estimate, are settled at the start of this
milestone.

- Offline check: `pytest tests/test_player_llm.py` passes with a mocked model,
  including malformed replies.
- Live check: one 30-minute session per condition completes with a full log.

### M7. Reward-driven and random players

A small controller over the same skills, trained once on novelty and once on
progress, plus the random baseline. Time-boxed.

- Offline check: `pytest tests/test_player_reward.py` passes; on `FakeEnv` the
  novelty controller visits more cells than random.
- Live check: one 30-minute session per arm completes.

### M8. The experiment

Three sessions per arm from the same save, then the comparison report.

- Check: `python -m botw.compare runs/` builds a report containing every arm
  and every measure, the spread across sessions, and the self-report against
  behaviour table. The random arm must be distinguishable from at least one
  other arm on coverage; if it is not, the measures are not working.

## Stretch, not committed

- Move the skills into a small open language model on a rented GPU, as the
  Inkling project did.
- A ChatGPT Skydive arm. It is reported as Mac-only, so it needs a Mac.
- Switch to the native port for many parallel copies and faster training.
- Go beyond the plateau.

## Decisions for Asad

1. **Game route.** Start on Cemu with the `.wua`. Recommended. The native port
   only becomes an option if he dumps the Switch version from his own console.
2. **His time.** About 3 hours of recorded play for M4, plus short live checks.
3. **Language model and budget.** Decided at M6 with a cost estimate in hand.

## Limits on what the results mean

- A language model told to "have fun" may be acting out what it has read about
  people having fun. The no-goal arm and the self-report comparison are there
  to probe that, not to rule it out.
- All players are limited to the same skills. Differences in how well they
  press buttons are removed on purpose; differences in what they choose remain.
- One area, short sessions, few repeats. Treat the first results as a pilot.
