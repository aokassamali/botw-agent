# BotW agent: teach a model to play, then let a language model decide

Status: approved 2026-12-27. M1 to M8 done (M8: waypoints 7 of 10, fights 5 of 5, twice in a row; the seventh waypoint is not dependable); see Milestones.

## Goal

Two linked projects on one harness:

1. **Teach a model to play.** A small model learns to control Link in Breath of
   the Wild: move, climb, swim, glide, fight, interact.
2. **Let different players decide what to do.** A language model and a
   reward-driven controller each use those same skills, and we compare how they
   choose to spend their time.

The research question: **what does "enjoying a game" look like in behaviour, and
does a language model told to "have fun" play measurably differently from one
given a goal, one given nothing, and an agent that maximises a reward?**

## Decisions already made by Asad

- Whole map in scope. A hard problem is fine; the work is making training
  efficient (2026-12-26).
- Training runs on rented Linux boxes, not his PC. About $100 of rented
  compute for training (2026-12-26).
- The run starts from a **new game on the Great Plateau**, the game's own
  starting area (2026-12-27).
- **Finishing the Great Plateau is our definition of "learned to play."** His
  point: the plateau teaches everything the game needs (moving, climbing,
  fighting, cooking, cold, all four runes, shrines, the paraglider). After it
  there is nothing new to learn, only a world to choose in (2026-12-27).
- **No recorded human play**, his or anyone's. Examples, where needed, come
  from scripted skills and from the language model's own play (2026-12-27).
- **Every test against the real game runs on a rented box**, not his PC. One
  cheap development box for checks, as he did for his Slay the Spire project.
  His PC holds the code and the master copy of the game files (2026-12-27).
- **Shrines: solving them is a result we want.** Each player first gets real,
  unaided attempts, and those are measured. A scripted solution is allowed
  only afterwards, so Part 1 can go on, and is reported as help given
  (2026-12-27).
- **Asad writes the core learning code himself**, as a learning experience:
  the policy network, the learning algorithm and its loss, and the reward
  design (M11 to M14). Codex builds the plumbing and the tests around those
  parts and leaves them as marked gaps for him (2026-12-27).

## Out of scope

- Beating the game as a goal. Players may go anywhere, but nothing requires
  them to reach the ending.
- Learning from pictures or from video of people playing. The small model
  reads game state. Only the language model sees screenshots.
- Building our own port, and playing on the real console.
- Cemu and the Wii U version. Dropped: one copy at about real-time speed.
- Fitting the skills into the language model itself, the way the Inkling
  project did. Listed under Stretch.
- Any claim about what a model experiences. We measure behaviour and
  self-report, and say so.
- Committing game files, keys, saves or recordings. `.gitignore` blocks them.
  Game files go only on Asad's PC and on private boxes he rents, and are
  deleted from a box before it is given up.

## The shape of the project

**Part 1, the school: the Great Plateau.** From a new game, a player has to
finish the plateau: the tower, four shrines (one rune each), the paraglider.
This is where the skills are trained and where "can it play" is tested. It is
also a fair first comparison, because every player gets the same gated task.

Shrines inside Part 1: a player gets up to 3 unaided attempts at each shrine,
20 game minutes each. We log whether it solved the shrine, how long it took
and how far it got. Only after three failures is that shrine's scripted
solution used, and the report marks it.

**Part 2, free play: the open world.** Every player starts from the same save,
standing at the edge of the plateau with the paraglider. Nothing is required
of them. This is where "how does it choose to play" is measured. Shrines a
player enters here are never helped; it solves them or leaves.

## How it works

Three layers, each replaceable:

| Layer | What it does |
|---|---|
| Environment | Runs many copies of the game, sends buttons, reads game state, starts and ends episodes |
| Skills | Short actions such as `go_to`, `fight`, `interact`, `use_rune`, `look_around`, `wait` |
| Player | Chooses which skill to run next |

### Environment

- **Game:** Savage Wind 0.7.2 beta (a native rebuild of the Switch game) with
  Asad's own version 1.9.0 dump. It has a control socket: one text command in,
  one JSON answer out.
- **Where it runs:** the Linux build on rented boxes, always. A cheap
  development box with one low-end graphics card for live checks and language
  model sessions (one copy), and bigger boxes for training (many copies). The
  recipe for rented boxes is in the appendix. Nothing runs the game on Asad's
  PC.
- **Game step 20.** The game advances 1/20 of a second per frame however fast
  frames come. Measured exact for movement. Step 15 is 2% off and step 10 is
  11% off.
- **The model acts 5 times per game second** (every 4 frames) and the game
  waits for it. Waiting needs a small change to the port (M3). Without it the
  game runs on while the model thinks.
- **What the model sees** (a list of numbers, no picture):
  - Link: position, speed, facing, life, stamina, and whether he is on the
    ground, climbing, swimming or gliding.
  - The camera direction.
  - The ground around him: heights on a small grid.
  - The nearest things: enemies, items, people and objects, each with its
    kind, position and life.
  - The target of the current skill.
- **Nearby things and ground heights are readable since M4** (`nearby` and
  `ground`, our second patch to the port; see the appendix). The small-picture
  fallback was not needed. Still to be read out: Link's speed and facing, and
  whether he is on the ground, climbing, swimming or gliding (M7).

### Episodes, and what happens when things go wrong

Dying in Zelda does not end anything, so we define the episode ourselves.

- **Training episodes are short** (30 to 120 game seconds) and start from many
  places. An episode ends on success, on death (with a penalty) or on time.
- **Save pool.** There are no save states, only game saves. Whenever any copy
  reaches a new point in the plateau (a new rune, a new shrine), its save is
  kept, and later episodes can start from it. Practice then starts from the
  frontier and does not replay the opening every time.
- **Practice across the map.** Asad's finished save can start a copy at any
  named place. It is used for practising movement and combat on varied ground,
  never for the experiment.
- **Supervisor.** Each copy is watched. One that hangs, crashes or stops
  answering is killed and restarted, and its episode is thrown away.
- **Death and Game Over are detected** from life and game state, not from the
  frame rate. A Game Over screen runs fast and looks like a healthy copy.
- **Model checkpoints** are written every few minutes and copied off the box.
  Training can resume from the last one after any failure.
- **Game files are uploaded once per box** and the disk is kept between
  sessions. Upload takes 55 minutes from Asad's line.
- In Part 2 sessions, death is not an ending. The game reloads as it would for
  a person, and deaths are counted.

### Skills

- **Scripted first.** Simple rule-based versions written against game state:
  walk toward a point, hit the nearest enemy, press through a dialogue, open a
  menu and eat. They are the baseline, they unblock the players early, and
  their runs are free examples.
- **Learned next.** A small model (under 5 million parameters) replaces the
  scripted versions where rules are weak: crossing rough ground, climbing,
  swimming, gliding, fighting. It learns by trial and error, with rewards read
  from game state (closer to the target, damage dealt and taken).
- **Menus and dialogue stay scripted.** They are fixed button sequences.
- **The skills must be enough to solve a shrine in principle:** use each rune
  on a chosen object, pick up, carry, throw and drop, hit a switch, and go to
  a point. The puzzle itself is left to the player.
- **If trial and error stalls on a skill,** it is warmed up on examples from
  the scripted skill or from the language model's play. Never from a person.

### Players

Every player uses the same skills and the same starting save.

| Arm | Player | Instruction or reward |
|---|---|---|
| A | Language model | Controls explained, no goal given |
| B | Language model | "Have fun" |
| C | Language model | "Make progress in the game as fast as you can" |
| D | Reward-driven | Rewarded for novelty (new places, new events) |
| E | Reward-driven | Rewarded for game progress (shrines, towers, items) |
| F | Random | Picks skills at random |

- The language model gets a state summary, a screenshot and recent history
  when a skill ends or 10 game seconds pass. It answers with a skill and its
  reason. The game is paused while it thinks, so its slowness does not change
  the result.
- The language model also has a `stop_playing` action, so how long it chooses
  to play is itself a measurement.
- Language model sessions run one copy with drawing on, because it needs
  screenshots. They run on the development box.

### Measures

All computed from the logged game state:

- Plateau progress (Part 1): which steps were reached, game time to each,
  deaths on the way.
- Shrines: solved unaided or not, attempts used, game time, how far the
  player got, and which shrines needed the scripted solution.
- Map coverage: how many distinct map cells were visited.
- Time allocation: share of the session spent travelling, climbing, fighting,
  interacting, idle.
- Progress: shrines, towers, Korok seeds, items (the port's `collectibles`
  command reads the first three).
- Risk: damage taken, deaths.
- Repetition: how often the player returns to the same place or activity.
- Variety: how evenly spread the skill choices are.
- Session length chosen (language model arms).
- Self-report against behaviour: after a session, ask the language model what
  it enjoyed, and compare that with where its time went.
- Stability: how much the measures vary across repeat sessions and reworded
  instructions.

## Speed and money

Measured on rented boxes with the port's release build (details in the
appendix):

- Each graphics card gives 290 to 375 frames a second in total, however many
  copies share it. Cheap cards are as good as expensive ones.
- About 6 million frames per dollar. $100 is about 600 million frames, or
  8,000 to 9,000 game hours at step 20.
- At 5 actions per game second that is about 150 million actions for $100.

Planned saving, unverified: build the port from source with drawing switched
off for training. The model does not need pictures, and drawing is both the
graphics card limit and about a third of the processor time. My estimate is 3
to 6 times more frames per dollar. It needs a source change and a check that
the game still behaves the same (M10).

Proposed use of the $100 (estimates; $1.94 already spent on the tests):

| Use | Budget |
|---|---|
| Setting up and shaking down a training box | $5 |
| Learned movement | $35 |
| Learned combat | $25 |
| Reward-driven players | $20 |
| Experiment runs and spare | $13 |

The development box is separate from that $100. Live prices on 2026-12-27 for
a box with one graphics card:

- Running: 8 to 14 cents an hour. My estimate is 30 to 60 hours over the whole
  build, so $3 to $8.
- Storage, charged for as long as the box exists, running or stopped: 4 to 20
  cents per GB per month depending on the box. An 80 GB disk is $3 to $16 a
  month, so the storage price matters as much as the hourly price when
  picking the box.
- The other choice is to destroy the box between work sessions and pay no
  storage, at the price of a 55-minute upload each time.
- A stopped box can sometimes not be restarted because the machine was rented
  to someone else, and then the upload is repeated anyway.

Every rental is asked for first. The language model's cost is separate and is
estimated at M9.

## What is known and unknown

Known, from running it (appendix):

- The game runs with no window or sound, several copies at once, on Windows
  and on rented Linux boxes, at a fixed game step.
- The control socket reads position, stamina, camera and collectibles; sends
  buttons, sticks and camera moves; takes screenshots; starts a copy at a
  named place; sets life; searches and reads memory.
- A 20-minute run of four copies under random input had no crashes.

Unknown, each settled by the milestone named:

- Whether we can build the port from source at all (M2). Everything marked
  "source change" depends on it.
- Whether the game can wait for the model between actions (M3).
- Whether nearby things and ground heights can be read out (M4).
- Whether a save can be triggered and collected by script, for the save pool
  (M5).
- How a new game's opening scenes are skipped by script (M5).
- Whether any player can solve the four plateau shrines unaided (first look
  at M9, measured properly at M15).
- How much faster the game runs with drawing off, and whether it behaves the
  same (M10).
- Whether trial and error learns climbing and combat inside the budget (M12,
  M13).
- The port's licence terms for changing its source. Read before M2. Our
  changes stay private either way.

If the source build fails, the project continues on the release build: the
game does not wait for the model, the model gets what the socket and memory
give plus a small picture, and frames cost what was measured.

## Who runs the checks

Codex has no network and cannot run the game. So each milestone has:

- an **offline check** that Codex can run: tests against `FakeGame`, a
  stand-in that speaks the control socket's language, and
- a **live check** that Claude runs against the real game on the rented
  development box. The code is copied to the box for each check.

Claude clones the port's source onto the box and installs what the builds
need. The source build compiles there too, so that load stays off Asad's PC.

## Files involved

```
botw/
  game.py        One copy of the game: start it, talk to its socket, stop it
  fake_game.py   Stand-in for offline tests
  vec_env.py     Many copies as one environment, with the supervisor
  state.py       What the model sees, progress flags, events
  saves.py       The save pool
  record.py      Logs state, actions and events to disk
  metrics.py     The measures above
  report.py      Per-session and comparison reports
  skills/        scripted.py, model.py, train.py, eval.py
  players/       llm.py, reward.py, random.py
  cloud/         Box setup, launch recipe, code and checkpoint sync
  smoke.py       Quick health check of a game build or a box
tests/           Offline tests and fixtures
patches/         Our changes to the port's source, as patch files
docs/specs/      This file
```

The port's source is cloned on the development box, outside this repo. Our
changes come back as patch files.

## Milestones

M0, feasibility, is done: see the appendix.

### M1. One copy under script control

Rent the development box (prices checked and shown to Asad first). A setup
script proves the display recipe works on the box before anything is
uploaded, then the game files go up once. `game.py` and `fake_game.py`: start
the release Linux build, wait for the world, read state, send input, take a
screenshot, stop cleanly.

- Offline check: `pytest tests/test_game.py` passes.
- Live check (box): `python -m botw.smoke --minutes 2` prints frames per second
  and state readings with no failed reads, walks Link forward and sees the
  position change, and leaves no game process behind.

### M2. Build the port from source

Build Savage Wind unchanged, with Asad's dump, on the development box.

- Live check: `python -m botw.smoke --build ours --minutes 2` passes on the
  build we made, at a frame rate within 10% of the release build.
- If it cannot be built after two rounds of fixes, stop and take the release
  build route described above.

### M3. The game waits for the model

A `step <n>` command: advance exactly n game frames, then hold. (A game frame
is one turn of the game's own loop. It usually shows one picture, but not
always; see the appendix.)

- Offline check: `pytest tests/test_step.py` passes against `FakeGame`.
- Live check: `python -m botw.smoke --build ours --check step`: after
  `step 20` the game frame counter is up by exactly 20 and stays there for 2 real
  seconds; Link's running distance over 30 game frames matches the free-running
  figure (8.46 units) within 1%.

### M4. Read what is around Link

Two commands: `nearby <radius> [max]` (name, kind, position and life of things
around Link) and `ground <n> [spacing] [up] [down]` (heights on an n by n grid
around him). Both answer only while the game is held by `step`.

- Live check: `python -m botw.smoke --build ours --check surroundings`: next
  to a known enemy camp `nearby` lists at least one enemy; after Link walks
  to three sampled grid points his own height matches `ground` within 0.5
  units.
- If this cannot be done, switch the model's input to a small picture and
  rewrite the cost section. (It could be done; see the appendix.)

### M5. New game, saves and the save pool

`saves.py`: start a new game and get through the opening by script; trigger a
save; copy it into the pool; start a copy from any pooled save. A `save`
command asks the game for one of its own autosaves; `state` also reports the
running cutscene or event.

- Offline check: `pytest tests/test_saves.py` passes.
- Live check: `python -m botw.smoke --build ours --check saves`: a new game
  reaches free movement outside the first cave without a person; a save taken
  there is restored 5 times out of 5 with the position matching.

### M6. Many copies as one environment

`vec_env.py`: reset, step and observe across copies; episode ends on death,
success or time; the supervisor. Episodes reset by reloading the start save
in place, with a process restart as the fallback.

- Offline check: `pytest tests/test_vec_env.py` passes, including a copy that
  hangs, a copy that dies in the game and a copy whose process is killed.
- Live check (box): `python -m botw.smoke --build ours --copies 3 --minutes 5`
  under random input ends with every failure recovered and prints total
  frames per second. The check kills one copy, freezes another and leaves a
  third on a quarter heart.

### M7. State, events, recording and measures

`state.py`, `record.py`, `metrics.py`, `report.py`.

- Offline check: `pytest tests/test_state.py tests/test_metrics.py` passes,
  with measures on a fixture session equal to values worked out by hand.
- Live check (box): `python -m botw.smoke --build ours --check record
  --minutes 10 --start plateau-open` records a 10-minute scripted wander;
  `python -m botw.report runs/<id>` shows a coverage map and time split that
  match the screenshots.

### M8. Scripted skills

The skills as rules, including dialogue and menus.

- Offline check: `pytest tests/test_skills_scripted.py` passes.
- Live check: `python -m botw.skills.eval --impl scripted` reaches at least 7
  of 10 fixed plateau waypoints inside the time limit and wins at least 3 of
  5 fights with a single weak enemy.

### M9. Language model player, first plateau attempt

The decision loop with the three instructions, `stop_playing`, and a full log
of every decision. Which model, and a cost estimate, are settled at the start
of this milestone and shown to Asad.

- Offline check: `pytest tests/test_player_llm.py` passes with a mocked model,
  including malformed replies.
- Live check (box): one session with the "make progress" instruction from a
  new game, capped at 2 game hours, with no shrine help. The check is that it
  completes with a full log. How far it gets on the plateau, and what it does
  inside its first shrine, is the first research result. It also tells us
  which skills most need learning.

### M10. Training build: drawing off

A switch that turns drawing off in our build.

- Live check: `python -m botw.smoke --build ours --no-draw --check movement`
  gives Link's running distance within 1% of the drawn build, and prints
  frames per second per processor core for both.
- If the gain is under 2 times, train on the drawn build and keep the
  measured costs.

### M11. Training loop on a rented box

`skills/train.py`, `cloud/`: a bigger box, many copies, the model learning,
and checkpoints copied off the box. First spend from the training budget
(about $5).

- Offline check: `pytest tests/test_train.py` passes; on `FakeGame` the reward
  rises over a short run, and a run killed halfway resumes from its checkpoint.
- Live check (box): a 30-minute run reports frames per second, frames per
  dollar and memory, survives one copy being killed by hand, and resumes after
  the trainer itself is killed.

### M12. Learned movement

Train `go_to` across rough ground, climbing, swimming and gliding.

- Live check: `python -m botw.skills.eval --impl learned` on the M8 waypoints
  plus 10 harder ones (cliffs, water). Target: beat the scripted score.
- If it does not within its budget, record the result and keep the better of
  the two for each kind of ground.

### M13. Learned combat

Train `fight` against the plateau's enemies.

- Live check: over 20 fights per enemy kind, the win rate beats the scripted
  skill's. Same rule if it does not.

### M14. Reward-driven and random players

A small controller over the same skills, trained once on novelty and once on
progress, plus the random baseline.

- Offline check: `pytest tests/test_player_reward.py` passes; on `FakeGame`
  the novelty controller visits more cells than random.
- Live check: one session per arm completes with a full log.

### M15. The experiment

- Part 1: each arm attempts the plateau from a new game, three times, with
  the shrine rule above (unaided attempts first, help marked).
- Part 2: each arm plays from the common save past the plateau, three
  sessions of 2 game hours.
- Check: `python -m botw.compare runs/` builds a report containing every arm
  and every measure, the spread across sessions, and the self-report against
  behaviour table. The random arm must be distinguishable from at least one
  other arm on coverage; if it is not, the measures are not working.

## Decisions for Asad

1. **Approve this spec** so the build can start at M1.
2. **Source build before training** (M2 to M4, then M10). This is the order
   above and my recommendation. The other choice is to skip it and train on
   the release build at the measured cost, with the model seeing less.
3. **Language model and its budget.** Decided at M9 with a cost estimate.

## Stretch, not committed

- Move the skills into a small open language model on a rented GPU, as the
  Inkling project did.
- A ChatGPT Skydive arm. It is reported as Mac-only, so it needs a Mac.
- A human reference read off a public playthrough video: where people go
  first and what they spend time on.
- Step 15 for a third more game time per dollar, once combat is checked at
  that step.
- A box with a fast processor and several cheap graphics cards, which the
  measurements suggest is the best value.

## Limits on what the results mean

- A language model told to "have fun" may be acting out what it has read about
  people having fun. The no-goal arm and the self-report comparison are there
  to probe that, not to rule it out.
- All players are limited to the same skills. Differences in how well they
  press buttons are removed on purpose; differences in what they choose remain.
- The skill list shapes what a player can choose. A player cannot do what no
  skill covers.
- Short sessions and few repeats. Treat the first results as a pilot.

## Appendix: measurements (M0)

The PC findings hold for that PC, where the processor was the limit. On the
rented boxes, with faster processors, the graphics card was the limit.

### Measured 2026-12-26 (Savage Wind 0.7.2 beta, Windows)

Setup: Asad's own dump, version 1.9.0, installed at
`C:\Emulation\SavageWind\Savage Wind`. Machine: i5-11600K (6 cores, 12
threads), RTX 3070 8 GB. Benchmark script and raw results are in
`C:\Emulation\SavageWind\bench` (`bench.py`, `results2.jsonl`, `shots/`).

Save used: a converted copy of Asad's Cemu save (the port's
`tools/botw_save_convert.py`), kept in `bench/saves/cemu`. Runs start in the
open world with `SAVAGEWIND_TEST_WARP=<place>`, clear weather, 10:00. Every
run saved a screenshot to confirm the scene.

What works, confirmed by running it:

- Control socket (`SAVAGEWIND_CONTROL=<port>`): position and stamina, buttons,
  sticks, screenshots, per-thread processor time, teleport (`goto tower 7`
  put Link on the Great Plateau Tower, confirmed by screenshot).
- No window, no sound (`SAVAGEWIND_HIDDEN=1`, `SAVAGEWIND_NO_AUDIO=1`). The
  game still draws every frame.
- Fixed game step (`SAVAGEWIND_DEBUG_FIXED_STEP=<n>`) with the frame limit
  lifted (`set vsync off`, `set fps 360`). Game time runs faster.
- Several copies, each with its own save folder (`SAVAGEWIND_SAVE_DIR`), port
  and processor cores (affinity mask).
- Starting a run at a named place without editing the save
  (`SAVAGEWIND_TEST_WARP`: plateau, stable, kakariko, hateno and others).

One copy, no window, open world:

| Place | Game step | Frames per second | Game time vs real time |
|---|---|---|---|
| Hyrule Field | 30 | 138 | 4.6x |
| Hyrule Field | 20 | 137 | 6.8x |
| Hyrule Field | 15 | 137 | 9.1x |
| Hyrule Field | 10 | failed (timed out) | n/a |
| Hyrule Field, lowest graphics | 30 | 141 | 4.7x |
| Great Plateau | 30 | 119 | 4.0x |
| Kakariko Village | 30 | 88 | 2.9x |

Several copies in Hyrule Field, each pinned to its own cores:

| Setup | Frames per second, each | Total | Game time vs real time |
|---|---|---|---|
| 1 copy on 1 core | 50 | 50 | 1.7x |
| 2 copies, 3 cores each, step 30 | 75, 86 | 162 | 5.4x |
| 3 copies, 2 cores each, step 30 | 56, 75, 69 | 199 | 6.6x |
| 3 copies, 2 cores each, step 20 | 59, 75, 67 | 201 | 10.1x |
| 4 copies, 1 core each, step 30 | failed (timed out) | n/a | n/a |

Findings:

- The processor is the limit. A frame costs about 29 ms of processor time in
  the field (43 ms in a village): about 18 ms in the game's own threads and
  about 11 ms in the two drawing threads. That is roughly 33 frames a second
  per physical core under full load.
- The game step is the big lever. Steps 20 and 15 kept Link's running distance
  per game second within 2% of step 30. Step 10 timed out here (it loads in
  the cloud, but Link runs 11% short there). Step 20 is the safe choice: the
  console game itself drops to 20 at times. Collisions and combat at steps 20
  and 15 are not yet checked.
- Pinning each copy to its own cores matters. In the earlier cave tests, three
  pinned copies gave 227 frames a second against 170 for unpinned copies.
- Graphics settings barely matter (141 against 138), because the graphics card
  is mostly idle. Not drawing at all could save about a third of processor
  time, but needs a source change to the port.
- Best setup on this machine: 3 copies, 2 cores each, step 20. About 200 frames
  a second, 10 times real time, about 17 million frames a day.

Hazards found:

- The fresh Eden autosave is still in the opening tutorial. Teleports there
  report a new position while Link stays in the cave. Do not use it.
- A teleport can kill Link (fall on arrival). The Game Over screen then runs at
  about 220 frames a second and looks like a fast copy. The harness must detect
  death and Game Over, and check a teleport with more than the position.
- Two runs timed out during loading (step 10; four copies on one core each).
  Most likely my script's 30-second wait was too short; step 10 loaded fine in
  the cloud with a 3-minute wait.

Linux build, tested in WSL on the same PC (`~/savagewind-linux`):

- The Linux AppImage (0.7.2 beta) starts, its `setup` command installed the
  dump in about 20 minutes, and the control socket answers (`os: Linux`).
- WSL has no driver that gives the game the graphics card, so it drew in
  software (llvmpipe). That works but is unusable: 24 frames a second on the
  title screen and 0.3 in Hyrule Field at 1280x720. A rented box must have a
  real graphics card with working Vulkan; processor-only machines are out.
- Both later confirmed on rented boxes (see the 2026-12-27 section): the
  Linux build runs on a real graphics card in a container with no display.

Decision by Asad, 2026-12-26: training runs in the cloud, not on his PC.

### Measured 2026-12-27 (rented boxes on Vast.ai)

Three boxes rented for a few hours; total spent $1.94. Scripts and raw results
are in `~/savagewind-linux` (`bench_linux.py`, `soak.py`, `cloud-results/`).
All runs: Hyrule Field unless stated, real save, no window, no sound, a
screenshot per copy.

How to make it run on a rented container (all three steps were needed):

- Point Vulkan at the card's driver file:
  `VK_DRIVER_FILES=/etc/vulkan/icd.d/nvidia_icd.json`. Without it the game
  silently draws in software.
- Give it a display that shares the card's memory: `weston --backend=headless
  --renderer=gl`, then run the game with `SDL_VIDEO_DRIVER=wayland`. With the
  usual virtual display (Xvfb) every frame is copied through the processor:
  29 frames a second at 1280x720, 119 at 640x360, against 249 through weston.
- The AppImage needs FUSE, which containers lack: unpack it once with
  `--appimage-extract` and run `squashfs-root/AppRun`.
- `SAVAGEWIND_GPU=<n>` picks the card for a copy.
- The game refuses to start until all 41,062 files are present. Upload from
  Asad's home line runs at 38 megabits a second: 55 minutes for 15 GB.

Box 1: Ryzen 9 5950X (16 cores, 32 vCPUs), one RTX 3090, $0.24 an hour.

| Setup | Frames per second | Game time vs real time |
|---|---|---|
| 1 copy, step 30 | 249 | 8.3x |
| 1 copy, step 20 | 286 | 14.3x |
| 1 copy, step 15 | 288 | 19.2x |
| 1 copy, step 10 | 282 | 28.2x |
| 2 copies, step 20 | 383 total | 19.1x |
| 4 copies, step 20 | 373 total | 18.7x |
| 8 copies, step 20 | 362 total | 18.1x |
| 8 copies, step 20, lowest graphics | 402 total | 20.1x |
| 4 copies, step 15 | 376 total | 25.1x |

- The graphics card is the limit here, not the processor. From two copies
  up the total stays near 375 while the card is 90% busy and the processor
  about 30% busy.
- The card's work is about 2.3 ms a frame spread over 173 small drawing
  passes (the game's own profiler). That is why lower graphics settings and a
  smaller picture barely help.
- Per copy: 18 to 30 ms of processor time a frame, 4.4 to 5 GB of memory,
  1.1 to 1.2 GB of video memory, 37 to 41 seconds from start to in the world.
- By place, 4 copies at step 20: field 373, Great Plateau 372, Hateno 335,
  Kakariko 328, Hyrule Castle 239.
- Game step: Link ran 8.46 units in 1.5 game seconds at steps 30 and 20, 8.27
  at step 15 (2% short) and 7.53 at step 10 (11% short). Step 10 does load;
  the earlier failure on the PC was most likely my script's 30-second wait.
- Soak: 4 copies under random input for 20 minutes. All stayed up at about
  86 frames a second each; memory grew 3 to 6%. One copy died in the game
  (Game Over) and its frame rate jumped to 134.

Box 2: four RTX 5060 Ti, EPYC 7443, driver 580.196. Starting weston hung
inside the graphics driver, nothing touching the cards worked after that, and
a restart never came back. Destroyed. Test weston on a new box before
uploading anything.

Box 3: four RTX 3060, two Xeon E5-2698 v4 (2016), allowance of 38 vCPUs,
$0.32 an hour, driver 610.57. Weston worked across all four cards.

| Setup, step 20 | Frames per second | Game time vs real time |
|---|---|---|
| 1 copy | 76 | 3.8x |
| 4 copies on one card | 292 total | 14.6x |
| 8 copies on one card | 283 total | 14.1x |
| 8 copies, 2 per card | 580 total | 29.0x |
| 16 copies, 4 per card | 485 total | 24.3x |
| 16 copies, 4 per card, lowest graphics | 516 total | 25.8x |
| 16 copies, 4 per card, step 15 | 483 total | 32.2x |
| 24 copies, 6 per card | failed to load | n/a |

- One RTX 3060 tops out near 290 frames a second, against 375 for the RTX
  3090. A card five times the price gives 1.3 times the frames.
- Adding cards adds frames: 580 with four cards, where the processor
  allowance ran out (all 38 vCPUs busy, cards half idle).
- This old processor needs 57 to 67 ms a frame, about three times the Ryzen.

What a frame costs, and what $100 buys with the release build:

| Box | Frames per second | Frames per dollar | Game hours per dollar, step 20 |
|---|---|---|---|
| Box 1 ($0.24 an hour) | 375 | 5.6 million | 78 |
| Box 3 ($0.32 an hour) | 580 | 6.5 million | 90 |

- $100 is about 560 to 650 million frames, or 7,800 to 9,000 game hours at
  step 20 (a third more at step 15).
- Rule for picking a box: each card gives 290 to 375 frames a second and
  needs about 12 fast (Ryzen-class) or 30 old (2016 Xeon) vCPUs to feed it.
  Cheap cards are as good as expensive ones. Count 5 GB of memory a copy.
- Not tested: a box with a fast processor and several cheap cards, which the
  rule says would be the best value (estimated up to 1.5 times better).

Renting the development box for M1 (same day), three boxes tried:

- Box A (RTX 5070, driver 620.73): weston started on the card, but Vulkan
  could not present through it (`vkcube-wayland`: "Could not find both
  graphics and present queues"). The host had the driver's display mode off
  (`/sys/module/nvidia_drm/parameters/modeset` read `N`). That cannot be seen
  in the listing or changed from inside a box. Destroyed before any upload.
- Box B (RTX 4060 Ti, driver 620.73, modeset on): passed the display check,
  but received at about 3 megabits a second from anywhere, against a listed
  500. Destroyed.
- Box C (RTX 5060 Ti, Ryzen 9 5900XT, driver 610.57, modeset on): passed. It
  took 30 megabits a second from Asad's line; the 15 GB went up in about an
  hour in two parallel streams. One copy on the Great Plateau at step 20: 227
  frames a second, 37.6 seconds to reach the world.
- Rule for a new box, in this order and before any upload: time a short
  upload to it, then run `botw/cloud/check_box.sh`. About half the boxes
  tried so far have failed one of the two; a failed try costs 2 to 5 cents.
- The port's licence is MIT for its own code (read 2026-12-27). It does not
  cover the code generated from the game or `third_party/`.

Building the port from source for M2 (same day, on box C):

- `botw/cloud/build_port.sh` does the whole build on a fresh box in 11
  minutes: the port's pinned libraries 3 minutes, the runtime 20 seconds,
  generating the game code from the dump 4 minutes, compiling it 3.5 minutes.
  After a change to the runtime's source only the 20 seconds are repeated.
- It needs the port's own package list and clang 21 (Ubuntu 24.04 ships clang
  18 and no SDL3). Both are in the script.
- Our build against the release build, Great Plateau, 10:00, clear, step 20,
  two minutes each: release 228.3 frames a second, ours 228.9. A repeat pair
  gave 212 and 226 against 229 and 235. No measurable difference.
- Other renters on the same machine move the numbers a lot: one pair measured
  while the host was busy gave 140 and 132. Compare builds back to back and
  look at the load before trusting a frame rate.
- A stopped box is not held for us: its card was rented to someone else within
  25 minutes and the restart was queued, then went through a few minutes later.

Making the game wait for M3 (2026-12-28, on box C). Our change to the port is
`patches/0001-step-command.patch`; `build_port.sh --patches patches` applies it.

- `step <n>` lets exactly n frames through and answers when the game is at
  rest again; `step 0` holds, `step off` lets it run. Commands sent after a
  step in the same write wait for it, so `step 4`, `pos`, `camera` is one
  round trip.
- The game computes on one thread and presents on another, a frame apart.
  Holding only the presenting side left the main thread working for about 9
  milliseconds after the answer: a position read at once was one frame stale,
  and an action could land a frame late or not. The patch now also stops the
  main thread at its own frame boundary (the port's `rt_vfr_update` hook) and
  counts its frames separately. The answer waits for both.
- Measured after that: stepped and free-running distances over the same
  ground are equal to six decimal places; 12 single steps, one step of 12 and
  5 + 7 move Link the same distance; two launches give the same trace.
- The port's socket answered every command 10 milliseconds late (it polled),
  and 51 milliseconds when several answers went out together. The patch wakes
  it when an answer is ready and turns off the network's small-packet delay.
  A one-frame step now takes about 5 milliseconds; reads while held take under
  0.1.
- Speed with the model acting every 4 frames (`step 4` + `pos` + `camera`): 42
  actions a second, 169 frames a second, with the same game free running at
  196. That is about 8 game seconds per real second for one copy.
- Do not test movement by running Link forward from the plateau warp point for
  long: about 110 frames on he runs off a cliff, falls 44 units and lies still
  for 35 frames. The step check keeps its runs under 105 frames.
- In free running the frame counter and the game's own frame can be one apart
  in either direction. Only stepped play is exact.

Reading what is around Link for M4 (2026-12-28, on box C). Our change to the
port is `patches/0002-surroundings.patch`, applied after 0001.

- `nearby <radius> [max]` walks the game's list of live actors, starting from
  Link, and returns name, id, position, distance and, for enemies, life,
  nearest first. Python adds a kind from the name (enemy, animal, npc, weapon,
  armor, item, object, other). At the plateau warp point 55 actors are within
  150 units; the three enemies are two red Bokoblins (life 13) and a silver
  one (life 720) on a platform about 110 units away.
- Life is read at one fixed place in an enemy's record. It shows the known
  full-health figures (13, 720, 300 for a Stone Talus). It has not yet been
  watched going down under damage; the first fight (M8 or M9) must confirm it.
- `ground <n> [spacing] [up] [down]` casts n by n vertical rays around Link
  with the game's own collision query and returns the height of the first
  ground hit under each, or nothing where there is none. Because it asks the
  game's collision world, it sees built structures as well as terrain: at the
  enemy platform it answers 256.98 where the enemies stand at 256.8, while the
  terrain height files alone say about 225.
- The ray functions were found for game version 1.9.0 through the text
  "raycast" that the game passes to its lock. The patch holds their five
  addresses and a checksum of each, and refuses to cast if the game's code
  does not match. No other game version is supported.
- Both commands run on the game's main thread while it is stopped at its frame
  boundary (the same place M3 stops it), because the physics library keeps
  per-thread state. They answer only at a hold.
- Check result: under Link the grid says 250.183 and he stands at 250.184;
  after walking to three grid points 9 units away the differences were +0.010,
  -0.006 and +0.022 units (limit 0.5). The run was the same twice.
- Reading does not change the game: 160 stepped frames with `nearby` and a 17
  by 17 `ground` after every step gave the same trace, byte for byte, as the
  run without them. The M3 step check and the smoke check still pass.
- Cost: about 12 microseconds a ray. `ground 9 1` (81 rays) takes 0.9
  milliseconds and 1.0 as a round trip; `ground 17 2` (289 rays) 3.5 to 3.7;
  the largest, 33 by 33, 11.8. `nearby 150` takes 1.1 milliseconds. An action
  (`step 4` and reads) takes about 24 milliseconds, so a 9 by 9 grid and
  `nearby` on every action cost under a tenth of the speed.
- The stick is relative to the camera. `botw/walk.py` measures the mapping by
  pushing the stick and watching where Link goes, then steers to a point;
  later milestones can reuse `walk_to`. (Changed in M5: it now reads the
  camera instead; see below.)
- Not covered yet: water. The collision rays use the ground layers only, and
  rivers and lakes are kept in separate water height files in the dump
  (`Terrain/A/MainField/*.water.extm.sstera`), not in the collision world.
  The terrain height files can be decoded too (layout checked against the
  game: 250.182 against Link's 250.184), which gives heights without a running
  game if that is ever wanted. Shrine interiors have not been tried.

New game, saves and the save pool for M5 (2026-12-28, on box C). Three more
patches: `0003-step-game-frames.patch`, `0004-state-event.patch` and
`0005-save-command.patch`.

- A fault in M3's `step` showed up first. When a cutscene or event starts, the
  game runs a frame without showing a picture. M3 counted pictures as well as
  game frames, so a step that crossed such a frame waited for ever. Patch 0003
  makes the game frame the only count: `step n` is n turns of the game's loop,
  button and stick durations count game frames, and the answer no longer
  needs a picture. `state` and `step` report both counters (`game_frame`,
  `frame`). Timeouts answer with an error instead of hanging. The first event
  of a new game skips exactly two pictures; the pause menu runs two game
  frames per picture.
- Speed after that change, same measure as M3 (`step 4` + `pos` + `camera`):
  59 actions a second, 236 game frames a second (was 42 and 169). The step,
  surroundings and smoke checks pass unchanged on the five-patch build, with
  stepped and free-running distances still equal to six decimal places.
- New game: with an empty save folder the game skips the title menu and
  starts a new game by itself; Link is under control in the Shrine of
  Resurrection about 11 seconds after launch.
- The opening by script (`saves.play_opening`), seven stages, each checking
  what it expects: wait out the first cutscene; walk to the pedestal, face it
  and press A (Sheikah Slate); walk through the first door to the terminal
  and press A (second door); walk up the stairs to the rock wall; hold the
  stick toward the exit and press X to climb; press A through the exit
  cutscenes; check Link moves freely outside. About 14,900 game frames, 63
  seconds on the box, every stage first try in five runs out of five, ending
  at (-1024.45, 252.65, 1799.87). Text boxes are passed by pressing A every 12
  frames while `state` reports an event.
- The two chests in the second room (the old shirt and trousers) are not
  opened. Link leaves the cave in his shorts. To be decided with the skills
  (M8) or left to the players.
- Walking: the M4 walker learnt its stick direction from how Link moved. In
  the corridor behind the first door he slides along the wall whatever the
  stick says, the estimate drifted about 60 degrees, and the walker pushed him
  into a ledge. It now reads the camera at every stride (stick up moves Link
  along the camera's view direction) and learns nothing.
- Saving: the port already had a way to ask the game for one of its own
  autosaves (for its achievements feature). Patch 0005 adds a `save` command
  that makes that request on the game's thread, and two counters in `state`.
  `saves.save_now` sends it and steps until the save file has changed and
  settled: 100 game frames, under half a second. The game refuses during
  events and where it does not allow saving.
- The pause menu route (Plus, R, A, Up, A, then B) also works and is kept as
  the fallback, but under stepping each press needs about 240 game frames for
  the menu to finish moving; sooner presses are dropped. The dialog opens with
  Cancel selected, hence the Up.
- The game also saves by itself at story points (new game start, leaving the
  cave). A save folder holds up to six slots of about 1 MB; "Continue" loads
  the newest. A manual save always overwrites the same slot.
- The pool (`saves.SavePool`): an entry is a copy of the whole save folder
  plus a small file with the position and hour. Starting from an entry copies
  it into a fresh folder for that launch. Entries live on the box under the
  game folder, never in the repository. The check left one entry,
  `plateau-start`, for later milestones.
- Restore accuracy: ten restores in two runs landed within 0.006 units of the
  saved position, the same place every time. A restore takes 40 seconds, the
  same as any load.
- After a load an event (`Demo025_0`) runs for 165 to 280 game frames and
  input is ignored. It starts at once or up to 50 frames after the world
  appears. `Game.enter_world` now waits it out before handing the game over.
- `state` reports `event` (name of the running cutscene or event, empty when
  none), `movie`, `game_menu`, `save_requests` and `save_writes`. The event
  name is what later milestones use to know that the game has taken control
  away from the player.

Many copies as one environment for M6 (2026-12-28, on box C). Two more
patches: `0006-link-life.patch` and `0007-autosave-switch.patch`.

- `botw/vec_env.py` runs N copies, each with its own port and save folder,
  on one shared display. One `step` sends every copy its action, lets each
  run 4 game frames and reads each one's state, all in one write per copy,
  so the copies compute at the same time.
- An episode ends on death, success (a rule the caller supplies) or time.
  The supervisor ends it as "lost" when the copy hangs (no answer in 10
  seconds), crashes or cannot be restarted; lost episodes are marked so
  nothing learns from them. The other copies keep stepping while one resets.
- Death is read from the game: Link's life reaches 0 and the event
  `Demo006_0` starts, then a Game Over screen waits for ever. (Asad's
  finished save revives Link once through Mipha's Grace; the new-game save
  does not.)
- Launching from a save took 38 to 40 seconds because our script pressed A
  and then waited in long fixed steps. `state` now says whether the title or
  a loading screen is up, and the script follows that: 15 to 16 seconds.
- Resetting without a restart, measured: Load from the pause menu takes 6.6
  seconds with one copy and about 8 with three (Plus, R, left stick down, A,
  A, Up, A; the confirm box starts on Cancel). Continue after a death takes
  10.5 and 12 (the Game Over animation alone is about 6.5). A process restart
  takes 18. All three put Link exactly on the start save.
- Both reloads load the newest save, and the game autosaves by itself, so the
  environment switches the game's own autosave off after every load
  (`autosave off`, patch 0007) and `save_now` turns it on only for its save.
- Check result: 3 copies, 5 minutes of random input. The killed copy and the
  frozen copy were detected and back in the world after 18 seconds each; the
  copy left on a quarter heart died and was detected; 50 episodes ended (32
  deaths, 16 on time, 2 lost); nothing was left running.
- Speed in that run: 106 game frames a second in total, but only a third of
  the time was spent playing. Random input walks Link off the cliff beside
  the start within seconds, and every death costs a 12-second reset. While
  playing, the three copies together ran about 300 game frames a second.
- What this means for training (M10 and M11): with episodes of 30 to 120 game
  seconds, an 8-second reload is still a large share of the time. Two things
  to try there: moving Link back with the port's `goto` (no load at all; fine
  for movement practice, where the world does not need restoring), and
  finding the game's own load call so the three seconds of menu presses go
  away.
- A new game must not be touched until its opening cutscene has started. The
  faster entry reached the first hold about 60 game frames before it, and the
  opening script then found an empty room. The script now waits for it.
- The box has 32 processor threads and 94 GB of memory visible; three copies
  did not need pinning.

State, recording and measures for M7 (2026-12-28, on box C). One more patch:
`0008-link-state.patch`.

- What Link is doing is read from 16 flag bytes in his actor (at +0xcec, game
  version 1.9.0), found by dumping the actor in each state and comparing:
  gliding and swimming each have a bit in the second byte; climbing clears a
  bit in the fifth; on the ground a bit in the sixth is set; anything else is
  in the air. Another byte says whether he is sprinting. His facing direction
  is the third column of his rotation matrix (checked by walking: the two
  agreed to three decimals).
- A field that looked like "in the air" (1 during a jump) turned out to read
  0 during a long fall and to stick at 256 after a death, so it is not used.
  The lesson: check a field in every state before trusting it.
- Plateau progress is read from the game's own save flags by name with the
  new `flag` command: `IsGet_Obj_DRStone_Get` (Sheikah Slate), `MapTower_07`
  (tower), `Enter_Dungeon` and `Clear_Dungeon` 009, 038, 041, 065 (the four
  shrines), `IsGet_Obj_Magnetglove`, `IsGet_Obj_RemoteBomb`,
  `IsGet_Obj_StopTimer`, `IsGet_Obj_IceMaker` (the runes) and
  `IsGet_PlayerStole2` (paraglider). All read false on the new game, apart
  from the Slate, and all true on Asad's finished save.
- The observation is 307 numbers: Link (position, speed, facing, life,
  stamina, movement mode), the camera direction, up to 16 nearby things in
  fixed slots by kind (enemy, item, npc and so on, each with relative
  position, distance, life), a 9 by 9 grid of ground heights turned to the
  camera, the time of day and the current target. The layout is a setting.
- A run folder holds one row per decision (state, action, skill), an event
  list (new map cell, damage, death, mode change, event start and end,
  progress) and screenshots named by game frame. `python -m botw.report`
  turns it into one page: the path on a map of 20-unit cells, the same on a
  plateau map with the shrines marked, the screenshots, the time split and
  the progress table.
- Check result: 10 minutes, 85,808 game frames, 18,392 decisions, 132 map
  cells, 4 deaths and 47 quarter hearts lost, 74% of frames spent moving.
  Time split: ground 58%, idle 13%, interact 12% (cutscenes, mostly the four
  Game Over screens), climb 8%, air 6%, fight 2%, swim 0.1%. Compared by eye
  with the run's 564 screenshots: positions, the map, life and stamina, a
  climb and the water all agree.
- Two things the first tries taught: a wander that only waits during a
  cutscene sits in the first one for ever (it now presses A through them),
  and one that stops when it sees no safe ground stops on the first wall (it
  now keeps climbing or relaxes its limits).
- A 46-unit fall kills Link from full health with three hearts. The straight
  line from the cave exit to the Old Man goes over such a drop.
- About 2,000 game frames after the cave, near the Old Man, the game runs a
  long event (`Demo318_0`, "Follow the Sheikah Slate", up to 3,400 frames).
  The pool entry `plateau-open` is a save made just after it, and is the
  better starting point for practice and checks.

Scripted skills for M8 (2026-12-28, on box C). One more patch:
`0009-pouch.patch`. The live check passed on the third fix round, which Asad
allowed after the stop at two: `SKILLS PASS` twice in a row on the original
ten waypoints (7 of 10, fights 5 of 5, extras 4 of 4).

- `botw/skills/`: one interface for scripted skills now and learned ones
  later (`base.py`; the learned policy is a marked gap for M11), nine scripted
  skills (`scripted.py`: `go_to`, `fight`, `interact`, `equip`, `eat`,
  `use_rune`, `look_around`, `dialogue`, `wait`), a route planner on ground
  heights (`planner.py`) and the evaluation (`eval.py`).
- `pouch` (patch 0009) lists what Link carries, by category and slot, with
  counts or durability and what is in hand. Menus need it because the game
  skips empty categories.
- Menus, measured: the pause menu opens on the tab used last; L and R do not
  wrap, so `R, R` always reaches System and `L, L, R` always reaches
  Inventory. A list's cursor can be inactive, and then the first press only
  wakes it. Lists do not wrap, so six pushes up always reach the top. The M6
  reload relied on a fresh menu and broke as soon as Link carried something;
  it now uses these rules (7.0 seconds, five of five exact).
- Fighting: walk to within 2.4 units, half stick toward the enemy, Y every 8
  frames. Against a lone red Bokoblin with the woodcutter's axe: 15 wins in
  15 across three runs, 10 to 19 game seconds each, at most one heart lost.
- Picking up is A within one unit (the first weapon goes into Link's hand);
  the weapon switch is D-pad right held plus the right stick; eating is three
  A presses on the item; an apple gives half a heart. Runes use the same
  wheel on D-pad up (checked on the finished save); using one on a target is
  not checked yet, because the new game has no runes.
- Walking to a point: a search over a 33 by 33 grid of ground heights every
  second, with a second, coarser grid (128 units each way) to pick the
  direction. Drops over 6 units are refused (79 recorded falls of 4 to 10
  units cost no life), walls are climbed when stamina allows, and a low scan
  finds ground under a roof.
- Two starting saves in the box's pool: `plateau-open` (after the Sheikah
  Slate event, by the Old Man, nothing carried) and `fight-start` (axe in
  hand, 36 units from a lone Bokoblin). They were made by hand; a script that
  makes them is still to do.
- Results on the ten waypoints before the third round, three full runs: 5, 6
  and 5 of 10 (the mark is 7).
- The third round began by recording every planning call with its ground
  grids (`--trace <file>` on the evaluation does this now). What the traces
  showed, and the rule that fixed each:
  - Tower site, "no route": Link bumped a one-cell object 4.7 units high that
    a scan centred elsewhere does not see, the game made him climb it, and on
    top every way down broke the 4-unit drop limit. Now the limit is 6, a
    stranded Link may step off a drop of up to 9, and thin objects seen once
    are remembered for the journey.
  - Oman Au shrine, "no route" and one drowning: the pond beside it looks
    like a 3-unit step down, and Link walked back in two cells along each
    time he climbed out. Water is level, so one swim now gives the surface
    height, and every connected cell whose bottom is more than 0.4 below it
    is treated as water.
  - Enemies: Link walked within 3 units of Bokoblins on three routes and lost
    1 to 1.5 hearts each time. `go_to` now keeps 18 units from enemies (it
    can be switched off) and sprints while one is within 30.
  - A wall he could not finish held him until the time limit. After 120
    frames without gaining a unit he lets go (B, checked on the game), the
    wall is blocked for a while and he goes round.
  - The evaluation ended when Link died during a reset. It now continues
    after the death, and restarts the game if that fails too.
- Results after the third round, two full runs, identical: 7 of 10, every
  one reached at full life. Reached: axe log, meadow, east path, tower site,
  cave exit, Oman Au shrine, Ja Baij shrine. Fights 5 of 5, extras 4 of 4
  (pick up and equip the axe, talk to the Old Man, eat an apple, look
  around).
- Six of the seven are dependable (reached in all three runs of the day).
  Ja Baij is not: reached twice in 221 of 250 seconds, past the three fixed
  Guardians at (-500, 1995), (-446, 2030) and (-457, 1950) without being
  hit, and in a third run killed outright from full life 63 units short. So
  the mark is met with nothing to spare, and a run can score 6. Guardians
  need cover from their line of sight, which these rules do not have.
- The three still failing all fail on cold:
  - Keh Namut shrine and the Korok rock are inside the plateau's cold region.
    Cold air takes half a heart every 200 game frames; an icy pond takes half
    a heart every 8 to 16 frames. Without warm clothes or food the right
    answer is to turn back ("hazard", alive), which Keh Namut does; at the
    Korok rock Link still dies.
  - Owa Daim shrine is in warm country, but the straight line to it clips
    the cold hill at about (-950, 2050). Measured by standing Link at grid
    points: on that hill everything from x = -950 west is cold and everything
    from x = -900 east is warm, so the warm way is about 40 units east of the
    line. Link cannot tell which side is warm before he is hurt, and goes
    round the wrong side.
- What cold needs is a sense, not more rules: the player sees snow and a
  thermometer, and Link's state has neither. Two ways to add one: find the
  game's temperature value (a first memory search did not narrow down), or
  have the ground rays report the surface type, so snow shows on the grid.
  Either also belongs in the M7 state for the learned players.
- A second waypoint set, `temperate`, swaps the two cold waypoints for two
  ordinary ones (both reached). One run after the third round: 8 of 10, the
  run in which Ja Baij failed. Which set the project keeps is Asad's
  decision.
- Water still cannot be seen before the first swim: the ground rays hit the
  bottom of ponds. The level rule costs one dip per pond, which is harmless
  in ordinary water and costs life in icy water. One known weakness: a pond
  with an outflow lower than its surface would mark the ground downstream as
  water too.

The control socket offers more than the docs list (full list saved in
`~/savagewind-linux/cloud-results/control-commands.txt`):

- `collectibles`: Korok seeds, shrines found and cleared, towers. Asad's save
  reads 900 seeds, 83 shrines, 15 towers.
- `life <quarter hearts>` sets Link's life; `hearts` sets heart containers.
- `mem scan` / `rescan` / `read` search and read game memory (how to find
  life, stamina and similar values to read back).
- `look <yaw> <pitch>`, `camera`, `input`, `places`, `time`, `weather`.
- `gpuprof`, `threads`, `frames`, `bench` for performance.
