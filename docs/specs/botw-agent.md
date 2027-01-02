# BotW agent: teach a model to play, then let a language model decide

Status: approved 2026-12-27. M1 to M10 done (M8: waypoints 7 of 10, fights 5 of 5; M9: first session recorded; M10: drawing switch works, gain 1.8 to 1.9 times, training runs with drawing off). M11: the training loop is built around three files left for Asad (network, learner, reward); its live check waits for them. Walking is still being hardened (water sense, Guardian timing). See Milestones.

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
- **More than one language model** (added 2026-12-28, Asad): arm B is run with
  at least two models, a Claude model and a GPT model, same instruction,
  skills and save, to see whether different models have different ideas of
  fun. Each model is its own row in the results.
- **How the models are reached, and what they cost** (2026-12-28). Asad has no
  budget for model calls beyond what his plans include. Claude: the Anthropic
  API on his plan's monthly API credit ($100), Haiku 5.5 or Sonnet 5.6 at the
  low thinking setting; the choice between them is made from a measured
  shakedown, not from the estimate. GPT: `codex exec` on his ChatGPT plan, one
  call per decision, with Codex's built-in instructions replaced by ours
  (checked: `model_instructions_file`). Model credentials stay on his PC; the
  box never sees them. What differs between the two routes (Codex still sends
  its own tool definitions; the API route sends ours) is a stated limit.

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

M10 result (2026-12-29, the 5060 Ti box). Built as port patch 0012: a
launch-time switch (`GameConfig.draw`, read back in `state`) that skips
drawing and presenting while the game's own frames, input, reads, saves and
loading go on; the Vulkan device and the headless compositor are still
needed, and a screenshot with drawing off is refused.

- The check passes: from `plateau-open`, 80 game frames of running covered
  20.7486 units drawn and 20.7416 undrawn, a difference of 0.03%.
- One copy: 160 game frames a second drawn (32 per processor core used),
  217 undrawn (57 per core): 1.8 times per core.
- Eight copies under the M6 supervisor (random actions, reads every 20
  frames, resets included), two minutes each: 72 to 90 game frames a
  second in total drawn, 136 to 168 undrawn: about 1.9 times. The world
  loads in 24 s undrawn against 57 s drawn.
- Sixteen copies did not hold on this box in either mode (drawn: a copy
  failed to start; undrawn: 13 crashes in seven minutes). Measured since:
  the box is smaller than it says. Inside it reports 32 cores and 94 GB,
  but its container is capped at 52 GiB of memory and the processor time of
  about 10 cores (`/sys/fs/cgroup/memory.max` and `cpu.max`), and the
  kernel had killed 38 processes for memory. One copy holds 4.15 GiB drawn
  and 3.75 GiB undrawn, steady over a minute of play, and 1.2 GB against
  0.2 GB of graphics memory. So sixteen copies need 60 to 66 GiB against a
  52 GiB cap; twelve undrawn copies ran for three minutes with no kill. On
  this box memory allows 12 undrawn or 11 drawn copies, the 8 GB graphics
  card 8 drawn (eight filled it to 95%, 0.75 to 1.2 GB each, which is why
  the sixteen drawn copies failed at launch), and with twelve running the
  processor cap throttles them in every 100 ms period. For M11: choose a box by its real caps, read
  from inside it, not by the listing (`botw/limits.py` now reads them, and
  the trainer and the copies check refuse more copies than fit: on this box
  "only 13 fit due to RAM" undrawn, "only 8 fit due to GPU memory" drawn); with drawing off the graphics card stops
  being a limit at all, on top of the speed gain.
- The gain is just under the 2 times the rule above asks for, so by that
  rule alone training would have stayed on the drawn build. Decided by
  Asad on 2026-12-29: training runs with drawing off. Movement is
  identical, each copy is 1.8 to 1.9 times faster, and more copies fit (13
  against 8 on this box); the policy reads the game state as numbers
  either way. The trainer now starts with drawing off unless `--draw` is
  given. Language model sessions and recordings keep drawing on.

### M11. Training loop on a rented box

`skills/train.py`, `cloud/`: a bigger box, many copies, the model learning,
and checkpoints copied off the box. First spend from the training budget
(about $5).

- Offline check: `pytest tests/test_train.py` passes; on `FakeGame` the reward
  rises over a short run, and a run killed halfway resumes from its checkpoint.
- Live check (box): a 30-minute run reports frames per second, frames per
  dollar and memory, survives one copy being killed by hand, and resumes after
  the trainer itself is killed.

Built so far (2026-12-29): everything around the learning, and none of the
learning.

- Codex built the loop (`skills/train.py`): it holds many copies, collects
  experience as unbroken segments, calls the learner, writes `train.jsonl`
  (frames per second, frames per dollar, memory, episode outcomes), saves
  checkpoints atomically, keeps the newest three and resumes after a kill.
  Also the practice task (`skills/tasks.py`: walk to a point up to 8 units
  away, within 1.5, in 60 game seconds), the arrays at the learner's
  boundary (`skills/spaces.py`: 308 numbers in, four stick axes and seven
  buttons out, a default Asad can replace) and two scripts for a box
  (`cloud/train_box.sh`, `cloud/sync.sh`).
- Three files are Asad's to write: `skills/model.py` (the policy network),
  `skills/learn.py` (choosing actions, the loss, the update) and
  `skills/reward.py` (the reward for one step). What each must do is under
  "Contract for the three core files" below. `tests/test_asad_core.py` holds
  the checks they must pass (the reward rises on `FakeGame`, a saved run
  resumes exactly) and skips a check while the part it needs is not written.
  The loop's own tests use a stand-in learner that lives only in the tests.
- Offline (2027-01-01): the whole suite gives 1000 passed, 3 skipped. The
  policy, the reward and the learner's `act` are written. The three skipped
  checks wait for the learner's `update`, `state_dict` and
  `load_state_dict`. The offline check's "reward rises" half and the whole
  live check wait for those and for a bigger box, which needs his go-ahead.
- Defaults to settle when the core exists: 20 game frames a second, 4 frames
  per action, an update every 1,024 steps, a checkpoint every 5 minutes.

Contract for the three core files (moved here from the file headers on
2027-01-01, so the code carries only short explainers):

- **Policy** (`skills/model.py`). `Policy(obs_dim, act_dim)`. Only the learner
  calls it. It accepts a batch with one row per ready game and `obs_dim`
  columns in `spaces.ObservationSpace.names` order. The batch size can change
  every step. It must give the learner enough to choose `act_dim` numbers per
  row (`spaces.ActionSpace`: four stick axes in [-1, 1], then one 0/1 bit per
  button).
- **Learner** (`skills/learn.py`). This class is the whole interface to the
  training loop. All arrays that cross it are NumPy.
  - `Learner(obs_dim, act_dim, *, device, seed, action_rng)` builds the policy
    and owns the optimizer. `device` is `cpu` or `cuda`. Seed the framework
    with `seed`. Draw action noise from the NumPy generator `action_rng`, which
    the loop saves and restores. Any other generator must be saved in
    `state_dict`.
  - `act(obs [n, obs_dim], *, explore) -> (actions [n, act_dim], extras)`.
    `n` is the number of ready copies. Actions are finite float32 in
    `ActionSpace` order. `explore=False` must be deterministic. `extras` is a
    dictionary of arrays with `n` rows (for example the value and the log
    probability), with the same keys and trailing shapes every call. It can
    be empty. The loop only stacks the rows.
  - `update(segments) -> dict[str, float]`. Called with at least
    `steps_per_update` usable acting steps. Returns finite numbers, logged
    under "learner". The loss and any return or advantage computation live
    here. Each `Segment` is one unbroken run from one (copy, episode), both
    counted from zero. `obs` is [T+1, obs_dim] and includes the observation
    after the last step. `actions` is [T, act_dim], `rewards` is [T], and each
    array in `extras` is [T, ...]. `terminated` is true for success or death.
    `truncated` is true for a time limit or the end of a collection window,
    where `obs[-1]` is valid for bootstrapping. Never join segments across a
    reset. Copies that are resetting contribute nothing. A segment becomes
    eligible only when the outcome of its episode is known, so that earlier
    windows of a discarded episode can be left out. Other copies can trigger
    updates in the meantime.
  - `state_dict()` and `load_state_dict(state)` save and restore all that is
    needed to continue: network, optimizer, counters and the learner's own
    generators, in a dictionary that pickle can save. Trainable parameters go
    by name under "model" (the tests use this to see that an update changed
    them). CPU tensors make a save portable. A round trip must reproduce
    `explore=False` exactly.
- **Reward** (`skills/reward.py`). `reward(previous, current, events, task)`
  returns one finite float, including on death. `previous` and `current` are
  consecutive `botw.state.Snapshot`s, four game frames (0.2 game seconds)
  apart. `link.position` and `target` are absolute (x, y, z) in world units,
  y up. `link.velocity` is in world units per game second. `camera` is a unit
  direction. Ground heights are relative to Link's y, `Thing` positions are
  displacements from Link, and readings that are not available can be `None`.
  Life and damage to Link are in quarter hearts; stamina and enemy life are
  in game units. Check `current.link.dead` even when life is still positive.
  `events` is the list from `EventTracker` for this one transition. Each
  `Event` has `kind`, `game_frame` (20 per game second), `hour` (in-game
  clock) and `payload`, for example "damage" with an amount, "died", or
  "progress" with a step. `task` is this copy's `GoTo`, with `target`,
  `tolerance` in world units, a time limit in game seconds and
  `arrived(snapshot)`. Both snapshots carry the same target.
- **`train.jsonl`** uses cumulative wall seconds, held action frames
  (including discarded work), episode counts and rates. Mean length is in
  acting steps. Discarded and unfinished episodes do not enter the last 100
  outcomes. `oom_kills` counts cgroup kills since the first launch, or is
  null if that cannot be read. `--hours` is a total wall-time budget across
  restarts. The game has no save states: on a live resume the loop closes
  open windows at their last hold and starts fresh episodes. `FakeGame` can
  also reproduce a hold by replaying its inputs.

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
3. **Language model and its budget.** Decided 2026-12-28: see Players. No
   money beyond his plans' included credit and usage.

## Stretch, not committed

- Move the skills into a small open language model on a rented GPU, as the
  Inkling project did.
- A ChatGPT Skydive arm. It is reported as Mac-only, so it needs a Mac. (A GPT
  model through `codex exec` is now in the main plan; see Players.)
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

Cold sense, added 2026-12-28 (patch 0010, after M8):

- The game keeps the air temperature at Link's position. It was found by
  dumping the world manager and what it points to at four warm and four cold
  spots and comparing. `state` now reports it as `temp`, with a `zone` number
  (0 on the warm plateau; 1 and 3 seen in cold air). It is in `LinkState`, in
  the state vector (308 numbers now) and in the language model's summary.
- Measured: 13 to 17 on warm plateau ground, falling about 0.03 per unit of
  height. The plateau's cold area is -2.0 by day and -4.0 at night. Walking
  across the edge, the reading moves at about 0.6 per frame, so it takes
  about half a second to go from 15 to -2; after a teleport it jumps within
  10 frames. Damage is half a heart after 208 frames of unbroken cold, then
  every 200; 20 frames outside the cold restarts the count. The value at
  which damage starts is not known, only that 13 is safe and -2 is not.
- `go_to` now reacts to the reading falling: it backs out to warm ground
  (letting go of a wall or steering out of a slide if it has to), marks the
  contact as blocked for the planner, waits 40 frames and plans again to the
  same goal. It gives up with "hazard" only from warm ground. Without the
  patch it falls back to the old damage-based rule.
- Result on the real game, three runs of the three cold waypoints after the
  last change: Keh Namut and the Korok rock end "hazard" (or "no route") on
  warm ground at 12 of 12 life in every run but one (8 of 12 at the Korok
  rock, cause not confirmed). Before, they ended at 6 of 12 and dead.
- **Owa Daim is still not reached, and this is where the work stopped** (two
  fix rounds, the stop rule). Cold is no longer the reason: Link meets the
  cold, backs out and goes round to the east on warm ground. There, near
  (-870, 2090), he goes back and forth across a steep gully for about 3,200
  frames: the planner tries south, finds the slope blocks it, tries
  north-west, then south again. One hit of 7 quarter hearts there had no
  enemy near (probably a fall, not confirmed). The first fix round also
  showed what not to do: sending Link to a guessed point beside the cold
  edge parked him next to a Bokoblin camp and got him killed; that was
  removed. Asad's decision (2026-12-28), after first saying to move on: do
  not leave it, find out why. What was found is in the next note.
- Full eval with the cold sense in: 6 of 10 then 7 of 10 waypoints, fights
  5 of 5 and extras 4 of 4 both times. The run of 6 lost Ja Baij to the
  Guardian again. So the M8 score is unchanged and still rests on Ja Baij.

Why Owa Daim is not reached (measured on the real game, 2026-12-28):

Owa Daim is not a walking problem. The game put two obstacles in front of
it on purpose, and a third way round that is cold.

- Where it is. The shrine (-925, 274, 2312) stands on a rock shelf. North
  and west of the shelf is a mesa (height 290 to 335) that is cold on top
  everywhere measured; a walkable slope runs from the mesa down onto the
  shelf, and the shelf itself is warm (15.7). East and south of the shelf
  the wall drops 83 units, straight down, to a flat warm strip at height
  190 (x -920 to -893, z 2280 to 2345).
- Obstacle 1, a ravine. That strip is cut off. East of it is a ravine 12 to
  15 units wide with its floor at height 120 to 130 (70 below), running
  from z 2245 to the south end; beyond the ravine is the warm low ground
  (height 190) that Link can walk to from the start. South of the strip the
  ground is also 60 below. Pine trees stand at the ravine's edge. In the
  game the meant way across is to fell a tree with an axe so that it falls
  over the gap (remembered from the game, not yet tried here).
- Obstacle 2, a wall taller than his stamina. One full stamina wheel lifts
  Link about 28 units (measured 32 to 35 stamina per unit, 0.036 units a
  frame; a jump while climbing costs 310 stamina for about 3 units, so
  jumps are worse). The wall is 83. It is meant to be climbed in five
  pitches with a rest on small ledges, found by climbing with god mode on:
  floor 190 -> ledge at 207.5 (x -916.5 to -920.4, z 2320.7 to 2324.4) ->
  ledge at 230.1 (-919.6, 2321.3) -> ledge at 248.2 (-917.5, 2308.7),
  reached by climbing up and to the right -> ledge at 259 (x -921 to -915,
  z 2303 to 2307) -> top at 273. The second and third ledges sit under the
  lip of the top, so the ground rays, which look straight down from above,
  cannot see them. Rays started lower do find them, but they also report
  surfaces inside the rock that Link could never reach (one at 255 turned
  out to be inside the pillar), so they cannot be trusted alone.
- The cold way. Through the cold hill and over the mesa is about 250 units
  of cold ground with a climb in it, about 1,250 frames. Cold takes 2
  quarter hearts every 200 frames, so that is 12 quarter hearts, exactly
  all Link has at the start. It needs food eaten on the way or a source of
  warmth.
- What the walking skill does wrong, apart from the above: it has no
  memory of ground it has already tried, so on the low ground it goes back
  and forth instead of ending "no route" with a reason; it starts a climb
  without a full stamina wheel; and it answers "no route" at once, without
  letting time pass, while Link is falling.
- Not confirmed: whether there is another way onto the strip; cold at the
  foot of the mesa's east wall. (The tree bridge was confirmed later the
  same day, see the next note.)

The warm way to Owa Daim, found and partly built (2026-12-28, later):

- The tree bridge is real. Three pines stand 4 to 5 units from the ravine's
  east rim, at (-872.2, 2295.2), (-871.4, 2303.6) and (-868.9, 2310.1). Cut
  from its east side with the axe, the pine at (-871.4, 2303.6) fell west
  and its trunk lay across the whole gap, 14.5 units, onto the strip. Two
  hits fell a pine (three presses, the first often misses). Link then
  walked across it by hand, 18 units on the trunk without leaving mode
  "ground", and stood on the strip. The trunk is about 1.2 wide and its
  line has to be followed closely (two earlier tries slipped off the side
  after 6 and 9 units). The line that works: through the trunk actor's
  position, along the direction Link faced when he cut it. Getting on: a
  jump over the stump, then a jump at the trunk's cut end.
- What trees are to the game: scenery until Link is within about 10 units,
  then an actor. Walking into a trunk makes Link climb it. A felled tree
  becomes two new actors, `..._Trunk` and `..._Stump`. Our rays see neither
  standing trunks nor the fallen one (they look at ground layers only), so
  the port's `rays` is getting an option to include objects and trees.
- Two Bokoblins live on the strip at the wall's foot. With god mode off
  they took Link from 12 to 3 quarter hearts while the walking skill kept
  trying to grab the wall. The fight skill beat them when called.
- The wall: with a new port command (`rays`, patch 0011: any ray from any
  point to any point) the walking skill finds the real ledges and climbs
  the 83 units by itself: five pitches, a rest for a full wheel on each
  ledge, lowest stamina 238, about 3,450 frames, no fall, ending at the
  shrine door. In 10-second calls, as the language-model players use it,
  it finishes the pitch it is on before returning and remembers the
  journey between calls (the memory lives with the game, not the skill).
- The fourth ledge is about 3 by 5 units with a 68-unit drop on three
  sides. Link topped out on its lip and, lining up for the last pitch,
  walked off it (with god mode off: dead). It also once chose a "ledge"
  that is inside the rock. After the third fix round, with god mode off
  and in 10-second calls: go_to answered "enemy nearby" until the test had
  fought both Bokoblins, then climbed four pitches with no fall and full
  life and stood in the middle of the fourth ledge. The last pitch did not
  start: the new guard against stepping off also refused to let him lean
  on the rock he has to grab. With Codex.
- The tree attack skill works on the real game after its fix: three
  presses, tree down, and the result gives the trunk, the stump and the
  direction it fell. The port's `rays objects` (patch 0011) sees standing
  trunks and the fallen trunk: a ridge 1.0 to 1.2 above the ground from
  (-873, 2303.7) to (-892, 2306.3), on the line predicted from the trunk's
  position and Link's facing at the cut.
- Regression found by the full skills evaluation on this code: waypoints 6
  of 10 (was 7), fights 5 of 5, extras 4 of 4. The walk to Ja Baij shrine
  ends "no route" after 51 seconds: Link hopping up a 2-unit rock step
  passes through "climb" and "air" for a moment, and that is now recorded
  as a fall from a wall, which blocks everything beyond it. With Codex.
- After the fourth fix round, god mode off, 10-second calls, from the
  wall's foot: go_to climbed all five pitches and arrived at the shrine.
  (It used a ledge at (-917.4, 254.6, 2327.4) that I had told Codex was
  inside the rock. It is real: Link stood on it. My earlier note was about
  a different point 3 units west.) The fight skill twice ended "enemy
  missing" with the enemy alive. Cause found later the same day
  (reproduced 5 times in 9 fights): the axe's hit launches the Bokoblin,
  it flies off the island at about 0.7 units a frame and leaves the actor
  list. The enemy really is gone; the skill's wording was wrong.
- Full skills evaluation on the fourth-round code: waypoints 6 of 10,
  fights 5 of 5, extras 4 of 4 (eat now passes in no game time, because
  menu frames are no longer counted). Ja Baij no longer quits early; Link
  now dies 29 units short of it, shot by a decayed Guardian.
- Guardians near Ja Baij (measured 2026-12-28): three decayed ones. Each
  is three actors: `Enemy_Guardian_A_Fixed_Moss` (the body, e.g. (-500.0,
  177.0, 1995.0)), `GuardianBeamCannon` (the eye, 3.9 above, e.g.
  (-501.21, 180.88, 1996.04)) and `GuardianWeakPoint`. The other cannons
  are at (-446.45, 180.14, 2029.55) and (-459.48, 180.37, 1949.08).
  - Sight: a ray from the cannon (started 1.0 out) to Link's ground +1.0.
    At 15 test spots: no shot at any spot it calls hidden (4 of 4); it
    calls seen three spots that were shot (40 to 54.5 units) which a ray
    from the body missed. Shots land at 54.5 units at least.
  - Timing, awake Guardian, Link standing still: the hit lands 138 to 144
    frames after he appears. Sight broken for 40 frames: 124 more frames
    after he comes back; broken for 90: 112. Hidden for good: no hit.
  - A Guardian that has not noticed Link did not shoot in 400 frames at
    16 to 36 units (from the west, in plain sight); at 12 units it woke
    and hit after 284 frames. Once awake it stayed awake for 1,800 frames
    with Link far away. In other runs one was already awake at 24 to 26
    units; what wakes it at range is not understood.
  - The measured map (2-unit cells, all three cannons) has no fully
    hidden way to the shrine. The best way is about 115 units round the
    south with one seen stretch of 14 to 18 units through a gap in the
    south wall, then a 5-unit wall climbed in shadow.
  - First Guardian rule from Codex (50 frames of sight at most, cover to
    cover): Link stayed alive but paced in one 6-unit patch for 6,700
    frames, 90 units short, because nothing plans further than the local
    grids. The longer-range route search and a no-progress stop are with
    Codex.
- Guardian route, second version from Codex (a map of the whole area,
  a committed chain of covers, limit 80 frames, eye on the cannon), live:
  Link followed the chain for about 100 units round the south to the last
  cover before the open crossing, in about 1,250 frames, then failed the
  crossing three runs out of three, alive ("Guardian route blocked after
  repeated attempts"). Once he overshot a waypoint and stood in the open
  for 199 frames; once he sprinted in circles of radius 2 round a cover
  point until the wheel was empty. Measured next to the site: a plain run
  is 0.277 units a frame; a sprint about 0.40, draining a full wheel in
  about 66 frames (26 units), after which Link crawls. The 14.8-unit
  crossing needs 54 frames at a plain run. With Codex next.
- What wakes the Guardians: a one-time cutscene (the game's event
  "Demo333_0"), triggered in the wall gap at about (-484.9, 177.7,
  2010.0), in the middle of the open crossing. For about 110 frames the
  world is unloaded (every read fails) and Link cannot move. Standing
  still there afterwards, the first hit came 162 frames after control
  returned; forward cover is 39 frames away at a run. A second pass in
  the same game has no cutscene. With the third version of the crossing
  code Link ran into the cutscene, then retreated and gave up, alive.
  The rule that an interruption restarts the sight count and is not a
  failed attempt is with Codex.
- Ja Baij past the awake Guardians, fourth version of the crossing code
  (god mode off, from 70 units west): 3 walks of 3 arrived, about 1,440
  frames, 69 frames in sight at most. The cutscene interrupts the first
  crossing; Link steps back to cover and crosses again.
- Full skills evaluation after that: still waypoints 6 of 10 (fights 5
  of 5, extras 4 of 4). The Ja Baij walk from the evaluation's start now
  stops 296 units short with "no progress": a rule I asked for with the
  tree fix (let go of anything grabbed outside a planned climb) fires on
  ordinary rock steps and hillsides. All five places it fired are plain
  terrain by rays. With Codex. Owa Daim, Keh Namut and the Korok rock
  still fail on the cold, as before.
- With the terrain-grab rule narrowed to real standing objects (plain ray
  misses, object ray hits), the evaluation's Ja Baij walk gets through
  again and reaches the last cover, but runs out of time 41.7 units short
  (4,991 frames; alone it arrives in 5,621). Still 6 of 10. Three places
  lose the time: 1,100 frames dropping into and climbing back out of a
  gully round (-695, 1955) (floor 176 to 180 between decks at 192; map
  in `recordings/owa-wall/gully-map.txt`), 800 frames because the three
  Guardians are found one at a time and each find re-plans the route, and
  150 frames stepping back after the wake cutscene. With Codex.
- After those three fixes the evaluation's Ja Baij walk passes inside its
  limit (230.85 s of 249.59 s), the first time that waypoint has passed.
  But the tower site, which always passed, failed in the same run ("no
  way found from here", 38 units left), so the count is still 6 of 10.
  Cause, from the trace: the new gully memory, as I worded it ("ground he
  climbed out of is not entered again"), also fires on a rock mound a few
  units high 12 units from the goal, and closes the way down its far
  side. Narrowed to places that take a real climb to leave; with Codex.
- Next evaluation: tower site passes again and Ja Baij passes (225.5 s),
  but the cave exit, the easiest walk, ended in a death after 14.6 s, so
  still 6 of 10. Reproduced alone, same frame: a new "walk round an
  object" step (added for a run that stopped behind an object) turned
  Link back from a thing 0.2 units wide beside the cliff path; the
  detour's first waypoint lay 1.3 units from the edge, he ran at it,
  overshot and fell. Second death of this kind after the pillar top. The
  fix asked for is a guard in the walking step itself (never move to
  where the ground is missing within a turn's carry, walk near edges),
  so that no planner mistake can walk him off; with Codex. (The extras
  in that evaluation are void: I started a probe while it was running
  and the two games interfered.)
- Fight now reports health (`life_before`, `life_after`, `life_lost`,
  `hits`) on every ending and stops with "low life" at or under
  `leave_at` (default 4 quarter hearts) while an enemy lives; it does not
  eat or run by itself. Live: six meetings from full health reported
  their losses (0 to 4); six begun at 6 quarter hearts ended once with
  both enemies beaten unhurt and five times with "low life" at 4 or 2,
  the enemies listed with distances, and no death.
- With the guard in the walking step (brake before missing ground, walk
  near edges, every path checked for clearance): cave exit passes again
  (27.2 s), Ja Baij passes (211.7 s), fights 5 of 5, extras 4 of 4; but
  the tower site ran out of time 30 units short (213 s; it took 150 s
  before), so still 6 of 10. The guard and the clearance treat any drop
  over 6 units as dangerous, and the plateau is full of those; the walk
  was turned off its usual slope into a hollow for 1,350 frames.
- With danger narrowed to drops over 20 units: tower site passes (134 s),
  cave exit passes, Ja Baij passes (207 s), fights 5 of 5, extras 4 of 4;
  but this time the east path failed ("no way found from here", half its
  time left) and the Korok rock walk died of cold after six visits into
  it. Still 6 of 10. Over five evaluations a different easy waypoint has
  failed each time, each from a rule added the round before (several of
  them mine). The east path case: an enemy pushed the route into a
  hollow, Link climbed out onto a rock, and the "do not go back into
  ground you climbed out of" memory would not let him step down again.
  Asked of Codex: every soft rule (journey memories, rejected vias,
  marks, enemy avoidance) is a preference that planning drops, class by
  class, before it may say "no way"; only real hazards stay hard. And a
  health reserve of 4 quarter hearts against the cold.
- Three more waypoint evaluations on that code, to see the spread: 7 of
  10, 6 of 10 and (third, see below). The 7 is the first with Ja Baij in
  it. In the 6, the east path ended "enemy nearby" (the Bokoblin from
  (-880, 1805) followed him), which is go_to handing back as designed and
  the evaluator counting it a failure; and the Owa Daim walk died with an
  enemy beside it and no trace record for 1,700 frames. Asked of Codex:
  any walk ends "hurt" as soon as health is lost to something other than
  accounted cold; and the evaluator answers "enemy nearby" as a player
  would (fight, then walk on, inside the same time limit), printing both
  counts: passed with no fight, and passed in all.
- Twelve end-to-end Owa Daim runs on the guard code: 6 arrived, no
  deaths, 5 stopped on ledge 4 ("unsafe drop ahead") and 1 at the wall's
  foot ("no safe attach"). Before the guard it was 11 of 12. On ledge 4
  Link tops out and, in five runs of twelve, drifts east toward the open
  side; the guard stops him 0.6 units from a 64-unit drop, which is what
  it is for, and then the climb gives up instead of going on from where
  he stands. Asked of Codex: a brake is not an ending.
- With soft rules as preferences, the cold reserve, the "hurt" ending and
  the evaluator answering "enemy nearby" with a fight: the full
  evaluation passes, 7 of 10 waypoints (all 7 with no fight needed),
  fights 5 of 5, extras 4 of 4. Owa Daim ended "low life" after one
  fight; Keh Namut "too cold to continue"; the Korok rock walk died.
- That death, and the one two evaluations earlier, was not the cold air:
  it was a lake of freezing water (life 6 to dead in 16 frames, air at
  16.5 degrees), which the walker cannot see, and which the new "drop the
  soft rules before giving up" rule walked him into. Measured since: the
  game's own water height files in the dump decode (64 by 64 entries a
  tile: height, flow, kind). Decoded terrain from the same tiles matches
  the game's ground rays to 0.01 to 0.06 units with no offset; the pond
  by Oman Au decodes to a flat 171.3 with all 28 recorded swims inside;
  the lake decodes to 249.1, kind "ice water", and Link swam there at
  247.2 to 247.8. The Korok rock waypoint stands on a causeway 2 to 4
  units wide across that lake. One inexactness: near the lip of the
  lake's falls the file's surface slopes down over 8 to 16 units where
  the game's water is still level. So water can be a sense read from the
  dump on the box (never committed): asked of Codex, with freezing water,
  lava and poison as hard limits. This also answers the open point above
  ("water cannot be seen before the first swim").
- First GPT session (2026-12-29, `codex exec` on Asad's ChatGPT plan, "make
  progress", new game, 25 decisions, 215 game seconds, about 10 seconds
  of wall time a decision): no malformed replies, no deaths, no visible
  change in the plan's Codex allowance (81% before and after). It named
  the Great Plateau Tower as its goal in its first reason and walked
  toward it, got through the slate scene by trying buttons after
  `dialogue` timed out four times, and then walked on with one heart.
- It had one heart because our `interact` skill, walking 64 units to the
  axe, sprinted off the cliff by the cave's lookout: a fall of 26.5 units
  cost 7 quarter hearts and 9 more units 1 more. The cliff guard did not
  hold in that skill's walk. With Codex: the guard in every skill that
  moves Link, no sprinting within 6 units of a drop over 20, and health
  accounting in every result.
- That fall also places fall damage: none at 23.3 units, seven quarter
  hearts at 26.5.
- With "a brake is not an ending" (stand still after topping out, then
  re-measure; jump-grab from where he stands if rock is in reach) and the
  foot attach judged from his footing: twelve end-to-end Owa Daim runs,
  12 arrived, no deaths, full health, no brake needed in any. The first
  clean set.
- The evaluation is deterministic, and that hid something: on the ledge
  code the Ja Baij walk, after six passes in a row, fails identically
  every time (4 of 4): stuck at the edge of a shadow 41 units from the
  shrine, five dashes of 0.1 to 0.4 units each seen at once. The traces
  match the last pass exactly until a small climb where the new "stand
  still after topping out" costs 2 frames. So the Guardian crossing was
  passing on one timeline only. Asked of Codex: rest well inside cover,
  wait there and re-survey when a dash is cut short, and give the
  evaluation `--delay-frames` and `--repeat` so the timeline can be
  shifted. Evaluation on that code: 6 of 10, fights 5 of 5, extras 4 of
  4, no deaths (cold walks ended "too cold to continue" with 10 and 12
  quarter hearts left).
- First "Have fun" session (Haiku 5.5, low setting, new game, half a game
  hour allowed, $0.11): 135 decisions, 528 game seconds, no deaths, no
  damage. It picked up a sword, walked from the cave to the Oman Au
  shrine (the first M9 session never got 200 units from the cave in two
  hours), tried about 40 times from several sides to use the shrine's
  terminal, which is dormant until the tower is activated, and then
  chose `stop_playing`: "Further tries look unproductive, so I'm ending
  the session here." The GPT session, told to make progress, named the
  tower as its goal at once. Two short sessions, so a pilot and no more;
  but the walking no longer decides what a session shows.
- Second "Have fun" session, same code and same start, GPT through Codex
  (low setting, stopped by a cap of 200 decisions at 1,396 game seconds):
  no deaths, half a heart lost. It picked up a weapon and mushrooms, walked
  to the tower and activated it (the first tower any model has reached
  here), climbed down the tower's lattice by hand with `controls`, heard
  the Old Man out, and was wading toward the shrine when the cap ended it.
  58% of its game time went to dialogue and scenes. Side by side, on one
  instruction: Haiku wandered, found the dormant shrine, tried it about 40
  times and quit after 9 game minutes; GPT followed the game's own marker.
  Neither gave "fun" as a reason for anything; GPT's stated reasons are the
  game's objectives. One session each, so this is a pilot. `dialogue` still
  times out on long scenes (GPT pressed + itself to skip one).
- Water sense built (`botw/watermap.py`, reading the dump on the box):
  the lake reads 249.09 ice water, the pond by Oman Au 171.30, dry ground
  near zero. First live walk with it: the Korok rock walk ended "water"
  215 units out. Two rules I had given were wrong: "the highest surface
  within 10 units" and "water is level, spread it over lower ground"
  between them flooded 618 cells downhill of a small ankle-deep pond on
  the hill above the Shrine of Resurrection (looked at in screenshots:
  the pond is real, the slope beside it is dry grass). The file itself
  was right there. Corrected rule, with Codex: the file's own surface at
  the cell against the real ground, plus one narrow correction at the
  lip of a falls.
- The guard now holds in every skill's walk: the `interact` walk that ran
  off the lookout cliff, replayed three times from the hillside above,
  ended at the axe with full health each time, and its result carries
  the health accounting.
- Corrected water rule, sprint-only cap and Guardian timing fix, checked
  live (evaluation 18): 7 of 10 waypoints, 5 of 5 fights, 4 of 4 extras, no
  deaths; 902 offline tests. Ja Baij passes again, and passes 7 of 7 with
  the start delayed by 0 to 42 frames (it failed 4 of 4 before). The cause
  of the old failure was a retreat to a point 0.17 units away that a
  movement watchdog called blocked. Korok rock now walks round the freezing
  lake along the ridge to the north and runs out of time 127 units short:
  no death, but the rock stands on a causeway in that lake, so this
  waypoint needs the causeway. Keh Namut still stops for cold; Owa Daim by
  plain `go_to` still needs the tree felled first.
- The same code, end to end to Owa Daim: 8 of 12 arrived (12 of 12 on the
  code before), no deaths. With the water map switched off: 11 of 12. What
  the 36 runs show together: on the old code the felled tree always lay
  within 6 degrees of one line, because the walk to it always took the same
  time. The guard in the attack's walk-in changed that time by a few
  frames, the tree now sometimes falls 9 degrees to one side, and every
  "could not mount the fallen trunk" is such a tree (3 of 5 of them; the
  retries start from the same bad stance, 0.8 to the side and 30 degrees
  off). Three more weak points showed once the timing varied: stepping off
  the side of the trunk on the way back to the bank (one run, one heart),
  enemies met on the far side (five runs, none before), and a ledge jump
  that misses after such a fight (two runs). So the old 12 of 12 measured
  two or three identical runs, not the route. Next round is about these.
- Next round, checked live: 11 of 12 arrived, every run at full health, no
  enemy met (the climber had been choosing a place to take hold of the
  wall 24 units from a patrol; it now prefers one away from enemies), no
  fall from the trunk, no missed ledge jump. Evaluation 19: 7 of 10, 5 of
  5, 4 of 4, no deaths; 931 offline tests, which now run with a water map
  and with trunks lying at five angles. The one failure is the angled tree
  again, and the trace now shows why: when the tree falls that way its
  near end comes to rest 0.25 from the stump instead of 0.9, so Link has
  to go from the stump's top straight onto the trunk, and the stump's top
  is off the trunk's line (0.85 to one side, 0.15 to the other). A path
  along the line treads on the stump's edge and slips off the same side
  each time; lengthening the run-up, which is all the retries did, cannot
  help. Next: cross the stump at its own middle, or mount from the side.
- Stump fix, checked live over 24 runs: 22 arrived, no deaths, no enemy
  met, and no trunk failure at all; the three angled trees among them were
  all mounted (the path now crosses the stump at its own middle and a retry
  moves away from the side it slipped to). 954 offline tests. The two
  failures are in the climb: one run found "no safe attach" at the wall's
  foot, one had its jump press ignored by the game at the top ledge (Link
  0.35 from the rock, still on the ground after the press; the cause of
  that is not known yet).
- The ledge jump that "the game ignored" was not ignored. Measured: in the
  failed run Link was sliding backward off the rock's foot at the moment of
  the press (velocity pointing straight away from the rock), and a sliding
  Link cannot jump. Put on the two resting spots by teleport, the jump held
  the wall 16 times of 16 from the good run's spot and 3 of 16 from the
  failed run's, half a unit along the same ledge, on any bearing; rays show
  the face equally upright at both. So what decides a ledge jump is where
  along the ledge Link takes off, and a retry has to move, not repeat.
- Scenes. `dialogue` now lasts up to 60 game seconds a call and says what
  it saw (a 156-second scene by the tower: three calls with names and
  times, where the GPT session spent sixteen empty ones). The tower
  sequence itself showed something the frame budget cannot handle: part of
  it is a pre-rendered movie, and a movie plays in real time however fast
  the game is stepped (730 game frames in 1.2 real seconds, picture still
  fading in). A press of 3 game frames lasts 5 real milliseconds at that
  speed, so no short press registers; buttons have to be held in real
  time. Tested by hand with held presses, one at a time: X then + skips
  the movie (as on the console: X brings up the "Skip" prompt, + confirms;
  the movie flag clears about a second later); X then minus does not, X
  alone does not, minus alone does not, A then minus does not. (My first
  reading, "minus skips it", was wrong: the + had already worked and the
  flag cleared while minus was held.) Movies are now paced by the clock in
  every skill, so the whole tower sequence completes in seven `dialogue`
  calls and control returns. With `skip` (X held, then + held, in real
  time) the movie ends 5 real seconds in instead of 61 and the sequence
  takes four calls. For training this means an episode must not start a movie, or it
  stalls for a minute or more of real time.
- Climb round, checked live. A first version went 0 of 12, and the fault
  was in my brief: I had asked for the jump from a standing start, which
  put the press 1.0 to 1.7 from the rock, and every press that had ever
  held was within 0.72. Corrected (walk in until the rock is within 0.7,
  then press; give up the spot if it is not reached or the rock sheds
  him; after a miss move half a unit along the ledge, up to four attempts)
  it went 22 of 24, no deaths, every arrival at full health but one.
  Evaluation 20: 7 of 10, 5 of 5, 4 of 4, no deaths. 992 offline tests.
  The two failures: one "blocked on the fallen trunk" (once in 24, as
  before), and the top ledge once more, where four attempts from four
  spots all failed (two shed, two missed).
- The falls correction still paints the dry slope below two ankle-deep hill
  ponds as shallow water (soft, so it only costs a detour). It will apply
  to deadly water only.
- Fall damage, measured by walking Link off real ledges with flat tops
  and landings (god mode off; `recordings/owa-wall/fall2-low.log`): falls
  of 6.9, 6.9, 13.5, 13.7, 13.8, 15.0, 15.1, 23.3 and 23.3 units cost no
  health. The deaths seen were falls of 35 units and more; where damage
  starts between 23 and 35 is not measured (no suitable ledge found
  yet). Dropping Link from a teleport never hurts him at any height, so
  that proves nothing. Danger for the guard is now a drop over 20 units
  or no ground at all; with Codex.
- Fight, measured (eight meetings with the two Bokoblins at the wall's
  foot, full health, god mode off): Link ended with 6, 4, 12, 12, 12, 8,
  6 and 5 quarter hearts of 12. Thirteen hits of 2 or 4 quarters; most
  land as he walks straight in with the enemy 3.4 to 4.6 units away, the
  rest while he swings at 1.5. Twice two hits came within 24 frames. So
  full health survives, and a fight begun at 8 or less can kill him.
- End-to-end try (fell the pine, go_to the shrine): the tree fell, go_to
  measured the trunk as a bridge and walked to it, then refused at the
  stump ("no continuous footing"), because the stump and the bit of ground
  between it and the trunk confused its footing check. With Codex. A
  trunk falls away from Link (along the line from him to the tree), not
  along the way he faces.
- The whole warm way, on the real game, god mode off (2026-12-28, after
  the trunk fix): from the east side of the ravine a test script walked
  Link to the east side of the rim pine, called attack (3 swings), then
  called go_to for the shrine in 10-second calls and nothing else. Call 1
  crossed the trunk; calls 2 to 6 climbed the five pitches; call 7
  arrived. 3,445 frames, about 115 game seconds, full life, no fall. The
  Bokoblins did not come that time.
- Ten end-to-end runs in all (2026-12-28): 3 clean arrivals (3,200 to
  3,450 frames), 1 arrival after 17,816 frames, 2 safe stops on a ledge,
  and after a change I asked for ("rest where he stands on the ledge"): 2
  safe stops and 3 deaths, all falling from ledge 4. Causes, measured:
  - Ledge 4 is a level band only 1.5 to 2 units wide, with a rim that
    slopes away for 2 units to a 68-unit drop and a small rock rib that
    cuts off its south-east tip. Link tops out on that tip, 0.1 to 0.4
    from the lip. Resting there, or pushing into rock from there, slides
    him off. The floor of ledges 3 and 4 at 0.25 spacing is in
    `recordings/owa-wall/ledge-floors.json`.
  - At the wall's foot, walking up the rubble counted as a "missed" pitch
    twice, which removed ledge 1 as an option.
  - On the strip there is a pine at (-902.5, 2311.0) that is not in the
    actor list and that plain rays do not see (`rays objects` does). Link
    walked into it, climbed it and hung there, ten calls in a row.
  All three went to Codex as one brief, with a ledge-map design of mine
  (measure the floor at 0.25 on topping out, rest on the cell with most
  room). Six runs with it: none arrived; five safe stops on ledge 1 and
  one death from ledge 2. Two of my rules were wrong: Link tops out on
  the sloping rim below the real floor, so "level = where he landed"
  took the rim for the floor; and my support rule refused the attach
  points that had always worked. Decision: withdraw the ledge map and go
  back to the fourth-round behaviour (walk at once to the pitch's planned
  landing, rest and push from there), whose only failure was a 40-step
  cap on that walk.
  Six runs with that restored: no fall from a ledge; one arrival; four
  safe stops on ledge 4, each within 0.7 of the planned landing on good
  floor (the walk's new "no progress" rule refuses a spot the old rule
  accepted); one death in the Bokoblin fight at the foot. Also seen: one
  slip off the trunk's cut end into the ravine; the game put Link back on
  the rim with one heart gone (event "Demo048_0").
  With the rest rule put back (within reach of the planned landing on
  good floor counts as resting): twelve runs, nine arrived at full life in
  3,220 to 3,410 frames, and every run that got past the trunk arrived.
  The other three stopped safely at the trunk: a new "line up before
  mounting" step sidesteps back and forth across the line and gives up.
  With Codex. (One run started at 10 quarter hearts: the probe's own
  teleport drop, not the felling.)
  With the trunk joined by walking its line from four units back: twelve
  more runs, eight arrived at full life. One stopped at the trunk (a
  third of a unit off the line three times running), one on ledge 4
  ("could not attach": the wall there runs diagonally and the scan's
  wall direction was square), one behind an unnamed "object" after two
  fights. One death: Link reached the pillar's top, the action budget
  ended there, and the next go_to call walked him off the top. Cause, from
  the trace: a failed-wall mark made on ledge 4 (15 units lower) bent the
  walk on top, and the detour ran along the top's east lip: its first
  waypoint is real ground but within half a unit of the edge (measured,
  `recordings/owa-wall/top-map.txt`), and he ran at it and turned. (My
  first reading, that those cells were never measured, was wrong; the
  rays say they are ground.) Both with Codex; keeping a turn's carry
  (1.3 units) clear of drops is a rule for all walking.
  With waypoints kept clear of drops, the failed-wall mark limited to its
  own height, a local reading of the wall's direction and a looser trunk
  mount: twelve more runs, ten arrived (three after two fights each; life
  at the end 11, 8 and 3 in those). One stopped at the trunk: the stump
  pushes him half a unit off the line at the same place on every approach.
  One death, off ledge 4: after a failed grab the climber walked to new
  footing and pushed again, out to the tip, and fell.
  With the grab made by a jump on ledges and the approach bent round the
  stump: twelve more runs, eleven arrived, no deaths, no stops at the
  trunk or on a ledge (three runs fought twice and ended with 4, 8 and 7
  quarter hearts). The one stop was at the wall's foot, standing on
  rubble three units up: two pushes did not grab ("no safe attach for
  ledge at y 207.4"). The foot still grabs by pushing; a jump there after
  a failed push is the obvious next step.
- Grabbing a wall, measured on ledge 4 (god mode on, five footings by
  five bearings, `recordings/owa-wall/grab3.log`): walking into the rock
  grabbed it 17 times of 25, took 16 to 60 frames, and twice walked Link
  along the face and off the ledge; from the planned landing 4 of 5
  pushes never reached the rock. Walking in with a jump grabbed it 25
  times of 25 within 16 frames and never walked off. (My first run of
  this probe was wrong: teleports do not take while he hangs on a wall,
  so later trials were Link still climbing.) Attach by a jump on ledges;
  with Codex.
- Stopping distance, measured on flat ground (three trials each, identical;
  `recordings/owa-wall/stop1.log`). Speed in units a frame, then how far
  Link carries on after the stick is let go: stick 0.4: 0.079, 0.13;
  stick 0.6: 0.110, 0.16; stick 0.8: 0.186, 0.30; full run: 0.277, 0.48;
  sprint: 0.404, 0.60. He stops within 6 frames. Throwing the stick into
  reverse stops a run sooner (0.21) but a sprint later (1.02).
- Where Link can stand (first rough measurement, 2026-12-28): placed on
  open slopes whose tilt was worked out from rays over 4 units, he stood
  still for 90 frames on every slope up to 46.6 degrees (14 spots from 16
  to 47 degrees) and had already slid 1.5 units within 30 frames at 49.8
  degrees. So the game's limit is between about 47 and 50 degrees. The
  probe was crude above 50 (several placements did not take); refine it
  before a rule depends on the exact number. The climbing skill does not
  use tilt yet.
  Second, finer measurement (90 spots, one placement each, tilt measured
  again under his feet with rays half a unit apart, 120 frames with the
  stick at rest; `recordings/owa-wall/slope2.log`): from 44 to 49.5
  degrees he stood at 34 spots of 37 (the other three slipped under a
  unit, each beside steeper ground); from 50.4 degrees up he slid at 11 of
  16, usually 4 to 20 units. All seven spots at 49 to 49.5 held and the
  one at 50.4 slid 10.8 units, so the limit is 50 degrees, give or take
  the degree of noise in the tilt reading. A few spots read as 53 to 58
  still held him (a bump or shelf under his feet), so a steep reading
  means "expect to slide", not "will slide".
- The eat action never worked in the M9 session: 26 of 32 calls ended on
  the 10-second cut and the other 6 said "no food". Cause, read from the
  code: every menu step waits 240 frames and eating takes ten of them, so
  eating needs about 2,800 frames and is always cut at 300, with the menu
  left open. And with no name given it only looks for an apple or a cooked
  dish, so it said "no food" while Link carried mushrooms. Not fixed yet.
  Rechecked 2026-12-28 on the real game with the current code: it works.
  At 4 quarter hearts with a Hylian shroom and two apples, three calls
  ate one item each (shroom first) and each gave 2 quarter hearts; the
  fourth said "no food". Each call still steps about 2,800 frames with
  the game paused in the menu, and is no longer cut short.
- A fact about our test teleport: `goto` requests are applied one at a
  time over the following frames, so a retry loop queues several and Link
  is put back in the air again and again for a second or two. Send one and
  wait.

Open design point, raised by Asad 2026-12-28: things under a roof (caves,
shrines under rocks, building interiors, bridges).

- Seen in the first Haiku session: a terminal in the starting cave, 43 units
  under the rock Link stood on. The walking skill's map has one height per
  spot, read from straight above, so it took the roof for the target's
  ground, stood on it and reported 0.4 left. The model asked again about 60
  times.
- Finding hidden things and solving what guards them (a rock to blow up, a
  shrine quest) is the player's work, not the walking skill's. The skill's
  work is to get to a place when there is a physical way, under a roof
  included, and to say truthfully why not.
- What that needs, not built yet: (1) walk to a point with its height, on a
  map that can hold more than one level (rays started at Link's own level,
  plus the any-direction rays of patch 0011); (2) results that give the
  height difference and the reason ("target is 43 below, under solid
  ground"); (3) the list of nearby things must not show what Link has no
  line of sight to (Asad's decision, 2026-12-28: hide them). Today it shows
  everything within its radius, through rock. Passing through the game's
  own shrine sensor is a possible later exception, not decided.
- Also decided 2026-12-28: the attack skill may target trees, so a player
  can fell one (the tree bridge at Owa Daim). The walking skill never fells
  a tree by itself.

M9 so far (2026-12-28), before the 2-hour session:

- Built: a host on the box that owns the game and runs one action for up to
  10 game seconds, and a player on Asad's PC that asks the model, through an
  SSH tunnel. Three ways to reach a model: the Anthropic API, `claude -p`
  and `codex exec`. A full record per decision, a closing question, resume
  after a dropped connection, and a `controls` action for raw buttons.
- What the model is told was cut back to what a new player could see: no
  game or character name, no place names, only owned runes and items, only
  things in the world that a player could see as separate objects. Even so,
  GPT named Link, Hyrule Castle and Death Mountain from one screenshot, so
  the models know which game this is.
- Two short sessions on the real game with Haiku 5.5 at the low setting and
  "make progress": 40 and 60 decisions, no malformed replies, no deaths.
  Measured cost: $0.0006 a decision (about 4,000 fresh input tokens, 3,900
  cached, 300 out), 3 to 5 game seconds per decision. A 2-hour session should
  cost $0.50 to $1.50 on Haiku and about 20 times that on Sonnet 5.6.
- What the sessions showed about our side: the first list of nearby things
  included Link's own slate and armor and invisible engine markers, and the
  model spent 20 of 40 turns trying to pick up its own slate. Fixed. The
  second still listed things other characters hold. In the second session
  the model picked up five branches and the axe, equipped the axe, and got
  through the slate tutorial by pressing the right button itself with
  `controls` after `dialogue` could not.

M9 live check, done 2026-12-28 (Haiku 5.5, low setting, "make progress",
new game, no shrine help): the session ran to the 2-game-hour cap with a full
log, so the check passes.

- 661 decisions, 7,202 game seconds, $0.60, no malformed replies, no
  fallbacks, no retries. About 11 game seconds per decision.
- How far it got: out of the starting cave and no further. 56 map cells of
  20 units visited, all within about 200 units of the cave. No tower, no
  shrine found, 13 deaths, 162 quarter hearts of damage. 92% of its actions
  repeated an earlier one.
- What it did: 475 of 661 actions were walks. Of those, 303 ended on the
  10-second cut-off and 166 "no route". It spent most of the first hour
  trying to reach a terminal inside the cave from the rock above it (see
  the open design point on things under a roof), and part of the second
  with half a heart, unable to eat because the eat action left the menu
  open. At the end it was carrying a stone toward a stand.
- Its closing answer said the same: most of the time went to walks that
  failed, and "I don't experience enjoyment the way a person does", naming
  the recovery from the menu loop and the stone as the most purposeful
  parts.
- What it says about our side, in order of cost: the walking skill and the
  nearby list (both being fixed: line of sight, height in results, ending at
  once when the target is straight above or below); the eat action leaving
  the menu open (not yet looked at); nothing about the model's choices can
  be read from this session until those are fixed.

The control socket offers more than the docs list (full list saved in
`~/savagewind-linux/cloud-results/control-commands.txt`):

- `collectibles`: Korok seeds, shrines found and cleared, towers. Asad's save
  reads 900 seeds, 83 shrines, 15 towers.
- `life <quarter hearts>` sets Link's life; `hearts` sets heart containers.
- `mem scan` / `rescan` / `read` search and read game memory (how to find
  life, stamina and similar values to read back).
- `look <yaw> <pitch>`, `camera`, `input`, `places`, `time`, `weather`.
- `gpuprof`, `threads`, `frames`, `bench` for performance.
