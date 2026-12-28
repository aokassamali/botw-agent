# Savage Wind Recomp patches

`0001-step-command.patch` targets the MIT-licensed port at tag `v0.7.2-beta.1`.
It adds the developer socket command `step` to advance the game's main thread
and presenter by the same frame count, then hold both while commands continue.
The control socket uses `TCP_NODELAY`. On POSIX, a pipe wakes the server
when replies are ready, and `sendmsg` sends queued replies together.
The code changes are confined to the port's own runtime and its control test,
with the command reference in the port's `docs/CONTROL.md`.
No game files, generated code or third-party dependencies are included.

`0002-surroundings.patch` applies after 0001 on the same tag. At a `step 0`
hold the game's main thread can list actors around Link with `nearby` and
sample a grid of ground heights with `ground` without advancing a frame.
The ray calls are guarded by five function hashes for game version 1.9.0.

`0003-step-game-frames.patch` applies after 0002. It makes `step`, `press` and
`stick` count game frames. The queue can serve a hold even when a frame skips
its present. Both `step` and `state` report `game_frame` alongside the existing
present count, `frame`.

`0004-state-event.patch` applies after 0003. It adds the active event name
(`event`) and video playback flag (`movie`) to `state`, both while running and
at a hold. An empty name means no event, and `?` means the name is unreadable.

`0005-save-command.patch` applies after 0004. The developer command `save`
queues one autosave request for the game thread, whether running or held.
`state` counts requests made and save-file writes seen. The game decides
whether it can save.

`0006-link-life.patch` applies after 0005. It adds `title` and `loading` to
`state` for world entry, and reports Link's `life` and `max_life` in quarter
hearts once the game thread has read them this boot.

`0007-autosave-switch.patch` applies after 0006. The developer command
`autosave [on|off]` reads or changes the same in-memory flag the benchmark
uses. Turning it off after each load keeps the starting save newest for
in-place resets. Turn it on for direct `save` requests.

`0008-link-state.patch` applies after 0007. It adds Link's raw movement
flags, two rotation axes and health to `pos`. `facing_b` is Link's forward
direction. The raw `air` field is unreliable for airborne detection. It can
read 0 during a fall and stay at 256 after Continue. Use the flag bytes to
determine ground contact as in `botw/state.py`. The developer
command `flag` reads up to 32 named boolean or signed integer game data
flags and reports which names were found.

`0009-pouch.patch` applies after 0008. The developer socket reads the
inventory on the game thread under the native pouch lock. A free-running
query borrows the next frame boundary and resumes automatically.

| Command | Data |
| --- | --- |
| `pouch` | `items` in page order with category, zero-based slot, actor name, raw count or durability (`value`) and `equipped` |

The port is https://github.com/Revivedx/SavageWindRecomp, copyright (c) 2026
Revivedx and the Savage Wind Recomp contributors and (c) 2026 Peiikai, under
the MIT licence in its `LICENSE` file. The patch and the lines of the port it
quotes as context are under that same licence.
