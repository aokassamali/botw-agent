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

The port is https://github.com/Revivedx/SavageWindRecomp, copyright (c) 2026
Revivedx and the Savage Wind Recomp contributors and (c) 2026 Peiikai, under
the MIT licence in its `LICENSE` file. The patch and the lines of the port it
quotes as context are under that same licence.
