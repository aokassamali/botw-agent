# Settings for the synthetic rock faces

`botw/fake_wall.py` reads the environment variable `BOTW_FAKE_WALL`. Its value is JSON.
The notes below list the keys.

```text
BOTW_FAKE_WALL is JSON with start [x,y,z], floor y, inward [dx,dz] (a cardinal
direction into the wall), boxes [[xmin,ymin,zmin,xmax,ymax,zmax], ...] and
optional actors [[name,x,y,z], ...]. Actor ids start at 1 in this order.
trunk_length and trunk_width control cut and pre-placed logs. trunk_direction is
for logs already on the ground. settle_frames lets a freshly cut log slide into place.
stump_size is length along the log, width across it and height above the bank.
ledge_floor is a measured height raster with x0,z0,spacing,heights (rows by z).
Ground jumps can only catch rock within 0.8 on the frame X is pressed.
jump_misses counts ground jumps onto the rock that fail to find a grip.
ignored_jumps counts ground presses against the rock that never leave the ground.
bad_grips lists [floor height, side min, side max, "miss" or "shed"] in the wall's
rightward coordinate. Rock in those strips looks solid to rays but cannot be held.
unlisted_trees hides the scenery pines from nearby while retaining object collision.
objects supplies additional boxes seen only by object rays.
run_physics defaults on for Guardian scenes. It models the measured speeds,
steering carry, sprint fatigue and the slow recovery after exhausting the wheel.
guardian_turn moves the cannon around the body with the given radius and period in frames.
coast adds the measured stick response and six frames of travel after release.
mantle_carry is a one-off horizontal coast [dx,dz] on the first top-out.
lakes are [xmin,zmin,xmax,zmax,surface,kind] rectangles, invisible to ground and rays.
shoves supplies external motion after input, [xmin,xmax,frames,dx,dz] in world units per frame.
walk_inertia is the fraction of walking velocity carried into the next frame.
ravine_return optionally supplies a rim position and event duration after a deep fall.
For an uneven face, append [dx/dy, dx/dz, dy/dz] to a box's six coordinates.
These shear the box about its upper edge at zmin.
Box surfaces can overlap. As with low ground scans, a ray starting inside a
box misses that box but can still see a buried surface.
```
