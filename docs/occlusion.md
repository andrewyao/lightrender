# Occlusion culling: measured, not built

lightrender culls by frustum (per pass, figures included), by fog, and by
distance (far twins). It does not yet skip things hidden behind other
things. This note records what that would cost to build, what it could save
today, and when to build it.

## What the games draw now

Scene-pass triangles (`Offscreen::triangles`, shadows left out) and native
render time on an Apple-silicon Mac, measured 2026-12-12 at each game's
`lightrender` branch. Time includes reading the frame back, so it
overstates the GPU's share.

| Game | View | Triangles | ms |
|---|---|---|---|
| lightandseek | City, follow camera | 239k | 3.4 |
| lightandseek | Forest, follow camera | 802k | 4.4 |
| lightandseek | Park, from above (not a play view) | 1.72M | 12.2 |
| lightandexplore | Town 0, street view | 510k | 9 (24 cold) |
| lightandexplore | Town 12, street view | 251k | 6.7 |
| lightlifesim | Every place | 44k–53k | 2–3 |

The views where occlusion would hide the most, Seek's city and
Lifesim's rooms, draw the fewest triangles: frustum culling has already
taken most of what lies out of sight. The heavy views are forests and
open ground. There, leaves are alpha-cut cards that hide little, so an
occlusion test would skip almost nothing.

## Decision

Not worth building yet. The gain is bounded by the triangles hidden in
dense views, and those views are already cheap. Build it when a game's
play view draws over about 1.5M scene triangles behind solid walls, or
when a WebGL2 device misses its frame budget on such a view. Count with
`Offscreen::triangles` in the game's examples first.

## The design, for when it is needed

WebGL2 has no compute shaders, and its occlusion queries answer a frame
late, so the test runs on the CPU:

1. **Occluders as data.** `SceneDraw` gains `occluders: &[Occluder]`,
   boxes the game knows are solid: Seek's and Lifesim's walls and
   buildings, Explore's cliffs. A game that passes none pays nothing,
   which keeps it a superset opt-in by data.
2. **A coarse depth buffer.** Each frame, rasterise the occluders' boxes
   from the scene `View` into a CPU depth buffer of about 128 x 64,
   keeping each texel's farthest covered depth (conservative).
3. **Test before batching.** In `render/cull.rs`, before
   `sort_into_runs`, test each instance's, model's, and figure's bounding
   box: project it, take its nearest depth, and drop it if every texel it
   covers is nearer. Scene pass only. Shadow passes keep everything,
   because what the eye can't see still casts.
4. **Prove it.** Add a pixel test: a box behind a wall is skipped, and the
   image is unchanged. Add a unit test that a box peeking past an
   occluder's edge is kept.
