# CLAUDE.md

The crates shared by lightandseek, lightandexplore, and lightlifesim (sibling checkouts). Each game depends on them by git rev.

- `lightrender`: the wgpu renderer.
- `lightmath`: plane geometry (`Vec2`, `Footprint`, `finite`) and the seeded PCG32 `Rng` the games' deterministic cores share. No I/O, no clock, no OS randomness.
- `lightaudio`: synthesized sound and music: `Tone`s, music `Note`s and the `Conductor`, and with the `web` feature a Web Audio `Mixer` whose sound and music switch apart. Every game gets both switches, never one master mute.
- `lightrooms`: the room shells. A game's authority implements `lightrooms::Game`; feature `server` runs it behind tokio + axum, feature `worker` as Cloudflare Durable Objects. Without features it does no I/O, so a game's deterministic core depends on it for `ConnId`, `Step`, and the room list.

## Commands

```sh
just check                                # every gate a commit must pass
LIGHTRENDER_DUMP=dir cargo test --test render   # also writes the pixel tests' PNGs
just scene                                # sample scene from the fixtures
cargo run -p lightrender --example pngdiff -- before/ after/   # pixel diff of two renders or two dirs of them
```

## Layout

- `crates/lightrender/src/render/cull.rs` decides what each pass draws (frustum, fog, far twins, batching). `render/shadow.rs` places the cascades.
- `docs/occlusion.md`: why there is no occlusion culling yet, the measurements, and the design for when it is needed.
- `tests/fixture/` holds CC0 assets and their `ModelInfo` table. Unit tests, the render tests, and the example include it by path.

## Rules

- **No game content.** Model enums, asset files, and bake drivers belong to the games. A game installs its assets (`assets::install`) and names models by `ModelId`. A feature one game needs goes in as data the frame carries, never as a cargo feature or a game's name.
- **A change here is a change for three games.** Before bumping a game to a new rev, run its `just check` and compare its example PNGs.
- **Input from the network is hostile** (lightrooms). A malformed or oversized frame, a bad room name, or a client that stops reading must give an error or a disconnect, never a panic or unbounded memory.
- **Non-test code doesn't panic on fallible paths.** Asset bytes are untrusted: parse through `Reader` and return `BadAsset`. `expect` only for a true internal invariant, with a message saying why it holds.
- **No `unsafe`.** The workspace sets `unsafe_code = "forbid"`.
- **Prove it:** a bug fix lands with a test that failed before it. Fix a lint rather than `#[allow]` it; an allow carries a one-line reason.

## Commit messages

Do not add a `Co-Authored-By` (or similar co-author) trailer to commit messages or PR descriptions.
