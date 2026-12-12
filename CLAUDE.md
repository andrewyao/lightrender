# CLAUDE.md

lightrender: the wgpu renderer shared by lightandseek, lightandexplore, and lightlifesim (sibling checkouts). Each game depends on it by git rev.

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
- **Non-test code doesn't panic on fallible paths.** Asset bytes are untrusted: parse through `Reader` and return `BadAsset`. `expect` only for a true internal invariant, with a message saying why it holds.
- **No `unsafe`.** The workspace sets `unsafe_code = "forbid"`.
- **Prove it:** a bug fix lands with a test that failed before it. Fix a lint rather than `#[allow]` it; an allow carries a one-line reason.

## Commit messages

Do not add a `Co-Authored-By` (or similar co-author) trailer to commit messages or PR descriptions.
